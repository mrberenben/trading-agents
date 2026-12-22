"""Unit tests for model adapters, <think> extraction, and registry discovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from ml.models import qwen3 as qwen3_mod
from ml.models.qwen3 import (
    Qwen3TradingModel,
    _JsonBraceTracker,
    _strip_end_tokens,
    extract_thinking,
)
from ml.models.registry import create_model, discover_adapters, resolve_model_class


def test_extract_thinking_closed_unclosed_and_plain() -> None:
    """extract_thinking handles closed <think>, truncated <think>, and plain JSON."""
    thinking, content = extract_thinking(
        '<think>\nRSI is neutral at 52.\n</think>\n{"action":"HOLD","size_pct":0.0,"confidence":0.6,"reason":"Neutral"}'
    )
    assert thinking == "RSI is neutral at 52."
    assert content.startswith('{"action":"HOLD"')

    trunc_think, trunc_content = extract_thinking("<think>Still analyzing momentum...")
    assert trunc_think == "Still analyzing momentum..."
    assert trunc_content == ""

    no_think, plain = extract_thinking('{"action":"BUY","size_pct":0.25}')
    assert no_think is None
    assert plain == '{"action":"BUY","size_pct":0.25}'

    cleaned = _strip_end_tokens('<think>x</think>{"action":"HOLD"}<|im_end|>', "<|im_end|>")
    assert cleaned == '<think>x</think>{"action":"HOLD"}'


class _FakeTokenizer:
    eos_token = "<|im_end|>"
    eos_token_id = 2
    pad_token_id = 2

    def __init__(self) -> None:
        self.last_enable_thinking: bool | None = None

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        self.last_enable_thinking = enable_thinking
        return "|".join(f"{m['role']}:{m['content']}" for m in messages)

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
        }

    def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = False) -> str:
        if self.last_enable_thinking:
            return (
                "<think>Trend is upward with positive MACD.</think>\n"
                '{"action":"BUY","size_pct":0.25,"confidence":0.78,"reason":"Bullish EMA alignment"}<|im_end|>'
            )
        return '{"action":"HOLD","size_pct":0.0,"confidence":0.55,"reason":"Range bound"}<|im_end|>'


class _FakeCausalLM:
    device = torch.device("cpu")

    def eval(self) -> _FakeCausalLM:
        return self

    def to(self, _device: Any) -> _FakeCausalLM:
        return self

    def generate(self, **kwargs: Any) -> torch.Tensor:
        input_ids = kwargs["input_ids"]
        generated = torch.tensor([[101, 102, 103, 2]], dtype=torch.long)
        return torch.cat([input_ids, generated], dim=1)


def test_qwen3_adapter_load_predict_thinking_and_unload(monkeypatch) -> None:
    """Qwen3TradingModel enforces use_kernels=False, handles enable_thinking, and unloads cleanly."""
    captured_load_kwargs: dict[str, Any] = {}
    fake_tok = _FakeTokenizer()
    fake_lm = _FakeCausalLM()

    def _fake_tok_from_pretrained(model_id: str) -> _FakeTokenizer:
        captured_load_kwargs["tok_model_id"] = model_id
        return fake_tok

    def _fake_lm_from_pretrained(model_id: str, **kwargs: Any) -> _FakeCausalLM:
        captured_load_kwargs["lm_model_id"] = model_id
        captured_load_kwargs.update(kwargs)
        return fake_lm

    monkeypatch.setattr(qwen3_mod.AutoTokenizer, "from_pretrained", _fake_tok_from_pretrained)
    monkeypatch.setattr(qwen3_mod.AutoModelForCausalLM, "from_pretrained", _fake_lm_from_pretrained)

    model = Qwen3TradingModel(device="cpu", dtype=torch.float32)
    assert not model.is_loaded

    with pytest.raises(RuntimeError):
        model.predict("hello")

    model.load("Qwen/Qwen3-0.6B")
    assert model.is_loaded
    assert captured_load_kwargs["use_kernels"] is False
    assert model.base_model_id == "Qwen/Qwen3-0.6B"

    out_fast = model.predict([{"role": "user", "content": "STATE:{}"}], enable_thinking=False)
    assert out_fast.thinking_text is None
    assert '"action":"HOLD"' in out_fast.content_text
    assert out_fast.tokens_generated == 4
    assert out_fast.latency_ms >= 0.0

    out_think = model.predict([{"role": "user", "content": "STATE:{}"}], enable_thinking=True)
    assert out_think.thinking_text == "Trend is upward with positive MACD."
    assert '"action":"BUY"' in out_think.content_text

    model.unload()
    assert not model.is_loaded


def test_qwen3_missing_adapter_raises_file_not_found(monkeypatch) -> None:
    """Passing a non-existent LoRA adapter path raises FileNotFoundError."""
    monkeypatch.setattr(
        qwen3_mod.AutoTokenizer, "from_pretrained", lambda _id: _FakeTokenizer()
    )
    monkeypatch.setattr(
        qwen3_mod.AutoModelForCausalLM, "from_pretrained", lambda _id, **_kw: _FakeCausalLM()
    )
    model = Qwen3TradingModel(device="cpu", dtype=torch.float32)
    with pytest.raises(FileNotFoundError):
        model.load("Qwen/Qwen3-0.6B", adapter_path="nonexistent/lora/dir")


def test_registry_resolution_and_adapter_discovery(tmp_path: Path) -> None:
    """Registry resolves Qwen3 models and discovers local PEFT adapter folders."""
    assert resolve_model_class("Qwen/Qwen3-0.6B") is Qwen3TradingModel
    assert isinstance(create_model("Qwen/Qwen3-0.6B", auto_load=False), Qwen3TradingModel)

    adapter_dir = tmp_path / "qwen3-0.6b-sft-v1"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"peft_type": "LORA"}', encoding="utf-8")
    (tmp_path / "not_an_adapter").mkdir()

    found = discover_adapters(tmp_path)
    assert len(found) == 1
    assert found[0]["name"] == "qwen3-0.6b-sft-v1"


def test_json_brace_tracker_handles_strings_escapes_and_early_stop() -> None:
    """_JsonBraceTracker stops cleanly on the closing brace while ignoring braces inside strings."""
    tracker = _JsonBraceTracker()
    assert not tracker.feed("  ")
    assert not tracker.feed('{"action":"BUY","reason":"price {87000} \\"ok\\"')
    assert tracker.started
    assert not tracker.complete
    assert not tracker.feed('","size_pct":0.25')
    assert tracker.feed("} trailing text")
    assert tracker.complete
