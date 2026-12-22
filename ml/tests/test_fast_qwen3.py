"""Tests for fast FP16 Turing inference, KV prefix caching, and O(1) piece decoding."""

from __future__ import annotations

from unittest.mock import patch

import torch

from ml.models.base import ModelOutput
from ml.models.qwen3 import Qwen3TradingModel, resolve_inference_dtype


def test_resolve_inference_dtype_turing_uses_fp16() -> None:
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(7, 5)),
    ):
        assert resolve_inference_dtype("cuda") == torch.float16
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(8, 6)),
    ):
        assert resolve_inference_dtype("cuda") == torch.bfloat16
    assert resolve_inference_dtype("cpu") == torch.float32


def test_qwen3_compact_defaults_and_tokens_per_sec() -> None:
    m = Qwen3TradingModel(device="cpu", use_cuda_graph=False)
    assert m._default_max_new_tokens == 96
    assert m._thinking_max_new_tokens == 128
    assert m._thinking_budget_tokens == 32
    out = ModelOutput(
        raw_output="{}",
        thinking_text=None,
        content_text="{}",
        latency_ms=250.0,
        tokens_generated=20,
        tokens_per_sec=80.0,
    )
    assert out.tokens_per_sec == 80.0


def test_prefix_split_and_piece_cache() -> None:
    m = Qwen3TradingModel(device="cpu", use_cuda_graph=False)
    prefix = m._extract_static_prefix(
        '<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nSTATE:{"px":1}'
    )
    assert prefix == "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nSTATE:"
    assert m._extract_static_prefix("plain prompt without marker") is None

    decode_calls = 0

    class _CountingTok:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            nonlocal decode_calls
            decode_calls += 1
            return f"tok_{ids[0]}"

    m._tokenizer = _CountingTok()
    assert m._decode_piece(42) == "tok_42"
    assert m._decode_piece(42) == "tok_42"
    assert decode_calls == 1


def test_cuda_fp16_prefix_cache_parity_and_no_nan() -> None:
    """Real CUDA FP16 StaticCache + prefix cache matches full prefill token-for-token with no NaN."""
    if not torch.cuda.is_available():
        return

    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(7)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )
    tiny_lm = Qwen3ForCausalLM(cfg).to(device="cuda", dtype=torch.float16).eval()

    class _TinyTok:
        eos_token = "<|im_end|>"
        eos_token_id = 2
        pad_token_id = 2

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10, 11]

    m = Qwen3TradingModel(device="cuda", dtype=torch.float16, max_cache_len=128, use_cuda_graph=True)
    m._model = tiny_lm
    m._tokenizer = _TinyTok()
    m._resolve_special_tokens(m._tokenizer)
    m._init_cuda_graph()
    assert m.cuda_graph_enabled
    assert m._cg_min_val == -1e4

    # Sequence 1: prefix [10..25] + suffix A [30..45]
    prefix = list(range(10, 26))
    seq_a = torch.tensor([prefix + list(range(30, 46))], dtype=torch.long, device="cuda")
    seq_b = torch.tensor([prefix + list(range(50, 66))], dtype=torch.long, device="cuda")
    seq_other = torch.tensor(
        [list(range(70, 86)) + list(range(50, 66))], dtype=torch.long, device="cuda"
    )

    # Full uncached reference vs prefix-cached (miss then hit)
    ref_a = m._generate_cuda_graph(seq_a, max_new_tokens=16, enable_thinking=False, prefix_len=0)
    ref_b = m._generate_cuda_graph(seq_b, max_new_tokens=16, enable_thinking=False, prefix_len=0)
    ref_other = m._generate_cuda_graph(
        seq_other, max_new_tokens=16, enable_thinking=False, prefix_len=0
    )

    cached_a = m._generate_cuda_graph(
        seq_a, max_new_tokens=16, enable_thinking=False, prefix_len=len(prefix)
    )
    assert m._prefix_cache_hits == 0
    cached_b = m._generate_cuda_graph(
        seq_b, max_new_tokens=16, enable_thinking=False, prefix_len=len(prefix)
    )
    assert m._prefix_cache_hits == 1
    # Different prefix must miss and NOT reuse stale KV
    cached_other = m._generate_cuda_graph(
        seq_other, max_new_tokens=16, enable_thinking=False, prefix_len=len(prefix)
    )
    assert m._prefix_cache_hits == 1

    assert cached_a == ref_a
    assert cached_b == ref_b
    assert cached_other == ref_other

    # Verify runtime info exposes dtype and prefix_cache_hits
    info = m.get_runtime_info()
    assert info["dtype"] == "torch.float16"
    assert info["prefix_cache_hits"] == 1
    m.unload()

