"""Qwen3 CUDA bf16 inference adapter with LoRA loading and <think> extraction."""

from __future__ import annotations

import gc
import logging
import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ml.models.base import BaseTradingModel, ModelOutput

logger = logging.getLogger(__name__)

DEFAULT_QWEN3_MODEL = "Qwen/Qwen3-0.6B"

_CLOSED_THINK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)
_OPEN_THINK_RE = re.compile(r"<think>(.*)$", flags=re.DOTALL | re.IGNORECASE)
_SPECIAL_TRAILER_RE = re.compile(r"(?:<\|im_end\|>|<\|endoftext\|>|<\|end\|>)\s*$")


def extract_thinking(raw_output: str) -> tuple[str | None, str]:
    """Split optional <think>...</think> reasoning from final assistant content.

    Handles both properly closed ``<think>...</think>`` blocks and truncated unclosed
    ``<think>...`` blocks (if generation stopped at ``max_new_tokens``).
    """
    text = raw_output.strip()
    if not text:
        return None, ""

    closed_matches = _CLOSED_THINK_RE.findall(text)
    if closed_matches:
        thinking = "\n".join(m.strip() for m in closed_matches if m.strip()) or None
        content = _CLOSED_THINK_RE.sub("", text).strip()
        return thinking, content

    open_match = _OPEN_THINK_RE.search(text)
    if open_match:
        thinking = open_match.group(1).strip() or None
        content = text[: open_match.start()].strip()
        return thinking, content

    return None, text


def _strip_end_tokens(decoded: str, eos_token: str | None) -> str:
    """Strip trailing chat/EOS markers while preserving <think>...</think> tags."""
    cleaned = decoded
    if eos_token:
        while cleaned.endswith(eos_token):
            cleaned = cleaned[: -len(eos_token)]
    while True:
        updated = _SPECIAL_TRAILER_RE.sub("", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned.strip()


class Qwen3TradingModel(BaseTradingModel):
    """Windows + CUDA native Qwen3 trading model adapter (`torch.bfloat16` + optional LoRA)."""

    def __init__(
        self,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        default_max_new_tokens: int = 128,
        thinking_max_new_tokens: int = 384,
    ) -> None:
        if device is not None:
            self._device = device
        else:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

        if dtype is not None:
            self._dtype = dtype
        else:
            self._dtype = torch.bfloat16 if self._device.startswith("cuda") else torch.float32

        self._default_max_new_tokens = int(default_max_new_tokens)
        self._thinking_max_new_tokens = int(thinking_max_new_tokens)

        self._tokenizer: Any = None
        self._model: Any = None
        self._base_model_id: str | None = None
        self._adapter_path: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    @property
    def base_model_id(self) -> str | None:
        return self._base_model_id

    @property
    def adapter_path(self) -> str | None:
        return self._adapter_path

    @property
    def device(self) -> str:
        return self._device

    def load(
        self,
        base_model: str = DEFAULT_QWEN3_MODEL,
        adapter_path: str | None = None,
    ) -> None:
        """Load base model in bf16 on CUDA (or fp32 on CPU) plus optional PEFT LoRA adapter."""
        if (
            self.is_loaded
            and self._base_model_id == base_model
            and self._adapter_path == adapter_path
        ):
            return

        if self.is_loaded:
            self.unload()

        logger.info(
            "Loading model '%s' (adapter=%s, device=%s, dtype=%s)",
            base_model,
            adapter_path,
            self._device,
            self._dtype,
        )
        t0 = time.perf_counter()

        tokenizer = AutoTokenizer.from_pretrained(base_model)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        load_kwargs: dict[str, Any] = {
            "dtype": self._dtype,
            # Mandatory on Windows with transformers>=5 so it never tries to import triton/liger
            "use_kernels": False,
        }
        if self._device.startswith("cuda"):
            load_kwargs["device_map"] = self._device

        model = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
        if not self._device.startswith("cuda"):
            model = model.to(self._device)

        resolved_adapter: str | None = None
        if adapter_path:
            adapter_dir = Path(adapter_path)
            if not adapter_dir.exists():
                raise FileNotFoundError(f"LoRA adapter path does not exist: {adapter_dir}")
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_dir))
            resolved_adapter = str(adapter_dir)

        model.eval()

        self._tokenizer = tokenizer
        self._model = model
        self._base_model_id = base_model
        self._adapter_path = resolved_adapter

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("Model '%s' loaded in %.0f ms", base_model, elapsed_ms)

    def _format_prompt(
        self,
        state_prompt: str | list[dict[str, str]],
        enable_thinking: bool,
    ) -> str:
        """Apply Qwen3 ChatML template with native enable_thinking toggle."""
        assert self._tokenizer is not None
        messages = (
            [{"role": "user", "content": state_prompt}]
            if isinstance(state_prompt, str)
            else list(state_prompt)
        )

        if hasattr(self._tokenizer, "apply_chat_template"):
            try:
                return str(
                    self._tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                )
            except TypeError:
                # Graceful fallback for non-Qwen3 chat templates without enable_thinking kwarg
                return str(
                    self._tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )

        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def predict(
        self,
        state_prompt: str | list[dict[str, str]],
        enable_thinking: bool = False,
        max_new_tokens: int | None = None,
    ) -> ModelOutput:
        """Generate a trading decision and extract any <think>...</think> reasoning trace."""
        if not self.is_loaded:
            raise RuntimeError("Model is not loaded. Call load() before predict().")

        assert self._tokenizer is not None and self._model is not None

        prompt_text = self._format_prompt(state_prompt, enable_thinking=enable_thinking)
        target_max_tokens = (
            int(max_new_tokens)
            if max_new_tokens is not None
            else (
                self._thinking_max_new_tokens
                if enable_thinking
                else self._default_max_new_tokens
            )
        )

        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        target_device = (
            self._model.device if hasattr(self._model, "device") else torch.device(self._device)
        )
        inputs = {k: v.to(target_device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": target_max_tokens,
            "do_sample": False,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
            # Clear sampling defaults from Qwen3 generation_config to avoid greedy warnings
            "temperature": None,
            "top_p": None,
            "top_k": None,
        }

        t0 = time.perf_counter()
        with torch.inference_mode():
            output_ids = self._model.generate(**inputs, **gen_kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        new_token_ids = output_ids[0, prompt_len:]
        tokens_generated = int(new_token_ids.numel())
        raw_decoded = self._tokenizer.decode(new_token_ids, skip_special_tokens=False)
        raw_output = _strip_end_tokens(raw_decoded, self._tokenizer.eos_token)
        thinking_text, content_text = extract_thinking(raw_output)

        return ModelOutput(
            raw_output=raw_output,
            thinking_text=thinking_text,
            content_text=content_text,
            latency_ms=round(latency_ms, 2),
            tokens_generated=tokens_generated,
            prompt_text=prompt_text,
            model_name=self._base_model_id or "",
            adapter_path=self._adapter_path,
        )

    def unload(self) -> None:
        """Unload weights from memory and release CUDA cache cleanly."""
        self._model = None
        self._tokenizer = None
        self._base_model_id = None
        self._adapter_path = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_runtime_info(self) -> dict[str, Any]:
        """Return model load state and CUDA VRAM telemetry when available."""
        info = super().get_runtime_info()
        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            info["gpu_name"] = torch.cuda.get_device_name(idx)
            info["vram_allocated_mb"] = round(torch.cuda.memory_allocated(idx) / (1024**2), 1)
            info["vram_total_mb"] = round(props.total_memory / (1024**2), 1)
        return info
