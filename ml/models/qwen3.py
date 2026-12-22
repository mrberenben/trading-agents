"""Qwen3 CUDA fp16/bf16 inference adapter with LoRA loading, KV prefix cache, and <think> extraction."""

from __future__ import annotations

import gc
import inspect
import logging
import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import StaticCache
except ImportError:  # pragma: no cover - older transformers fallback
    StaticCache = None  # type: ignore[assignment,misc]

from ml.models.base import BaseTradingModel, ModelOutput

logger = logging.getLogger(__name__)

DEFAULT_QWEN3_MODEL = "Qwen/Qwen3-0.6B"
STATIC_PREFIX_MARKER = "STATE:"
_MAX_PREFIX_CACHE_ENTRIES = 4
_SAFE_ATTN_MASK_FILL = -1e4


def resolve_inference_dtype(device: str) -> torch.dtype:
    """Select native fp16 on Turing/Volta (CC < 8.0), bf16 on Ampere+ (CC >= 8.0), fp32 on CPU."""
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return torch.float32
    try:
        cc_major, _cc_minor = torch.cuda.get_device_capability()
        return torch.bfloat16 if cc_major >= 8 else torch.float16
    except Exception:  # noqa: BLE001
        return torch.float16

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


class _JsonBraceTracker:
    """Incremental top-level JSON object brace tracker for early decode stopping."""

    __slots__ = ("_depth", "_escape", "_in_string", "complete", "started")

    def __init__(self) -> None:
        self.started = False
        self.complete = False
        self._depth = 0
        self._in_string = False
        self._escape = False

    def feed(self, chunk: str) -> bool:
        """Feed decoded token text; returns True once the first JSON object closes."""
        if self.complete:
            return True
        for ch in chunk:
            if not self.started:
                if ch == "{":
                    self.started = True
                    self._depth = 1
                continue
            if self._in_string:
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_string = False
                continue
            if ch == '"':
                self._in_string = True
            elif ch == "{":
                self._depth += 1
            elif ch == "}":
                self._depth -= 1
                if self._depth <= 0:
                    self.complete = True
                    return True
        return False


class Qwen3TradingModel(BaseTradingModel):
    """Windows + CUDA native Qwen3 trading model adapter (`torch.bfloat16` + optional LoRA).

    Uses pure-PyTorch `StaticCache` + `torch.cuda.CUDAGraph` single-token decode on CUDA
    (zero Triton / Linux dependencies) to eliminate Windows WDDM kernel-launch overhead,
    with a configurable `<think>` token budget and JSON early-stop.
    """

    def __init__(
        self,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        default_max_new_tokens: int = 96,
        thinking_max_new_tokens: int = 128,
        thinking_budget_tokens: int = 32,
        max_cache_len: int = 1024,
        use_cuda_graph: bool = True,
    ) -> None:
        if device is not None:
            self._device = device
        else:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

        if dtype is not None:
            self._dtype = dtype
        else:
            self._dtype = resolve_inference_dtype(self._device)

        self._default_max_new_tokens = int(default_max_new_tokens)
        self._thinking_max_new_tokens = int(thinking_max_new_tokens)
        self._thinking_budget_tokens = max(0, int(thinking_budget_tokens))
        self._max_cache_len = max(512, int(max_cache_len))
        self._use_cuda_graph = bool(use_cuda_graph)

        self._tokenizer: Any = None
        self._model: Any = None
        self._base_model_id: str | None = None
        self._adapter_path: str | None = None

        # Cached special token IDs, O(1) piece cache & CUDA Graph decode state
        self._eos_token_ids: set[int] = set()
        self._open_think_token_id: int | None = None
        self._close_think_token_id: int | None = None
        self._close_think_inject_ids: list[int] = []
        self._piece_cache: dict[int, str] = {}
        self._cache_kwarg_name: str = "past_key_values"

        self._cg_ready: bool = False
        self._cg_graph: Any = None
        self._cg_cache: Any = None
        self._cg_input_ids: Any = None
        self._cg_cache_pos: Any = None
        self._cg_pos_ids: Any = None
        self._cg_attn_mask: Any = None
        self._cg_next_tok: Any = None
        self._cg_min_val: float = _SAFE_ATTN_MASK_FILL
        self._prefix_kv_cache: dict[tuple[int, ...], list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self._prefix_cache_hits: int = 0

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

    @property
    def cuda_graph_enabled(self) -> bool:
        return self._cg_ready

    def _resolve_special_tokens(self, tokenizer: Any) -> None:
        """Cache EOS and <think>/</think> token IDs for fast decode loop checks."""
        eos_ids: set[int] = set()
        raw_eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(raw_eos, int):
            eos_ids.add(raw_eos)
        elif isinstance(raw_eos, (list, tuple)):
            eos_ids.update(int(x) for x in raw_eos if isinstance(x, int))

        convert = getattr(tokenizer, "convert_tokens_to_ids", None)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if callable(convert):
            for tok_str in ("<|im_end|>", "<|endoftext|>"):
                tid = convert(tok_str)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    eos_ids.add(tid)

            open_tid = convert("<think>")
            self._open_think_token_id = (
                int(open_tid) if isinstance(open_tid, int) and open_tid >= 0 and open_tid != unk_id else None
            )
            close_tid = convert("</think>")
            self._close_think_token_id = (
                int(close_tid)
                if isinstance(close_tid, int) and close_tid >= 0 and close_tid != unk_id
                else None
            )
        else:
            self._open_think_token_id = None
            self._close_think_token_id = None

        encode = getattr(tokenizer, "encode", None)
        if callable(encode):
            try:
                # Close <think> with Qwen3's canonical newline framing and seed `{` so the model
                # transitions directly into a valid JSON object instead of emitting EOS mid-thought.
                self._close_think_inject_ids = [
                    int(x) for x in encode("\n</think>\n\n{", add_special_tokens=False)
                ]
            except Exception:  # noqa: BLE001
                self._close_think_inject_ids = (
                    [self._close_think_token_id] if self._close_think_token_id is not None else []
                )
        else:
            self._close_think_inject_ids = (
                [self._close_think_token_id] if self._close_think_token_id is not None else []
            )
        self._eos_token_ids = eos_ids

    def _decode_piece(self, token_id: int) -> str:
        """O(1) cached single-token decoder to avoid per-token HF tokenizer overhead."""
        cached = self._piece_cache.get(token_id)
        if cached is not None:
            return cached
        assert self._tokenizer is not None
        piece = self._tokenizer.decode([token_id], skip_special_tokens=False)
        self._piece_cache[token_id] = piece
        return piece

    @staticmethod
    def _extract_static_prefix(prompt_text: str) -> str | None:
        """Return the static prefix up to and including the STATE: marker, if present."""
        idx = prompt_text.find(STATIC_PREFIX_MARKER)
        if idx < 0:
            return None
        return prompt_text[: idx + len(STATIC_PREFIX_MARKER)]

    @staticmethod
    def _get_cache_layers(cache: Any) -> list[Any] | None:
        """Return list of initialized StaticLayer-like objects with .keys/.values, or None."""
        layers = getattr(cache, "layers", None)
        if layers and all(hasattr(layer, "keys") and hasattr(layer, "values") for layer in layers):
            return list(layers)
        return None

    def _snapshot_prefix_kv(
        self, prefix_key: tuple[int, ...], prefix_len: int
    ) -> bool:
        """Snapshot the first prefix_len KV slots of self._cg_cache onto GPU."""
        layers = self._get_cache_layers(self._cg_cache)
        if not layers or any(
            getattr(layer, "keys", None) is None or getattr(layer, "values", None) is None
            for layer in layers
        ):
            return False
        if len(self._prefix_kv_cache) >= _MAX_PREFIX_CACHE_ENTRIES:
            oldest_key = next(iter(self._prefix_kv_cache))
            del self._prefix_kv_cache[oldest_key]
        self._prefix_kv_cache[prefix_key] = [
            (
                layer.keys[:, :, :prefix_len, :].clone(),
                layer.values[:, :, :prefix_len, :].clone(),
            )
            for layer in layers
        ]
        return True

    def _restore_prefix_kv(
        self, prefix_key: tuple[int, ...], prefix_len: int
    ) -> bool:
        """Restore a cached prefix KV snapshot into self._cg_cache and advance cumulative_length."""
        snapshot = self._prefix_kv_cache.get(prefix_key)
        if snapshot is None:
            return False
        layers = self._get_cache_layers(self._cg_cache)
        if not layers or len(layers) != len(snapshot):
            return False
        self._cg_cache.reset()
        for layer, (k_buf, v_buf) in zip(layers, snapshot):
            if getattr(layer, "keys", None) is None or getattr(layer, "values", None) is None:
                return False
            layer.keys[:, :, :prefix_len, :].copy_(k_buf)
            layer.values[:, :, :prefix_len, :].copy_(v_buf)
            if hasattr(layer, "cumulative_length"):
                if isinstance(layer.cumulative_length, int):
                    layer.cumulative_length = prefix_len
                else:
                    layer.cumulative_length.fill_(prefix_len)
        return True

    def _clear_cuda_graph(self) -> None:
        """Release CUDA Graph and static KV cache buffers cleanly."""
        self._cg_ready = False
        self._cg_graph = None
        self._cg_cache = None
        self._cg_input_ids = None
        self._cg_cache_pos = None
        self._cg_pos_ids = None
        self._cg_attn_mask = None
        self._cg_next_tok = None
        self._prefix_kv_cache.clear()
        self._prefix_cache_hits = 0

    def _init_cuda_graph(self) -> None:
        """Capture a single-token StaticCache CUDA Graph for low-latency Windows decode."""
        self._clear_cuda_graph()
        if not self._use_cuda_graph or StaticCache is None or self._model is None:
            return
        if not torch.cuda.is_available():
            return

        target_device = (
            self._model.device if hasattr(self._model, "device") else torch.device(self._device)
        )
        if target_device.type != "cuda":
            return
        if not hasattr(self._model, "config") or not hasattr(self._model, "forward"):
            return

        try:
            sig = inspect.signature(self._model.forward)
            self._cache_kwarg_name = "cache" if "cache" in sig.parameters else "past_key_values"
        except (TypeError, ValueError):
            self._cache_kwarg_name = "past_key_values"

        try:
            t0 = time.perf_counter()
            model_dtype = next(self._model.parameters()).dtype
            # Clamp to -1e4 to prevent FP16 softmax overflow/NaN on Turing (CC 7.5)
            min_val = max(float(torch.finfo(model_dtype).min), _SAFE_ATTN_MASK_FILL)

            cache = StaticCache(config=self._model.config, max_cache_len=self._max_cache_len)
            static_input_ids = torch.zeros((1, 1), dtype=torch.long, device=target_device)
            static_cache_pos = torch.tensor([1], dtype=torch.long, device=target_device)
            static_pos_ids = torch.zeros((1, 1), dtype=torch.long, device=target_device)
            static_attn_mask = torch.zeros(
                (1, 1, 1, self._max_cache_len), dtype=model_dtype, device=target_device
            )

            cache_kw = {self._cache_kwarg_name: cache}

            # Prime lazy StaticCache allocation on main stream
            with torch.no_grad():
                self._model(
                    input_ids=static_input_ids,
                    cache_position=torch.tensor([0], dtype=torch.long, device=target_device),
                    position_ids=torch.tensor([[0]], dtype=torch.long, device=target_device),
                    use_cache=True,
                    **cache_kw,
                )

            # Warmup on side stream (required by PyTorch CUDA Graph capture)
            stream = torch.cuda.Stream(device=target_device)
            stream.wait_stream(torch.cuda.current_stream(target_device))
            with torch.cuda.stream(stream), torch.no_grad():
                for pos in range(1, 4):
                    static_cache_pos.fill_(pos)
                    static_pos_ids.fill_(pos)
                    static_attn_mask.fill_(min_val)
                    static_attn_mask[:, :, :, : pos + 1] = 0.0
                    self._model(
                        input_ids=static_input_ids,
                        attention_mask=static_attn_mask,
                        position_ids=static_pos_ids,
                        cache_position=static_cache_pos,
                        use_cache=True,
                        **cache_kw,
                    )
            torch.cuda.current_stream(target_device).wait_stream(stream)
            torch.cuda.synchronize(target_device)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), torch.no_grad():
                out_g = self._model(
                    input_ids=static_input_ids,
                    attention_mask=static_attn_mask,
                    position_ids=static_pos_ids,
                    cache_position=static_cache_pos,
                    use_cache=True,
                    **cache_kw,
                )
                static_next_tok = out_g.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize(target_device)

            self._cg_graph = graph
            self._cg_cache = cache
            self._cg_input_ids = static_input_ids
            self._cg_cache_pos = static_cache_pos
            self._cg_pos_ids = static_pos_ids
            self._cg_attn_mask = static_attn_mask
            self._cg_next_tok = static_next_tok
            self._cg_min_val = min_val
            self._cg_ready = True
            logger.info(
                "Captured CUDA Graph decode (max_cache_len=%d, dtype=%s) in %.0f ms",
                self._max_cache_len,
                model_dtype,
                (time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:  # noqa: BLE001
            self._clear_cuda_graph()
            logger.warning("CUDA Graph capture unavailable; falling back to eager generate: %s", exc)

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

        model = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
        model = model.to(self._device)

        resolved_adapter: str | None = None
        if adapter_path:
            adapter_dir = Path(adapter_path)
            if not adapter_dir.exists():
                raise FileNotFoundError(f"LoRA adapter path does not exist: {adapter_dir}")
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_dir))
            if hasattr(model, "merge_and_unload"):
                model = model.merge_and_unload()
            resolved_adapter = str(adapter_dir)

        model.eval()

        self._tokenizer = tokenizer
        self._model = model
        self._base_model_id = base_model
        self._adapter_path = resolved_adapter
        self._resolve_special_tokens(tokenizer)
        self._init_cuda_graph()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Model '%s' loaded in %.0f ms (cuda_graph=%s)",
            base_model,
            elapsed_ms,
            self._cg_ready,
        )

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

    def _generate_cuda_graph(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        enable_thinking: bool,
        prefix_len: int = 0,
    ) -> list[int]:
        """Run StaticCache prefill (with optional KV prefix cache) + CUDA Graph greedy decode."""
        assert self._model is not None and self._tokenizer is not None
        assert self._cg_graph is not None and self._cg_cache is not None

        device = input_ids.device
        plen = int(input_ids.shape[1])
        model_dtype = self._cg_attn_mask.dtype
        min_val = self._cg_min_val
        cache_kw = {self._cache_kwarg_name: self._cg_cache}

        with torch.no_grad():
            use_prefix_split = (
                prefix_len > 0
                and prefix_len < plen
                and self._get_cache_layers(self._cg_cache) is not None
            )

            if use_prefix_split:
                prefix_key = tuple(int(x) for x in input_ids[0, :prefix_len].tolist())
                restored = self._restore_prefix_kv(prefix_key, prefix_len)
                if restored:
                    self._prefix_cache_hits += 1
                else:
                    self._cg_cache.reset()
                    p_pos = torch.arange(prefix_len, device=device, dtype=torch.long)
                    p_mask = torch.full(
                        (1, 1, prefix_len, self._max_cache_len),
                        min_val,
                        dtype=model_dtype,
                        device=device,
                    )
                    p_mask[:, :, :, :prefix_len] = torch.triu(
                        torch.full((prefix_len, prefix_len), min_val, dtype=model_dtype, device=device),
                        diagonal=1,
                    )
                    self._model(
                        input_ids=input_ids[:, :prefix_len],
                        attention_mask=p_mask,
                        position_ids=p_pos.unsqueeze(0),
                        cache_position=p_pos,
                        use_cache=True,
                        **cache_kw,
                    )
                    self._snapshot_prefix_kv(prefix_key, prefix_len)

                # Prefill only the dynamic suffix tokens (prefix_len..plen-1)
                slen = plen - prefix_len
                s_pos = torch.arange(prefix_len, plen, device=device, dtype=torch.long)
                s_mask = torch.full(
                    (1, 1, slen, self._max_cache_len),
                    min_val,
                    dtype=model_dtype,
                    device=device,
                )
                s_mask[:, :, :, :prefix_len] = 0.0
                s_mask[:, :, :, prefix_len:plen] = torch.triu(
                    torch.full((slen, slen), min_val, dtype=model_dtype, device=device),
                    diagonal=1,
                )
                out = self._model(
                    input_ids=input_ids[:, prefix_len:],
                    attention_mask=s_mask,
                    position_ids=s_pos.unsqueeze(0),
                    cache_position=s_pos,
                    use_cache=True,
                    **cache_kw,
                )
            else:
                self._cg_cache.reset()
                # Causal mask for prefill over StaticCache slots 0..plen-1 (future slots masked)
                prefill_pos = torch.arange(plen, device=device, dtype=torch.long)
                prefill_mask = torch.full(
                    (1, 1, plen, self._max_cache_len), min_val, dtype=model_dtype, device=device
                )
                prefill_mask[:, :, :, :plen] = torch.triu(
                    torch.full((plen, plen), min_val, dtype=model_dtype, device=device),
                    diagonal=1,
                )
                out = self._model(
                    input_ids=input_ids,
                    attention_mask=prefill_mask,
                    position_ids=prefill_pos.unsqueeze(0),
                    cache_position=prefill_pos,
                    use_cache=True,
                    **cache_kw,
                )

            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            first_id = int(next_tok.item())

            # Initialize decode attention mask: 0 for 0..plen-1, min_val afterwards
            self._cg_attn_mask.fill_(min_val)
            self._cg_attn_mask[:, :, :, :plen] = 0.0

            generated: list[int] = [first_id]
            cur_pos = plen

            in_thinking = False
            think_tokens = 0
            tracker = _JsonBraceTracker()

            if enable_thinking:
                if self._open_think_token_id is not None and first_id == self._open_think_token_id:
                    in_thinking = True
                    think_tokens = 1
                else:
                    first_piece = self._decode_piece(first_id)
                    if "<think" in first_piece:
                        in_thinking = True
                        think_tokens = 1
                    else:
                        tracker.feed(first_piece)
            else:
                first_piece = self._decode_piece(first_id)
                tracker.feed(first_piece)

            if first_id in self._eos_token_ids or tracker.complete:
                return generated

            budget = self._thinking_budget_tokens
            inject_ids = self._close_think_inject_ids

            def _step_graph(tok_tensor: torch.Tensor) -> torch.Tensor:
                nonlocal cur_pos
                self._cg_input_ids.copy_(tok_tensor)
                self._cg_cache_pos.fill_(cur_pos)
                self._cg_pos_ids.fill_(cur_pos)
                self._cg_attn_mask[0, 0, 0, cur_pos] = 0.0
                cur_pos += 1
                self._cg_graph.replay()
                return self._cg_next_tok

            while len(generated) < max_new_tokens and cur_pos < self._max_cache_len:
                # Enforce hard <think> token budget by cleanly closing the think block
                if in_thinking and budget > 0 and think_tokens >= budget and inject_ids:
                    # Feed the last generated token into KV cache, then inject \n</think>\n\n{
                    _ = _step_graph(next_tok)
                    seen_close = False
                    for idx_i, inj_id in enumerate(inject_ids):
                        if len(generated) >= max_new_tokens or cur_pos >= self._max_cache_len:
                            break
                        generated.append(inj_id)
                        if seen_close:
                            tracker.feed(self._decode_piece(inj_id))
                        elif (
                            self._close_think_token_id is not None
                            and inj_id == self._close_think_token_id
                        ):
                            seen_close = True
                        else:
                            inj_piece = self._decode_piece(inj_id)
                            if "</think>" in inj_piece:
                                seen_close = True
                                after_inj = inj_piece.split("</think>", 1)[1]
                                if after_inj:
                                    tracker.feed(after_inj)
                        inj_tensor = torch.tensor([[inj_id]], dtype=torch.long, device=device)
                        pred = _step_graph(inj_tensor)
                        if idx_i == len(inject_ids) - 1:
                            next_tok = pred
                    in_thinking = False
                    next_id = int(next_tok.item())
                    generated.append(next_id)
                    if next_id in self._eos_token_ids:
                        break
                    piece = self._decode_piece(next_id)
                    if tracker.feed(piece):
                        break
                    continue

                next_tok = _step_graph(next_tok)
                next_id = int(next_tok.item())
                generated.append(next_id)

                if next_id in self._eos_token_ids:
                    break

                if in_thinking:
                    think_tokens += 1
                    if self._close_think_token_id is not None and next_id == self._close_think_token_id:
                        in_thinking = False
                    else:
                        piece = self._decode_piece(next_id)
                        if "</think>" in piece:
                            in_thinking = False
                            after = piece.split("</think>", 1)[1]
                            if after and tracker.feed(after):
                                break
                else:
                    piece = self._decode_piece(next_id)
                    if tracker.feed(piece):
                        break

        return generated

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

        can_use_cg = (
            self._cg_ready
            and target_device.type == "cuda"
            and (prompt_len + target_max_tokens + len(self._close_think_inject_ids) + 4)
            <= self._max_cache_len
        )

        prefix_len = 0
        if can_use_cg:
            static_prefix = self._extract_static_prefix(prompt_text)
            if static_prefix is not None:
                prefix_ids = self._tokenizer.encode(static_prefix, add_special_tokens=False)
                # Only split when tokenized prefix matches the exact leading tokens of input_ids
                # (guards against BPE boundary merges at the STATE: boundary)
                cand_len = len(prefix_ids)
                if (
                    0 < cand_len < prompt_len
                    and inputs["input_ids"][0, :cand_len].tolist() == prefix_ids
                ):
                    prefix_len = cand_len

        t0 = time.perf_counter()
        if can_use_cg:
            gen_ids = self._generate_cuda_graph(
                input_ids=inputs["input_ids"],
                max_new_tokens=target_max_tokens,
                enable_thinking=enable_thinking,
                prefix_len=prefix_len,
            )
            torch.cuda.synchronize(target_device)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            tokens_generated = len(gen_ids)
            raw_decoded = self._tokenizer.decode(gen_ids, skip_special_tokens=False)
        else:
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
            with torch.inference_mode():
                output_ids = self._model.generate(**inputs, **gen_kwargs)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            new_token_ids = output_ids[0, prompt_len:]
            tokens_generated = int(new_token_ids.numel())
            raw_decoded = self._tokenizer.decode(new_token_ids, skip_special_tokens=False)

        raw_output = _strip_end_tokens(raw_decoded, self._tokenizer.eos_token)
        thinking_text, content_text = extract_thinking(raw_output)
        tps = round(tokens_generated / max(latency_ms / 1000.0, 1e-6), 1)

        return ModelOutput(
            raw_output=raw_output,
            thinking_text=thinking_text,
            content_text=content_text,
            latency_ms=round(latency_ms, 2),
            tokens_generated=tokens_generated,
            tokens_per_sec=tps,
            prompt_text=prompt_text,
            model_name=self._base_model_id or "",
            adapter_path=self._adapter_path,
        )

    def unload(self) -> None:
        """Unload weights from memory and release CUDA cache cleanly."""
        self._clear_cuda_graph()
        self._model = None
        self._tokenizer = None
        self._base_model_id = None
        self._adapter_path = None
        self._eos_token_ids = set()
        self._open_think_token_id = None
        self._close_think_token_id = None
        self._close_think_inject_ids = []
        self._piece_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_runtime_info(self) -> dict[str, Any]:
        """Return model load state and CUDA VRAM telemetry when available."""
        info = super().get_runtime_info()
        info["dtype"] = str(self._dtype)
        info["cuda_graph_enabled"] = self._cg_ready
        info["thinking_budget_tokens"] = self._thinking_budget_tokens
        info["prefix_cache_hits"] = self._prefix_cache_hits
        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            info["gpu_name"] = torch.cuda.get_device_name(idx)
            info["vram_allocated_mb"] = round(torch.cuda.memory_allocated(idx) / (1024**2), 1)
            info["vram_total_mb"] = round(props.total_memory / (1024**2), 1)
        return info
