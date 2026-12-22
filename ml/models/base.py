"""Model-agnostic inference interface for local open-source trading LLMs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class ModelOutput:
    """Structured output returned by a BaseTradingModel prediction call."""

    raw_output: str
    thinking_text: str | None
    content_text: str
    latency_ms: float
    tokens_generated: int
    tokens_per_sec: float = 0.0
    prompt_text: str = ""
    model_name: str = ""
    adapter_path: str | None = None


class BaseTradingModel(ABC):
    """Abstract adapter interface keeping all inference and fine-tuning model-agnostic."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether model weights are currently resident in memory/VRAM."""

    @property
    @abstractmethod
    def base_model_id(self) -> str | None:
        """Loaded base HuggingFace model ID or local path."""

    @property
    @abstractmethod
    def adapter_path(self) -> str | None:
        """Loaded LoRA adapter path, if any."""

    @property
    @abstractmethod
    def device(self) -> str:
        """Active execution device string (e.g., 'cuda' or 'cpu')."""

    @abstractmethod
    def load(self, base_model: str, adapter_path: str | None = None) -> None:
        """Load base model weights and optional LoRA adapter into memory."""

    @abstractmethod
    def predict(
        self,
        state_prompt: str | list[dict[str, str]],
        enable_thinking: bool = False,
        max_new_tokens: int | None = None,
    ) -> ModelOutput:
        """Run a single trading decision inference and return parsed ModelOutput."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and reclaim GPU VRAM."""

    def get_runtime_info(self) -> dict[str, Any]:
        """Return lightweight runtime telemetry for status endpoints."""
        return {
            "loaded": self.is_loaded,
            "base_model": self.base_model_id,
            "adapter_path": self.adapter_path,
            "device": self.device,
        }
