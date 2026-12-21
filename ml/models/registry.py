"""Model adapter factory and local LoRA checkpoint discovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ml.models.base import BaseTradingModel
from ml.models.qwen3 import DEFAULT_QWEN3_MODEL, Qwen3TradingModel

MODEL_FAMILIES: dict[str, type[BaseTradingModel]] = {
    "qwen3": Qwen3TradingModel,
    "qwen": Qwen3TradingModel,
    "default": Qwen3TradingModel,
}


def resolve_model_class(base_model: str) -> type[BaseTradingModel]:
    """Resolve a HuggingFace model identifier to its registered adapter class."""
    lowered = base_model.lower()
    if "qwen3" in lowered:
        return MODEL_FAMILIES["qwen3"]
    if "qwen" in lowered:
        return MODEL_FAMILIES["qwen"]
    return MODEL_FAMILIES["default"]


def create_model(
    base_model: str = DEFAULT_QWEN3_MODEL,
    adapter_path: str | None = None,
    auto_load: bool = False,
    **kwargs: Any,
) -> BaseTradingModel:
    """Instantiate (and optionally load) a BaseTradingModel adapter."""
    cls = resolve_model_class(base_model)
    model = cls(**kwargs)
    if auto_load:
        model.load(base_model=base_model, adapter_path=adapter_path)
    return model


def discover_adapters(adapters_dir: Path | str) -> list[dict[str, Any]]:
    """Discover locally saved PEFT LoRA adapters under ``adapters_dir``."""
    root = Path(adapters_dir)
    if not root.exists() or not root.is_dir():
        return []

    found: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        config_file = child / "adapter_config.json"
        if config_file.exists():
            found.append(
                {
                    "name": child.name,
                    "adapter_path": str(child.resolve()),
                    "config_path": str(config_file.resolve()),
                }
            )
    return found
