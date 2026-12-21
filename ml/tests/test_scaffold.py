"""Smoke tests for the ML package scaffold."""

import importlib

import torch


def test_ml_subpackages_importable() -> None:
    """Ensure all ML submodules resolve cleanly."""
    for module_name in (
        "features",
        "models",
        "data",
        "training",
        "eval",
        "scripts.cuda_check",
    ):
        mod = importlib.import_module(module_name)
        assert mod is not None


def test_torch_installed_and_supports_bfloat16_dtype() -> None:
    """Verify PyTorch exposes bfloat16 tensors cleanly."""
    tensor = torch.ones((2, 2), dtype=torch.bfloat16)
    assert tensor.dtype == torch.bfloat16
