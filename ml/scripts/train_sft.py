"""CLI wrapper so `cd ml && python -m scripts.train_sft --config ...` works per AGENTS.md."""

from __future__ import annotations

from ml.training.train_sft import main

if __name__ == "__main__":
    raise SystemExit(main())
