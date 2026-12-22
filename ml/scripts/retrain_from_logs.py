"""CLI wrapper matching AGENTS.md: `cd ml && python -m scripts.retrain_from_logs --run-ids ...`."""

from ml.training.retrain_from_logs import main

if __name__ == "__main__":
    raise SystemExit(main())
