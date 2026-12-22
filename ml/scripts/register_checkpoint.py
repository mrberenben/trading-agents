"""Register a trained LoRA adapter checkpoint into the SQLite ``model_versions`` table.

Uses Python's stdlib ``sqlite3`` so ``ml/`` maintains zero dependency on ``backend/``.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def register_checkpoint(
    db_path: Path,
    name: str,
    base_model: str,
    adapter_path: Path | None,
    training_type: str = "sft",
    eval_report_path: Path | None = None,
    activate: bool = False,
) -> dict[str, Any]:
    """Upsert a checkpoint row into ``model_versions`` and optionally mark it active."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    metrics_json: str | None = None
    if eval_report_path is not None and Path(eval_report_path).exists():
        report_data = json.loads(Path(eval_report_path).read_text(encoding="utf-8"))
        metrics_json = json.dumps(report_data, ensure_ascii=True)

    resolved_adapter = str(Path(adapter_path).resolve()) if adapter_path is not None else None
    now_iso = datetime.now(UTC).isoformat()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name VARCHAR(128) NOT NULL UNIQUE,
                base_model VARCHAR(256) NOT NULL,
                adapter_path VARCHAR(512),
                training_type VARCHAR(32) NOT NULL DEFAULT 'base',
                metrics_json TEXT,
                is_active BOOLEAN NOT NULL DEFAULT 0,
                created_at DATETIME NOT NULL
            )
            """
        )

        if activate:
            conn.execute("UPDATE model_versions SET is_active = 0")

        existing = conn.execute(
            "SELECT id, is_active FROM model_versions WHERE name = ?",
            (name,),
        ).fetchone()

        if existing is not None:
            row_id = int(existing[0])
            is_active_val = 1 if activate else int(existing[1])
            conn.execute(
                """
                UPDATE model_versions
                SET base_model = ?, adapter_path = ?, training_type = ?,
                    metrics_json = COALESCE(?, metrics_json), is_active = ?
                WHERE id = ?
                """,
                (base_model, resolved_adapter, training_type, metrics_json, is_active_val, row_id),
            )
        else:
            cursor = conn.execute(
                """
                INSERT INTO model_versions
                    (name, base_model, adapter_path, training_type, metrics_json, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    base_model,
                    resolved_adapter,
                    training_type,
                    metrics_json,
                    1 if activate else 0,
                    now_iso,
                ),
            )
            row_id = int(cursor.lastrowid or 0)

        conn.commit()
    finally:
        conn.close()

    return {
        "id": row_id,
        "name": name,
        "base_model": base_model,
        "adapter_path": resolved_adapter,
        "training_type": training_type,
        "has_metrics": metrics_json is not None,
        "is_active": activate,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Register a LoRA adapter checkpoint in data/trading_agent.db."
    )
    parser.add_argument("--db-path", type=Path, default=Path("data/trading_agent.db"))
    parser.add_argument("--name", type=str, default="qwen3-0.6b-sft-v1")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=Path("artifacts/adapters/qwen3-0.6b-sft-v1"),
    )
    parser.add_argument("--training-type", type=str, default="sft")
    parser.add_argument(
        "--eval-report",
        type=Path,
        default=Path("artifacts/eval_reports/qwen3-0.6b-sft-v1.json"),
    )
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Mark this checkpoint as the active model version",
    )
    args = parser.parse_args(argv)

    if args.adapter_path is not None and not args.adapter_path.exists():
        raise FileNotFoundError(f"Adapter directory does not exist: {args.adapter_path}")

    result = register_checkpoint(
        db_path=args.db_path,
        name=args.name,
        base_model=args.base_model,
        adapter_path=args.adapter_path,
        training_type=args.training_type,
        eval_report_path=args.eval_report if args.eval_report.exists() else None,
        activate=args.activate,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
