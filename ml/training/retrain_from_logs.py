"""Unified self-improvement retraining CLI (`retrain_from_logs`).

Executes the full 4-stage M5 retraining loop in an isolated Python process so
GPU memory is completely decoupled from the FastAPI inference server (ADR-06):

  [STAGE 1/4] Export & score logged simulation decisions -> Filtered SFT + DPO datasets
  [STAGE 2/4] Fine-tune LoRA adapter via Filtered SFT (with replay mix) or LoRA DPO
  [STAGE 3/4] Run deterministic offline backtest on held-out test slice -> eval report JSON
  [STAGE 4/4] Register new checkpoint + metrics in SQLite `model_versions` table
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml.data.export_sim_logs import (
    ExportConfig,
    build_retraining_datasets,
    load_and_score_decisions,
)
from ml.eval.backtest import evaluate_checkpoint
from ml.eval.perp_backtest import evaluate_perp_checkpoint
from ml.scripts.register_checkpoint import register_checkpoint
from ml.training.train_dpo import load_dpo_config, train_dpo
from ml.training.train_sft import find_repo_root, load_sft_config, resolve_path, train_sft

logger = logging.getLogger(__name__)

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,95}$")


def sanitize_checkpoint_name(name: str) -> str:
    """Validate and normalize a checkpoint version name for safe filesystem paths."""
    cleaned = name.strip()
    if not _SAFE_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid checkpoint name '{name}'. Use 2-96 alphanumeric, '.', '_', or '-' characters."
        )
    return cleaned


def run_retrain_pipeline(
    version_name: str,
    mode: str = "sft",
    run_ids: Sequence[int] | None = None,
    db_path: Path | None = None,
    base_model: str = "Qwen/Qwen3-0.6B",
    base_adapter_path: Path | None = None,
    replay_ratio: float = 0.40,
    max_steps: int = 16,
    max_train_samples: int | None = 128,
    max_val_samples: int | None = 32,
    eval_symbol: str = "BTCUSDT",
    eval_timeframe: str = "5m",
    eval_max_bars: int = 120,
    eval_stride: int = 3,
    skip_base_eval: bool = True,
    activate: bool = False,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run all 4 stages of the M5 retraining loop and return a structured summary."""
    root = repo_root or find_repo_root()
    clean_name = sanitize_checkpoint_name(version_name)
    clean_mode = mode.strip().lower()
    if clean_mode not in ("sft", "dpo"):
        raise ValueError(f"Unsupported retraining mode '{mode}'; expected 'sft' or 'dpo'.")

    resolved_db = resolve_path(db_path or Path("data/trading_agent.db"), root)
    dataset_dir = resolve_path(Path("data/datasets") / f"retrain_{clean_name}", root)
    adapter_out_dir = resolve_path(Path("artifacts/adapters") / clean_name, root)
    report_out_path = resolve_path(Path("artifacts/eval_reports") / f"{clean_name}.json", root)

    perp_replay_train = resolve_path(Path("data/datasets/perp_sft_v1/train.jsonl"), root)
    perp_replay_val = resolve_path(Path("data/datasets/perp_sft_v1/val.jsonl"), root)
    spot_replay_train = resolve_path(Path("data/datasets/sft_v1/train.jsonl"), root)
    spot_replay_val = resolve_path(Path("data/datasets/sft_v1/val.jsonl"), root)
    ds_meta_path = resolve_path(Path("data/datasets/sft_v1/metadata.json"), root)

    futures_parquet = resolve_path(
        Path("data/futures") / f"{eval_symbol.upper()}_{eval_timeframe}.parquet",
        root,
    )
    futures_5m_fallback = resolve_path(
        Path("data/futures") / f"{eval_symbol.upper()}_5m.parquet",
        root,
    )
    spot_parquet = resolve_path(
        Path("data/historical") / f"{eval_symbol.upper()}_{eval_timeframe}.parquet",
        root,
    )
    spot_15m_fallback = resolve_path(
        Path("data/historical") / f"{eval_symbol.upper()}_15m.parquet",
        root,
    )

    resolved_base_adapter: Path | None = None
    if base_adapter_path is not None:
        candidate = resolve_path(base_adapter_path, root)
        if candidate.exists() and (candidate / "adapter_config.json").is_file():
            resolved_base_adapter = candidate

    # ── Stage 1: Export & score simulation history ──────────────────────────
    logger.info(
        "[STAGE 1/4] Exporting simulation logs (runs=%s, mode=%s, replay_ratio=%.2f)...",
        list(run_ids) if run_ids else "ALL",
        clean_mode,
        replay_ratio,
    )
    export_cfg = ExportConfig(replay_ratio=replay_ratio)
    scored_decisions = load_and_score_decisions(
        db_path=resolved_db,
        run_ids=run_ids,
        cfg=export_cfg,
    )
    is_perp_mode = any(s.is_perp for s in scored_decisions)
    replay_train = (
        perp_replay_train
        if (is_perp_mode and perp_replay_train.exists())
        else spot_replay_train
    )
    replay_val = (
        perp_replay_val
        if (is_perp_mode and perp_replay_val.exists())
        else spot_replay_val
    )
    export_summary = build_retraining_datasets(
        scored=scored_decisions,
        output_dir=dataset_dir,
        replay_train_path=replay_train if replay_train.exists() else None,
        replay_val_path=replay_val if replay_val.exists() else None,
        cfg=export_cfg,
    )

    # ── Stage 2: Fine-tune LoRA adapter (Filtered SFT or DPO) ───────────────
    logger.info("[STAGE 2/4] Running LoRA %s training for '%s'...", clean_mode.upper(), clean_name)
    if clean_mode == "sft":
        cfg_rel = (
            Path("ml/configs/qwen3_0.6b_perp_sft.yaml")
            if is_perp_mode
            else Path("ml/configs/qwen3_0.6b_sft.yaml")
        )
        cfg_file = resolve_path(cfg_rel, root)
        train_config = load_sft_config(cfg_file)
        train_config["checkpoint_name"] = clean_name
        train_config["base_model"] = base_model
        train_config["training_type"] = "sft"
        train_config["train_file"] = str(dataset_dir / "sft_train.jsonl")
        train_config["val_file"] = str(dataset_dir / "sft_val.jsonl")
        train_config["output_dir"] = str(adapter_out_dir)
        train_config.setdefault("training", {})["per_device_train_batch_size"] = 2
        train_config["training"]["gradient_accumulation_steps"] = 4
        train_config["training"]["logging_steps"] = 5

        train_summary = train_sft(
            config=train_config,
            repo_root=root,
            max_train_samples=max_train_samples,
            max_val_samples=max_val_samples,
            max_steps_override=max_steps if max_steps and max_steps > 0 else None,
            output_dir_override=adapter_out_dir,
            base_adapter_path=resolved_base_adapter,
        )
    else:
        cfg_rel = (
            Path("ml/configs/qwen3_0.6b_perp_dpo.yaml")
            if is_perp_mode
            else Path("ml/configs/qwen3_0.6b_dpo.yaml")
        )
        cfg_file = resolve_path(cfg_rel, root)
        train_config = load_dpo_config(cfg_file)
        train_config["checkpoint_name"] = clean_name
        train_config["base_model"] = base_model
        train_config["training_type"] = "dpo"
        train_config["train_file"] = str(dataset_dir / "dpo_train.jsonl")
        train_config["val_file"] = str(dataset_dir / "dpo_val.jsonl")
        train_config["output_dir"] = str(adapter_out_dir)
        train_config.setdefault("training", {})["per_device_train_batch_size"] = 1
        train_config["training"]["gradient_accumulation_steps"] = 4
        train_config["training"]["logging_steps"] = 5

        train_summary = train_dpo(
            config=train_config,
            repo_root=root,
            max_train_samples=max_train_samples,
            max_val_samples=max_val_samples,
            max_steps_override=max_steps if max_steps and max_steps > 0 else None,
            output_dir_override=adapter_out_dir,
            base_adapter_path=resolved_base_adapter,
        )

    # ── Stage 3: Deterministic Offline Backtest Evaluation Gate ─────────────
    is_perp_mode = export_summary.get("trading_mode") == "perp"
    eval_report: dict[str, Any] | None = None
    alpha_model_dir = resolve_path(Path("artifacts/alpha/lgbm_perp_v1"), root)

    if is_perp_mode and (futures_parquet.exists() or futures_5m_fallback.exists()):
        use_parquet = futures_parquet if futures_parquet.exists() else futures_5m_fallback
        use_tf = eval_timeframe if futures_parquet.exists() else "5m"
        logger.info(
            "[STAGE 3/4] Running held-out PERP backtest on %s %s (%d bars, stride=%d)...",
            eval_symbol.upper(),
            use_tf,
            eval_max_bars,
            eval_stride,
        )
        eval_report = evaluate_perp_checkpoint(
            parquet_path=use_parquet,
            symbol=eval_symbol.upper(),
            timeframe=use_tf,
            checkpoint_name=clean_name,
            base_model=base_model,
            adapter_path=adapter_out_dir,
            output_report_path=report_out_path,
            alpha_model_dir=alpha_model_dir if alpha_model_dir.exists() else None,
            max_eval_bars=eval_max_bars,
            decision_stride=eval_stride,
            enable_thinking=False,
            skip_base_model=skip_base_eval,
        )
    elif spot_parquet.exists() or spot_15m_fallback.exists():
        use_parquet = spot_parquet if spot_parquet.exists() else spot_15m_fallback
        use_tf = eval_timeframe if spot_parquet.exists() else "15m"
        logger.info(
            "[STAGE 3/4] Running held-out SPOT backtest on %s %s (%d bars, stride=%d)...",
            eval_symbol.upper(),
            use_tf,
            eval_max_bars,
            eval_stride,
        )
        eval_report = evaluate_checkpoint(
            parquet_path=use_parquet,
            symbol=eval_symbol.upper(),
            timeframe=use_tf,
            checkpoint_name=clean_name,
            base_model=base_model,
            adapter_path=adapter_out_dir,
            output_report_path=report_out_path,
            dataset_metadata_path=ds_meta_path if ds_meta_path.exists() else None,
            max_eval_bars=eval_max_bars,
            decision_stride=eval_stride,
            enable_thinking=False,
            skip_base_model=skip_base_eval,
        )
    else:
        logger.warning(
            "[STAGE 3/4] Historical Parquet not found (%s / %s); skipping offline backtest.",
            futures_parquet,
            spot_parquet,
        )

    if eval_report is not None:
        # Attach retraining provenance metadata onto the eval report JSON for UI display
        eval_report["retraining"] = {
            "mode": clean_mode,
            "trading_mode": export_summary.get("trading_mode", "spot"),
            "run_ids": [int(r) for r in run_ids] if run_ids else [],
            "scored_decisions": export_summary["scored_decisions"],
            "sim_sft_examples": export_summary["sim_sft_examples"],
            "sim_dpo_pairs": export_summary["sim_dpo_pairs"],
            "training_loss": train_summary.get("training_loss"),
            "global_step": train_summary.get("global_step"),
            "peak_vram_mb": train_summary.get("peak_vram_mb"),
        }
        report_out_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

    # ── Stage 4: Register checkpoint in SQLite model_versions ───────────────
    logger.info("[STAGE 4/4] Registering checkpoint '%s' in %s...", clean_name, resolved_db)
    registered = register_checkpoint(
        db_path=resolved_db,
        name=clean_name,
        base_model=base_model,
        adapter_path=adapter_out_dir,
        training_type=clean_mode,
        eval_report_path=report_out_path if report_out_path.exists() else None,
        activate=activate,
    )

    result = {
        "status": "COMPLETED",
        "checkpoint_name": clean_name,
        "mode": clean_mode,
        "model_version_id": registered["id"],
        "adapter_path": str(adapter_out_dir),
        "eval_report_path": str(report_out_path) if report_out_path.exists() else None,
        "export": export_summary,
        "training": train_summary,
        "eval_summary": eval_report.get("summary") if eval_report else None,
        "registered": registered,
        "completed_at": datetime.now(UTC).isoformat(),
    }
    logger.info(
        "Retraining complete: checkpoint='%s' (id=%s, mode=%s)",
        clean_name,
        registered["id"],
        clean_mode,
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Retrain Qwen3 trading LoRA adapter from accumulated simulation logs."
    )
    parser.add_argument(
        "--version-name",
        type=str,
        default="qwen3-0.6b-sft-v2",
        help="New checkpoint version name (e.g. qwen3-0.6b-sft-v2 or qwen3-0.6b-dpo-v2)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("sft", "dpo"),
        default="sft",
        help="Retraining mode: Filtered SFT + replay mix ('sft') or LoRA DPO ('dpo')",
    )
    parser.add_argument(
        "--run-ids",
        type=int,
        nargs="*",
        default=None,
        help="Simulation run IDs to export (omit to include all logged runs)",
    )
    parser.add_argument("--db-path", type=Path, default=Path("data/trading_agent.db"))
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--base-adapter",
        type=Path,
        default=None,
        help="Optional existing LoRA adapter directory to continue from",
    )
    parser.add_argument("--replay-ratio", type=float, default=0.40)
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--max-train-samples", type=int, default=128)
    parser.add_argument("--max-val-samples", type=int, default=32)
    parser.add_argument("--eval-symbol", type=str, default="BTCUSDT")
    parser.add_argument("--eval-timeframe", type=str, default="5m")
    parser.add_argument("--eval-max-bars", type=int, default=120)
    parser.add_argument("--eval-stride", type=int, default=3)
    parser.add_argument(
        "--include-base-eval",
        action="store_true",
        help="Also re-run zero-shot base model during backtest (slower)",
    )
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Immediately activate the newly registered checkpoint",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    result = run_retrain_pipeline(
        version_name=args.version_name,
        mode=args.mode,
        run_ids=args.run_ids,
        db_path=args.db_path,
        base_model=args.base_model,
        base_adapter_path=args.base_adapter,
        replay_ratio=args.replay_ratio,
        max_steps=args.max_steps,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        eval_symbol=args.eval_symbol,
        eval_timeframe=args.eval_timeframe,
        eval_max_bars=args.eval_max_bars,
        eval_stride=args.eval_stride,
        skip_base_eval=not args.include_base_eval,
        activate=args.activate,
    )
    print(f"RETRAIN_RESULT_JSON:{json.dumps(result, ensure_ascii=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
