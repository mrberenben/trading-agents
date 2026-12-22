"""Offline deterministic spot backtesting and baseline comparison."""

from ml.eval.backtest import (
    BARS_PER_YEAR,
    BacktestConfig,
    SpotBacktestEngine,
    compute_metrics,
    evaluate_checkpoint,
    extract_json_object,
    parse_decision_json,
    resolve_test_slice_indices,
    run_buy_and_hold_baseline,
    run_ema_crossover_baseline,
    run_llm_backtest,
)

__all__ = [
    "BARS_PER_YEAR",
    "BacktestConfig",
    "SpotBacktestEngine",
    "compute_metrics",
    "evaluate_checkpoint",
    "extract_json_object",
    "parse_decision_json",
    "resolve_test_slice_indices",
    "run_buy_and_hold_baseline",
    "run_ema_crossover_baseline",
    "run_llm_backtest",
]
