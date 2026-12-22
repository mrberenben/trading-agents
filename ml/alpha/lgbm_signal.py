"""LightGBM 3-class perpetual alpha model with strictly chronological expanding-window OOF."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from ml.alpha.features import ALPHA_FEATURE_COLUMNS, extract_alpha_feature_frame
from ml.data.build_sft_dataset import split_chronological
from ml.features.derivatives import compute_derivatives_df, timeframe_to_minutes
from ml.features.indicators import compute_indicators_df

logger = logging.getLogger(__name__)

# Class mapping: 0 = FLAT, 1 = LONG, 2 = SHORT
CLASS_FLAT = 0
CLASS_LONG = 1
CLASS_SHORT = 2


def _horizon_params(timeframe: str) -> dict[str, float | int]:
    tf_min = timeframe_to_minutes(timeframe)
    if tf_min <= 1:
        return {
            "horizon_bars": 15,
            "min_tp_pct": 0.0028,
            "min_sl_pct": 0.0020,
            "atr_tp_mult": 1.5,
            "atr_sl_mult": 1.1,
        }
    if tf_min <= 5:
        return {
            "horizon_bars": 12,
            "min_tp_pct": 0.0040,
            "min_sl_pct": 0.0028,
            "atr_tp_mult": 1.3,
            "atr_sl_mult": 1.0,
        }
    return {
        "horizon_bars": 8,
        "min_tp_pct": 0.0060,
        "min_sl_pct": 0.0040,
        "atr_tp_mult": 1.2,
        "atr_sl_mult": 0.9,
    }


def compute_perp_alpha_labels(
    df: pd.DataFrame,
    timeframe: str = "5m",
    rt_cost: float = 0.0012,
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric fee-aware triple-barrier perpetual labeling (0=FLAT, 1=LONG, 2=SHORT).

    Last `horizon_bars` are always labeled 0 (FLAT) to guarantee zero tail leakage.
    Also returns `target_move_bps` (net barrier move in bps after round-trip cost).
    """
    n = len(df)
    labels = np.zeros(n, dtype=np.int64)
    move_bps = np.zeros(n, dtype=np.float64)
    if n == 0:
        return labels, move_bps

    work = df if "atr_14_pct" in df.columns else compute_indicators_df(df)
    params = _horizon_params(timeframe)
    horizon = int(params["horizon_bars"])
    min_tp = float(params["min_tp_pct"])
    min_sl = float(params["min_sl_pct"])
    atr_tp_mult = float(params["atr_tp_mult"])
    atr_sl_mult = float(params["atr_sl_mult"])

    close = work["close"].to_numpy(dtype=np.float64)
    high = work["high"].to_numpy(dtype=np.float64)
    low = work["low"].to_numpy(dtype=np.float64)
    atr_frac = np.clip(work["atr_14_pct"].to_numpy(dtype=np.float64) / 100.0, 0.0005, 0.05)

    for t in range(max(0, n - horizon)):
        c0 = close[t]
        if c0 <= 0.0:
            continue
        tp_pct = max(min_tp, atr_frac[t] * atr_tp_mult)
        sl_pct = max(min_sl, atr_frac[t] * atr_sl_mult)

        long_tp = c0 * (1.0 + tp_pct)
        long_sl = c0 * (1.0 - sl_pct)
        short_tp = c0 * (1.0 - tp_pct)
        short_sl = c0 * (1.0 + sl_pct)

        long_hit_bar = -1
        long_stop_bar = -1
        short_hit_bar = -1
        short_stop_bar = -1

        end = t + horizon + 1
        for k in range(t + 1, end):
            hk = high[k]
            lk = low[k]
            if long_hit_bar < 0 and hk >= long_tp:
                long_hit_bar = k
            if long_stop_bar < 0 and lk <= long_sl:
                long_stop_bar = k
            if short_hit_bar < 0 and lk <= short_tp:
                short_hit_bar = k
            if short_stop_bar < 0 and hk >= short_sl:
                short_stop_bar = k

        long_clean = long_hit_bar > 0 and (long_stop_bar < 0 or long_hit_bar < long_stop_bar)
        short_clean = short_hit_bar > 0 and (short_stop_bar < 0 or short_hit_bar < short_stop_bar)

        net_bps = max(0.0, (tp_pct - rt_cost) * 10_000.0)
        if long_clean and not short_clean:
            labels[t] = CLASS_LONG
            move_bps[t] = net_bps
        elif short_clean and not long_clean:
            labels[t] = CLASS_SHORT
            move_bps[t] = -net_bps
        elif long_clean and short_clean:
            if long_hit_bar < short_hit_bar:
                labels[t] = CLASS_LONG
                move_bps[t] = net_bps
            elif short_hit_bar < long_hit_bar:
                labels[t] = CLASS_SHORT
                move_bps[t] = -net_bps
            else:
                labels[t] = CLASS_FLAT
        else:
            labels[t] = CLASS_FLAT

    return labels, move_bps


def _make_lgbm_classifier(n_estimators: int = 600, min_child_samples: int = 80) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        class_weight="balanced",
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=min_child_samples,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def _predict_probs_safe(model: lgb.LGBMClassifier, x_df: pd.DataFrame) -> np.ndarray:
    """Return (N, 3) probabilities ordered [FLAT, LONG, SHORT] even if a small fold missed a class."""
    raw = np.asarray(model.predict_proba(x_df), dtype=np.float64)
    if raw.shape[1] == 3 and list(model.classes_) == [0, 1, 2]:
        return raw
    out = np.full((len(x_df), 3), 1e-6, dtype=np.float64)
    for col_idx, cls in enumerate(model.classes_):
        if 0 <= int(cls) < 3:
            out[:, int(cls)] = raw[:, col_idx]
    out /= out.sum(axis=1, keepdims=True)
    return out


def _eval_multiclass_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    if len(y_true) == 0:
        return {"rows": 0}
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    clipped /= clipped.sum(axis=1, keepdims=True)
    ll = float(log_loss(y_true, clipped, labels=[0, 1, 2]))
    pred_cls = clipped.argmax(axis=1)
    acc = float((pred_cls == y_true).mean())

    # Directional precision when confident (p_long >= 0.45 or p_short >= 0.45)
    long_mask = (clipped[:, 1] >= 0.45) & (clipped[:, 1] > clipped[:, 2])
    short_mask = (clipped[:, 2] >= 0.45) & (clipped[:, 2] > clipped[:, 1])
    long_prec = float((y_true[long_mask] == 1).mean()) if long_mask.any() else 0.0
    short_prec = float((y_true[short_mask] == 2).mean()) if short_mask.any() else 0.0
    return {
        "rows": len(y_true),
        "log_loss": round(ll, 4),
        "uniform_log_loss": round(float(np.log(3.0)), 4),
        "accuracy": round(acc, 4),
        "long_signals": int(long_mask.sum()),
        "long_precision_at_45": round(long_prec, 4),
        "short_signals": int(short_mask.sum()),
        "short_precision_at_45": round(short_prec, 4),
        "class_distribution": {
            "FLAT": int((y_true == 0).sum()),
            "LONG": int((y_true == 1).sum()),
            "SHORT": int((y_true == 2).sum()),
        },
    }


def train_alpha_model(
    futures_dir: Path | str,
    output_dir: Path | str,
    symbols: list[str] | None = None,
    intervals: list[str] | None = None,
    n_oof_blocks: int = 4,
    warmup_bars: int = 50,
) -> dict[str, Any]:
    """Train LightGBM 3-class perp alpha model with strictly chronological expanding-window OOF."""
    f_dir = Path(futures_dir)
    out_dir = Path(output_dir)
    oof_dir = out_dir / "oof_predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted(
        p for p in f_dir.glob("*.parquet") if not p.name.startswith(".") and p.name != "liquidations_live.parquet"
    )
    if symbols:
        sym_set = {s.upper() for s in symbols}
        parquet_files = [p for p in parquet_files if p.stem.split("_")[0].upper() in sym_set]
    if intervals:
        iv_set = {i.lower() for i in intervals}
        parquet_files = [p for p in parquet_files if p.stem.split("_")[-1].lower() in iv_set]

    if not parquet_files:
        raise FileNotFoundError(f"No Futures Parquet files found in {f_dir} matching filters.")

    file_records: list[dict[str, Any]] = []
    train_x_parts: list[pd.DataFrame] = []
    train_y_parts: list[np.ndarray] = []
    train_ts_parts: list[np.ndarray] = []
    val_x_parts: list[pd.DataFrame] = []
    val_y_parts: list[np.ndarray] = []
    test_x_parts: list[pd.DataFrame] = []
    test_y_parts: list[np.ndarray] = []
    pos_move_bps_list: list[float] = []

    for pf in parquet_files:
        parts = pf.stem.split("_")
        sym = parts[0].upper()
        tf = parts[-1].lower()
        raw_df = pd.read_parquet(pf).sort_values("open_time_ms").reset_index(drop=True)
        if len(raw_df) < 120:
            logger.warning("Skipping %s (only %d rows)", pf.name, len(raw_df))
            continue

        # Compute strictly causal features once on the full sorted file (zero lookahead verified)
        ind_df = compute_indicators_df(raw_df)
        deriv_df = compute_derivatives_df(ind_df, timeframe=tf)
        feat_df = extract_alpha_feature_frame(deriv_df, timeframe=tf, precomputed=True)

        # Chronological 70 / 15 / 15 split
        n = len(raw_df)
        tr_df, va_df, te_df = split_chronological(raw_df, train_ratio=0.70, val_ratio=0.15)
        tr_end = len(tr_df)
        va_end = tr_end + len(va_df)

        # Label strictly INSIDE each split so val/test future candles never leak into train labels!
        y_tr, m_tr = compute_perp_alpha_labels(deriv_df.iloc[:tr_end].reset_index(drop=True), timeframe=tf)
        y_va, m_va = compute_perp_alpha_labels(deriv_df.iloc[tr_end:va_end].reset_index(drop=True), timeframe=tf)
        y_te, m_te = compute_perp_alpha_labels(deriv_df.iloc[va_end:].reset_index(drop=True), timeframe=tf)

        horizon = int(_horizon_params(tf)["horizon_bars"])
        tr_valid_end = max(warmup_bars, tr_end - horizon)
        va_valid_end = max(0, len(va_df) - horizon)
        te_valid_end = max(0, len(te_df) - horizon)

        if tr_valid_end > warmup_bars:
            sl = slice(warmup_bars, tr_valid_end)
            train_x_parts.append(feat_df.iloc[sl].reset_index(drop=True))
            train_y_parts.append(y_tr[sl])
            train_ts_parts.append(raw_df["open_time_ms"].iloc[sl].to_numpy(dtype=np.int64))
            nz = np.abs(m_tr[sl])
            nz = nz[nz > 0]
            if len(nz):
                pos_move_bps_list.append(float(np.median(nz)))

        if va_valid_end > 0:
            val_x_parts.append(feat_df.iloc[tr_end : tr_end + va_valid_end].reset_index(drop=True))
            val_y_parts.append(y_va[:va_valid_end])
        if te_valid_end > 0:
            test_x_parts.append(feat_df.iloc[va_end : va_end + te_valid_end].reset_index(drop=True))
            test_y_parts.append(y_te[:te_valid_end])

        file_records.append(
            {
                "path": pf,
                "symbol": sym,
                "timeframe": tf,
                "n": n,
                "tr_end": tr_end,
                "va_end": va_end,
                "open_time_ms": raw_df["open_time_ms"].to_numpy(dtype=np.int64),
                "feat_df": feat_df,
                "labels": np.concatenate([y_tr, y_va, y_te]),
                "move_bps": np.concatenate([m_tr, m_va, m_te]),
            }
        )

    if not train_x_parts or not val_x_parts:
        raise ValueError("Insufficient training/validation rows to train LightGBM alpha model.")

    x_train_all = pd.concat(train_x_parts, ignore_index=True)
    y_train_all = np.concatenate(train_y_parts)
    ts_train_all = np.concatenate(train_ts_parts)
    x_val_all = pd.concat(val_x_parts, ignore_index=True)
    y_val_all = np.concatenate(val_y_parts)
    x_test_all = pd.concat(test_x_parts, ignore_index=True) if test_x_parts else x_val_all
    y_test_all = np.concatenate(test_y_parts) if test_y_parts else y_val_all

    # Adapt min_child_samples cleanly for tiny synthetic test sets while keeping 80 for real data
    min_child = min(80, max(10, len(x_train_all) // 30))
    expected_move_bps = round(float(np.median(pos_move_bps_list)) if pos_move_bps_list else 28.0, 2)

    # 1. Chronological expanding-window OOF models inside the 70% train slice
    # Purge horizon_ms right before each OOF cutoff so no triple-barrier label peeks across boundary
    max_horizon_ms = max(
        int(_horizon_params(rec["timeframe"])["horizon_bars"])
        * timeframe_to_minutes(rec["timeframe"])
        * 60_000
        for rec in file_records
    )
    n_blocks = max(2, int(n_oof_blocks))
    quantiles = np.linspace(0.0, 1.0, n_blocks + 1)
    block_edges = np.quantile(ts_train_all, quantiles)
    oof_boosters: list[tuple[int, int, lgb.LGBMClassifier]] = []

    for b in range(1, n_blocks):
        ts_cut_start = int(block_edges[b])
        ts_cut_end = (10**18) if b == n_blocks - 1 else int(block_edges[b + 1])
        fit_mask = ts_train_all < (ts_cut_start - max_horizon_ms)
        if int(fit_mask.sum()) < 30:
            continue
        x_fit = x_train_all.loc[fit_mask]
        y_fit = y_train_all[fit_mask]
        fold_model = _make_lgbm_classifier(n_estimators=250, min_child_samples=min(min_child, max(5, len(x_fit) // 20)))
        fold_model.fit(x_fit, y_fit)
        oof_boosters.append((ts_cut_start, ts_cut_end, fold_model))

    # 2. Final production model trained on full 70% train with early stopping on 15% val
    final_model = _make_lgbm_classifier(n_estimators=600, min_child_samples=min_child)
    final_model.fit(
        x_train_all,
        y_train_all,
        eval_set=[(x_val_all, y_val_all)],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    booster = final_model.booster_
    model_path = out_dir / "model.txt"
    booster.save_model(str(model_path))

    val_probs = _predict_probs_safe(final_model, x_val_all)
    test_probs = _predict_probs_safe(final_model, x_test_all)

    # 3. Persist per-file leak-free OOF (train) + final-model (val/test) probability Parquets
    for rec in file_records:
        n = rec["n"]
        tr_end = rec["tr_end"]
        va_end = rec["va_end"]
        ts_arr = rec["open_time_ms"]
        f_df = rec["feat_df"]

        probs = np.full((n, 3), 1.0 / 3.0, dtype=np.float64)
        oof_valid = np.zeros(n, dtype=bool)
        splits = np.empty(n, dtype=object)
        splits[:tr_end] = "train"
        splits[tr_end:va_end] = "val"
        splits[va_end:] = "test"

        # Train rows: strictly predicted by an OOF booster trained ONLY on timestamps < ts_start
        for ts_start, ts_end, fold_model in oof_boosters:
            mask = (np.arange(n) < tr_end) & (ts_arr >= ts_start) & (ts_arr < ts_end)
            if mask.any():
                probs[mask] = _predict_probs_safe(fold_model, f_df.loc[mask])
                oof_valid[mask] = True

        # Val & Test rows: predicted by final model (which never saw test labels, and only early-stopped on val)
        if tr_end < n:
            probs[tr_end:] = _predict_probs_safe(final_model, f_df.iloc[tr_end:])
            oof_valid[tr_end:] = True

        edge_bps = (probs[:, 1] - probs[:, 2]) * expected_move_bps
        oof_frame = pd.DataFrame(
            {
                "open_time_ms": ts_arr,
                "split": splits,
                "oof_valid": oof_valid,
                "label": rec["labels"],
                "move_bps": rec["move_bps"],
                "p_flat": probs[:, 0],
                "p_long": probs[:, 1],
                "p_short": probs[:, 2],
                "edge_bps": edge_bps,
            }
        )
        oof_frame.to_parquet(oof_dir / f"{rec['symbol']}_{rec['timeframe']}.parquet", index=False)

    # Feature importance top 15
    importances = final_model.feature_importances_
    top_feats = sorted(
        zip(ALPHA_FEATURE_COLUMNS, [int(x) for x in importances]),
        key=lambda kv: kv[1],
        reverse=True,
    )[:15]

    metadata: dict[str, Any] = {
        "model_type": "lightgbm_multiclass_perp_alpha",
        "classes": {"0": "FLAT", "1": "LONG", "2": "SHORT"},
        "n_features": len(ALPHA_FEATURE_COLUMNS),
        "feature_columns": list(ALPHA_FEATURE_COLUMNS),
        "expected_move_bps": expected_move_bps,
        "best_iteration": int(getattr(final_model, "best_iteration_", 0) or booster.current_iteration()),
        "n_oof_blocks": n_blocks,
        "oof_purge_ms": max_horizon_ms,
        "train_rows": len(x_train_all),
        "val_metrics": _eval_multiclass_metrics(y_val_all, val_probs),
        "test_metrics": _eval_multiclass_metrics(y_test_all, test_probs),
        "top_features": [{"feature": f, "splits": s} for f, s in top_feats],
        "files": [f"{r['symbol']}_{r['timeframe']}" for r in file_records],
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info(
        "Trained LightGBM alpha model -> %s | val log_loss=%.4f | test log_loss=%.4f | long_p45=%.3f short_p45=%.3f",
        model_path,
        metadata["val_metrics"].get("log_loss", 0.0),
        metadata["test_metrics"].get("log_loss", 0.0),
        metadata["test_metrics"].get("long_precision_at_45", 0.0),
        metadata["test_metrics"].get("short_precision_at_45", 0.0),
    )
    return metadata


class AlphaSignalPredictor:
    """Sub-millisecond CPU LightGBM booster wrapper for live & offline perpetual inference."""

    def __init__(self, model_dir: Path | str) -> None:
        self._model_dir = Path(model_dir)
        self._booster: lgb.Booster | None = None
        self._expected_move_bps: float = 28.0
        self._feature_columns: tuple[str, ...] = ALPHA_FEATURE_COLUMNS

    @property
    def is_loaded(self) -> bool:
        return self._booster is not None

    @property
    def model_dir(self) -> Path:
        return self._model_dir

    def load(self) -> bool:
        model_path = self._model_dir / "model.txt"
        if not model_path.exists():
            return False
        meta_path = self._model_dir / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self._expected_move_bps = float(meta.get("expected_move_bps", 28.0))
            cols = meta.get("feature_columns")
            if cols:
                self._feature_columns = tuple(cols)
        self._booster = lgb.Booster(model_file=str(model_path))
        return True

    def predict_df(self, feat_df: pd.DataFrame) -> pd.DataFrame:
        if self._booster is None:
            raise RuntimeError("AlphaSignalPredictor not loaded. Call load() first.")
        x_mat = feat_df[list(self._feature_columns)].to_numpy(dtype=np.float64)
        raw = np.asarray(self._booster.predict(x_mat), dtype=np.float64)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        if raw.shape[1] != 3:
            raise ValueError(f"Expected 3-class probabilities, got shape {raw.shape}")
        edge = (raw[:, 1] - raw[:, 2]) * self._expected_move_bps
        return pd.DataFrame(
            {
                "p_flat": raw[:, 0],
                "p_long": raw[:, 1],
                "p_short": raw[:, 2],
                "edge_bps": edge,
            },
            index=feat_df.index,
        )

    def predict_row(self, feat_row: pd.DataFrame | np.ndarray) -> dict[str, float]:
        """Predict compact alpha dict {'pl', 'ps', 'pf', 'eb'} for a single bar (< 1 ms)."""
        if self._booster is None:
            raise RuntimeError("AlphaSignalPredictor not loaded. Call load() first.")
        if isinstance(feat_row, pd.DataFrame):
            arr = feat_row[list(self._feature_columns)].iloc[[-1]].to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(feat_row, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
        probs = np.asarray(self._booster.predict(arr), dtype=np.float64).reshape(-1)
        pf, pl, ps = float(probs[0]), float(probs[1]), float(probs[2])
        eb = (pl - ps) * self._expected_move_bps
        return {
            "pl": round(pl, 2),
            "ps": round(ps, 2),
            "pf": round(pf, 2),
            "eb": round(eb, 1),
        }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train LightGBM 3-class perpetual alpha model.")
    parser.add_argument("--futures-dir", type=Path, default=Path("data/futures"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/alpha/lgbm_perp_v1"))
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--intervals", nargs="*", default=None)
    parser.add_argument("--n-oof-blocks", type=int, default=4)
    args = parser.parse_args()

    meta = train_alpha_model(
        futures_dir=args.futures_dir,
        output_dir=args.output_dir,
        symbols=args.symbols,
        intervals=args.intervals,
        n_oof_blocks=args.n_oof_blocks,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
