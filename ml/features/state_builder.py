"""Compact JSON market/portfolio state builder and ChatML prompt formatter.

Designed to stay strictly under the compact token budget so 0.6B models stay fast
and focused during 5x-100x leveraged scalping, while reserving an optional
``derivatives`` slot for upcoming liquidation heatmap / open-interest features.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from ml.features.indicators import compute_orderbook_features, extract_latest_features

SPOT_SYSTEM_PROMPT = (
    "You are a disciplined spot-only crypto paper-trading agent. "
    "Analyze the compact JSON market state and portfolio snapshot. "
    "Respond ONLY with one valid JSON object matching this exact schema: "
    '{"action":"BUY"|"SELL"|"HOLD","size_pct":0.0..0.5,"confidence":0.0..1.0,"reason":"brief 1-sentence rationale"}. '
    "Rules: Spot long-only (never short). Use size_pct=0.0 for HOLD. "
    "Do not BUY if cash_pct is near 0 or position_pct>=0.90. "
    "Do not SELL if position_pct==0. Keep any thinking concise (<60 words). "
    "No markdown fences or extra text outside JSON."
)

PERP_SYSTEM_PROMPT = (
    "Perp scalper(L/S,5-100x). Reply 1 JSON: "
    '{"action":"OPEN_LONG"|"OPEN_SHORT"|"CLOSE"|"HOLD","size_pct":0.05..0.5,'
    '"leverage":5..100,"tp_pct":0.1..5,"sl_pct":0.1..2,"confidence":0..1,"reason":"<=10w"}. '
    "Omit lev/tp/sl on HOLD/CLOSE(size=0 on HOLD). "
    "No same-side add; CLOSE on roe/pk fade or loss, else HOLD. No CLOSE if FLAT. "
    "rk.m=1:slider sets lev/tp/sl. Think<=24w."
)

SYSTEM_PROMPT = PERP_SYSTEM_PROMPT


def build_trading_state(
    symbol: str,
    timeframe: str,
    candles: pd.DataFrame | Sequence[Any],
    portfolio: Mapping[str, Any] | None = None,
    bids: Sequence[Sequence[float]] | None = None,
    asks: Sequence[Sequence[float]] | None = None,
    recent_bars: int = 3,
    current_price: float | None = None,
    risk_config: Mapping[str, Any] | None = None,
    derivatives: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the compact state dictionary (<380 Qwen3 tokens) with optional risk & derivatives hooks."""
    features = extract_latest_features(candles, recent_bars=recent_bars)
    orderbook = compute_orderbook_features(bids=bids, asks=asks, top_n=10)

    price = float(current_price) if (current_price and current_price > 0) else features["price"]
    p_dec = 1 if price >= 1_000.0 else (2 if price >= 10.0 else (3 if price >= 1.0 else 5))

    p = portfolio or {}
    pos_pct_raw = p.get("position_pct", p.get("margin_pct", 0.0))
    upnl_raw = p.get("unrealized_pnl_pct", p.get("roe_pct", 0.0))
    portfolio_state: dict[str, Any] = {
        "cash_pct": round(float(p.get("cash_pct", 1.0)), 2),
        "position_pct": round(float(pos_pct_raw), 2),
        "unrealized_pnl_pct": round(float(upnl_raw), 2),
        "bars_in_position": int(p.get("bars_in_position", 0)),
        "last_action": str(p.get("last_action") or "HOLD").upper(),
    }
    if "side" in p:
        portfolio_state["side"] = str(p["side"] or "FLAT").upper()
    if "leverage" in p:
        portfolio_state["leverage"] = int(p["leverage"])
    if p.get("liq_dist_pct") is not None:
        portfolio_state["liq_dist_pct"] = round(float(p["liq_dist_pct"]), 2)

    state: dict[str, Any] = {
        "symbol": symbol.upper(),
        "tf": timeframe,
        "price": round(price, p_dec),
        "returns_pct": features["returns_pct"],
        "indicators": features["indicators"],
        "orderbook": orderbook,
        "portfolio": portfolio_state,
        "recent_candles": features["recent_candles"],
    }

    if risk_config:
        state["risk"] = {
            "managed": bool(risk_config.get("managed", True)),
            "profile": str(risk_config.get("profile") or "BALANCED").upper(),
            "leverage": int(risk_config.get("leverage", 25)),
        }

    if derivatives:
        state["derivatives"] = dict(derivatives)

    return state


def build_perp_trading_state(
    symbol: str,
    timeframe: str,
    candles: pd.DataFrame | Sequence[Any] | None = None,
    portfolio: Mapping[str, Any] | None = None,
    risk_config: Mapping[str, Any] | None = None,
    derivatives: Mapping[str, Any] | None = None,
    alpha_signal: Mapping[str, Any] | None = None,
    current_price: float | None = None,
    precomputed_features: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build ultra-compact leveraged perp state JSON (<= 440 tokens with PERP_SYSTEM_PROMPT)."""
    if precomputed_features is not None:
        features = precomputed_features
    else:
        if candles is None:
            raise ValueError("Either candles or precomputed_features must be provided.")
        features = extract_latest_features(candles, recent_bars=1)

    price = float(current_price) if (current_price and current_price > 0) else float(features["price"])
    p_dec = 1 if price >= 1_000.0 else (2 if price >= 10.0 else (3 if price >= 1.0 else 5))

    ret = features["returns_pct"]
    ind = features["indicators"]
    d = derivatives or {}
    a = alpha_signal or {}
    p = portfolio or {}
    rk = risk_config or {}

    side = str(p.get("side") or "FLAT").upper()
    margin_pct = float(p.get("margin_pct", p.get("position_pct", 0.0)))
    roe_pct = float(p.get("roe_pct", p.get("unrealized_pnl_pct", 0.0)))
    peak_roe_pct = float(p.get("peak_roe_pct", max(0.0, roe_pct) if side != "FLAT" else 0.0))

    p_block: dict[str, Any] = {
        "side": side,
        "c": round(float(p.get("cash_pct", 1.0)), 2),
        "m": round(margin_pct, 2),
        "roe": round(roe_pct, 1),
        "pk": round(peak_roe_pct, 1),
        "lev": int(p.get("leverage", rk.get("leverage", 25))),
        "b": int(p.get("bars_in_position", 0)),
        "la": str(p.get("last_action") or "HOLD").upper(),
    }
    if p.get("liq_dist_pct") is not None:
        p_block["ld"] = round(float(p["liq_dist_pct"]), 1)

    pl_val = round(float(a.get("pl", a.get("p_long", 0.33))), 2)
    ps_val = round(float(a.get("ps", a.get("p_short", 0.33))), 2)
    eb_val = round(float(a.get("eb", a.get("edge_bps", 0.0))), 1)
    cvd_val = round(float(d.get("cvd", 0.0)), 2)
    htf_val = int(d.get("htf", 0))
    wrd_val = round(float(d.get("wrd", 0.0)), 2)

    # Strictly causal discrete regime hint from present alpha + derivatives + current ROE/peak
    alpha_diff = pl_val - ps_val
    flow_score = (1 if cvd_val > 0.35 else (-1 if cvd_val < -0.35 else 0)) + htf_val + (
        1 if wrd_val > 0.10 else (-1 if wrd_val < -0.10 else 0)
    )
    if alpha_diff >= 0.015 or (alpha_diff >= 0.005 and flow_score >= 1) or flow_score >= 2:
        sig_bias = "BULL"
    elif alpha_diff <= -0.015 or (alpha_diff <= -0.005 and flow_score <= -1) or flow_score <= -2:
        sig_bias = "BEAR"
    else:
        sig_bias = "NEUT"

    if side == "FLAT":
        sig_exit = "OK"
    elif roe_pct >= 8.0:
        sig_exit = "TP"
    elif peak_roe_pct >= 7.0 and roe_pct <= peak_roe_pct * 0.68:
        sig_exit = "FADE"
    elif roe_pct <= -3.5 and (
        (side == "LONG" and sig_bias == "BEAR") or (side == "SHORT" and sig_bias == "BULL")
    ):
        sig_exit = "CUT"
    else:
        sig_exit = "OK"

    state: dict[str, Any] = {
        "sym": symbol.upper(),
        "tf": str(timeframe),
        "px": round(price, p_dec),
        "r": {
            "1": round(float(ret.get("1bar", 0.0)), 2),
            "3": round(float(ret.get("3bar", 0.0)), 2),
            "12": round(float(ret.get("12bar", 0.0)), 2),
        },
        "ind": {
            "e9": round(float(ind.get("ema_9_dist_pct", 0.0)), 2),
            "e21": round(float(ind.get("ema_21_dist_pct", 0.0)), 2),
            "rsi": round(float(ind.get("rsi_14", 50.0)), 1),
            "atr": round(float(ind.get("atr_14_pct", 0.0)), 2),
            "bb": round(float(ind.get("bb_pos", 0.5)), 2),
            "vz": round(float(ind.get("vol_zscore_20", 0.0)), 1),
        },
        "d": {
            "oi5": round(float(d.get("oi5", 0.0)), 2),
            "oi15": round(float(d.get("oi15", 0.0)), 2),
            "fnd": round(float(d.get("fnd", 0.0)), 1),
            "bas": round(float(d.get("bas", 0.0)), 1),
            "cvd": cvd_val,
            "wrd": wrd_val,
            "db1": round(float(d.get("db1", 0.0)), 2),
            "la": round(float(d.get("la", 5.0)), 1),
            "lb": round(float(d.get("lb", 5.0)), 1),
            "ls": round(float(d.get("ls", 0.0)), 2),
            "htf": htf_val,
        },
        "a": {
            "pl": pl_val,
            "ps": ps_val,
            "eb": eb_val,
        },
        "sig": {"b": sig_bias, "x": sig_exit},
        "p": p_block,
        "rk": {
            "m": 1 if bool(rk.get("managed", True)) else 0,
            "pr": str(rk.get("profile") or "BALANCED").upper()[:4],
            "lv": int(rk.get("leverage", 25)),
        },
    }
    return state


def serialize_state(state: Mapping[str, Any]) -> str:
    """Serialize state dict to compact JSON without unnecessary whitespace."""
    return json.dumps(state, separators=(",", ":"), ensure_ascii=True)


def build_messages(
    state: Mapping[str, Any],
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build ChatML system + user messages for the trading LLM."""
    state_json = serialize_state(state)
    suffix = "" if system_prompt == PERP_SYSTEM_PROMPT else "\nRespond with JSON only."
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"STATE:{state_json}{suffix}"},
    ]


def estimate_token_count(text: str) -> int:
    """Digit-aware offline token count estimate calibrated to Qwen3 BPE (~1 tok/digit)."""
    if not text:
        return 0
    digits = sum(1 for ch in text if ch.isdigit())
    non_digits = len(text) - digits
    return digits + max(1, int(non_digits / 2.6))
