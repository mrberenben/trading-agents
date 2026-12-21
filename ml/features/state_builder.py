"""Compact JSON market/portfolio state builder and ChatML prompt formatter.

Designed to stay strictly under the 350-token input state budget specified in
docs/ML_PIPELINE.md so 0.6B models stay fast and focused.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from ml.features.indicators import compute_orderbook_features, extract_latest_features

SYSTEM_PROMPT = (
    "You are a disciplined spot-only crypto paper-trading agent. "
    "Analyze the compact JSON market state and portfolio snapshot. "
    "Respond ONLY with one valid JSON object matching this exact schema: "
    '{"action":"BUY"|"SELL"|"HOLD","size_pct":0.0..0.5,"confidence":0.0..1.0,"reason":"brief 1-sentence rationale"}. '
    "Rules: Spot long-only (never short). Use size_pct=0.0 for HOLD. "
    "Do not BUY if cash_pct is near 0 or position_pct>=0.90. "
    "Do not SELL if position_pct==0. Keep any thinking concise (<60 words). "
    "No markdown fences or extra text outside JSON."
)


def build_trading_state(
    symbol: str,
    timeframe: str,
    candles: pd.DataFrame | Sequence[Any],
    portfolio: Mapping[str, Any] | None = None,
    bids: Sequence[Sequence[float]] | None = None,
    asks: Sequence[Sequence[float]] | None = None,
    recent_bars: int = 3,
    current_price: float | None = None,
) -> dict[str, Any]:
    """Build the compact state dictionary matching docs/ML_PIPELINE.md (<350 Qwen3 tokens)."""
    features = extract_latest_features(candles, recent_bars=recent_bars)
    orderbook = compute_orderbook_features(bids=bids, asks=asks, top_n=10)

    price = float(current_price) if (current_price and current_price > 0) else features["price"]
    p_dec = 1 if price >= 1_000.0 else (2 if price >= 10.0 else (3 if price >= 1.0 else 5))

    p = portfolio or {}
    portfolio_state = {
        "cash_pct": round(float(p.get("cash_pct", 1.0)), 2),
        "position_pct": round(float(p.get("position_pct", 0.0)), 2),
        "unrealized_pnl_pct": round(float(p.get("unrealized_pnl_pct", 0.0)), 2),
        "bars_in_position": int(p.get("bars_in_position", 0)),
        "last_action": str(p.get("last_action") or "HOLD").upper(),
    }

    return {
        "symbol": symbol.upper(),
        "tf": timeframe,
        "price": round(price, p_dec),
        "returns_pct": features["returns_pct"],
        "indicators": features["indicators"],
        "orderbook": orderbook,
        "portfolio": portfolio_state,
        "recent_candles": features["recent_candles"],
    }


def serialize_state(state: Mapping[str, Any]) -> str:
    """Serialize state dict to compact JSON without unnecessary whitespace."""
    return json.dumps(state, separators=(",", ":"), ensure_ascii=True)


def build_messages(
    state: Mapping[str, Any],
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build ChatML system + user messages for the trading LLM."""
    state_json = serialize_state(state)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"STATE:{state_json}\nRespond with JSON only."},
    ]


def estimate_token_count(text: str) -> int:
    """Digit-aware offline token count estimate calibrated to Qwen3 BPE (~1 tok/digit)."""
    if not text:
        return 0
    digits = sum(1 for ch in text if ch.isdigit())
    non_digits = len(text) - digits
    return digits + max(1, int(non_digits / 2.6))
