"""Application configuration loaded from environment variables."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings for the Trading Agents backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Trading Agents API"
    api_v1_prefix: str = "/api/v1"
    debug: bool = False

    data_dir: Path = PROJECT_ROOT / "data"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    database_url: str = (
        f"sqlite+aiosqlite:///{(PROJECT_ROOT / 'data' / 'trading_agent.db').as_posix()}"
    )

    # Market data provider settings (strictly public market-data-only endpoints)
    market_provider: Literal["binance", "replay", "auto"] = "binance"
    binance_rest_base_url: str = "https://data-api.binance.vision"
    binance_ws_base_url: str = "wss://data-stream.binance.vision:443"
    futures_rest_base_url: str = "https://fapi.binance.com"
    futures_ws_base_url: str = "wss://fstream.binance.com"
    alpha_model_dir: Path = PROJECT_ROOT / "artifacts" / "alpha" / "lgbm_perp_v1"
    watched_symbols: list[str] = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
    default_kline_interval: str = "1m"
    orderbook_broadcast_interval_ms: int = 250
    replay_speed_multiplier: float = 10.0

    # Simulation & model defaults (USDT-M perpetual isolated-margin defaults)
    default_base_model: str = "Qwen/Qwen3-0.6B"
    default_initial_capital: float = 10_000.0
    default_fee_rate: float = 0.0004
    default_taker_fee_rate: float = 0.0004
    default_maker_fee_rate: float = 0.0002
    default_slippage_bps: float = 2.0
    default_maintenance_margin_rate: float = 0.004
    default_leverage: int = 25

    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


settings = Settings()
