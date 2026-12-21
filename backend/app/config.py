"""Application configuration loaded from environment variables."""

from pathlib import Path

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
    database_url: str = f"sqlite+aiosqlite:///{(PROJECT_ROOT / 'data' / 'trading_agent.db').as_posix()}"

    default_base_model: str = "Qwen/Qwen3-0.6B"
    default_initial_capital: float = 10_000.0
    default_fee_rate: float = 0.001
    default_slippage_bps: float = 5.0

    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


settings = Settings()
