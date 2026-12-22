"""Integration tests for M5 /api/v1/training endpoints, VRAM handoff, and run counts."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.db import database
from app.db.database import create_engine_and_sessionmaker, init_db
from app.main import create_app
from app.market.replay import ParquetReplayProvider
from app.schemas.trading import RetrainRequest
from tests.test_agent_runner import ScriptedMockModel, _sample_candles


def _make_fake_retrain_cmd_builder(db_path: Path, sleep_sec: float = 0.25):
    """Return a command_builder that runs a fast mocked subprocess registering a v2 checkpoint."""
    script = f"""
import json, sqlite3, sys, time
from datetime import UTC, datetime
from pathlib import Path

version_name = sys.argv[1]
mode = sys.argv[2]
db_path = Path(sys.argv[3])

print("[STAGE 1/4] Exporting simulation logs...", flush=True)
time.sleep({sleep_sec / 2:.3f})
print("[STAGE 2/4] Running LoRA training...", flush=True)
time.sleep({sleep_sec / 2:.3f})
print("[STAGE 3/4] Running held-out backtest...", flush=True)
print("[STAGE 4/4] Registering checkpoint...", flush=True)

metrics = {{
    "checkpoint_name": version_name,
    "symbol": "BTCUSDT",
    "timeframe": "15m",
    "summary": {{
        "total_return_pct": 1.45,
        "buy_and_hold_delta_pct": 2.10,
        "sharpe_ratio": 1.85,
        "max_drawdown_pct": 1.20,
        "win_rate_pct": 66.7,
        "profit_factor": 1.9,
        "trade_count": 6,
        "closed_trade_count": 3,
        "decision_count": 40,
        "valid_json_rate_pct": 100.0
    }},
    "strategies": {{
        "buy_and_hold": {{
            "total_return_pct": -0.65,
            "buy_and_hold_delta_pct": 0.0,
            "sharpe_ratio": -0.5,
            "max_drawdown_pct": 2.4,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "trade_count": 1,
            "valid_json_rate_pct": 100.0
        }},
        version_name: {{
            "total_return_pct": 1.45,
            "buy_and_hold_delta_pct": 2.10,
            "sharpe_ratio": 1.85,
            "max_drawdown_pct": 1.20,
            "win_rate_pct": 66.7,
            "profit_factor": 1.9,
            "trade_count": 6,
            "valid_json_rate_pct": 100.0
        }}
    }}
}}

conn = sqlite3.connect(str(db_path))
cur = conn.execute(
    "INSERT INTO model_versions (name, base_model, adapter_path, training_type, metrics_json, is_active, created_at) VALUES (?, ?, ?, ?, ?, 0, ?)",
    (version_name, "Qwen/Qwen3-0.6B", str(db_path.parent / version_name), mode, json.dumps(metrics), datetime.now(UTC).isoformat()),
)
mv_id = cur.lastrowid
conn.commit()
conn.close()

print("RETRAIN_RESULT_JSON:" + json.dumps({{"status": "COMPLETED", "model_version_id": mv_id, "checkpoint_name": version_name}}), flush=True)
"""

    def _builder(
        req: RetrainRequest,
        _base_model: str,
        _base_adapter_path: str | None,
        _resolved_db: Path,
    ) -> list[str]:
        return [sys.executable, "-u", "-c", script, req.version_name, req.mode.value, str(db_path)]

    return _builder


def test_training_retrain_pauses_unloads_and_registers_checkpoint(
    tmp_path: Path, monkeypatch
) -> None:
    """Triggering /training/retrain unloads GPU model, blocks concurrent jobs, and exposes v2."""
    from app import config, main

    db_file = tmp_path / "train_test.db"
    db_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    test_engine, test_session_factory = create_engine_and_sessionmaker(db_url)
    monkeypatch.setattr(config.settings, "database_url", db_url)
    monkeypatch.setattr(database, "engine", test_engine)
    monkeypatch.setattr(database, "async_session_factory", test_session_factory)
    monkeypatch.setattr(main, "init_db", lambda: init_db(test_engine, test_session_factory))

    async def override_get_db():
        async with test_session_factory() as session:
            yield session

    mock_model = ScriptedMockModel(
        outputs=[
            json.dumps(
                {"action": "BUY", "size_pct": 0.25, "confidence": 0.80, "reason": "Entry."}
            )
        ]
    )
    provider = ParquetReplayProvider(
        historical_dir=tmp_path,
        symbols=["BTCUSDT"],
        interval="1m",
        speed_multiplier=20.0,
        base_step_interval_sec=0.5,
        preloaded_candles={"BTCUSDT": _sample_candles()},
    )

    app = create_app(
        market_provider=provider,
        start_market_stream=True,
        model_factory=lambda _base, _adapter: mock_model,
        enable_agent_runner=True,
        training_command_builder=_make_fake_retrain_cmd_builder(db_file, sleep_sec=0.4),
    )
    app.dependency_overrides[database.get_db] = override_get_db

    with TestClient(app) as client:
        # 1. Start agent run so model loads and produces a decision + trade
        start_res = client.post(
            "/api/v1/agent/start",
            json={
                "symbol": "BTCUSDT",
                "timeframe": "1m",
                "decision_interval_sec": 60,
                "thinking_enabled": False,
                "initial_capital": 10_000.0,
            },
        )
        assert start_res.status_code == 200
        run_id = start_res.json()["run"]["id"]

        # Wait briefly for first autonomous tick to load the mock model
        deadline = time.time() + 5.0
        while time.time() < deadline:
            st = client.get("/api/v1/agent/status").json()
            if st["model_loaded"] and not st["is_inferring"]:
                break
            time.sleep(0.05)

        assert mock_model.is_loaded is True

        # Verify /runs reports decision_count & trade_count
        runs_list = client.get("/api/v1/runs").json()
        assert len(runs_list) >= 1
        assert runs_list[0]["id"] == run_id
        assert runs_list[0]["decision_count"] >= 1
        assert runs_list[0]["trade_count"] >= 1

        # 2. Trigger retraining -> must pause agent & unload GPU model immediately (ADR-06)
        retrain_res = client.post(
            "/api/v1/training/retrain",
            json={
                "version_name": "qwen3-0.6b-sft-v2",
                "mode": "sft",
                "run_ids": [run_id],
                "max_steps": 8,
            },
        )
        assert retrain_res.status_code == 202
        job = retrain_res.json()
        job_id = job["job_id"]
        assert job["status"] == "RUNNING"
        assert mock_model.is_loaded is False

        # Agent run status should be PAUSED in DB
        status_during = client.get("/api/v1/agent/status").json()
        assert status_during["status"] == "PAUSED"
        assert status_during["model_loaded"] is False

        # Concurrent retrain or live agent start must be rejected with 409 Conflict
        dup_res = client.post(
            "/api/v1/training/retrain",
            json={"version_name": "qwen3-0.6b-sft-v3", "mode": "sft", "run_ids": [run_id]},
        )
        assert dup_res.status_code == 409

        blocked_start = client.post(
            "/api/v1/agent/start",
            json={"symbol": "BTCUSDT", "timeframe": "1m", "decision_interval_sec": 60},
        )
        assert blocked_start.status_code == 409

        # 3. Poll job status until COMPLETED
        final_job = None
        poll_deadline = time.time() + 10.0
        while time.time() < poll_deadline:
            poll = client.get(f"/api/v1/training/jobs/{job_id}")
            assert poll.status_code == 200
            final_job = poll.json()
            if final_job["status"] in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.1)

        assert final_job is not None
        assert final_job["status"] == "COMPLETED", final_job
        assert final_job["stage"] == "DONE"
        assert final_job["progress_pct"] == 100
        assert final_job["model_version_id"] is not None
        assert any("[STAGE 4/4]" in line for line in final_job["logs"])

        # 4. List jobs and confirm new v2 checkpoint appears in /api/v1/models and can be activated
        jobs = client.get("/api/v1/training/jobs").json()
        assert len(jobs) == 1
        assert jobs[0]["job_id"] == job_id

        models = client.get("/api/v1/models").json()
        v2 = next((m for m in models if m["name"] == "qwen3-0.6b-sft-v2"), None)
        assert v2 is not None
        assert v2["training_type"] == "sft"
        assert v2["metrics_json"] is not None
        parsed_metrics = json.loads(v2["metrics_json"])
        assert parsed_metrics["summary"]["valid_json_rate_pct"] == 100.0

        act_res = client.post("/api/v1/models/activate", json={"model_version_id": v2["id"]})
        assert act_res.status_code == 200
        assert act_res.json()["is_active"] is True
