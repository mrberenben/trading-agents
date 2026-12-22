"""Isolated subprocess training manager with GPU VRAM handoff (ADR-06).

Pauses the live ``AgentRunner`` and unloads inference weights from CUDA VRAM
before spawning ``python -m ml.training.retrain_from_logs`` in a separate OS
process. Uses ``subprocess.Popen`` inside a background thread so it works
consistently across all Windows asyncio event loop policies (including
``uvicorn --reload`` and ``pytest-asyncio``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.engine import make_url

from app.config import settings
from app.engine.runner import AgentRunner
from app.schemas.trading import RetrainRequest, TrainingJobOut, TrainingJobStatus, TrainingMode

logger = logging.getLogger(__name__)

CommandBuilder = Callable[[RetrainRequest, str, str | None, Path], list[str]]

_STAGE_MARKERS: tuple[tuple[str, str, int], ...] = (
    ("[STAGE 1/4]", "EXPORTING", 15),
    ("[STAGE 2/4]", "TRAINING", 45),
    ("[STAGE 3/4]", "EVALUATING", 78),
    ("[STAGE 4/4]", "REGISTERING", 94),
)


def resolve_sqlite_db_path(database_url: str | None = None) -> Path:
    """Resolve the local SQLite database file path from the SQLAlchemy URL."""
    url = make_url(database_url or settings.database_url)
    if url.database and url.database != ":memory:":
        return Path(url.database).expanduser().resolve()
    return (settings.data_dir / "trading_agent.db").resolve()


def default_command_builder(
    req: RetrainRequest,
    base_model: str,
    base_adapter_path: str | None,
    db_path: Path,
) -> list[str]:
    """Build the isolated Python CLI invocation for ``ml.training.retrain_from_logs``."""
    cmd: list[str] = [
        sys.executable,
        "-u",
        "-m",
        "ml.training.retrain_from_logs",
        "--version-name",
        req.version_name,
        "--mode",
        req.mode.value,
        "--db-path",
        str(db_path),
        "--base-model",
        base_model,
        "--replay-ratio",
        f"{req.replay_ratio:.4f}",
        "--max-steps",
        str(req.max_steps),
        "--max-train-samples",
        str(req.max_train_samples),
        "--max-val-samples",
        str(req.max_val_samples),
        "--eval-symbol",
        req.eval_symbol.upper(),
        "--eval-timeframe",
        req.eval_timeframe,
        "--eval-max-bars",
        str(req.eval_max_bars),
        "--eval-stride",
        str(req.eval_stride),
    ]
    if req.run_ids:
        cmd.append("--run-ids")
        cmd.extend(str(int(rid)) for rid in req.run_ids)
    if base_adapter_path:
        cmd.extend(["--base-adapter", base_adapter_path])
    if req.activate_on_complete:
        cmd.append("--activate")
    return cmd


@dataclass
class _TrainingJobRecord:
    job_id: str
    version_name: str
    mode: TrainingMode
    status: TrainingJobStatus
    stage: str
    progress_pct: int
    run_ids: list[int]
    base_model: str
    base_adapter_path: str | None
    started_at: datetime
    completed_at: datetime | None = None
    model_version_id: int | None = None
    error: str | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=200))
    result_summary: dict[str, Any] | None = None

    def to_schema(self) -> TrainingJobOut:
        return TrainingJobOut(
            job_id=self.job_id,
            version_name=self.version_name,
            mode=self.mode,
            status=self.status,
            stage=self.stage,
            progress_pct=self.progress_pct,
            run_ids=list(self.run_ids),
            base_model=self.base_model,
            base_adapter_path=self.base_adapter_path,
            model_version_id=self.model_version_id,
            started_at=self.started_at,
            completed_at=self.completed_at,
            error=self.error,
            logs=list(self.logs),
            result_summary=self.result_summary,
        )


class TrainingManager:
    """Coordinates single-job isolated retraining subprocesses and VRAM handoff."""

    def __init__(
        self,
        agent_runner: AgentRunner | None = None,
        repo_root: Path | None = None,
        db_path: Path | None = None,
        command_builder: CommandBuilder | None = None,
    ) -> None:
        self.agent_runner = agent_runner
        self.repo_root = (repo_root or settings.data_dir.parent).resolve()
        self.db_path = (db_path or resolve_sqlite_db_path()).resolve()
        self._command_builder: CommandBuilder = command_builder or default_command_builder

        self._jobs: dict[str, _TrainingJobRecord] = {}
        self._job_order: list[str] = []
        self._active_job_id: str | None = None
        self._active_task: asyncio.Task[None] | None = None
        self._active_proc: subprocess.Popen[str] | None = None
        self._start_lock = asyncio.Lock()

    @property
    def is_training(self) -> bool:
        if self._active_job_id is None:
            return False
        job = self._jobs.get(self._active_job_id)
        return job is not None and job.status in (
            TrainingJobStatus.QUEUED,
            TrainingJobStatus.RUNNING,
        )

    def list_jobs(self) -> list[TrainingJobOut]:
        """Return recent training jobs ordered newest-first."""
        return [self._jobs[jid].to_schema() for jid in reversed(self._job_order)]

    def get_job(self, job_id: str) -> TrainingJobOut | None:
        record = self._jobs.get(job_id)
        return record.to_schema() if record is not None else None

    async def start_retrain(
        self,
        req: RetrainRequest,
        base_model: str,
        base_adapter_path: str | None = None,
    ) -> TrainingJobOut:
        """Pause live GPU inference, unload weights, and start an isolated retraining job."""
        async with self._start_lock:
            if self.is_training:
                raise RuntimeError(
                    f"Retraining job '{self._active_job_id}' is already running. "
                    "Wait for it to finish before starting another job."
                )

            # Release GPU VRAM before spawning the training subprocess (ADR-06)
            if self.agent_runner is not None:
                await self.agent_runner.pause()
                await self.agent_runner.unload_model()

            job_id = f"train-{uuid.uuid4().hex[:10]}"
            record = _TrainingJobRecord(
                job_id=job_id,
                version_name=req.version_name,
                mode=req.mode,
                status=TrainingJobStatus.RUNNING,
                stage="EXPORTING",
                progress_pct=5,
                run_ids=[int(rid) for rid in req.run_ids],
                base_model=base_model,
                base_adapter_path=base_adapter_path,
                started_at=datetime.now(UTC),
            )
            record.logs.append(
                f"Prepared GPU handoff (live inference paused & weights unloaded). "
                f"Starting {req.mode.value.upper()} retraining -> '{req.version_name}'."
            )

            self._jobs[job_id] = record
            self._job_order.append(job_id)
            self._active_job_id = job_id

            cmd = self._command_builder(req, base_model, base_adapter_path, self.db_path)
            self._active_task = asyncio.create_task(
                self._run_job_async(record, cmd),
                name=f"retrain-{job_id}",
            )
            return record.to_schema()

    def _run_subprocess_blocking(self, record: _TrainingJobRecord, cmd: list[str]) -> int:
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._active_proc = proc
        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    if not line:
                        continue
                    if line.startswith("RETRAIN_RESULT_JSON:"):
                        payload_str = line.split("RETRAIN_RESULT_JSON:", 1)[1].strip()
                        try:
                            parsed = json.loads(payload_str)
                            record.result_summary = parsed
                            mv_id = parsed.get("model_version_id")
                            if mv_id is not None:
                                record.model_version_id = int(mv_id)
                        except ValueError:
                            record.logs.append(line[:400])
                        continue

                    for marker, stage_name, pct in _STAGE_MARKERS:
                        if marker in line:
                            record.stage = stage_name
                            record.progress_pct = max(record.progress_pct, pct)
                            break

                    record.logs.append(line[:400])
            return int(proc.wait())
        finally:
            self._active_proc = None

    async def _run_job_async(self, record: _TrainingJobRecord, cmd: list[str]) -> None:
        try:
            rc = await asyncio.to_thread(self._run_subprocess_blocking, record, cmd)
            record.completed_at = datetime.now(UTC)
            if rc == 0:
                record.status = TrainingJobStatus.COMPLETED
                record.stage = "DONE"
                record.progress_pct = 100
                record.logs.append(
                    f"Retraining completed successfully for '{record.version_name}'."
                )
            else:
                record.status = TrainingJobStatus.FAILED
                record.stage = "FAILED"
                tail_err = record.logs[-1] if record.logs else f"Process exited with code {rc}"
                record.error = f"Training subprocess exited with code {rc}: {tail_err}"
        except asyncio.CancelledError:
            record.status = TrainingJobStatus.FAILED
            record.stage = "FAILED"
            record.completed_at = datetime.now(UTC)
            record.error = "Training job cancelled on server shutdown."
            raise
        except Exception as exc:
            logger.exception("Training job %s failed unexpectedly", record.job_id)
            record.status = TrainingJobStatus.FAILED
            record.stage = "FAILED"
            record.completed_at = datetime.now(UTC)
            record.error = f"{type(exc).__name__}: {exc}"
        finally:
            if self._active_job_id == record.job_id:
                self._active_job_id = None

    async def stop(self) -> None:
        """Terminate any active retraining subprocess cleanly on app shutdown."""
        proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        task = self._active_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
