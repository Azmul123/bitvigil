"""SQLite metadata store for BitVigil API (no raw model weights stored in DB)."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

from sqlalchemy import DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""


class ExperimentIndexRow(Base):
    """Lightweight metadata index pointing to immutable run directories on disk."""

    __tablename__ = "experiments"

    experiment_id: Mapped[str] = mapped_column(String(200), primary_key=True)
    status: Mapped[str] = mapped_column(String(40), nullable=False)
    model_id: Mapped[str] = mapped_column(String(120), nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(120), nullable=False)
    strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    completed_trials: Mapped[int] = mapped_column(Integer, nullable=False)
    total_trials_planned: Mapped[int] = mapped_column(Integer, nullable=False)
    baseline_accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    mean_degradation: Mapped[float | None] = mapped_column(Float, nullable=True)
    non_finite_trial_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    run_dir: Mapped[str] = mapped_column(String(500), nullable=False)
    indexed_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class MetadataStore:
    """Local SQLite metadata repository synced from immutable run directories."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.engine = create_engine(
            f"sqlite:///{db_path.resolve().as_posix()}",
            future=True,
        )
        Base.metadata.create_all(self.engine)
        self._session_factory = sessionmaker(bind=self.engine, future=True)

    def close(self) -> None:
        """Dispose the underlying SQLAlchemy engine so Windows file locks release cleanly."""
        self.engine.dispose()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def sync_from_runs_dir(self, runs_dir: Path) -> int:
        """Scan `runs_dir` for contained `summary.json` files and upsert metadata rows."""
        if not runs_dir.is_dir():
            return 0
        resolved_root = runs_dir.resolve()
        count = 0
        now = datetime.now(UTC)
        with self._session_factory() as session:
            for summary_path in sorted(resolved_root.rglob("summary.json")):
                # Validate symlink / containment BEFORE opening or reading any file.
                try:
                    resolved_summary = summary_path.resolve()
                    run_dir = resolved_summary.parent
                    resolved_summary.relative_to(resolved_root)
                    run_dir.relative_to(resolved_root)
                except ValueError:
                    logger.warning("Skipping run entry outside runs_dir boundary.")
                    continue

                required_names = (
                    "summary.json",
                    "config.json",
                    "model_manifest.json",
                    "dataset_manifest.json",
                    "baseline.json",
                )
                try:
                    if not all(
                        (run_dir / fname).resolve().is_relative_to(resolved_root)
                        for fname in required_names
                    ):
                        logger.warning("Skipping run containing symlink outside runs_dir.")
                        continue
                    sm_wrap = json.loads(resolved_summary.read_text(encoding="utf-8"))
                    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
                    mm = json.loads((run_dir / "model_manifest.json").read_text(encoding="utf-8"))
                    dm = json.loads((run_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
                    bl = json.loads((run_dir / "baseline.json").read_text(encoding="utf-8"))
                except (OSError, ValueError, json.JSONDecodeError):
                    continue

                sm = sm_wrap.get("summary", {})
                exp_id = str(sm_wrap.get("campaign_id") or run_dir.name)
                row = session.get(ExperimentIndexRow, exp_id)
                if row is not None and row.run_dir != str(run_dir):
                    # Avoid silently overwriting an indexed experiment on duplicate campaign_id.
                    logger.warning(
                        "Skipping duplicate campaign_id '%s' from a second run directory.",
                        exp_id,
                    )
                    continue
                if row is None:
                    row = ExperimentIndexRow(experiment_id=exp_id, indexed_at_utc=now)
                    session.add(row)

                row.status = str(sm_wrap.get("status", "unknown"))
                row.model_id = str(mm.get("model_id", "unknown"))
                row.dataset_name = str(dm.get("name", "unknown"))
                row.strategy = str(cfg.get("strategy", "unknown"))
                row.completed_trials = int(sm.get("completed_trials", 0))
                row.total_trials_planned = int(sm.get("total_trials_planned", 0))
                acc = bl.get("accuracy")
                row.baseline_accuracy = float(acc) if isinstance(acc, (int, float)) else None
                mean_d = sm.get("accuracy_delta_stats", {}).get("mean")
                row.mean_degradation = float(mean_d) if isinstance(mean_d, (int, float)) else None
                row.non_finite_trial_count = int(sm.get("non_finite_trial_count", 0))
                row.run_dir = str(run_dir)
                row.indexed_at_utc = now
                count += 1
            session.commit()
        return count

    def list_experiments(self) -> list[ExperimentIndexRow]:
        with self._session_factory() as session:
            stmt = select(ExperimentIndexRow).order_by(ExperimentIndexRow.indexed_at_utc.desc())
            return list(session.scalars(stmt).all())

    def get_experiment(self, experiment_id: str) -> ExperimentIndexRow | None:
        with self._session_factory() as session:
            return session.get(ExperimentIndexRow, experiment_id)

    def get_session(self) -> Session:
        return self._session_factory()
