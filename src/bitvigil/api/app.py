"""Versioned FastAPI backend wrapping BitVigil Core (zero science logic in UI)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, ValidationError

from bitvigil import __version__
from bitvigil.api.db import MetadataStore
from bitvigil.config import CampaignConfig
from bitvigil.faults import (
    INT8DType,
    INT8QuantizationSpec,
    inspect_fp32_bit_flip,
    inspect_int8_bit_flip,
)
from bitvigil.models import SUPPORTED_PRETRAINED_MODELS
from bitvigil.reports import build_passport_from_run_dir
from bitvigil.storage import RunIntegrityError, verify_run_manifest

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def is_loopback_host(host: str) -> bool:
    """Return True iff `host` binds strictly to a local loopback interface."""
    return host.strip().lower() in _LOOPBACK_HOSTS


class FP32InspectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: float
    bit_index: int


class INT8InspectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_int: int
    bit_index: int
    dtype: INT8DType = "int8"
    scale: float
    zero_point: int = 0


def _ensure_within_dir(target: Path, root: Path) -> Path:
    resolved_target = target.resolve()
    resolved_root = root.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid experiment path.") from exc
    return resolved_target


def create_app(
    *,
    runs_dir: Path = Path(".bitvigil/runs"),
    db_path: Path = Path(".bitvigil/bitvigil.db"),
) -> FastAPI:
    """Create a configured local-first BitVigil FastAPI application."""
    app = FastAPI(
        title="BitVigil API",
        version=__version__,
        description=(
            "Local-first API for BitVigil AI reliability engineering. "
            "Software-simulated fault evaluation only; not safety certification."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    store = MetadataStore(db_path)
    app.state.store = store
    app.state.runs_dir = runs_dir.resolve()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "bitvigil-api",
            "version": __version__,
        }

    @app.get("/api/v1/models")
    def list_models() -> list[dict[str, Any]]:
        return [spec.model_dump(mode="json") for spec in SUPPORTED_PRETRAINED_MODELS.values()]

    @app.post("/api/v1/faults/inspect-fp32")
    def api_inspect_fp32(req: FP32InspectRequest) -> dict[str, Any]:
        try:
            info = inspect_fp32_bit_flip(req.value, req.bit_index)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return info.model_dump(mode="json")

    @app.post("/api/v1/faults/inspect-int8")
    def api_inspect_int8(req: INT8InspectRequest) -> dict[str, Any]:
        expected_sym_zp = 0 if req.dtype == "int8" else 128
        scheme = (
            "per_tensor_symmetric" if req.zero_point == expected_sym_zp else "per_tensor_asymmetric"
        )
        try:
            spec = INT8QuantizationSpec(
                dtype=req.dtype,
                scheme=scheme,  # type: ignore[arg-type]
                scale=[req.scale],
                zero_point=[req.zero_point],
            )
            info = inspect_int8_bit_flip(req.raw_int, req.bit_index, spec)
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return info.model_dump(mode="json")

    @app.post("/api/v1/experiments/validate")
    def validate_experiment_config(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            cfg = CampaignConfig.model_validate(payload)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        return {"valid": True, "config": cfg.model_dump(mode="json")}

    @app.get("/api/v1/experiments")
    def list_experiments() -> list[dict[str, Any]]:
        store.sync_from_runs_dir(app.state.runs_dir)
        rows = store.list_experiments()
        return [
            {
                "experiment_id": r.experiment_id,
                "status": r.status,
                "model_id": r.model_id,
                "dataset_name": r.dataset_name,
                "strategy": r.strategy,
                "completed_trials": r.completed_trials,
                "total_trials_planned": r.total_trials_planned,
                "baseline_accuracy": r.baseline_accuracy,
                "mean_degradation": r.mean_degradation,
                "non_finite_trial_count": r.non_finite_trial_count,
            }
            for r in rows
        ]

    @app.get("/api/v1/experiments/{experiment_id}")
    def get_experiment_detail(experiment_id: str) -> dict[str, Any]:
        if "/" in experiment_id or "\\" in experiment_id or ".." in experiment_id:
            raise HTTPException(status_code=400, detail="Invalid experiment_id.")
        store.sync_from_runs_dir(app.state.runs_dir)
        row = store.get_experiment(experiment_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
        run_dir = _ensure_within_dir(Path(row.run_dir), app.state.runs_dir)
        required = ("summary.json", "baseline.json", "model_manifest.json", "dataset_manifest.json")
        try:
            verify_run_manifest(run_dir, required_files=required)
            return {
                "summary": json.loads((run_dir / "summary.json").read_text(encoding="utf-8")),
                "baseline": json.loads((run_dir / "baseline.json").read_text(encoding="utf-8")),
                "model_manifest": json.loads(
                    (run_dir / "model_manifest.json").read_text(encoding="utf-8")
                ),
                "dataset_manifest": json.loads(
                    (run_dir / "dataset_manifest.json").read_text(encoding="utf-8")
                ),
            }
        except RunIntegrityError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (FileNotFoundError, OSError) as exc:
            raise HTTPException(status_code=404, detail="Experiment artifact missing.") from exc
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422, detail="Corrupt experiment JSON.") from exc

    @app.get("/api/v1/experiments/{experiment_id}/passport")
    def get_experiment_passport(experiment_id: str) -> dict[str, Any]:
        if "/" in experiment_id or "\\" in experiment_id or ".." in experiment_id:
            raise HTTPException(status_code=400, detail="Invalid experiment_id.")
        store.sync_from_runs_dir(app.state.runs_dir)
        row = store.get_experiment(experiment_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
        run_dir = _ensure_within_dir(Path(row.run_dir), app.state.runs_dir)
        try:
            passport, _ = build_passport_from_run_dir(run_dir)
        except RunIntegrityError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (FileNotFoundError, OSError) as exc:
            raise HTTPException(status_code=404, detail="Experiment artifact missing.") from exc
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422, detail="Corrupt experiment JSON.") from exc
        return passport.model_dump(mode="json")

    return app
