"""Reliability Passport builder and PDF / JSON / CSV exporter (Blueprint §13).

Includes all 18 required sections, traceable SHA-256 hashes, tested & untested
scope disclosures, and prominent non-certification warnings. No raw model weights
are embedded.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from pydantic import BaseModel, ConfigDict, Field

from bitvigil import __version__
from bitvigil.campaigns import CampaignResult
from bitvigil.gates import NON_CERTIFICATION_WARNING, ReleaseGateReport
from bitvigil.mission import MissionProfile
from bitvigil.mitigation import MitigationResult
from bitvigil.storage import verify_run_manifest
from bitvigil.utils import dump_json_strict


class ReliabilityPassport(BaseModel):
    """Machine-readable Reliability Passport covering all 18 Blueprint §13.2 sections."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # 1. Project & BitVigil version
    schema_version: str = "1.0"
    project_name: str = "BitVigil"
    bitvigil_version: str = __version__
    # 2. Experiment identity
    experiment_id: str
    generated_at_utc: str
    # 3. Model identity, architecture & checksum (no raw weights)
    model_identity: dict[str, Any]
    # 4. Dataset identity & preprocessing
    dataset_identity: dict[str, Any]
    # 5. Hardware & software environment
    environment: dict[str, Any]
    # 6. Baseline results
    baseline_results: dict[str, Any]
    # 7. Fault scenario definitions
    fault_scenarios: dict[str, Any]
    # 8. Fault injection summary
    fault_injection_summary: dict[str, Any]
    # 9. Per-trial outcomes (summary table)
    per_trial_outcomes: list[dict[str, Any]] = Field(default_factory=list)
    # 10. Layer/tensor vulnerability findings
    layer_vulnerability: list[dict[str, Any]] = Field(default_factory=list)
    # 11. Statistical analysis
    statistical_analysis: dict[str, Any]
    # 12. Protection strategy comparison
    mitigation_comparisons: list[dict[str, Any]] = Field(default_factory=list)
    # 13. Resource overhead
    resource_overhead: dict[str, Any]
    # 14. Mission profile
    mission_profile: dict[str, Any] | None = None
    # 15. Release Gate outcome
    release_gate: dict[str, Any] | None = None
    # 16. Reproducibility instructions
    reproducibility_instructions: str
    # 17. Scope limitations (tested & untested)
    tested_scope: list[str] = Field(default_factory=list)
    untested_scope: list[str] = Field(default_factory=list)
    # 18. Warnings & caveats
    warnings: list[str] = Field(default_factory=list)
    non_certification_warning: str = NON_CERTIFICATION_WARNING


def _format_mechanism_scope(fault_mechanism: str, model_id: str) -> str:
    if fault_mechanism == "software_simulated_parameter_fault":
        label = "Software-simulated FP32 parameter faults"
    elif fault_mechanism == "software_simulated_activation_fault":
        label = "Software-simulated activation faults"
    elif fault_mechanism == "software_simulated_int8_parameter_fault":
        label = "Software-simulated INT8 parameter faults"
    else:
        label = f"Software-simulated faults ({fault_mechanism})"
    return f"{label} on '{model_id}'"


def _parse_csv_trial_row(raw: dict[str, str]) -> dict[str, Any]:
    """Convert raw CSV string values into typed Python values matching `build_passport()`."""
    int_fields = {
        "trial_index",
        "seed",
        "num_fault_events",
        "non_finite_param_count",
        "non_finite_prediction_count",
        "non_finite_loss_count",
    }
    float_fields = {
        "baseline_accuracy",
        "faulted_accuracy",
        "accuracy_delta_abs",
        "accuracy_delta_rel",
        "accuracy_retained",
        "baseline_loss",
        "faulted_loss",
        "wall_time_sec",
    }
    parsed: dict[str, Any] = {}
    for key, val in raw.items():
        if val == "" or val is None:
            if key in ("target_tensors", "bit_indices", "bit_fields"):
                parsed[key] = []
            else:
                parsed[key] = None
        elif key == "bit_indices":
            parsed[key] = [int(x) for x in val.split(";") if x != ""]
        elif key in ("target_tensors", "bit_fields"):
            parsed[key] = [x for x in val.split(";") if x != ""]
        elif key == "is_failure":
            parsed[key] = val.strip().lower() in ("true", "1", "yes")
        elif key in int_fields:
            parsed[key] = int(val)
        elif key in float_fields:
            parsed[key] = float(val)
        else:
            parsed[key] = val
    return parsed


def _redact_passport_fields(
    dataset_identity: dict[str, Any],
    environment: dict[str, Any],
    repro_cmd: str,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    ds_copy = dict(dataset_identity)
    env_copy = dict(environment)
    if ds_copy.get("source"):
        ds_copy["source"] = "<REDACTED_PATH>"
    if env_copy.get("python_executable"):
        env_copy["python_executable"] = "<REDACTED_PATH>"
    return ds_copy, env_copy, repro_cmd


def build_passport(
    campaign: CampaignResult,
    *,
    mitigation_results: list[MitigationResult] | None = None,
    mission_profile: MissionProfile | None = None,
    gate_report: ReleaseGateReport | None = None,
    redact_paths: bool = False,
) -> ReliabilityPassport:
    """Build a traceable ReliabilityPassport strictly from a CampaignResult."""
    mm = campaign.model_manifest
    dm = campaign.dataset_manifest
    s = campaign.summary

    model_identity = {
        "model_id": mm.model_id,
        "architecture": mm.architecture,
        "framework": mm.framework,
        "weights_source": mm.weights_source,
        "weights_id": mm.weights_id,
        "num_classes": mm.num_classes,
        "total_parameters": mm.total_parameters,
        "dtypes": mm.dtypes,
        "total_bytes": mm.total_bytes,
        "model_sha256": mm.model_sha256,
        "original_model_unchanged": campaign.original_model_unchanged,
    }
    dataset_identity = {
        "dataset_id": dm.dataset_id,
        "name": dm.name,
        "source": dm.source,
        "split": dm.split,
        "sample_count": dm.sample_count,
        "num_classes_in_subset": dm.num_classes_in_subset,
        "class_mapping": dm.class_mapping,
        "preprocessing": dm.preprocessing,
        "dataset_sha256": dm.dataset_sha256,
        "seed": dm.seed,
        "license_notes": dm.license_notes,
    }
    fault_scenarios = {
        "fault_mechanism": campaign.fault_mechanism,
        "strategy": campaign.config.strategy,
        "values_per_trial": campaign.config.values_per_trial,
        "bits_per_value": campaign.config.bits_per_value,
        "bit_field": campaign.config.bit_field,
        "target_tensors": campaign.config.target_tensors,
        "degradation_threshold": campaign.config.degradation_threshold,
        "seed": campaign.config.seed,
    }
    fault_injection_summary = {
        "status": campaign.status,
        "total_trials_planned": s.total_trials_planned,
        "completed_trials": s.completed_trials,
        "failed_trials": s.failed_trials,
        "cancelled_trials": s.cancelled_trials,
        "total_fault_events": len(campaign.fault_events),
        "sampling_label": s.sampling_label,
        "non_finite_trial_count": s.non_finite_trial_count,
    }
    trial_rows = [
        {
            "trial_id": t.trial_id,
            "status": t.status,
            "target_tensors": t.target_tensors,
            "bit_indices": t.bit_indices,
            "faulted_accuracy": t.faulted_accuracy,
            "accuracy_delta_abs": t.accuracy_delta_abs,
            "non_finite_prediction_count": t.non_finite_prediction_count,
            "is_failure": t.is_failure,
            "wall_time_sec": t.wall_time_sec,
        }
        for t in campaign.trials
    ]
    resource_overhead = {
        "baseline_wall_time_sec": campaign.baseline_metrics.wall_time_sec,
        "baseline_latency_ms_per_sample": campaign.baseline_metrics.mean_latency_ms_per_sample,
        "baseline_throughput_samples_per_sec": (
            campaign.baseline_metrics.throughput_samples_per_sec
        ),
        "total_trial_wall_time_sec": round(sum(t.wall_time_sec for t in campaign.trials), 4),
        "device": campaign.baseline_metrics.device,
    }
    repro_cmd = (
        f"bitvigil campaign run --config <saved_config.yaml> --output-dir <out_dir>  "
        f"(master seed={campaign.config.seed}, model SHA-256={mm.model_sha256[:16]}..., "
        f"dataset SHA-256={dm.dataset_sha256[:16]}...)"
    )
    env_dict = campaign.environment.model_dump(mode="json")
    if redact_paths:
        dataset_identity, env_dict, repro_cmd = _redact_passport_fields(
            dataset_identity, env_dict, repro_cmd
        )

    return ReliabilityPassport(
        experiment_id=campaign.campaign_id,
        generated_at_utc=datetime.now(UTC).isoformat(),
        model_identity=model_identity,
        dataset_identity=dataset_identity,
        environment=env_dict,
        baseline_results=campaign.baseline_metrics.model_dump(mode="json"),
        fault_scenarios=fault_scenarios,
        fault_injection_summary=fault_injection_summary,
        per_trial_outcomes=trial_rows,
        layer_vulnerability=[layer.model_dump(mode="json") for layer in s.layer_summaries],
        statistical_analysis={
            "accuracy_delta_stats": s.accuracy_delta_stats.model_dump(mode="json"),
            "failure_rate": s.failure_rate.model_dump(mode="json"),
            "confidence_level": campaign.config.confidence_level,
            "sampling_label": s.sampling_label,
        },
        mitigation_comparisons=[m.model_dump(mode="json") for m in (mitigation_results or [])],
        resource_overhead=resource_overhead,
        mission_profile=mission_profile.model_dump(mode="json") if mission_profile else None,
        release_gate=gate_report.model_dump(mode="json") if gate_report else None,
        reproducibility_instructions=repro_cmd,
        tested_scope=[
            _format_mechanism_scope(campaign.fault_mechanism, mm.model_id),
            f"Strategy: {campaign.config.strategy} ({s.completed_trials} completed trials)",
            f"Dataset subset: {dm.name} ({dm.sample_count} samples, split='{dm.split}')",
        ],
        untested_scope=[
            "Physical DRAM, SRAM, register, cache, or radiation-induced hardware faults",
            "Untested parameters, bit positions, datasets, and model architectures",
            "Runtime computation errors and non-FP32/quantized deployments (unless separately run)",
            "Clinical, aerospace, automotive, or industrial safety certification",
        ],
        warnings=list(campaign.warnings),
    )


def build_passport_from_run_dir(
    run_dir: Path,
    *,
    mission_profile_path: Path | None = None,
    mitigation_report_path: Path | None = None,
    gate_report_path: Path | None = None,
    verify_integrity: bool = True,
    redact_paths: bool = False,
) -> tuple[ReliabilityPassport, list[dict[str, Any]]]:
    """Load a saved Phase 4 campaign directory and hydrate optional mission/gate/mitigation JSON."""
    required = (
        "config.json",
        "environment.json",
        "model_manifest.json",
        "dataset_manifest.json",
        "baseline.json",
        "summary.json",
        "trials.csv",
    )
    if verify_integrity:
        verify_run_manifest(run_dir, required_files=required)
    for name in required:
        if not (run_dir / name).is_file():
            raise FileNotFoundError(f"Missing required campaign artifact: {name}")

    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    env = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    mm = json.loads((run_dir / "model_manifest.json").read_text(encoding="utf-8"))
    dm = json.loads((run_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    bl = json.loads((run_dir / "baseline.json").read_text(encoding="utf-8"))
    sm_wrap = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    sm = sm_wrap["summary"]

    with (run_dir / "trials.csv").open(encoding="utf-8", newline="") as f:
        csv_rows = [_parse_csv_trial_row(row) for row in csv.DictReader(f)]

    # Hydrate optional MissionProfile, MitigationResult list, and ReleaseGateReport
    mission_data: dict[str, Any] | None = None
    if mission_profile_path is not None:
        raw_mp = json.loads(mission_profile_path.read_text(encoding="utf-8"))
        mission_data = MissionProfile.model_validate(raw_mp).model_dump(mode="json")
    elif (run_dir / "mission_profile.json").is_file():
        raw_mp = json.loads((run_dir / "mission_profile.json").read_text(encoding="utf-8"))
        mission_data = MissionProfile.model_validate(raw_mp).model_dump(mode="json")

    mitigation_data: list[dict[str, Any]] = []
    mit_path = mitigation_report_path or (
        run_dir / "mitigation_results.json"
        if (run_dir / "mitigation_results.json").is_file()
        else None
    )
    if mit_path is not None:
        raw_mit = json.loads(mit_path.read_text(encoding="utf-8"))
        items = raw_mit if isinstance(raw_mit, list) else [raw_mit]
        mitigation_data = [
            MitigationResult.model_validate(m).model_dump(mode="json") for m in items
        ]

    gate_data: dict[str, Any] | None = None
    g_path = gate_report_path or (
        run_dir / "release_gate.json" if (run_dir / "release_gate.json").is_file() else None
    )
    if g_path is not None:
        raw_gate = json.loads(g_path.read_text(encoding="utf-8"))
        gate_data = ReleaseGateReport.model_validate(raw_gate).model_dump(mode="json")

    total_events = sum(int(r.get("num_fault_events") or 0) for r in csv_rows)
    total_wall = round(sum(float(r.get("wall_time_sec") or 0.0) for r in csv_rows), 4)

    ds_identity: dict[str, Any] = {
        "dataset_id": dm["dataset_id"],
        "name": dm["name"],
        "source": dm["source"],
        "split": dm["split"],
        "sample_count": dm["sample_count"],
        "num_classes_in_subset": dm["num_classes_in_subset"],
        "class_mapping": dm["class_mapping"],
        "preprocessing": dm["preprocessing"],
        "dataset_sha256": dm["dataset_sha256"],
        "seed": dm["seed"],
        "license_notes": dm["license_notes"],
    }
    cfg_ref = "<REDACTED_PATH>/config.json" if redact_paths else str(run_dir / "config.json")
    repro_text = (
        f"Run: bitvigil campaign run --config {cfg_ref} "
        f"(model SHA-256={mm['model_sha256'][:16]}..., "
        f"dataset SHA-256={dm['dataset_sha256'][:16]}...)"
    )
    if redact_paths:
        ds_identity, env, repro_text = _redact_passport_fields(ds_identity, env, repro_text)

    passport = ReliabilityPassport(
        experiment_id=sm_wrap["campaign_id"],
        generated_at_utc=datetime.now(UTC).isoformat(),
        model_identity={
            "model_id": mm["model_id"],
            "architecture": mm["architecture"],
            "framework": mm["framework"],
            "weights_source": mm["weights_source"],
            "weights_id": mm["weights_id"],
            "num_classes": mm["num_classes"],
            "total_parameters": mm["total_parameters"],
            "dtypes": mm["dtypes"],
            "total_bytes": mm["total_bytes"],
            "model_sha256": mm["model_sha256"],
            "original_model_unchanged": sm_wrap["original_model_unchanged"],
        },
        dataset_identity=ds_identity,
        environment=env,
        baseline_results=bl,
        fault_scenarios={
            "fault_mechanism": sm_wrap["fault_mechanism"],
            "strategy": cfg["strategy"],
            "values_per_trial": cfg["values_per_trial"],
            "bits_per_value": cfg["bits_per_value"],
            "bit_field": cfg["bit_field"],
            "target_tensors": cfg["target_tensors"],
            "degradation_threshold": cfg["degradation_threshold"],
            "seed": cfg["seed"],
        },
        fault_injection_summary={
            "status": sm_wrap["status"],
            "total_trials_planned": sm["total_trials_planned"],
            "completed_trials": sm["completed_trials"],
            "failed_trials": sm["failed_trials"],
            "cancelled_trials": sm["cancelled_trials"],
            "total_fault_events": total_events,
            "sampling_label": sm["sampling_label"],
            "non_finite_trial_count": sm["non_finite_trial_count"],
        },
        per_trial_outcomes=csv_rows,
        layer_vulnerability=sm.get("layer_summaries", []),
        statistical_analysis={
            "accuracy_delta_stats": sm["accuracy_delta_stats"],
            "failure_rate": sm["failure_rate"],
            "confidence_level": cfg["confidence_level"],
            "sampling_label": sm["sampling_label"],
        },
        mitigation_comparisons=mitigation_data,
        resource_overhead={
            "baseline_wall_time_sec": bl["wall_time_sec"],
            "baseline_latency_ms_per_sample": bl["mean_latency_ms_per_sample"],
            "baseline_throughput_samples_per_sec": bl["throughput_samples_per_sec"],
            "total_trial_wall_time_sec": total_wall,
            "device": bl["device"],
        },
        mission_profile=mission_data,
        release_gate=gate_data,
        reproducibility_instructions=repro_text,
        tested_scope=[
            _format_mechanism_scope(sm_wrap["fault_mechanism"], mm["model_id"]),
            f"Strategy: {cfg['strategy']} ({sm['completed_trials']} completed trials)",
            f"Dataset subset: {dm['name']} ({dm['sample_count']} samples, split='{dm['split']}')",
        ],
        untested_scope=[
            "Physical DRAM, SRAM, register, cache, or radiation-induced hardware faults",
            "Untested parameters, bit positions, datasets, and model architectures",
            "Runtime computation errors and non-FP32/quantized deployments",
            "Clinical, aerospace, automotive, or industrial safety certification",
        ],
        warnings=sm.get("warnings", []),
    )
    return passport, csv_rows


def _render_passport_pdf(passport: ReliabilityPassport, pdf_path: Path) -> None:
    """Render a clean, restrained, honest Reliability Passport PDF via ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"BitVigil Reliability Passport — {passport.experiment_id}",
    )
    styles = getSampleStyleSheet()
    heading = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        spaceBefore=12,
        spaceAfter=4,
        textColor=colors.HexColor("#1f2937"),
    )
    body = styles["BodyText"]
    warn_style = ParagraphStyle(
        "WarnStyle",
        parent=body,
        backColor=colors.HexColor("#fef3c7"),
        borderPadding=6,
        textColor=colors.HexColor("#78350f"),
    )

    def _kv_table(rows: list[tuple[str, str]]) -> Table:
        tbl = Table([[k, v] for k, v in rows], colWidths=[2.2 * inch, 5.0 * inch])
        tbl.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        return tbl

    mi = passport.model_identity
    di = passport.dataset_identity
    bl = passport.baseline_results
    fi = passport.fault_injection_summary
    fr = passport.statistical_analysis["failure_rate"]
    ad = passport.statistical_analysis["accuracy_delta_stats"]

    title_text = xml_escape(f"BitVigil Reliability Passport — {passport.experiment_id}")
    cell_style = ParagraphStyle(
        "TableCell",
        parent=body,
        fontSize=7.8,
        leading=9.5,
        wordWrap="CJK",
    )

    story: list[Any] = [
        Paragraph(title_text, styles["Title"]),
        Paragraph(
            xml_escape(
                f"BitVigil v{passport.bitvigil_version} | Generated: {passport.generated_at_utc}"
            ),
            body,
        ),
        Spacer(1, 8),
        Paragraph(
            f"IMPORTANT NOTICE: {xml_escape(passport.non_certification_warning)}", warn_style
        ),
        Paragraph("1. Model Identity & Integrity", heading),
        _kv_table(
            [
                ("Model ID / Arch", f"{mi['model_id']} ({mi['architecture']})"),
                ("Weights Source", f"{mi['weights_source']} ({mi.get('weights_id') or 'none'})"),
                ("Parameters / Dtypes", f"{mi['total_parameters']:,} | {mi['dtypes']}"),
                ("Model SHA-256", str(mi["model_sha256"])),
                ("Original Unchanged", str(mi["original_model_unchanged"])),
            ]
        ),
        Paragraph("2. Dataset & Preprocessing", heading),
        _kv_table(
            [
                ("Dataset / Split", f"{di['name']} ({di['split']}, {di['sample_count']} samples)"),
                ("Dataset SHA-256", str(di["dataset_sha256"])),
                ("License Notes", str(di["license_notes"])),
                ("Preprocessing", json.dumps(di["preprocessing"])),
            ]
        ),
        Paragraph("3. Baseline & Campaign Summary", heading),
        _kv_table(
            [
                ("Baseline Accuracy", f"{bl['accuracy']} (Top-5: {bl.get('top5_accuracy')})"),
                ("Baseline CE Loss", str(bl.get("mean_cross_entropy_loss"))),
                (
                    "Campaign / Trials",
                    f"{fi['status']} | {fi['completed_trials']}/{fi['total_trials_planned']} "
                    f"(failed={fi['failed_trials']}, cancelled={fi['cancelled_trials']})",
                ),
                ("Sampling Label", str(fi["sampling_label"])),
                (
                    "Mean Δ Accuracy (B-F)",
                    f"{ad['mean']} (median={ad['median']}, max={ad['max']})",
                ),
                ("Failure Rate & Wilson CI", str(fr["note"])),
                ("Non-Finite Trials", str(fi["non_finite_trial_count"])),
            ]
        ),
    ]

    if passport.layer_vulnerability:
        total_layers = len(passport.layer_vulnerability)
        layer_heading = (
            f"4. Layer Vulnerability Summary (Sampled — Top 12 of {total_layers} Shown)"
            if total_layers > 12
            else "4. Layer Vulnerability Summary (Sampled)"
        )
        story.append(Paragraph(xml_escape(layer_heading), heading))
        layer_rows: list[list[Any]] = [["Tensor", "Trials", "Mean Δ", "Failures", "Non-Finite"]]
        for layer in passport.layer_vulnerability[:12]:
            layer_rows.append(
                [
                    Paragraph(xml_escape(str(layer["tensor_name"])), cell_style),
                    str(layer["trial_count"]),
                    str(layer["degradation_stats"]["mean"]),
                    str(layer["failure_count"]),
                    str(layer["non_finite_trial_count"]),
                ]
            )
        ltbl = Table(
            layer_rows, colWidths=[3.1 * inch, 0.7 * inch, 1.0 * inch, 0.9 * inch, 1.0 * inch]
        )
        ltbl.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(ltbl)

    if passport.per_trial_outcomes:
        story.append(Paragraph("5. Per-Trial Outcomes (Up to 25 Shown)", heading))
        trial_rows: list[list[str]] = [
            ["Trial ID", "Tensor(s)", "Bit(s)", "Acc", "Δ Acc", "NF", "Fail"]
        ]
        for tr in passport.per_trial_outcomes[:25]:
            t_name = tr.get("target_tensors", "")
            if isinstance(t_name, list):
                t_name = ";".join(str(x) for x in t_name)
            bits = tr.get("bit_indices", "")
            if isinstance(bits, list):
                bits = ";".join(str(x) for x in bits)
            trial_rows.append(
                [
                    str(tr.get("trial_id", ""))[:22],
                    str(t_name)[:28],
                    str(bits)[:10],
                    str(tr.get("faulted_accuracy", "")),
                    str(tr.get("accuracy_delta_abs", "")),
                    str(tr.get("non_finite_prediction_count", "")),
                    str(tr.get("is_failure", "")),
                ]
            )
        ttbl = Table(
            trial_rows,
            colWidths=[
                1.5 * inch,
                1.95 * inch,
                0.7 * inch,
                0.7 * inch,
                0.75 * inch,
                0.5 * inch,
                0.6 * inch,
            ],
        )
        ttbl.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                    ("PADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(ttbl)

    if passport.mitigation_comparisons:
        story.append(Paragraph("6. Mitigation Strategy Comparisons", heading))
        mit_rows: list[list[str]] = [["Strategy", "U Acc", "P Acc", "Recovery", "Extra Mem (B)"]]
        for m in passport.mitigation_comparisons:
            mit_rows.append(
                [
                    str(m["mitigation_name"]),
                    str(m["unprotected_accuracy"]),
                    str(m["protected_accuracy"]),
                    str(m["recovery_fraction"]),
                    str(m["overhead"]["extra_memory_bytes"]),
                ]
            )
        mtbl = Table(
            mit_rows, colWidths=[2.3 * inch, 0.9 * inch, 0.9 * inch, 1.1 * inch, 1.5 * inch]
        )
        mtbl.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(mtbl)

    if passport.release_gate is not None:
        rg = passport.release_gate
        story.append(Paragraph("7. Mission-Aware Release Gate (Not Certification)", heading))
        story.append(
            _kv_table(
                [
                    ("Profile", f"{rg['profile_name']} ({rg['profile_id']})"),
                    ("Overall Outcome", str(rg["overall_outcome"])),
                    ("Evaluated Scope", str(rg["evaluated_scope"])),
                ]
            )
        )

    story.extend(
        [
            Paragraph("8. Scope & Limitations", heading),
            Paragraph(
                "<b>Tested:</b> " + xml_escape("; ".join(passport.tested_scope)),
                body,
            ),
            Spacer(1, 4),
            Paragraph(
                "<b>Untested / Excluded:</b> " + xml_escape("; ".join(passport.untested_scope)),
                body,
            ),
            Paragraph("9. Reproducibility & Warnings", heading),
            Paragraph(xml_escape(passport.reproducibility_instructions), body),
            Spacer(1, 4),
        ]
    )
    for w in passport.warnings:
        story.append(Paragraph(f"- {xml_escape(w)}", body))

    doc.build(story)


def export_passport(
    passport: ReliabilityPassport,
    output_dir: Path,
    *,
    export_pdf: bool = True,
) -> dict[str, Path]:
    """Export passport.json, optional passport.pdf, and LF-safe passport_manifest.sha256."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    hash_lines: list[str] = []

    json_bytes = (dump_json_strict(passport.model_dump(mode="json")) + "\n").encode("utf-8")
    json_path = output_dir / "passport.json"
    json_path.write_bytes(json_bytes)
    written["json"] = json_path
    hash_lines.append(f"{hashlib.sha256(json_bytes).hexdigest()}  passport.json")

    if export_pdf:
        pdf_path = output_dir / "passport.pdf"
        _render_passport_pdf(passport, pdf_path)
        pdf_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        written["pdf"] = pdf_path
        hash_lines.append(f"{pdf_hash}  passport.pdf")

    manifest_path = output_dir / "passport_manifest.sha256"
    manifest_path.write_bytes(("\n".join(hash_lines) + "\n").encode("utf-8"))
    written["manifest"] = manifest_path
    return written
