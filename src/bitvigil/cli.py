"""Command-line interface for BitVigil."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from bitvigil import __version__

if TYPE_CHECKING:
    from bitvigil.campaigns import CampaignResult


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level BitVigil argument parser."""
    parser = argparse.ArgumentParser(
        prog="bitvigil",
        description="BitVigil — Mission-Aware AI Reliability and Adaptive Fault Tolerance.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"bitvigil {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command")

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Inspect Python, hardware, and dependency status for this environment.",
    )
    doctor_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the diagnostic report as strict RFC 8259 JSON.",
    )

    model_parser = subparsers.add_parser(
        "model",
        help="Inspect supported models and tensor manifests.",
    )
    model_sub = model_parser.add_subparsers(dest="model_command")
    inspect_parser = model_sub.add_parser(
        "inspect",
        help="Inspect model architecture metadata, parameter counts, and tensor SHA-256 manifest.",
    )
    inspect_parser.add_argument(
        "--model",
        default="mobilenet_v3_small",
        help="Registered model architecture (default: mobilenet_v3_small).",
    )
    inspect_parser.add_argument(
        "--weights-source",
        choices=("none", "local", "torchvision"),
        default="none",
        help="Weights source: none (no download), local (.safetensors/.pt/.pth), or torchvision.",
    )
    inspect_parser.add_argument(
        "--weights-path",
        type=Path,
        default=None,
        help="Path to local state_dict file when --weights-source=local.",
    )
    inspect_parser.add_argument(
        "--spec-only",
        action="store_true",
        help="Show registered pretrained model metadata without instantiating weights.",
    )
    inspect_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit output as strict RFC 8259 JSON.",
    )

    baseline_parser = subparsers.add_parser(
        "baseline",
        help="Run reproducible clean baseline evaluations (no fault injection).",
    )
    baseline_sub = baseline_parser.add_subparsers(dest="baseline_command")
    run_parser = baseline_sub.add_parser(
        "run",
        help="Execute a validated baseline evaluation from a YAML configuration file.",
    )
    run_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to a YAML file matching BaselineConfig.",
    )
    run_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write baseline JSON artifacts and manifest.sha256.",
    )
    run_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the complete result as strict RFC 8259 JSON.",
    )

    fault_parser = subparsers.add_parser(
        "fault",
        help="Inspect IEEE 754 FP32 bit flips and run single isolated fault trials.",
    )
    fault_sub = fault_parser.add_subparsers(dest="fault_command")

    fp32_parser = fault_sub.add_parser(
        "inspect-fp32",
        help="Inspect the exact IEEE 754 binary32 effect of flipping one bit.",
    )
    fp32_parser.add_argument("--value", type=float, required=True, help="FP32 numeric value.")
    fp32_parser.add_argument("--bit", type=int, required=True, help="Bit index in [0, 31].")
    fp32_parser.add_argument("--json", action="store_true", help="Emit strict RFC 8259 JSON.")

    int8_parser = fault_sub.add_parser(
        "inspect-int8",
        help="Inspect an INT8/UINT8 bit flip with explicit quantization metadata.",
    )
    int8_parser.add_argument("--raw-int", type=int, required=True, help="Raw quantized integer.")
    int8_parser.add_argument("--bit", type=int, required=True, help="Bit index in [0, 7].")
    int8_parser.add_argument(
        "--dtype", choices=("int8", "uint8"), default="int8", help="Storage signedness."
    )
    int8_parser.add_argument("--scale", type=float, required=True, help="Positive scale (> 0).")
    int8_parser.add_argument("--zero-point", type=int, default=0, help="Quantization zero point.")
    int8_parser.add_argument("--json", action="store_true", help="Emit strict RFC 8259 JSON.")

    fault_run_parser = fault_sub.add_parser(
        "run",
        help="Run a single deterministic or seeded FP32 fault trial from YAML.",
    )
    fault_run_parser.add_argument(
        "--config", type=Path, required=True, help="FaultTrialConfig YAML."
    )
    fault_run_parser.add_argument(
        "--output-dir", type=Path, default=None, help="Artifact directory."
    )
    fault_run_parser.add_argument("--json", action="store_true", help="Emit strict RFC 8259 JSON.")

    replay_parser = fault_sub.add_parser(
        "replay",
        help="Replay a saved fault_plan.json against a checksum-verified model.",
    )
    replay_parser.add_argument("--plan", type=Path, required=True, help="Saved fault_plan.json.")
    replay_parser.add_argument(
        "--baseline-config", type=Path, required=True, help="BaselineConfig YAML."
    )
    replay_parser.add_argument("--trial-id", default="replay-0", help="Trial identifier.")
    replay_parser.add_argument("--output-dir", type=Path, default=None, help="Artifact directory.")
    replay_parser.add_argument("--json", action="store_true", help="Emit strict RFC 8259 JSON.")

    campaign_parser = subparsers.add_parser(
        "campaign",
        help="Run, list, and inspect repeated FP32 fault campaigns.",
    )
    campaign_sub = campaign_parser.add_subparsers(dest="campaign_command")

    camp_run_parser = campaign_sub.add_parser(
        "run",
        help="Execute a reproducible multi-trial campaign from YAML.",
    )
    camp_run_parser.add_argument("--config", type=Path, required=True, help="CampaignConfig YAML.")
    camp_run_parser.add_argument(
        "--output-dir", type=Path, default=None, help="Directory for JSON/CSV artifacts."
    )
    camp_run_parser.add_argument("--json", action="store_true", help="Emit strict RFC 8259 JSON.")

    camp_list_parser = campaign_sub.add_parser(
        "list",
        help="List saved campaign runs under a runs directory.",
    )
    camp_list_parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path(".bitvigil/runs"),
        help="Directory containing saved runs.",
    )

    camp_show_parser = campaign_sub.add_parser(
        "show",
        help="Display summary.json for a completed or partial campaign run.",
    )
    camp_show_parser.add_argument("--run-dir", type=Path, required=True, help="Campaign run path.")
    camp_show_parser.add_argument("--json", action="store_true", help="Emit strict RFC 8259 JSON.")

    camp_cmp_parser = campaign_sub.add_parser(
        "compare",
        help="Compare two saved campaign runs for reliability regression.",
    )
    camp_cmp_parser.add_argument("--baseline-run", type=Path, required=True, help="Run A path.")
    camp_cmp_parser.add_argument("--candidate-run", type=Path, required=True, help="Run B path.")
    camp_cmp_parser.add_argument("--json", action="store_true", help="Emit strict RFC 8259 JSON.")

    report_parser = subparsers.add_parser(
        "report",
        help="Export traceable Reliability Passports from saved campaign runs.",
    )
    report_sub = report_parser.add_subparsers(dest="report_command")
    export_parser = report_sub.add_parser(
        "export",
        help="Generate passport.json, passport.pdf, and SHA-256 manifest.",
    )
    export_parser.add_argument("--run-dir", type=Path, required=True, help="Campaign run path.")
    export_parser.add_argument("--output-dir", type=Path, required=True, help="Output directory.")
    export_parser.add_argument(
        "--mission-profile",
        type=Path,
        default=None,
        help="Optional MissionProfile JSON file to hydrate into the Passport.",
    )
    export_parser.add_argument(
        "--mitigation-report",
        type=Path,
        default=None,
        help="Optional MitigationResult JSON file (single object or list).",
    )
    export_parser.add_argument(
        "--gate-report",
        type=Path,
        default=None,
        help="Optional ReleaseGateReport JSON file to hydrate into the Passport.",
    )
    export_parser.add_argument(
        "--format",
        choices=("all", "json", "pdf"),
        default="all",
        help="Export formats (default: all).",
    )
    export_parser.add_argument(
        "--redact-paths",
        action="store_true",
        help="Redact local filesystem paths in exported Passport metadata.",
    )

    api_parser = subparsers.add_parser(
        "api",
        help="Run the local-first FastAPI backend for BitVigil Studio.",
    )
    api_sub = api_parser.add_subparsers(dest="api_command")
    serve_parser = api_sub.add_parser("serve", help="Start the local API server on localhost.")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    serve_parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    serve_parser.add_argument(
        "--runs-dir", type=Path, default=Path(".bitvigil/runs"), help="Saved runs directory."
    )
    serve_parser.add_argument(
        "--db-path", type=Path, default=Path(".bitvigil/bitvigil.db"), help="SQLite metadata DB."
    )

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="List and run versioned BitVigil Bench recipes.",
    )
    bench_sub = bench_parser.add_subparsers(dest="bench_command")
    bench_list = bench_sub.add_parser("list", help="List available benchmark recipes.")
    bench_list.add_argument(
        "--recipes-dir",
        type=Path,
        default=Path("benchmarks/recipes"),
        help="Directory containing recipe YAML files.",
    )
    bench_run = bench_sub.add_parser("run", help="Run a benchmark recipe by ID or YAML path.")
    bench_run.add_argument("--recipe", required=True, help="Recipe ID or YAML file path.")
    bench_run.add_argument(
        "--recipes-dir",
        type=Path,
        default=Path("benchmarks/recipes"),
        help="Directory containing recipe YAML files.",
    )
    bench_run.add_argument("--output-dir", type=Path, default=None, help="Artifact directory.")
    bench_run.add_argument("--json", action="store_true", help="Emit strict RFC 8259 JSON.")

    bench_val = bench_sub.add_parser(
        "validate-pair",
        help="Validate whether two benchmark runs are comparable side by side.",
    )
    bench_val.add_argument("--run-a", type=Path, required=True, help="First benchmark run path.")
    bench_val.add_argument("--run-b", type=Path, required=True, help="Second benchmark run path.")
    bench_val.add_argument("--json", action="store_true", help="Emit strict RFC 8259 JSON.")

    plugin_parser = subparsers.add_parser(
        "plugin",
        help="Inspect opt-in plugin entry points without executing plugin code.",
    )
    plugin_sub = plugin_parser.add_subparsers(dest="plugin_command")
    plugin_list = plugin_sub.add_parser(
        "list",
        help="List discovered plugin entry points (metadata only; none loaded).",
    )
    plugin_list.add_argument("--json", action="store_true", help="Emit strict RFC 8259 JSON.")
    return parser


def _handle_model_inspect(args: argparse.Namespace) -> int:
    from bitvigil.models import get_pretrained_model_spec
    from bitvigil.utils import dump_json_strict

    if args.spec_only:
        spec = get_pretrained_model_spec(args.model)
        if args.json:
            print(dump_json_strict(spec.model_dump(mode="json")))
        else:
            print(f"Model Spec: {spec.name}")
            print(f"  Weights ID:       {spec.weights_id}")
            print(f"  Num classes:      {spec.num_classes}")
            print(f"  Input size:       {spec.input_size}")
            print(f"  Resize / Crop:    {spec.resize_size} / {spec.crop_size}")
            print(f"  Approx size:      {spec.approx_weights_mb} MB")
            print(f"  Download URL:     {spec.weights_url}")
            print(f"  License notes:    {spec.license_notes}")
        return 0

    from bitvigil.adapters import PyTorchCNNAdapter

    weights_source: Literal["none", "local", "torchvision"] = args.weights_source
    adapter = PyTorchCNNAdapter(
        model_name=args.model,
        weights_source=weights_source,
        weights_path=args.weights_path,
        device="cpu",
    )
    manifest = adapter.inspect_model()
    if args.json:
        print(dump_json_strict(manifest.model_dump(mode="json")))
    else:
        print(f"Model Manifest: {manifest.model_id} ({manifest.architecture})")
        print(f"  Weights source:   {manifest.weights_source}")
        print(f"  Weights ID:       {manifest.weights_id or 'none'}")
        print(f"  Device:           {manifest.device}")
        print(f"  Num classes:      {manifest.num_classes}")
        print(f"  Parameters:       {manifest.total_parameters:,}")
        print(f"  Tensors:          {len(manifest.tensors)}")
        print(f"  Dtypes:           {', '.join(manifest.dtypes)}")
        print(f"  Total bytes:      {manifest.total_bytes:,}")
        print(f"  Model SHA-256:    {manifest.model_sha256}")
    return 0


def _handle_baseline_run(args: argparse.Namespace) -> int:
    from bitvigil.baseline import run_baseline
    from bitvigil.config import BaselineConfig
    from bitvigil.utils import dump_json_strict, load_yaml_safe

    raw_cfg = load_yaml_safe(args.config)
    config = BaselineConfig.model_validate(raw_cfg)
    result = run_baseline(config, output_dir=args.output_dir)
    if args.json:
        print(dump_json_strict(result.model_dump(mode="json")))
    else:
        print(f"Baseline Evaluation: {result.config.experiment_name}")
        print(f"  Model:            {result.model_manifest.model_id}")
        print(f"  Model SHA-256:    {result.model_manifest.model_sha256}")
        print(f"  Unchanged:        {result.original_model_unchanged}")
        print(
            f"  Dataset:          {result.dataset_manifest.name} "
            f"({result.metrics.num_samples} samples)"
        )
        print(f"  Accuracy:         {result.metrics.accuracy:.4f}")
        if result.metrics.top5_accuracy is not None:
            print(f"  Top-5 accuracy:   {result.metrics.top5_accuracy:.4f}")
        if result.metrics.mean_cross_entropy_loss is not None:
            print(f"  Cross-entropy:    {result.metrics.mean_cross_entropy_loss:.4f}")
        print(f"  Non-finite loss:  {result.metrics.non_finite_loss_count}")
        print(f"  Non-finite preds: {result.metrics.non_finite_prediction_count}")
        print(f"  Latency/sample:   {result.metrics.mean_latency_ms_per_sample:.2f} ms")
        if result.warnings:
            print("  Warnings:")
            for warning in result.warnings:
                print(f"    - {warning}")
        if args.output_dir is not None:
            print(f"  Artifacts saved:  {args.output_dir}")
    return 0


def _handle_fault_inspect_fp32(args: argparse.Namespace) -> int:
    from bitvigil.faults.fp32 import inspect_fp32_bit_flip
    from bitvigil.utils import dump_json_strict

    info = inspect_fp32_bit_flip(args.value, args.bit)
    if args.json:
        print(dump_json_strict(info.model_dump(mode="json")))
    else:
        print(f"IEEE 754 binary32 Bit Flip (bit {info.bit_index}, {info.bit_field})")
        print(f"  Bit change:   {info.bit_before} -> {info.bit_after}")
        print(f"  Hex bits:     {info.before_hex} -> {info.after_hex}")
        print(f"  Class:        {info.before_class} -> {info.after_class}")
        print(f"  Value:        {info.before_value} -> {info.after_value}")
    return 0


def _handle_fault_inspect_int8(args: argparse.Namespace) -> int:
    from bitvigil.faults import INT8QuantizationSpec, inspect_int8_bit_flip
    from bitvigil.utils import dump_json_strict

    scheme: Literal["per_tensor_symmetric", "per_tensor_asymmetric"]
    expected_sym_zp = 0 if args.dtype == "int8" else 128
    scheme = (
        "per_tensor_symmetric" if args.zero_point == expected_sym_zp else "per_tensor_asymmetric"
    )
    spec = INT8QuantizationSpec(
        dtype=args.dtype,
        scheme=scheme,
        scale=[args.scale],
        zero_point=[args.zero_point],
    )
    info = inspect_int8_bit_flip(args.raw_int, args.bit, spec)
    if args.json:
        print(dump_json_strict(info.model_dump(mode="json")))
    else:
        print(f"INT8 Bit Flip ({info.dtype}, {info.scheme}, bit {info.bit_indices})")
        print(f"  Raw int:      {info.before_raw_int} -> {info.after_raw_int}")
        print(f"  Hex byte:     {info.before_hex} -> {info.after_hex}")
        print(f"  Dequantized:  {info.before_dequantized:.6g} -> {info.after_dequantized:.6g}")
        print(f"  Delta (FP32): {info.dequantized_delta:+.6g}")
    return 0


def _print_fault_trial_summary(result: object, output_dir: Path | None) -> None:
    from bitvigil.faults import FaultTrialResult

    assert isinstance(result, FaultTrialResult)
    print(f"Fault Trial: {result.trial_id} ({result.fault_plan.fault_kind})")
    print(f"  Mechanism:        {result.fault_mechanism}")
    print(f"  Sampling:         {result.fault_plan.sampling_label}")
    print(f"  Model SHA-256:    {result.model_manifest.model_sha256}")
    print(f"  Original intact:  {result.original_model_unchanged}")
    print(f"  Fault events:     {len(result.fault_events)}")
    print(f"  Baseline acc:     {result.comparison.baseline_accuracy:.4f}")
    print(f"  Faulted acc:      {result.comparison.faulted_accuracy:.4f}")
    print(f"  Delta acc (B-F):  {result.comparison.accuracy_delta_abs:+.4f}")
    print(f"  Non-finite preds: {result.comparison.faulted_non_finite_predictions}")
    print(f"  Non-finite loss:  {result.comparison.faulted_non_finite_loss}")
    if result.warnings:
        print("  Warnings:")
        for warning in result.warnings:
            print(f"    - {warning}")
    if output_dir is not None:
        print(f"  Artifacts saved:  {output_dir}")


def _handle_fault_run(args: argparse.Namespace) -> int:
    from bitvigil.config import FaultTrialConfig
    from bitvigil.faults import run_fault_trial
    from bitvigil.utils import dump_json_strict, load_yaml_safe

    raw_cfg = load_yaml_safe(args.config)
    config = FaultTrialConfig.model_validate(raw_cfg)
    result = run_fault_trial(config, output_dir=args.output_dir)
    if args.json:
        print(dump_json_strict(result.model_dump(mode="json")))
    else:
        _print_fault_trial_summary(result, args.output_dir)
    return 0


def _handle_fault_replay(args: argparse.Namespace) -> int:
    from bitvigil.config import BaselineConfig
    from bitvigil.faults import replay_fault_plan
    from bitvigil.utils import dump_json_strict, load_yaml_safe

    raw_base = load_yaml_safe(args.baseline_config)
    base_cfg = BaselineConfig.model_validate(raw_base)
    result = replay_fault_plan(
        args.plan,
        base_cfg,
        trial_id=args.trial_id,
        output_dir=args.output_dir,
    )
    if args.json:
        print(dump_json_strict(result.model_dump(mode="json")))
    else:
        _print_fault_trial_summary(result, args.output_dir)
    return 0


def _print_campaign_summary(result: CampaignResult, output_dir: Path | None) -> None:
    s = result.summary
    print(f"Campaign: {result.campaign_id} [{result.status}] ({result.config.strategy})")
    print(
        f"  Model:            {result.model_manifest.model_id} "
        f"(intact={result.original_model_unchanged})"
    )
    print(f"  Model SHA-256:    {result.model_manifest.model_sha256}")
    print(
        f"  Dataset:          {result.dataset_manifest.name} "
        f"({result.dataset_manifest.sample_count} samples)"
    )
    print(
        f"  Trials:           {s.completed_trials}/{s.total_trials_planned} completed "
        f"(failed={s.failed_trials}, cancelled={s.cancelled_trials})"
    )
    print(f"  Sampling:         {s.sampling_label}")
    print(f"  Baseline acc:     {result.baseline_metrics.accuracy:.4f}")
    if s.accuracy_delta_stats.mean is not None:
        print(
            f"  Mean Δ acc (B-F): {s.accuracy_delta_stats.mean:+.4f} "
            f"(median={s.accuracy_delta_stats.median:+.4f}, max={s.accuracy_delta_stats.max:+.4f})"
        )
    print(f"  Failure rate:     {s.failure_rate.note}")
    print(f"  Non-finite trials:{s.non_finite_trial_count}")
    if s.layer_summaries:
        print("  Layer vulnerability (top observed mean Δ acc):")
        for layer in s.layer_summaries[:10]:
            print(
                f"    - {layer.tensor_name}: n={layer.trial_count}, "
                f"mean_d={layer.degradation_stats.mean:+.4f}, "
                f"fails={layer.failure_count}, nf={layer.non_finite_trial_count}"
            )
    if result.warnings:
        print("  Warnings:")
        for w in result.warnings:
            print(f"    - {w}")
    if output_dir is not None:
        print(f"  Artifacts saved:  {output_dir}")


def _handle_campaign_run(args: argparse.Namespace) -> int:
    from bitvigil.campaigns import run_campaign
    from bitvigil.config import CampaignConfig
    from bitvigil.utils import dump_json_strict, load_yaml_safe

    raw_cfg = load_yaml_safe(args.config)
    config = CampaignConfig.model_validate(raw_cfg)
    result = run_campaign(config, output_dir=args.output_dir)
    if args.json:
        print(dump_json_strict(result.model_dump(mode="json")))
    else:
        _print_campaign_summary(result, args.output_dir)
    return 0


def _handle_campaign_list(args: argparse.Namespace) -> int:
    runs_dir: Path = args.runs_dir
    if not runs_dir.is_dir():
        print(f"No runs directory found at {runs_dir}")
        return 0
    found = sorted(p for p in runs_dir.rglob("summary.json") if p.is_file())
    if not found:
        print(f"No campaign summaries found under {runs_dir}")
        return 0
    for summary_file in found:
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        cid = data.get("campaign_id", summary_file.parent.name)
        status = data.get("status", "unknown")
        trials = data.get("summary", {}).get("completed_trials", "?")
        print(f"  {cid:<40} [{status}] trials={trials}  ({summary_file.parent})")
    return 0


def _handle_campaign_show(args: argparse.Namespace) -> int:
    from bitvigil.utils import dump_json_strict

    summary_file: Path = args.run_dir / "summary.json"
    if not summary_file.is_file():
        raise FileNotFoundError(f"Campaign summary not found: {summary_file}")
    data = json.loads(summary_file.read_text(encoding="utf-8"))
    if args.json:
        print(dump_json_strict(data))
    else:
        s = data["summary"]
        print(f"Campaign: {data['campaign_id']} [{data['status']}]")
        print(f"  Sampling:         {s['sampling_label']}")
        print(f"  Completed trials: {s['completed_trials']}/{s['total_trials_planned']}")
        print(f"  Failure rate:     {s['failure_rate']['note']}")
        print(f"  Original intact:  {data['original_model_unchanged']}")
    return 0


def _handle_campaign_compare(args: argparse.Namespace) -> int:
    from bitvigil.analysis import compare_campaign_runs
    from bitvigil.utils import dump_json_strict

    report = compare_campaign_runs(args.baseline_run, args.candidate_run)
    if args.json:
        print(dump_json_strict(report.model_dump(mode="json")))
    else:
        print(
            f"Campaign Comparison: {report.baseline_campaign_id} vs "
            f"{report.candidate_campaign_id} [{report.verdict}]"
        )
        print(f"  Kind:       {report.comparison_kind}")
        print(f"  Comparable: {report.comparable}")
        for reason in report.reasons:
            print(f"  - {reason}")
        for warning in report.warnings:
            print(f"  [warn] {warning}")
    return 0 if report.comparable else 2


def _handle_report_export(args: argparse.Namespace) -> int:
    from bitvigil.reports import build_passport_from_run_dir, export_passport

    passport, _ = build_passport_from_run_dir(
        args.run_dir,
        mission_profile_path=args.mission_profile,
        mitigation_report_path=args.mitigation_report,
        gate_report_path=args.gate_report,
        redact_paths=args.redact_paths,
    )
    include_pdf = args.format in ("all", "pdf")
    try:
        written = export_passport(passport, args.output_dir, export_pdf=include_pdf)
    except ImportError as exc:
        print(
            "Missing optional PDF dependency. Install with: pip install 'bitvigil[passport]'",
            file=sys.stderr,
        )
        print(f"Details: {exc}", file=sys.stderr)
        return 1
    print(f"Reliability Passport exported for '{passport.experiment_id}':")
    for kind, path in sorted(written.items()):
        print(f"  [{kind}] {path}")
    return 0


def _handle_benchmark_list(args: argparse.Namespace) -> int:
    from bitvigil.bench import discover_recipes

    recipes = discover_recipes(args.recipes_dir)
    if not recipes:
        print(f"No benchmark recipes found under {args.recipes_dir}")
        return 0
    for path, recipe in recipes:
        print(f"  {recipe.recipe_id:<42} [{recipe.hardware_tier}]  ({path})")
        print(f"    {recipe.title}")
    return 0


def _handle_benchmark_run(args: argparse.Namespace) -> int:
    from bitvigil.bench import run_recipe
    from bitvigil.utils import dump_json_strict

    recipe, result = run_recipe(
        args.recipe,
        recipes_dir=args.recipes_dir,
        output_dir=args.output_dir,
    )
    if args.json:
        print(
            dump_json_strict(
                {
                    "recipe_id": recipe.recipe_id,
                    "result": result.model_dump(mode="json"),
                }
            )
        )
    else:
        print(f"Benchmark Recipe: {recipe.recipe_id} — {recipe.title}")
        _print_campaign_summary(result, args.output_dir)
    return 0


def _handle_benchmark_validate_pair(args: argparse.Namespace) -> int:
    from bitvigil.bench import validate_benchmark_pair
    from bitvigil.utils import dump_json_strict

    report = validate_benchmark_pair(args.run_a, args.run_b)
    if args.json:
        print(dump_json_strict(report.model_dump(mode="json")))
    else:
        status = "COMPARABLE" if report.comparable else "NOT COMPARABLE"
        print(f"Benchmark Pair: {report.run_a_id} vs {report.run_b_id} [{status}]")
        for item in report.blocking_mismatches:
            print(f"  [blocking] {item}")
        for warning in report.warnings:
            print(f"  [warn] {warning}")
    return 0 if report.comparable else 2


def _handle_plugin_list(args: argparse.Namespace) -> int:
    from bitvigil.plugins import PluginRegistry

    discovered = PluginRegistry().discover_plugins()
    if args.json:
        print(json.dumps([d.model_dump(mode="json") for d in discovered], indent=2, sort_keys=True))
    elif not discovered:
        print("No external BitVigil plugins discovered (metadata-only scan).")
    else:
        for d in discovered:
            print(f"  {d.name:<30} [{d.kind}] {d.group} -> {d.value} (loaded=False)")
    return 0


def _handle_api_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from bitvigil.api import create_app
        from bitvigil.api.app import is_loopback_host
    except ImportError as exc:
        print(
            "Missing optional API dependencies. Install with: pip install 'bitvigil[api]'",
            file=sys.stderr,
        )
        print(f"Details: {exc}", file=sys.stderr)
        return 1

    if not is_loopback_host(args.host):
        print(
            f"WARNING: Binding BitVigil API to non-loopback address '{args.host}'. "
            "This API has NO authentication, NO rate limiting, and may expose local "
            "experiment metadata and paths over the network. Prefer --host 127.0.0.1.",
            file=sys.stderr,
        )

    app = create_app(runs_dir=args.runs_dir, db_path=args.db_path)
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        app.state.store.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        from bitvigil.provenance import capture_environment, format_environment_report

        report = capture_environment()
        if args.json:
            print(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
        else:
            print(format_environment_report(report))
        return 0 if report.is_healthy else 1

    if args.command == "model" and args.model_command == "inspect":
        return _handle_model_inspect(args)

    if args.command == "baseline" and args.baseline_command == "run":
        return _handle_baseline_run(args)

    if args.command == "fault":
        if args.fault_command == "inspect-fp32":
            return _handle_fault_inspect_fp32(args)
        if args.fault_command == "inspect-int8":
            return _handle_fault_inspect_int8(args)
        if args.fault_command == "run":
            return _handle_fault_run(args)
        if args.fault_command == "replay":
            return _handle_fault_replay(args)

    if args.command == "campaign":
        if args.campaign_command == "run":
            return _handle_campaign_run(args)
        if args.campaign_command == "list":
            return _handle_campaign_list(args)
        if args.campaign_command == "show":
            return _handle_campaign_show(args)
        if args.campaign_command == "compare":
            return _handle_campaign_compare(args)

    if args.command == "report" and args.report_command == "export":
        return _handle_report_export(args)

    if args.command == "api" and args.api_command == "serve":
        return _handle_api_serve(args)

    if args.command == "benchmark":
        if args.bench_command == "list":
            return _handle_benchmark_list(args)
        if args.bench_command == "run":
            return _handle_benchmark_run(args)
        if args.bench_command == "validate-pair":
            return _handle_benchmark_validate_pair(args)

    if args.command == "plugin" and args.plugin_command == "list":
        return _handle_plugin_list(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
