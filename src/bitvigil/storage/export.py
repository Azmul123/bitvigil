"""Immutable JSON/CSV artifact writers with cross-platform LF SHA-256 manifests."""

from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bitvigil.utils import dump_json_strict


def _rows_to_csv_bytes(rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        serialized: dict[str, Any] = {}
        for key in fieldnames:
            val = row.get(key)
            if isinstance(val, list):
                serialized[key] = ";".join(str(x) for x in val)
            else:
                serialized[key] = "" if val is None else val
        writer.writerow(serialized)
    return buffer.getvalue().encode("utf-8")


class RunIntegrityError(RuntimeError):
    """Raised when a saved run directory's manifest.sha256 is missing, malformed, or mismatched."""


def verify_run_manifest(
    run_dir: Path,
    *,
    required_files: Sequence[str] = (),
) -> dict[str, str]:
    """Verify every artifact listed in `manifest.sha256` without leaking host paths."""
    resolved_dir = run_dir.resolve()
    manifest_path = resolved_dir / "manifest.sha256"
    if not manifest_path.is_file():
        raise RunIntegrityError("Missing required 'manifest.sha256' in run directory.")

    try:
        resolved_manifest = manifest_path.resolve()
        resolved_manifest.relative_to(resolved_dir)
    except ValueError as exc:
        raise RunIntegrityError("Manifest path escapes run directory boundary.") from exc

    try:
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise RunIntegrityError("Unable to read 'manifest.sha256'.") from exc

    verified: dict[str, str] = {}
    for line_no, raw_line in enumerate(lines, start=1):
        if not raw_line.strip():
            continue
        parts = raw_line.split("  ", 1)
        if len(parts) != 2:
            raise RunIntegrityError(f"Malformed entry at line {line_no} in 'manifest.sha256'.")
        expected_hex, filename = parts[0].strip().lower(), parts[1].strip()
        if len(expected_hex) != 64 or any(c not in "0123456789abcdef" for c in expected_hex):
            raise RunIntegrityError(f"Invalid SHA-256 digest at line {line_no} in manifest.")
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ".." in filename
            or Path(filename).is_absolute()
        ):
            raise RunIntegrityError(f"Unsafe filename '{filename}' in 'manifest.sha256'.")

        target = resolved_dir / filename
        try:
            resolved_target = target.resolve()
            resolved_target.relative_to(resolved_dir)
        except ValueError as exc:
            raise RunIntegrityError(f"Manifest entry '{filename}' escapes run directory.") from exc

        if not resolved_target.is_file():
            raise RunIntegrityError(f"Manifest artifact '{filename}' is missing.")

        actual_hex = hashlib.sha256(resolved_target.read_bytes()).hexdigest()
        if actual_hex != expected_hex:
            raise RunIntegrityError(
                f"SHA-256 mismatch for artifact '{filename}' (file may be tampered or corrupted)."
            )
        verified[filename] = actual_hex

    if not verified:
        raise RunIntegrityError("'manifest.sha256' contains no valid artifact entries.")

    missing_required = [name for name in required_files if name not in verified]
    if missing_required:
        raise RunIntegrityError(
            f"Required artifact(s) missing from 'manifest.sha256': {missing_required}."
        )

    return verified


def write_run_bundle(
    output_dir: Path,
    *,
    json_files: Mapping[str, Any],
    csv_files: Mapping[str, tuple[Sequence[str], Sequence[Mapping[str, Any]]]] | None = None,
) -> Path:
    """Write strict RFC 8259 JSON files, CSV tables, and a SHA-256 manifest (LF bytes)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    hash_lines: list[str] = []

    for filename in sorted(json_files.keys()):
        raw = (dump_json_strict(json_files[filename]) + "\n").encode("utf-8")
        (output_dir / filename).write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        hash_lines.append(f"{digest}  {filename}")

    if csv_files:
        for filename in sorted(csv_files.keys()):
            fieldnames, rows = csv_files[filename]
            raw = _rows_to_csv_bytes(rows, fieldnames)
            (output_dir / filename).write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            hash_lines.append(f"{digest}  {filename}")

    (output_dir / "manifest.sha256").write_bytes(("\n".join(hash_lines) + "\n").encode("utf-8"))
    return output_dir
