"""Safe YAML parsing and strict RFC 8259 JSON serialization helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

DEFAULT_MAX_YAML_BYTES = 1_048_576  # 1 MiB safety limit for config YAML files


def load_yaml_safe(path: Path, *, max_bytes: int = DEFAULT_MAX_YAML_BYTES) -> dict[str, Any]:
    """Load a YAML mapping using yaml.safe_load with a bounded file-size guard.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the file exceeds `max_bytes`, cannot be parsed safely, or
            does not contain a top-level mapping.
    """
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive.")
    if not path.is_file():
        raise FileNotFoundError(f"YAML file not found: {path}")

    size_bytes = path.stat().st_size
    if size_bytes > max_bytes:
        raise ValueError(
            f"YAML file '{path.name}' ({size_bytes} bytes) exceeds size limit ({max_bytes} bytes)."
        )

    raw_text = path.read_text(encoding="utf-8")
    try:
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to safely parse YAML file '{path}': {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(
            f"Expected a top-level mapping in YAML file '{path}', got {type(parsed).__name__}."
        )
    return parsed


def dump_json_strict(data: Any, *, indent: int = 2) -> str:
    """Serialize data as strict RFC 8259 JSON with allow_nan=False.

    Non-finite float values (NaN, Infinity, -Infinity) must be encoded explicitly
    as tagged fields rather than emitted as invalid JSON tokens.
    """
    return json.dumps(data, indent=indent, sort_keys=True, allow_nan=False)
