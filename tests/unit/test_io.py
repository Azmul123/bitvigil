"""Unit tests for safe YAML loading and strict JSON serialization."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from bitvigil.utils import dump_json_strict, load_yaml_safe


@pytest.mark.unit
def test_load_yaml_safe_parses_mapping(tmp_path: Path) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text("schema_version: '1.0'\nmodel: mobilenet_v3_small\n", encoding="utf-8")
    loaded = load_yaml_safe(cfg)
    assert loaded == {"schema_version": "1.0", "model": "mobilenet_v3_small"}


@pytest.mark.unit
def test_load_yaml_safe_rejects_unsafe_python_tag(tmp_path: Path) -> None:
    cfg = tmp_path / "unsafe.yaml"
    cfg.write_text("payload: !!python/object/apply:os.system ['echo pwned']\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to safely parse YAML"):
        load_yaml_safe(cfg)


@pytest.mark.unit
def test_load_yaml_safe_rejects_non_mapping(tmp_path: Path) -> None:
    cfg = tmp_path / "list.yaml"
    cfg.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected a top-level mapping"):
        load_yaml_safe(cfg)


@pytest.mark.unit
def test_load_yaml_safe_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_yaml_safe(tmp_path / "does_not_exist.yaml")


@pytest.mark.unit
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_dump_json_strict_rejects_non_finite_floats(bad_value: float) -> None:
    with pytest.raises(ValueError):
        dump_json_strict({"value": bad_value})


@pytest.mark.unit
def test_dump_json_strict_formats_sorted_valid_json() -> None:
    rendered = dump_json_strict({"b": 2, "a": 1})
    assert rendered == '{\n  "a": 1,\n  "b": 2\n}'
