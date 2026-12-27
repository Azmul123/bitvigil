"""Isolated unit tests for WP-12.2 opt-in PluginRegistry (no third-party plugins installed)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, ClassVar

import pytest

from bitvigil.cli import main
from bitvigil.plugins import (
    PLUGIN_API_VERSION,
    PluginManifest,
    PluginRegistry,
    check_api_compatible,
)


@dataclass
class _FakeEntryPoint:
    name: str
    group: str
    value: str
    factory: Any
    loaded_flag: list[bool]

    def load(self) -> Any:
        self.loaded_flag.append(True)
        return self.factory


class _ValidMetricPlugin:
    manifest = PluginManifest(
        name="margin_metric",
        version="0.1.0",
        api_version=PLUGIN_API_VERSION,
        kind="metric",
        description="Top-1 minus top-2 logit gap.",
    )

    def compute(self, logits: list[float]) -> float:
        ordered = sorted(logits, reverse=True)
        return ordered[0] - ordered[1] if len(ordered) >= 2 else 0.0


class _IncompatibleMetricPlugin:
    manifest = PluginManifest(
        name="future_metric",
        version="0.1.0",
        api_version="2.0",
        kind="metric",
    )

    def compute(self, logits: list[float]) -> float:
        return 0.0


class _MalformedManifestPlugin:
    manifest: ClassVar[dict[str, Any]] = {"wrong_field": 123}

    def compute(self) -> float:
        return 0.0


class _MissingMethodPlugin:
    manifest = PluginManifest(
        name="incomplete_metric",
        version="0.1.0",
        api_version="1.2",
        kind="metric",
    )


class _CrashingRuntimePlugin:
    manifest = PluginManifest(
        name="boom_metric",
        version="0.1.0",
        api_version="1.0",
        kind="metric",
    )

    def compute(self) -> float:
        raise RuntimeError("boom at runtime")


@pytest.mark.unit
def test_discovery_never_executes_and_allow_list_enforced() -> None:
    calls_a: list[bool] = []
    calls_b: list[bool] = []
    eps = [
        _FakeEntryPoint("margin_metric", "bitvigil.metrics", "pkg:A", _ValidMetricPlugin, calls_a),
        _FakeEntryPoint("untrusted_x", "bitvigil.metrics", "pkg:B", _ValidMetricPlugin, calls_b),
    ]
    registry = PluginRegistry(entry_point_provider=lambda: eps)

    discovered = registry.discover_plugins(allow_list=["margin_metric"])
    assert len(discovered) == 2
    assert calls_a == [] and calls_b == []  # discovery MUST NOT import/execute!

    results = registry.load_allowed_plugins(allow_list=["margin_metric"])
    by_name = {r.name: r for r in results}
    assert by_name["margin_metric"].status == "loaded"
    assert calls_a == [True]
    assert by_name["untrusted_x"].status == "skipped_untrusted"
    assert calls_b == []

    ok, val, err = registry.invoke_plugin_safely("margin_metric", "compute", [3.0, 1.0, 0.5])
    assert ok is True and val == 2.0 and err is None


@pytest.mark.unit
def test_compatibility_invalid_init_runtime_duplicate_and_missing() -> None:
    assert check_api_compatible("1.0") is True
    assert check_api_compatible("1.9") is True
    assert check_api_compatible("2.0") is False
    assert check_api_compatible("0.9") is False

    def _init_fail() -> Any:
        raise ValueError("init exploded")

    eps = [
        _FakeEntryPoint("margin_metric", "bitvigil.metrics", "p:1", _ValidMetricPlugin, []),
        _FakeEntryPoint("margin_metric", "bitvigil.metrics", "p:dup", _ValidMetricPlugin, []),
        _FakeEntryPoint("future_metric", "bitvigil.metrics", "p:2", _IncompatibleMetricPlugin, []),
        _FakeEntryPoint("bad_meta", "bitvigil.metrics", "p:3", _MalformedManifestPlugin, []),
        _FakeEntryPoint("incomplete_metric", "bitvigil.metrics", "p:4", _MissingMethodPlugin, []),
        _FakeEntryPoint("init_fail", "bitvigil.metrics", "p:5", _init_fail, []),
        _FakeEntryPoint("boom_metric", "bitvigil.metrics", "p:6", _CrashingRuntimePlugin, []),
    ]
    registry = PluginRegistry(entry_point_provider=lambda: eps)
    allow = [
        "margin_metric",
        "future_metric",
        "bad_meta",
        "incomplete_metric",
        "init_fail",
        "boom_metric",
        "missing_plugin",
    ]
    results = registry.load_allowed_plugins(allow_list=allow)
    statuses: dict[str, list[str]] = {}
    for r in results:
        statuses.setdefault(r.name, []).append(r.status)

    assert statuses["margin_metric"] == ["loaded", "duplicate"]
    assert statuses["future_metric"] == ["incompatible"]
    assert statuses["bad_meta"] == ["invalid"]
    assert statuses["incomplete_metric"] == ["invalid"]
    assert statuses["init_fail"] == ["failed"]
    assert statuses["boom_metric"] == ["loaded"]
    assert statuses["missing_plugin"] == ["missing"]

    # Runtime exception captured safely without crashing caller
    ok, val, err = registry.invoke_plugin_safely("boom_metric", "compute")
    assert ok is False and val is None and err is not None and "RuntimeError" in err

    # Unloaded plugin invocation rejected safely
    ok2, _, err2 = registry.invoke_plugin_safely("future_metric", "compute")
    assert ok2 is False and err2 is not None


@pytest.mark.unit
def test_edge_cases_manifest_kind_malformed_version_and_property_error() -> None:
    class _NoManifestPlugin:
        def compute(self) -> float:
            return 0.0

    class _WrongKindPlugin:
        manifest = PluginManifest(
            name="wrong_kind",
            version="0.1.0",
            api_version="1.0",
            kind="exporter",
        )

        def compute(self) -> float:
            return 0.0

    class _MalformedVersionPlugin:
        manifest = PluginManifest(
            name="bad_ver",
            version="0.1.0",
            api_version="abc.0",
            kind="metric",
        )

        def compute(self) -> float:
            return 0.0

    class _RaisingManifestPlugin:
        @property
        def manifest(self) -> PluginManifest:
            raise RuntimeError("manifest property exploded")

        def compute(self) -> float:
            return 0.0

    eps = [
        _FakeEntryPoint("no_manifest", "bitvigil.metrics", "p:a", _NoManifestPlugin, []),
        _FakeEntryPoint("wrong_kind", "bitvigil.metrics", "p:b", _WrongKindPlugin, []),
        _FakeEntryPoint("bad_ver", "bitvigil.metrics", "p:c", _MalformedVersionPlugin, []),
        _FakeEntryPoint("raise_manifest", "bitvigil.metrics", "p:d", _RaisingManifestPlugin, []),
    ]
    registry = PluginRegistry(entry_point_provider=lambda: eps)

    # Empty allow_list loads nothing.
    skipped = registry.load_allowed_plugins(allow_list=())
    assert all(r.status == "skipped_untrusted" for r in skipped)

    results = registry.load_allowed_plugins(
        allow_list=["no_manifest", "wrong_kind", "bad_ver", "raise_manifest"]
    )
    by_name = {r.name: r for r in results}
    assert by_name["no_manifest"].status == "invalid"
    assert by_name["wrong_kind"].status == "invalid"
    assert by_name["bad_ver"].status == "incompatible"
    assert by_name["raise_manifest"].status == "failed"
    assert by_name["raise_manifest"].error is not None
    assert "RuntimeError" in by_name["raise_manifest"].error


@pytest.mark.unit
def test_cli_plugin_list_runs_safely(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plugin", "list"]) == 0
    assert capsys.readouterr().out

    assert main(["plugin", "list", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert isinstance(parsed, list)
