"""Explicit opt-in plugin discovery, validation, and safe loading (WP-12.2).

Security boundary:
- `discover_plugins()` inspects `importlib.metadata.entry_points` metadata ONLY.
  It NEVER imports or executes plugin code.
- `load_allowed_plugins()` loads ONLY plugin names explicitly listed in `allow_list`.
- Incompatible API versions, malformed manifests, missing required methods, duplicates,
  and initialization/runtime errors are captured per-plugin so unrelated BitVigil
  functionality never crashes.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

PLUGIN_API_VERSION = "1.0"
PLUGIN_API_MAJOR = 1

PluginKind = Literal[
    "fault_model",
    "model_adapter",
    "dataset_adapter",
    "metric",
    "mitigation",
    "exporter",
]

PLUGIN_ENTRY_POINT_GROUPS: dict[PluginKind, str] = {
    "fault_model": "bitvigil.fault_models",
    "model_adapter": "bitvigil.model_adapters",
    "dataset_adapter": "bitvigil.dataset_adapters",
    "metric": "bitvigil.metrics",
    "mitigation": "bitvigil.mitigations",
    "exporter": "bitvigil.exporters",
}

GROUP_TO_KIND: dict[str, PluginKind] = {v: k for k, v in PLUGIN_ENTRY_POINT_GROUPS.items()}

REQUIRED_METHODS_BY_KIND: dict[PluginKind, tuple[str, ...]] = {
    "fault_model": ("validate_config", "generate_fault_plan", "describe_fault"),
    "model_adapter": ("load_model", "inspect_model", "clone_model", "evaluate"),
    "dataset_adapter": ("load_dataset", "validate_dataset", "get_dataset_identity"),
    "metric": ("compute",),
    "mitigation": ("prepare", "apply_or_check", "describe_limitations"),
    "exporter": ("export",),
}


class EntryPointLike(Protocol):
    """Minimal subset of `importlib.metadata.EntryPoint` used by PluginRegistry."""

    @property
    def name(self) -> str: ...

    @property
    def group(self) -> str: ...

    @property
    def value(self) -> str: ...

    def load(self) -> Any: ...


class PluginCompatibilityError(ValueError):
    """Raised when a plugin declares an incompatible or malformed API version."""


class PluginManifest(BaseModel):
    """Declared metadata contract every BitVigil plugin must expose."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    api_version: str = Field(min_length=1)
    kind: PluginKind
    description: str = ""
    required_dependencies: list[str] = Field(default_factory=list)
    trust_note: str = "User-allow-listed third-party plugin (executes in-process)."


class DiscoveredPlugin(BaseModel):
    """Metadata-only discovery entry (plugin code is NOT imported or executed)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    group: str
    kind: PluginKind
    value: str
    dist_name: str | None = None
    dist_version: str | None = None
    allow_listed: bool = False


class PluginLoadResult(BaseModel):
    """Per-plugin outcome from explicit allow-listed loading."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    name: str
    group: str
    status: Literal[
        "loaded",
        "skipped_untrusted",
        "incompatible",
        "invalid",
        "failed",
        "duplicate",
        "missing",
    ]
    manifest: PluginManifest | None = None
    instance: Any = None
    error: str | None = None


def _parse_major_version(version_str: str) -> int:
    parts = version_str.strip().split(".")
    if not parts or not parts[0].isdigit():
        raise PluginCompatibilityError(f"Malformed api_version '{version_str}'.")
    return int(parts[0])


def check_api_compatible(api_version: str) -> bool:
    """Return True iff `api_version` matches BitVigil's supported major PLUGIN_API_VERSION."""
    return _parse_major_version(api_version) == PLUGIN_API_MAJOR


def _default_entry_points() -> Sequence[EntryPointLike]:
    eps = importlib.metadata.entry_points()
    collected: list[EntryPointLike] = []
    for group in PLUGIN_ENTRY_POINT_GROUPS.values():
        collected.extend(eps.select(group=group))
    return collected


class PluginRegistry:
    """Safe, explicit opt-in registry for BitVigil extension plugins."""

    def __init__(
        self,
        *,
        entry_point_provider: Callable[[], Sequence[EntryPointLike]] | None = None,
    ) -> None:
        self._entry_point_provider = entry_point_provider or _default_entry_points
        self._loaded: dict[str, PluginLoadResult] = {}

    def discover_plugins(
        self,
        *,
        allow_list: Iterable[str] = (),
    ) -> list[DiscoveredPlugin]:
        """Discover installed plugin entry points via metadata ONLY (never calls load())."""
        allowed = set(allow_list)
        discovered: list[DiscoveredPlugin] = []
        for ep in self._entry_point_provider():
            kind = GROUP_TO_KIND.get(ep.group)
            if kind is None:
                continue
            dist = getattr(ep, "dist", None)
            dist_name = getattr(dist, "name", None) if dist is not None else None
            dist_ver = getattr(dist, "version", None) if dist is not None else None
            discovered.append(
                DiscoveredPlugin(
                    name=ep.name,
                    group=ep.group,
                    kind=kind,
                    value=ep.value,
                    dist_name=str(dist_name) if dist_name is not None else None,
                    dist_version=str(dist_ver) if dist_ver is not None else None,
                    allow_listed=ep.name in allowed,
                )
            )
        discovered.sort(key=lambda d: (d.group, d.name))
        return discovered

    def load_allowed_plugins(
        self,
        allow_list: Iterable[str],
    ) -> list[PluginLoadResult]:
        """Explicitly load and validate ONLY plugins named in `allow_list`."""
        allowed = set(allow_list)
        results: list[PluginLoadResult] = []
        seen_names: set[str] = set()
        found_names: set[str] = set()

        for ep in sorted(self._entry_point_provider(), key=lambda e: (e.group, e.name)):
            kind = GROUP_TO_KIND.get(ep.group)
            if kind is None:
                continue
            found_names.add(ep.name)

            if ep.name not in allowed:
                results.append(
                    PluginLoadResult(
                        name=ep.name,
                        group=ep.group,
                        status="skipped_untrusted",
                        error="Plugin is not in explicit allow_list; skipped without executing.",
                    )
                )
                continue

            if ep.name in seen_names:
                results.append(
                    PluginLoadResult(
                        name=ep.name,
                        group=ep.group,
                        status="duplicate",
                        error=f"Duplicate plugin name '{ep.name}' ignored for safety.",
                    )
                )
                continue
            seen_names.add(ep.name)

            result = self._load_single_entry_point(ep, kind)
            results.append(result)
            if result.status == "loaded":
                self._loaded[ep.name] = result

        for missing_name in sorted(allowed - found_names):
            results.append(
                PluginLoadResult(
                    name=missing_name,
                    group="",
                    status="missing",
                    error=f"Allow-listed plugin '{missing_name}' was not found in entry points.",
                )
            )

        return results

    def _load_single_entry_point(
        self,
        ep: EntryPointLike,
        expected_kind: PluginKind,
    ) -> PluginLoadResult:
        try:
            loaded_obj = ep.load()
            instance = loaded_obj() if callable(loaded_obj) else loaded_obj
        except Exception as exc:
            return PluginLoadResult(
                name=ep.name,
                group=ep.group,
                status="failed",
                error=f"Plugin initialization failed: {type(exc).__name__}: {exc}",
            )

        try:
            raw_manifest = getattr(instance, "manifest", None)
        except Exception as exc:
            return PluginLoadResult(
                name=ep.name,
                group=ep.group,
                status="failed",
                error=f"Reading plugin 'manifest' failed: {type(exc).__name__}: {exc}",
            )
        if raw_manifest is None:
            return PluginLoadResult(
                name=ep.name,
                group=ep.group,
                status="invalid",
                error="Plugin object is missing required 'manifest' attribute.",
            )

        try:
            manifest = (
                raw_manifest
                if isinstance(raw_manifest, PluginManifest)
                else PluginManifest.model_validate(raw_manifest)
            )
        except ValidationError as exc:
            return PluginLoadResult(
                name=ep.name,
                group=ep.group,
                status="invalid",
                error=f"Invalid PluginManifest: {exc}",
            )

        if manifest.kind != expected_kind:
            return PluginLoadResult(
                name=ep.name,
                group=ep.group,
                status="invalid",
                manifest=manifest,
                error=(
                    f"Plugin manifest kind '{manifest.kind}' does not match entry-point "
                    f"group '{ep.group}' (expected '{expected_kind}')."
                ),
            )

        try:
            compatible = check_api_compatible(manifest.api_version)
        except PluginCompatibilityError as exc:
            return PluginLoadResult(
                name=ep.name,
                group=ep.group,
                status="incompatible",
                manifest=manifest,
                error=str(exc),
            )

        if not compatible:
            return PluginLoadResult(
                name=ep.name,
                group=ep.group,
                status="incompatible",
                manifest=manifest,
                error=(
                    f"Incompatible plugin api_version '{manifest.api_version}'; "
                    f"BitVigil requires major version {PLUGIN_API_MAJOR}.x "
                    f"(current: {PLUGIN_API_VERSION})."
                ),
            )

        required_methods = REQUIRED_METHODS_BY_KIND[expected_kind]
        try:
            missing_methods = [
                m for m in required_methods if not callable(getattr(instance, m, None))
            ]
        except Exception as exc:
            return PluginLoadResult(
                name=ep.name,
                group=ep.group,
                status="failed",
                manifest=manifest,
                error=f"Inspecting plugin interface failed: {type(exc).__name__}: {exc}",
            )
        if missing_methods:
            return PluginLoadResult(
                name=ep.name,
                group=ep.group,
                status="invalid",
                manifest=manifest,
                error=f"Plugin missing required callable method(s): {missing_methods}.",
            )

        return PluginLoadResult(
            name=ep.name,
            group=ep.group,
            status="loaded",
            manifest=manifest,
            instance=instance,
        )

    def get_loaded(self, name: str) -> Any:
        """Return a successfully loaded, allow-listed plugin instance by name."""
        res = self._loaded.get(name)
        return res.instance if res is not None else None

    def invoke_plugin_safely(
        self,
        plugin_name: str,
        method_name: str,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[bool, Any, str | None]:
        """Invoke a method on a loaded plugin without letting errors crash BitVigil."""
        instance = self.get_loaded(plugin_name)
        if instance is None:
            return False, None, f"Plugin '{plugin_name}' is not loaded or not allow-listed."
        method = getattr(instance, method_name, None)
        if not callable(method):
            return (
                False,
                None,
                f"Plugin '{plugin_name}' does not expose callable method '{method_name}'.",
            )
        try:
            return True, method(*args, **kwargs), None
        except Exception as exc:
            return (
                False,
                None,
                f"Plugin '{plugin_name}.{method_name}' failed: {type(exc).__name__}: {exc}",
            )
