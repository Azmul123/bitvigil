"""Explicit opt-in plugin registry for BitVigil."""

from bitvigil.plugins.registry import (
    PLUGIN_API_MAJOR,
    PLUGIN_API_VERSION,
    PLUGIN_ENTRY_POINT_GROUPS,
    DiscoveredPlugin,
    PluginCompatibilityError,
    PluginKind,
    PluginLoadResult,
    PluginManifest,
    PluginRegistry,
    check_api_compatible,
)

__all__ = [
    "PLUGIN_API_MAJOR",
    "PLUGIN_API_VERSION",
    "PLUGIN_ENTRY_POINT_GROUPS",
    "DiscoveredPlugin",
    "PluginCompatibilityError",
    "PluginKind",
    "PluginLoadResult",
    "PluginManifest",
    "PluginRegistry",
    "check_api_compatible",
]
