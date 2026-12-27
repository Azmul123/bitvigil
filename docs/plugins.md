# BitVigil Plugin Developer Guide (`WP-12.2`)

BitVigil supports explicit, opt-in extensions via Python `importlib.metadata` entry points.

## 1. Architecture & Discovery Groups

| `kind` | Entry-point group | Required callable methods |
| :--- | :--- | :--- |
| `fault_model` | `bitvigil.fault_models` | `validate_config`, `generate_fault_plan`, `describe_fault` |
| `model_adapter` | `bitvigil.model_adapters` | `load_model`, `inspect_model`, `clone_model`, `evaluate` |
| `dataset_adapter` | `bitvigil.dataset_adapters` | `load_dataset`, `validate_dataset`, `get_dataset_identity` |
| `metric` | `bitvigil.metrics` | `compute` |
| `mitigation` | `bitvigil.mitigations` | `prepare`, `apply_or_check`, `describe_limitations` |
| `exporter` | `bitvigil.exporters` | `export` |

- **Current API version:** `1.0` (`PLUGIN_API_MAJOR = 1`; plugins with matching major version `1.x` are accepted, others are rejected as `incompatible`).

## 2. Installation & Discovery (Metadata Only)

Third-party packages register plugins in their `pyproject.toml`:

```toml
[project.entry-points."bitvigil.metrics"]
example_margin = "my_pkg.plugin:ExampleMarginMetric"
```

List discovered plugins **without executing any plugin code**:

```powershell
.\.venv\Scripts\bitvigil.exe plugin list
```

## 3. Explicit Activation (Allow-List Required)

BitVigil **never** loads or executes discovered plugins automatically. Pass an explicit allow-list:

```python
from bitvigil.plugins import PluginRegistry

registry = PluginRegistry()
discovered = registry.discover_plugins()  # metadata only; zero imports
results = registry.load_allowed_plugins(allow_list=["example_margin"])
ok, value, error = registry.invoke_plugin_safely("example_margin", "compute", [0.8, 0.2])
```

## 4. Working Example Plugin

```python
from bitvigil.plugins import PluginManifest


class ExampleMarginMetric:
    manifest = PluginManifest(
        name="example_margin",
        version="0.1.0",
        api_version="1.0",
        kind="metric",
        description="Computes top-1 minus top-2 margin from logits.",
    )

    def compute(self, logits: list[float]) -> float:
        ordered = sorted(logits, reverse=True)
        return ordered[0] - ordered[1] if len(ordered) >= 2 else 0.0
```

## 5. Error Handling

`load_allowed_plugins()` returns a `PluginLoadResult` per entry point with status:
- `loaded`, `skipped_untrusted`, `incompatible`, `invalid`, `failed`, `duplicate`, or `missing`.

Plugin init or runtime failures are caught and returned as structured errors so unrelated BitVigil workflows continue safely.

## 6. Security Considerations

- **Python plugins run in-process with the caller's OS privileges once allow-listed.** Only allow-list packages whose source and license you have audited.
- Never allow plugins to mutate original baseline models (verify canonical SHA-256 before and after plugin calls) or write directly into immutable run directories.
- Do not install or auto-load untrusted plugins from arbitrary paths or network URLs.
