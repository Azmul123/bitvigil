"""Capture host, Python, hardware, and dependency metadata without telemetry."""

from __future__ import annotations

import ctypes
import importlib
import importlib.metadata
import importlib.util
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from bitvigil import __version__

CORE_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pydantic",
    "PyYAML",
    "safetensors",
    "scipy",
    "torch",
    "torchvision",
)

DEV_PACKAGES: tuple[str, ...] = (
    "mypy",
    "pytest",
    "ruff",
)

OPTIONAL_PACKAGES: tuple[tuple[str, str], ...] = (
    ("reportlab", "passport"),
    ("fastapi", "api"),
    ("sqlalchemy", "api"),
    ("uvicorn", "api"),
)


class DependencyStatus(BaseModel):
    """Installed status and version of a single Python distribution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    group: Literal["core", "dev"]
    installed: bool
    version: str | None = None


class EnvironmentReport(BaseModel):
    """Snapshot of the local execution environment for reproducibility and diagnostics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bitvigil_version: str
    python_version: str
    python_executable: str
    in_virtualenv: bool
    os_name: str
    os_release: str
    os_version: str
    machine: str
    processor: str
    cpu_logical_count: int | None
    total_ram_gb: float | None
    disk_free_gb: float | None
    torch_cuda_available: bool
    torch_cuda_version: str | None
    dependencies: list[DependencyStatus] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def is_healthy(self) -> bool:
        """Return True when all core dependencies are installed on a supported Python version."""
        missing_core = [d for d in self.dependencies if d.group == "core" and not d.installed]
        python_ok = (3, 11) <= sys.version_info[:2] < (3, 14)
        return python_ok and not missing_core


def _detect_total_ram_gb() -> float | None:
    """Detect total physical RAM in GiB using standard-library mechanisms."""
    if sys.platform == "win32":

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        kernel32 = ctypes.windll.kernel32
        if kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(float(status.ullTotalPhys) / (1024**3), 2)
        return None

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kib = int(line.split()[1])
                    return round(kib / (1024**2), 2)
        except (OSError, ValueError, IndexError):
            return None

    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0:
                return round((pages * page_size) / (1024**3), 2)
        except (OSError, ValueError):
            return None
    return None


def _detect_disk_free_gb(path: Path | None = None) -> float | None:
    """Detect free disk space in GiB for the target path."""
    target = path if path is not None else Path.cwd()
    try:
        usage = shutil.disk_usage(target)
        return round(usage.free / (1024**3), 2)
    except OSError:
        return None


def _probe_distribution(name: str, group: Literal["core", "dev"]) -> DependencyStatus:
    """Query installed distribution metadata without importing heavy modules."""
    try:
        version = importlib.metadata.version(name)
        return DependencyStatus(name=name, group=group, installed=True, version=version)
    except importlib.metadata.PackageNotFoundError:
        return DependencyStatus(name=name, group=group, installed=False, version=None)


def _probe_torch_cuda() -> tuple[bool, str | None]:
    """Safely check whether PyTorch CUDA is available when torch is installed."""
    if importlib.util.find_spec("torch") is None:
        return False, None
    try:
        torch = importlib.import_module("torch")
        cuda_available = bool(torch.cuda.is_available())
        cuda_version_raw = getattr(torch.version, "cuda", None)
        cuda_version = str(cuda_version_raw) if cuda_version_raw else None
        return cuda_available, cuda_version
    except Exception:
        return False, None


def capture_environment(check_path: Path | None = None) -> EnvironmentReport:
    """Collect real runtime facts about the current host and Python environment."""
    dependencies = [
        *(_probe_distribution(pkg, "core") for pkg in CORE_PACKAGES),
        *(_probe_distribution(pkg, "dev") for pkg in DEV_PACKAGES),
    ]
    cuda_available, cuda_version = _probe_torch_cuda()
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    total_ram_gb = _detect_total_ram_gb()
    disk_free_gb = _detect_disk_free_gb(check_path)

    warnings: list[str] = []
    if not ((3, 11) <= sys.version_info[:2] < (3, 14)):
        warnings.append(
            f"Unsupported Python version {platform.python_version()}; "
            "BitVigil requires Python >=3.11,<3.14."
        )
    if not in_venv:
        warnings.append(
            "Running outside a virtual environment; use a dedicated .venv to avoid conflicts."
        )
    missing_core = [d.name for d in dependencies if d.group == "core" and not d.installed]
    if missing_core:
        warnings.append(f"Missing core dependencies: {', '.join(missing_core)}.")
    if not cuda_available:
        warnings.append(
            "No CUDA GPU detected; BitVigil will run in CPU-only mode "
            "(recommended model: mobilenet_v3_small)."
        )
    if total_ram_gb is not None and total_ram_gb < 12.0:
        warnings.append(
            f"Detected {total_ram_gb:.2f} GiB total RAM; "
            "keep campaign budgets and batch sizes small."
        )

    return EnvironmentReport(
        bitvigil_version=__version__,
        python_version=platform.python_version(),
        python_executable=sys.executable,
        in_virtualenv=in_venv,
        os_name=platform.system(),
        os_release=platform.release(),
        os_version=platform.version(),
        machine=platform.machine(),
        processor=platform.processor() or "unknown",
        cpu_logical_count=os.cpu_count(),
        total_ram_gb=total_ram_gb,
        disk_free_gb=disk_free_gb,
        torch_cuda_available=cuda_available,
        torch_cuda_version=cuda_version,
        dependencies=dependencies,
        warnings=warnings,
    )


def format_environment_report(report: EnvironmentReport) -> str:
    """Format an EnvironmentReport as readable plain text for the CLI."""
    ram_text = f"{report.total_ram_gb:.2f} GiB" if report.total_ram_gb is not None else "unknown"
    disk_text = f"{report.disk_free_gb:.2f} GiB" if report.disk_free_gb is not None else "unknown"
    cpu_text = str(report.cpu_logical_count) if report.cpu_logical_count is not None else "unknown"
    if report.torch_cuda_available:
        cuda_text = f"available (CUDA {report.torch_cuda_version or 'unknown'})"
    elif report.torch_cuda_version:
        cuda_text = f"unavailable (torch built for CUDA {report.torch_cuda_version})"
    else:
        cuda_text = "unavailable (CPU-only build)"

    lines = [
        f"BitVigil Doctor — v{report.bitvigil_version}",
        "Status: OK" if report.is_healthy else "Status: ISSUES DETECTED",
        "",
        "Runtime:",
        f"  Python:      {report.python_version} ({report.python_executable})",
        f"  Virtualenv:  {'yes' if report.in_virtualenv else 'no'}",
        f"  OS:          {report.os_name} {report.os_release} ({report.os_version})",
        f"  Machine:     {report.machine}",
        f"  CPU cores:   {cpu_text}",
        f"  RAM:         {ram_text}",
        f"  Disk free:   {disk_text}",
        f"  CUDA:        {cuda_text}",
        "",
        "Dependencies:",
    ]
    for dep in report.dependencies:
        state = dep.version if dep.installed and dep.version else "NOT INSTALLED"
        lines.append(f"  [{dep.group:<4}] {dep.name:<14} {state}")

    lines.append("")
    lines.append("Optional extras:")
    for pkg, extra in OPTIONAL_PACKAGES:
        try:
            ver = importlib.metadata.version(pkg)
            lines.append(f"  [{extra:<8}] {pkg:<14} {ver}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"  [{extra:<8}] {pkg:<14} not installed (extra: bitvigil[{extra}])")

    if report.warnings:
        lines.append("")
        lines.append("Notes:")
        for warning in report.warnings:
            lines.append(f"  - {warning}")

    lines.append("")
    lines.append(
        "Scope note: Phases 1-11 and CPU-safe Phase 12 work packages (WP-12.1 to WP-12.6) "
        "are implemented locally. Large LLMs, ONNX/TF adapters, GPU FI bridges, and hosted "
        "benchmark portals (WP-12.7) remain deferred."
    )
    return "\n".join(lines)
