"""Unit tests for environment capture and health diagnostics."""

from __future__ import annotations

import pytest

from bitvigil import __version__
from bitvigil.provenance import (
    DependencyStatus,
    EnvironmentReport,
    capture_environment,
    format_environment_report,
)


@pytest.mark.unit
def test_capture_environment_returns_real_host_facts() -> None:
    report = capture_environment()
    assert report.bitvigil_version == __version__
    assert report.python_executable
    assert report.os_name
    assert report.cpu_logical_count is None or report.cpu_logical_count >= 1
    assert report.total_ram_gb is None or report.total_ram_gb > 0
    assert report.disk_free_gb is None or report.disk_free_gb >= 0
    dep_names = {dep.name for dep in report.dependencies}
    assert {"numpy", "pydantic", "PyYAML", "safetensors", "scipy", "torch", "torchvision"} <= (
        dep_names
    )


@pytest.mark.unit
def test_environment_health_flags_missing_core_dependency() -> None:
    report = EnvironmentReport(
        bitvigil_version=__version__,
        python_version="3.12.10",
        python_executable="python",
        in_virtualenv=True,
        os_name="Windows",
        os_release="11",
        os_version="10.0",
        machine="AMD64",
        processor="x86_64",
        cpu_logical_count=4,
        total_ram_gb=8.0,
        disk_free_gb=50.0,
        torch_cuda_available=False,
        torch_cuda_version=None,
        dependencies=[
            DependencyStatus(name="torch", group="core", installed=False, version=None),
            DependencyStatus(name="pytest", group="dev", installed=True, version="8.0.0"),
        ],
        warnings=["Missing core dependencies: torch."],
    )
    assert report.is_healthy is False
    formatted = format_environment_report(report)
    assert "ISSUES DETECTED" in formatted
    assert "NOT INSTALLED" in formatted
