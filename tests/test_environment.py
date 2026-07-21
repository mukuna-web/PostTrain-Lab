from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from posttrain_lab.environment import (
    EnvironmentInfo,
    capture_environment,
    package_versions,
    python_executable,
)


def test_package_versions_reports_installed_and_missing() -> None:
    versions = package_versions(("pytest", "definitely-not-a-real-package-xyz"))
    assert isinstance(versions["pytest"], str)
    assert versions["definitely-not-a-real-package-xyz"] is None


def test_capture_environment_degrades_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force the ImportError branch regardless of whether torch is installed locally.
    monkeypatch.setitem(sys.modules, "torch", None)

    info = capture_environment(package_names=("pytest",))

    assert isinstance(info, EnvironmentInfo)
    assert info.cuda_available is False
    assert info.gpu_name is None
    assert info.gpu_total_memory_bytes is None
    assert info.device_count == 0
    assert info.python_version
    assert info.to_dict()["packages"] == {"pytest": info.packages["pytest"]}


def _fake_torch(*, raises: bool = False) -> ModuleType:
    module = ModuleType("torch")

    def get_device_properties(index: int) -> SimpleNamespace:
        if raises:
            raise RuntimeError("driver/runtime mismatch")
        return SimpleNamespace(total_memory=16 * 1024**3)

    module.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        current_device=lambda: 0,
        get_device_properties=get_device_properties,
        get_device_capability=lambda index: (7, 5),
        get_device_name=lambda index: "Tesla T4",
        device_count=lambda: 1,
    )
    module.version = SimpleNamespace(cuda="12.4")  # type: ignore[attr-defined]
    return module


def test_capture_environment_reads_accelerator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())

    info = capture_environment(package_names=("pytest",))

    assert info.cuda_available is True
    assert info.gpu_name == "Tesla T4"
    assert info.gpu_total_memory_bytes == 16 * 1024**3
    assert info.gpu_capability == "7.5"
    assert info.cuda_runtime_version == "12.4"
    assert info.device_count == 1


def test_capture_environment_handles_driver_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(raises=True))

    info = capture_environment(package_names=("pytest",))

    assert info.cuda_available is False
    assert info.gpu_name is None


def test_python_executable_is_a_path() -> None:
    assert python_executable()
