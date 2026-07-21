from __future__ import annotations

import platform
import sys
from dataclasses import asdict, dataclass
from importlib import metadata
from typing import Any

# Packages whose exact versions must appear in every benchmark artifact so that a
# measured result can be reproduced. Names are PyPI distribution names.
TRACKED_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "accelerate",
    "datasets",
)


@dataclass(frozen=True, slots=True)
class EnvironmentInfo:
    """A runtime snapshot of the machine and software actually executing a run.

    Every field is captured at runtime. Nothing here is assumed or hard-coded: a
    ``None`` accelerator field means the probe did not observe a GPU, never that a
    particular GPU was expected.
    """

    python_version: str
    python_implementation: str
    platform: str
    packages: dict[str, str | None]
    cuda_available: bool
    cuda_runtime_version: str | None
    gpu_name: str | None
    gpu_total_memory_bytes: int | None
    gpu_capability: str | None
    device_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def package_versions(names: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str | None]:
    """Return installed versions for ``names``; ``None`` when a package is absent.

    Uses installed distribution metadata rather than importing the package, so it is
    cheap, side-effect free, and safe to call before the training stack is present.
    """

    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _probe_accelerator() -> dict[str, Any]:
    """Best-effort GPU probe via torch.

    Degrades gracefully: if torch is missing or CUDA is unavailable, the accelerator
    fields report absence instead of raising. This lets the same module run during
    local, GPU-free development and on a Colab GPU without branching call sites.
    """

    absent: dict[str, Any] = {
        "cuda_available": False,
        "cuda_runtime_version": None,
        "gpu_name": None,
        "gpu_total_memory_bytes": None,
        "gpu_capability": None,
        "device_count": 0,
    }
    try:
        import torch
    except ImportError:
        return absent

    try:
        if not torch.cuda.is_available():
            return absent
        index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        major, minor = torch.cuda.get_device_capability(index)
        return {
            "cuda_available": True,
            "cuda_runtime_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(index),
            "gpu_total_memory_bytes": int(properties.total_memory),
            "gpu_capability": f"{major}.{minor}",
            "device_count": torch.cuda.device_count(),
        }
    except (RuntimeError, AssertionError):
        # A driver/runtime mismatch should record "no usable accelerator", not crash
        # the whole benchmark before any evidence is written.
        return absent


def capture_environment(
    package_names: tuple[str, ...] = TRACKED_PACKAGES,
) -> EnvironmentInfo:
    """Capture a reproducibility snapshot of the current runtime."""

    accelerator = _probe_accelerator()
    return EnvironmentInfo(
        python_version=platform.python_version(),
        python_implementation=platform.python_implementation(),
        platform=platform.platform(),
        packages=package_versions(package_names),
        cuda_available=bool(accelerator["cuda_available"]),
        cuda_runtime_version=accelerator["cuda_runtime_version"],
        gpu_name=accelerator["gpu_name"],
        gpu_total_memory_bytes=accelerator["gpu_total_memory_bytes"],
        gpu_capability=accelerator["gpu_capability"],
        device_count=int(accelerator["device_count"]),
    )


def python_executable() -> str:
    """The interpreter path, useful for provenance in the notebook."""

    return sys.executable
