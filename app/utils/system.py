"""Hardware detection: GPU, VRAM, system RAM, disk space.

Runs without blocking the GUI: the probe itself is cheap, but torch CUDA
initialization can take a moment, so callers may run it in a worker thread.
"""
from __future__ import annotations

import ctypes
import shutil
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class GpuInfo:
    available: bool = False
    name: str = ""
    vram_gb: float = 0.0
    cuda_version: str = ""
    capability: str = ""
    error: str = ""

    @property
    def summary(self) -> str:
        if not self.available:
            return self.error or "No NVIDIA GPU detected"
        return f"{self.name}, {self.vram_gb:.0f} GB"


@dataclass
class SystemInfo:
    gpu: GpuInfo = field(default_factory=GpuInfo)
    system_ram_gb: float = 0.0
    system_ram_total_gb: float = 0.0
    disk_free_gb: dict = field(default_factory=dict)

    @property
    def has_cuda(self) -> bool:
        return self.gpu.available


def _system_ram() -> tuple[float, float]:
    """Return (available_gb, total_gb) using the Windows memory status API."""
    class MEMORYSTATUSEX(ctypes.Structure):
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

    try:
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        gb = 1024 ** 3
        return stat.ullAvailPhys / gb, stat.ullTotalPhys / gb
    except Exception:
        return 0.0, 0.0


def _disk_free(paths: list[Path]) -> dict[str, float]:
    result: dict[str, float] = {}
    seen: set[str] = set()
    for p in paths:
        try:
            resolved = str(Path(p).resolve())
        except OSError:
            continue
        # Walk up until we find an existing drive root.
        probe = Path(resolved)
        while not probe.exists() and probe != probe.anchor:
            probe = probe.parent
        key = str(probe.anchor or probe)
        if key in seen:
            continue
        seen.add(key)
        try:
            usage = shutil.disk_usage(str(probe))
            result[key] = usage.free / (1024 ** 3)
        except OSError:
            continue
    return result


def probe(gpu_check: bool = True, watch_paths: list[Path] | None = None) -> SystemInfo:
    """Collect hardware information. ``gpu_check=False`` skips torch/CUDA."""
    info = SystemInfo()
    info.system_ram_gb, info.system_ram_total_gb = _system_ram()
    info.disk_free_gb = _disk_free(watch_paths or [Path.cwd(), Path.home()])

    if not gpu_check:
        info.gpu.error = "GPU check skipped"
        return info

    try:
        import torch

        if not torch.cuda.is_available():
            info.gpu.error = "No NVIDIA graphics card found"
            return info
        props = torch.cuda.get_device_properties(0)
        info.gpu = GpuInfo(
            available=True,
            name=props.name,
            vram_gb=props.total_memory / (1024 ** 3),
            cuda_version=torch.version.cuda,
            capability=f"{props.major}.{props.minor}",
        )
    except ImportError:
        info.gpu.error = "PyTorch is not installed; GPU detection unavailable."
    except Exception as exc:  # pragma: no cover - driver-dependent
        info.gpu.error = f"GPU detection failed: {exc}"
    return info
