"""Hardware inspection and unified GPU/CPU compute device management."""

from __future__ import annotations

import os
import platform
import shutil
import sys
from typing import Any, Dict

import torch


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Return a PyTorch device supporting seamless GPU/CPU execution."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def inspect_environment(workspace_path: str = ".") -> Dict[str, Any]:
    """Inspect OS, Python, NVIDIA GPU, CUDA, VRAM, PyTorch, and storage."""
    abs_path = os.path.abspath(workspace_path)
    usage = shutil.disk_usage(abs_path)
    cuda_available = bool(torch.cuda.is_available())
    gpu_name = None
    vram_gb = 0.0
    cuda_version = torch.version.cuda

    if cuda_available:
        try:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = round(props.total_memory / (1024**3), 2)
        except Exception:
            gpu_name = torch.cuda.get_device_name(0)

    return {
        "os": platform.platform(),
        "os_system": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "python_version": sys.version.split()[0],
        "cpu_count": os.cpu_count() or 1,
        "pytorch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_runtime_version": cuda_version,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "active_device": str(get_device(prefer_gpu=True)),
        "workspace_path": abs_path,
        "storage_total_gb": round(usage.total / (1024**3), 2),
        "storage_free_gb": round(usage.free / (1024**3), 2),
    }
