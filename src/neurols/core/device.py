"""Device resolution and reporting utilities for NeuroLS.

Automatically selects an available GPU accelerator (CUDA, then Apple MPS) by
default and falls back cleanly to CPU when no GPU is present.
"""

from __future__ import annotations

import torch

from neurols.types import Device, DeviceType


def is_gpu_available() -> bool:
    """Return True if a supported GPU backend (CUDA or MPS) is available."""
    if torch.cuda.is_available():
        return True
    mps_backend = getattr(torch.backends, "mps", None)
    return bool(mps_backend is not None and mps_backend.is_available())


def get_default_device() -> torch.device:
    """Return the default computation device (GPU if available, otherwise CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps", 0)
    return torch.device("cpu")


def resolve_device(device: DeviceType | None = None) -> torch.device:
    """Resolve a user-provided device specification into a canonical torch.device.

    When `device` is None or `'auto'`, automatically selects a GPU (CUDA or MPS)
    if available, and otherwise falls back to CPU.
    """
    if device is None:
        return get_default_device()

    if isinstance(device, str):
        cleaned = device.strip().lower()
        if cleaned in ("", Device.AUTO.value):
            return get_default_device()

    target = torch.device(device)
    if target.type == "cuda" and target.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    mps_backend = getattr(torch.backends, "mps", None)
    if (
        target.type == "mps"
        and target.index is None
        and mps_backend is not None
        and mps_backend.is_available()
    ):
        return torch.device("mps", 0)
    return target


def format_device(device: DeviceType | None = None) -> str:
    """Return a concise human-readable label for the resolved device."""
    dev = resolve_device(device)
    if dev.type == "cuda":
        try:
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            gpu_name = torch.cuda.get_device_name(idx)
            return f"GPU ({dev}: {gpu_name})"
        except Exception:
            return f"GPU ({dev})"
    if dev.type == "mps":
        return f"GPU ({dev}: Apple MPS)"
    return "CPU"


def format_device_message(device: DeviceType | None = None) -> str:
    """Return a user-facing status message indicating which device is being used."""
    dev = resolve_device(device)
    label = format_device(dev)
    if dev.type in ("cuda", "mps"):
        return f"Using device: {label}"
    if not is_gpu_available():
        return f"Using device: {label} (no GPU detected, fallback to CPU)"
    return f"Using device: {label}"
