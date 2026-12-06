# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Linux VRAM budget and usage probes (NVML for NVIDIA, DRM sysfs for AMD)."""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

_AMD_VENDOR_ID = "0x1002"
_DRM_DIR = Path("/sys/class/drm")


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_uint64),
        ("free", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
    ]


def _adapter_matches(candidate: str, adapter_name: str) -> bool:
    if not adapter_name:
        return True
    cand, target = candidate.casefold(), adapter_name.casefold()
    return cand == target or cand in target or target in cand


def _query_nvml(adapter_name: str) -> tuple[int, int] | None:
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        return None
    if nvml.nvmlInit_v2() != 0:
        return None
    try:
        count = ctypes.c_uint()
        if nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0 or count.value == 0:
            return None
        best: tuple[int, int] | None = None
        name_buf = ctypes.create_string_buffer(128)
        for index in range(count.value):
            handle = ctypes.c_void_p()
            if nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(handle)) != 0:
                continue
            if nvml.nvmlDeviceGetName(handle, name_buf, ctypes.sizeof(name_buf)) != 0:
                continue
            name = name_buf.value.decode("utf-8", "replace")
            if not _adapter_matches(name, adapter_name):
                continue
            mem = _NvmlMemory()
            if nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) != 0 or mem.total == 0:
                continue
            candidate = (int(mem.total), int(mem.used))
            if best is None or candidate[0] > best[0]:
                best = candidate
        return best
    except Exception:       # noqa: BLE001 - optional probe must never fail startup
        return None
    finally:
        nvml.nvmlShutdown()


def _query_amd_sysfs(adapter_name: str, drm_root: Path = _DRM_DIR) -> tuple[int, int] | None:
    lowered = adapter_name.casefold()
    if lowered and "amd" not in lowered and "radeon" not in lowered:
        return None
    if not drm_root.is_dir():
        return None
    best: tuple[int, int] | None = None
    for card in sorted(drm_root.glob("card*")):
        dev = card / "device"
        try:
            vendor = (dev / "vendor").read_text(encoding="utf-8").strip().casefold()
            if vendor != _AMD_VENDOR_ID:
                continue
            total = int((dev / "mem_info_vram_total").read_text(encoding="utf-8").strip())
            used = int((dev / "mem_info_vram_used").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        if total <= 0 or used < 0:
            continue
        candidate = (total, used)
        if best is None or candidate[0] > best[0]:
            best = candidate
    return best


def query_video_memory(adapter_name: str) -> tuple[int, int] | None:
    """``(budget, current_usage)`` bytes for ``adapter_name`` on Linux, or None if unavailable."""
    if not sys.platform.startswith("linux"):
        return None
    return _query_nvml(adapter_name) or _query_amd_sysfs(adapter_name)
