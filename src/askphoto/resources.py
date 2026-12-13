"""Small helpers for measuring resources: time percentiles, image tokens and memory."""

import ctypes
import sys

import numpy as np


def latency_summary(times_ms) -> dict:
    """Median (P50), 95th percentile (P95) and mean of times in milliseconds."""
    times = np.asarray(times_ms, dtype=float)
    return {"p50_ms": round(float(np.percentile(times, 50)), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2),
            "mean_ms": round(float(times.mean()), 2)}


def visual_tokens(image_size: int, patch_size: int) -> int:
    """Tokens a vision transformer makes from one image: one per patch, plus the class token."""
    return (image_size // patch_size) ** 2 + 1


def peak_ram_mb() -> float | None:
    """Largest amount of memory this process has used so far, in MB; None if it cannot be read."""
    if sys.platform == "win32":
        class Counters(ctypes.Structure):   # PROCESS_MEMORY_COUNTERS of the Windows API
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage",
                    "PeakPagefileUsage")]

        kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        counters = Counters(cb=ctypes.sizeof(Counters))
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / 2**20
        return None
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss   # KB on Linux, bytes on macOS
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10
