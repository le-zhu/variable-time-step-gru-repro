"""Cross-platform CPU core pinning and single-thread environment configuration."""

from __future__ import annotations

import ctypes
import os
import struct


def configure_single_thread_jax_env() -> None:
    """Configure JAX/XLA and OpenMP environment variables for single-core CPU execution."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def pin_single_performance_core() -> dict:
    """Pin the current process to a single performance core on Windows or Linux."""
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = ctypes.c_void_p(-1)
        count = ctypes.c_ulong()
        kernel.GetSystemCpuSetInformation(None, 0, ctypes.byref(count), handle, 0)
        buf = ctypes.create_string_buffer(count.value)
        if not kernel.GetSystemCpuSetInformation(buf, count, ctypes.byref(count), handle, 0):
            raise ctypes.WinError(ctypes.get_last_error())
        classes = {}
        off = 0
        while off < count.value:
            size, kind = struct.unpack_from("<II", buf, off)
            if kind == 0:
                group, logical, _, _, _, efficiency = struct.unpack_from("<HBBBBB", buf, off + 12)
                if group == 0:
                    classes[logical] = efficiency
            off += size
        if not classes:
            return {"pinned": False, "platform": "windows"}
        perf = [idx for idx, lvl in classes.items() if lvl == max(classes.values())]
        chosen = perf[len(perf) // 2]
        if not kernel.SetProcessAffinityMask(handle, ctypes.c_size_t(1 << chosen)):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"pinned": True, "platform": "windows", "logical_cpu": chosen}

    if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        available = sorted(os.sched_getaffinity(0))
        if available:
            chosen = available[0]
            os.sched_setaffinity(0, {chosen})
            return {"pinned": True, "platform": "posix", "logical_cpu": chosen}
    return {"pinned": False, "platform": os.name}
