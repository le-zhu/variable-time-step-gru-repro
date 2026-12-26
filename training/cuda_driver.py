"""CUDA Driver API loader and NVRTC / nvcc JIT compiler for FP32 fused kernels."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Iterable

import torch

HERE = Path(__file__).resolve().parent
POINTER = ct.c_void_p


def require_cuda_training_environment() -> None:
    """Enforce CUDA GPU availability for training to preserve FP32 fused-kernel precision."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Training requires an NVIDIA CUDA GPU (with NVRTC on Windows or nvcc on Linux) "
            "because all checkpoints are trained with FP32 fused CUDA recurrent kernels. "
            "To evaluate released checkpoints or generate figures on CPU without CUDA, "
            "use the evaluation and plotting scripts in scripts/ and figures/."
        )


def bind(lib, name: str, argtypes: list):
    fn = getattr(lib, name)
    fn.argtypes = argtypes
    fn.restype = ct.c_int
    return fn


def checked(code: int, where: str) -> None:
    if code:
        raise RuntimeError(f"{where} returned CUDA error status {code}")


class GradientList(ct.Structure):
    """By-value kernel parameter holding up to 16 contiguous FP32 gradient pointers."""

    _fields_ = [("pointers", POINTER * 16), ("sizes", ct.c_int * 16), ("count", ct.c_int)]

    def __init__(self, gradients: list[torch.Tensor]) -> None:
        super().__init__()
        if not 0 < len(gradients) <= len(self.sizes):
            raise ValueError(f"Expected 1..16 gradient tensors, got {len(gradients)}")
        self.count = len(gradients)
        for i, g in enumerate(gradients):
            if g.dtype != torch.float32 or not g.is_cuda or not g.is_contiguous():
                raise ValueError("Expected contiguous CUDA FP32 gradient tensors")
            self.pointers[i], self.sizes[i] = g.data_ptr(), g.numel()


def compile_windows_nvrtc(source_bytes: bytes, arch: str, unit_name: bytes = b"kernel.cu") -> bytes:
    torch_lib = Path(torch.__file__).parent / "lib"
    dll = next((p for p in torch_lib.glob("nvrtc64_*.dll") if ".alt." not in p.name), None)
    if dll is None:
        raise RuntimeError("Could not locate nvrtc64_*.dll in PyTorch installation")
    nv = ct.WinDLL(str(dll))
    program = POINTER()
    checked(
        bind(nv, "nvrtcCreateProgram", [ct.POINTER(POINTER), ct.c_char_p, ct.c_char_p, ct.c_int, POINTER, POINTER])(
            ct.byref(program), source_bytes, unit_name, 0, None, None
        ),
        "nvrtcCreateProgram",
    )
    try:
        options = (ct.c_char_p * 2)(f"--gpu-architecture=sm_{arch}".encode(), b"--std=c++17")
        status = bind(nv, "nvrtcCompileProgram", [POINTER, ct.c_int, ct.POINTER(ct.c_char_p)])(
            program, len(options), options
        )
        kind = "ProgramLog" if status else "CUBIN"
        size = ct.c_size_t()
        checked(
            bind(nv, f"nvrtcGet{kind}Size", [POINTER, ct.POINTER(ct.c_size_t)])(program, ct.byref(size)),
            kind,
        )
        blob = ct.create_string_buffer(size.value)
        checked(bind(nv, f"nvrtcGet{kind}", [POINTER, POINTER])(program, blob), kind)
        if status:
            raise RuntimeError(blob.value.decode(errors="replace"))
        return blob.raw
    finally:
        checked(bind(nv, "nvrtcDestroyProgram", [ct.POINTER(POINTER)])(ct.byref(program)), "nvrtcDestroyProgram")


class CudaKernelModule:
    """Compiled CUDA module bound to PyTorch's active device context and stream."""

    def __init__(self, device_index: int, prefix: str, source_bytes: bytes, entrypoints: Iterable[str]) -> None:
        require_cuda_training_environment()
        torch.cuda.init()
        torch.empty(1, device=torch.device("cuda", device_index))
        arch = "".join(map(str, torch.cuda.get_device_capability(device_index)))
        sha = hashlib.sha256(source_bytes).hexdigest()[:16]
        cache_dir = Path(torch.hub.get_dir()).parent / "rategru_fp32_cubin"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cubin = cache_dir / f"{prefix}_{sha}_sm{arch}_{torch.version.cuda}.cubin"

        if not cubin.is_file():
            with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
                out = Path(tmp) / "module.cubin"
                if os.name == "nt":
                    out.write_bytes(compile_windows_nvrtc(source_bytes, arch, f"{prefix}.cu".encode()))
                else:
                    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
                    if not Path(nvcc).is_file() and shutil.which(nvcc) is None:
                        raise RuntimeError("nvcc compiler not found; install CUDA Toolkit to compile training kernels")
                    unit = Path(tmp) / f"{prefix}.cu"
                    unit.write_bytes(source_bytes)
                    subprocess.run(
                        [nvcc, "-std=c++17", "-O3", f"-arch=sm_{arch}", "--cubin", str(unit), "-o", str(out)],
                        check=True,
                    )
                os.replace(out, cubin)

        driver = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
        self.context = POINTER()
        checked(bind(driver, "cuCtxGetCurrent", [ct.POINTER(POINTER)])(ct.byref(self.context)), "cuCtxGetCurrent")
        if not self.context.value:
            raise RuntimeError("PyTorch CUDA context is not active")
        self.set_context = bind(driver, "cuCtxSetCurrent", [POINTER])
        self.module = POINTER()
        checked(
            bind(driver, "cuModuleLoadData", [ct.POINTER(POINTER), POINTER])(
                ct.byref(self.module), cubin.read_bytes()
            ),
            "cuModuleLoadData",
        )
        self.functions = {}
        for fn_name in entrypoints:
            fn = POINTER()
            checked(
                bind(driver, "cuModuleGetFunction", [ct.POINTER(POINTER), POINTER, ct.c_char_p])(
                    ct.byref(fn), self.module, fn_name.encode()
                ),
                fn_name,
            )
            self.functions[fn_name] = fn
        self.launch = bind(
            driver, "cuLaunchKernel", [POINTER, *([ct.c_uint] * 7), POINTER, ct.POINTER(POINTER), POINTER]
        )

    def run(self, name: str, blocks: int, threads: int, *args) -> None:
        checked(self.set_context(self.context), "cuCtxSetCurrent")
        values = []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                arg = POINTER(arg.data_ptr())
            elif isinstance(arg, int):
                arg = ct.c_int(arg)
            elif isinstance(arg, float):
                arg = ct.c_float(arg)
            values.append(arg)
        argv = (POINTER * len(values))(*(ct.addressof(v) for v in values))
        checked(
            self.launch(
                self.functions[name],
                int(blocks),
                1,
                1,
                int(threads),
                1,
                1,
                0,
                torch.cuda.current_stream().cuda_stream,
                argv,
                None,
            ),
            name,
        )


@lru_cache(maxsize=None)
def _cached_cell_module(device_index: int, hidden: int) -> CudaKernelModule:
    if hidden not in (32, 64):
        raise ValueError(f"Unsupported GRU hidden size for fused kernel: {hidden}")
    src = f"#define HIDDEN_SIZE {hidden}\n".encode() + (HERE / "cell.cu").read_bytes()
    return CudaKernelModule(
        device_index,
        f"cell_h{hidden}",
        src,
        ("rollout", "evaluate", "reverse", "gather", "recover_clip_factor"),
    )


def cell_module(hidden: int = 64, device_index: int | None = None) -> CudaKernelModule:
    idx = torch.cuda.current_device() if device_index is None else int(device_index)
    return _cached_cell_module(idx, hidden)


@lru_cache(maxsize=None)
def _cached_dopri_module(device_index: int) -> CudaKernelModule:
    src = b"\n".join((HERE / name).read_bytes() for name in ("ode_flow.cu", "ode_reverse.cu"))
    return CudaKernelModule(device_index, "ode_dopri5", src, ("solve", "reverse", "replay_stages"))


def dopri_module(device_index: int | None = None) -> CudaKernelModule:
    idx = torch.cuda.current_device() if device_index is None else int(device_index)
    return _cached_dopri_module(idx)


@lru_cache(maxsize=None)
def _cached_euler_module(device_index: int) -> CudaKernelModule:
    src = (HERE / "ode_euler.cu").read_bytes()
    return CudaKernelModule(device_index, "ode_euler", src, ("euler_solve", "euler_reverse"))


def euler_module(device_index: int | None = None) -> CudaKernelModule:
    idx = torch.cuda.current_device() if device_index is None else int(device_index)
    return _cached_euler_module(idx)
