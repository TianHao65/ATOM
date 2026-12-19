# SPDX-License-Identifier: MIT
"""Single-row router with the partitioning of the ROCm 7.2.4 MI308X gate."""
import ctypes
import functools
import os
import subprocess
import tempfile
from pathlib import Path

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard


@functools.cache
def _library():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "gate.so"
        subprocess.run(
            ["hipcc", "--offload-arch=gfx942", "-std=c++17", "-O3",
             "-fPIC", "-shared", str(Path(__file__).with_suffix(".hip")), "-o", str(path)],
            check=True,
        )
        lib = ctypes.CDLL(str(path))
    lib.router_mi308x.argtypes = [ctypes.c_void_p] * 4
    lib.router_mi308x.restype = ctypes.c_int
    return lib


def pack_gate(weight):
    if os.getenv("ATOM_DSV41_ROUTER_MI308X") != "1" or not weight.is_cuda:
        return None
    if weight.shape != (384, 5120) or weight.dtype != torch.bfloat16:
        return None
    props = torch.cuda.get_device_properties(weight.device)
    if props.gcnArchName.split(":")[0] != "gfx942" or props.multi_processor_count != 80:
        return None
    from atom.config import get_current_atom_config
    runtime = get_current_atom_config()
    if (runtime.runner_qualname != "atom.model_engine.model_runner.ModelRunner"
            or runtime.weight_sync_runner or runtime.enable_rapidserve
            or runtime.plugin_config is not None or runtime.weight_cache_session is not None):
        return None
    _library()
    return weight.detach().reshape(24, 16, 160, 4, 8).permute(0, 2, 3, 1, 4).contiguous()


def _fake(x: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    return x.new_empty((1, 384))


@torch_compile_guard(gen_fake=_fake, mutates_args=[])
def packed_logits(x: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    if (x.shape != (1, 5120) or x.dtype != torch.bfloat16 or not x.is_cuda
            or packed.shape != (24, 160, 4, 16, 8) or packed.dtype != x.dtype
            or packed.device != x.device or not x.is_contiguous() or not packed.is_contiguous()
            or x.data_ptr() % 16 or packed.data_ptr() % 16):
        raise ValueError("Invalid MI308X gate operands")
    out = _fake(x, packed)
    with torch.cuda.device(x.device):
        status = _library().router_mi308x(
            x.data_ptr(), packed.data_ptr(), out.data_ptr(), torch.cuda.current_stream().cuda_stream
        )
    if status:
        raise RuntimeError(f"MI308X router HIP error {status}")
    return out
