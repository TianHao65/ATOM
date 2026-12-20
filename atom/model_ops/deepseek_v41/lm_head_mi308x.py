# SPDX-License-Identifier: MIT
"""Single-row vocab projection for the native V4.1 TP4 MI308X runner."""

import ctypes
import functools
import os
import subprocess
import tempfile
from pathlib import Path

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard

VOCAB_ROWS = 32320
HIDDEN = 5120
PACKED = (VOCAB_ROWS // 16, HIDDEN // 32, 4, 16, 8)


@functools.cache
def _library():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "lm_head.so"
        subprocess.run(
            [
                "hipcc",
                "--offload-arch=gfx942",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_suffix(".hip")),
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(path))
    lib.lm_head_mi308x.argtypes = [ctypes.c_void_p] * 4
    lib.lm_head_mi308x.restype = ctypes.c_int
    return lib


def pack_head(weight: torch.Tensor) -> torch.Tensor | None:
    if (
        os.getenv("ATOM_DSV41_LM_HEAD_MI308X") != "1"
        or weight.shape != (VOCAB_ROWS, HIDDEN)
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
    ):
        return None
    props = torch.cuda.get_device_properties(weight.device)
    if (
        getattr(props, "gcnArchName", "").partition(":")[0] != "gfx942"
        or props.multi_processor_count != 80
    ):
        return None
    from atom.config import get_current_atom_config

    cfg = get_current_atom_config()
    if (
        cfg.runner_qualname != "atom.model_engine.model_runner.ModelRunner"
        or cfg.plugin_config is not None
        or cfg.weight_sync_runner
        or cfg.enable_rapidserve
        or cfg.weight_cache_session is not None
    ):
        return None
    _library()
    return (
        weight.detach()
        .reshape(VOCAB_ROWS // 16, 16, HIDDEN // 32, 4, 8)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
    )


def _fake(x: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    return x.new_empty((1, VOCAB_ROWS))


@torch_compile_guard(gen_fake=_fake, mutates_args=[])
def project(x: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    if (
        x.shape != (1, HIDDEN)
        or packed.shape != PACKED
        or not x.is_cuda
        or packed.device != x.device
        or x.dtype != torch.bfloat16
        or packed.dtype != x.dtype
        or not x.is_contiguous()
        or not packed.is_contiguous()
        or x.data_ptr() % 16
        or packed.data_ptr() % 16
    ):
        raise ValueError("Invalid MI308X vocabulary projection operands")
    out = _fake(x, packed)
    with torch.cuda.device(x.device):
        status = _library().lm_head_mi308x(
            x.data_ptr(),
            packed.data_ptr(),
            out.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
    if status:
        raise RuntimeError(
            f"MI308X vocabulary projection failed with HIP error {status}"
        )
    return out
