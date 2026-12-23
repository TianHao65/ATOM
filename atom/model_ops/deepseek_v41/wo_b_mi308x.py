# SPDX-License-Identifier: MIT
"""Consume packed wo_a partials directly in the TP4 wo_b GEMV on MI308X."""

import ctypes
import functools
import logging
import subprocess
import tempfile
from pathlib import Path

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.model_ops.communication_op import tensor_model_parallel_all_reduce
from atom.model_ops.deepseek_v41.woa_m1 import _woa_m1_packed_gemv


@functools.cache
def _library():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "wo_b.so"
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
    lib.launch_wo_b.argtypes = [ctypes.c_void_p] * 5
    lib.launch_wo_b.restype = ctypes.c_int
    return lib


def prepare(linear):
    """Called only on the existing static MI308X TP4 packed wo_a path."""
    from atom.model_ops.linear import weight_is_stored_preshuffled

    if (
        linear.tp_size != 4
        or linear.tp_dim != 1
        or not linear.reduce_results
        or linear.is_output_padded
        or linear.bias is not None
        or linear.native_a8_group_rows is not None
        or not weight_is_stored_preshuffled(linear.quant_type, linear.params_dtype)
    ):
        return None
    _library()
    return project_out


def _supported(partial, w, s):
    return (
        partial.is_cuda
        and partial.shape == (2, 2048)
        and w.shape == (5120, 2048)
        and s.numel() == 5120
        and w.dtype == torch.float8_e4m3fnuz
        and partial.dtype == s.dtype == torch.float32
        and partial.device == w.device == s.device
        and all(t.is_contiguous() for t in (partial, w, s))
        and partial.data_ptr() % 16 == w.data_ptr() % 16 == 0
    )


def _fake(partial, w, s):
    return partial.new_empty((1, 5120), dtype=torch.bfloat16)


@torch_compile_guard(gen_fake=_fake, mutates_args=[])
def combine_project(
    partial: torch.Tensor, w: torch.Tensor, s: torch.Tensor
) -> torch.Tensor:
    if not _supported(partial, w, s):
        raise ValueError("Invalid MI308X wo_b operands")
    out = _fake(partial, w, s)
    with torch.cuda.device(partial.device):
        status = _library().launch_wo_b(
            partial.data_ptr(),
            w.data_ptr(),
            s.data_ptr(),
            out.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
    if status:
        raise RuntimeError(f"MI308X wo_b failed with HIP error {status}")
    return out


@functools.cache
def _log_dispatch():
    logging.getLogger(__name__).info("MI308X wo_b: fused wo_a reduction and FP8 GEMV")


def project_out(x, wa, sa, linear):
    # Caller verifies a single target token and a BF16 packed wo_a input.
    partial = torch.empty((2, 2048), dtype=torch.float32, device=x.device)
    if not _supported(partial, linear.weight, linear.weight_scale):
        return None
    _log_dispatch()
    _woa_m1_packed_gemv[(128, 2, 2)](x, wa, sa, partial, num_warps=4)
    local = combine_project(partial, linear.weight, linear.weight_scale)
    return tensor_model_parallel_all_reduce(local)
