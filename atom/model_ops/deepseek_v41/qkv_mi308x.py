# SPDX-License-Identifier: MIT
"""FP8 Wqkv_a for one target decode row on MI308X TP4."""

import ctypes
import functools
import logging
import subprocess
import tempfile
from pathlib import Path

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard

ROWS = 1792
HIDDEN = 5120


@functools.cache
def _library():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "qkv.so"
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
    lib.qkv_mi308x.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 6
    lib.qkv_mi308x.restype = ctypes.c_int
    return lib


def prepare(linear, mode):
    """Resolve the native per-token weight layout before graph capture."""
    from aiter import QuantType

    from atom.config import get_current_atom_config
    from atom.model_ops.linear import weight_is_stored_preshuffled

    split = {"1": 1, "split8": 8}.get(mode)
    cfg = get_current_atom_config()
    if (
        split is None
        or cfg.runner_qualname != "atom.model_engine.model_runner.ModelRunner"
        or cfg.plugin_config is not None
        or cfg.weight_sync_runner
        or cfg.enable_rapidserve
        or cfg.weight_cache_session is not None
        or linear.quant_type.value != QuantType.per_Token.value
        or linear.native_a8_group_rows is not None
        or linear.runs_bf16
        or linear.params_dtype != torch.float8_e4m3fnuz
        or linear.bias is not None
        or getattr(linear, "input_scale", None) is not None
        or list(linear.output_sizes) != [1280, 512]
        or linear.input_size != HIDDEN
        or not weight_is_stored_preshuffled(linear.quant_type, linear.params_dtype)
    ):
        return None
    _library()
    return functools.partial(try_project, split=split)


@functools.cache
def _log_dispatch(split):
    logging.getLogger(__name__).info("MI308X Wqkv_a: one-row FP8 decode, split=%d", split)


def try_project(linear, x, sx, step, *, split):
    if (
        x is None
        or sx is None
        or not step.decode
        or step.tentative
        or step.running_tokens != 1
        or x.shape not in ((1, HIDDEN), (1, 1, HIDDEN))
        or not x.is_contiguous()
    ):
        return None
    # Native V4.1 stages a single request as [batch, tokens, hidden].
    # Project one contiguous row and retain the leading axes for both readers.
    row = x.view(1, HIDDEN)
    if not _supported(row, linear.weight, sx, linear.weight_scale):
        return None
    _log_dispatch(split)
    out = project_wqkv_mi308x(row, linear.weight, sx, linear.weight_scale, split)
    return out.view(*x.shape[:-1], ROWS)


def _supported(x, w, sx, sw):
    return (
        x.is_cuda
        and x.shape == (1, HIDDEN)
        and w.shape == (ROWS, HIDDEN)
        and sx.numel() == 1
        and sw.numel() == ROWS
        and x.dtype == w.dtype == torch.float8_e4m3fnuz
        and sx.dtype == sw.dtype == torch.float32
        and x.device == w.device == sx.device == sw.device
        and all(t.is_contiguous() for t in (x, w, sx, sw))
        and x.storage_offset() % 16 == w.storage_offset() % 16 == 0
    )


def _fake(x, w, sx, sw, split):
    return x.new_empty((1, ROWS), dtype=torch.bfloat16)


@torch_compile_guard(gen_fake=_fake, mutates_args=[])
def project_wqkv_mi308x(
    x: torch.Tensor, w: torch.Tensor, sx: torch.Tensor, sw: torch.Tensor, split: int
) -> torch.Tensor:
    if not _supported(x, w, sx, sw) or x.data_ptr() % 16 or w.data_ptr() % 16:
        raise ValueError("Invalid MI308X QKV operands")
    out = _fake(x, w, sx, sw, split)
    with torch.cuda.device(x.device):
        status = _library().qkv_mi308x(
            split,
            x.data_ptr(),
            w.data_ptr(),
            sx.data_ptr(),
            sw.data_ptr(),
            out.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
    if status:
        raise RuntimeError(f"MI308X QKV projection failed with HIP error {status}")
    return out
