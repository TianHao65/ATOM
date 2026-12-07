# SPDX-License-Identifier: MIT
"""Experimental gfx942 M1 TP4 wq_b with Q RoPE after BF16 rounding."""

from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
import logging
from pathlib import Path
import sys

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg

logger = logging.getLogger("atom")


@cache
def _compile_wq_b_rope():
    module_name = "aiter.ops.flydsl.kernels.preshuffle_gemm_q_rope"
    source = Path(__file__).resolve().with_name("preshuffle_gemm_q_rope.py")
    spec = spec_from_file_location(module_name, source)
    module = module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.compile_preshuffle_gemm(
        N=8192, K=1280, tile_m=16, tile_n=64, tile_k=256, waves_per_eu=4, q_rope=True
    )


def _fake(q, weight, query_scale, weight_scale, cos, sin, positions):
    return torch.empty((*q.shape[:-1], 8192), device=q.device, dtype=torch.bfloat16)


@cache
def _dummy_tensors(device):
    return (
        torch.empty((0,), device=device, dtype=torch.int32),
        torch.empty((0,), device=device, dtype=torch.bfloat16),
    )


@cache
def _log_dispatch():
    logger.info("DeepSeek-V4.1 Decode wq_b Q RoPE epilogue enabled (TP4 M1 FP8, BF16 KV)")


@torch_compile_guard(mutates_args=[], gen_fake=_fake)
def dsv41_wq_b_q_rope(
    q: torch.Tensor,
    weight: torch.Tensor,
    query_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    out = _fake(q, weight, query_scale, weight_scale, cos, sin, positions)
    dummy_i32, dummy_bf16 = _dummy_tensors(q.device)
    _run_compiled(
        _compile_wq_b_rope(),
        out.view(-1),
        out.view(-1),
        dummy_i32,
        q.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        query_scale.view(-1),
        weight_scale.view(-1),
        dummy_bf16,
        cos.view(-1),
        sin.view(-1),
        positions.view(-1),
        1,
        8192,
        current_stream_arg(),
    )
    _log_dispatch()
    return out
