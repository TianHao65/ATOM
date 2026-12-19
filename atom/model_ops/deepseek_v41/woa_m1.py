# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1 TP4 BF16 grouped GEMV and per-token FP8 quantization on MI308X."""

import torch
import triton
import triton.language as tl


def woa_m1_supported_device() -> bool:
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return (
        getattr(props, "gcnArchName", "").partition(":")[0] == "gfx942"
        and props.multi_processor_count == 80
    )


@triton.jit
def _woa_m1_gemv(
    X, W, Partial, K: tl.constexpr, N: tl.constexpr, BLOCK_N: tl.constexpr
):
    group = tl.program_id(1)
    split = tl.program_id(2)
    col = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = split * (K // 2) + tl.arange(0, K // 2)
    x = tl.load(X + group * K + k).to(tl.float32)
    w = tl.load(W + (group * N + col[:, None]) * K + k[None, :]).to(tl.float32)
    result = tl.sum(w * x[None, :], axis=1)
    tl.store(Partial + (split * 2 + group) * N + col, result)


def pack_woa_m1(weight: torch.Tensor, scale: torch.Tensor):
    """Retain the checkpoint's TP4 shard before the normal BF16 expansion."""
    if not (
        weight is not None
        and scale is not None
        and weight.is_cuda
        and weight.device == scale.device
        and weight.dtype == torch.float8_e4m3fn
        and scale.dtype == torch.float8_e8m0fnu
        and weight.shape == (2048, 4096)
        and scale.shape == (64, 128)
    ):
        return None, None

    # A stride divisible by 8 but not 16 gives Triton the same eight-wide
    # vectorization and reduction order as the BF16 kernel on gfx942.
    codes = torch.empty((2048, 4104), dtype=torch.uint8, device=weight.device)
    live = codes[:, :4096]
    live.copy_(weight.detach().view(torch.uint8))
    # FN -0 is FNUZ NaN. Every other finite code has half its FN value
    # in FNUZ, so double each exact power-of-two scale, in FP32.
    live.masked_fill_(live == 128, 0)
    scales = scale.detach().float().contiguous() * 2.0
    return codes.view(torch.float8_e4m3fnuz), scales


@triton.jit
def _woa_m1_packed_gemv(X, W, S, Partial):
    group = tl.program_id(1)
    split = tl.program_id(2)
    row = group * 1024 + tl.program_id(0) * 8
    n = row + tl.arange(0, 8)
    k = split * 2048 + tl.arange(0, 2048)
    # The eight output channels share one 32x32 scale per 32 input channels.
    x = tl.load(X + group * 4096 + k).to(tl.float32)
    scale = tl.load(S + (row // 32) * 128 + k // 32)
    w = tl.load(W + n[:, None] * 4104 + k[None, :]).to(tl.float32)
    y = w * (x * scale)[None, :]
    tl.store(Partial + split * 2048 + n, tl.sum(y, axis=1))


@triton.jit
def _woa_m1_combine(Partial, Output, Scale, N: tl.constexpr, FP8_MAX: tl.constexpr):
    # One program owns both output groups: wo_b needs one scale for the full row.
    n = tl.arange(0, N)
    partials = tl.load(Partial + tl.arange(0, 2)[:, None] * N + n[None, :])
    y = tl.sum(partials, axis=0).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(y), axis=0)
    scale = amax * (1.0 / FP8_MAX)
    # Match the reciprocal and saturation in AITER's dynamic per-token quantizer.
    inv_scale = tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1",
        constraints="=v,v",
        args=[scale],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    quantized = tl.where(amax > 0.0, y * inv_scale, 0.0)
    tl.store(Output + n, tl.minimum(tl.maximum(quantized, -FP8_MAX), FP8_MAX))
    tl.store(Scale, scale)


def woa_m1_fp8(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor | None = None
):
    """Project two BF16 input groups and quantize their joined output row.

    The input is [1, 2, 4096]. Pass a [2, 1024, 4096] BF16 weight or the
    padded FNUZ weight and FP32 scales returned by ``pack_woa_m1``. Return the
    [1, 2048] E4M3FNUZ row and its shared [1, 1] FP32 scale for ``wo_b``.
    """
    partial = torch.empty((2, 2048), dtype=torch.float32, device=x.device)
    out = torch.empty((1, 2048), dtype=torch.float8_e4m3fnuz, device=x.device)
    scale = torch.empty((1, 1), dtype=torch.float32, device=x.device)
    if weight_scale is None:
        _woa_m1_gemv[(1024 // 4, 2, 2)](x, weight, partial, 4096, 1024, 4, num_warps=4)
    else:
        _woa_m1_packed_gemv[(1024 // 8, 2, 2)](
            x, weight, weight_scale, partial, num_warps=4
        )
    _woa_m1_combine[(1,)](
        partial, out, scale, 2048, torch.finfo(out.dtype).max, num_warps=8
    )
    return out, scale
