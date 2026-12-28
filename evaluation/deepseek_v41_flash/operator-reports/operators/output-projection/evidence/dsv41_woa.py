"""Grouped BF16 output projection candidates for gfx942 Decode M=1."""

import torch
import triton
import triton.language as tl


GROUPS, INPUT, OUTPUT = 2, 4096, 1024


@triton.jit
def _woa_m1_gemv(
    X, W, Output, K: tl.constexpr, N: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    group = tl.program_id(1)
    split = tl.program_id(2)
    col = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = split * BLOCK_K + tl.arange(0, BLOCK_K)
    x = tl.load(X + group * K + k).to(tl.float32)
    w = tl.load(W + (group * N + col[:, None]) * K + k[None, :]).to(tl.float32)
    total = tl.sum(w * x[None, :], axis=1)
    tl.store(Output + (split * 2 + group) * N + col, total)


@triton.jit
def _woa_m1_combine(
    Partial, Output, SCALE, SPLITS: tl.constexpr, N: tl.constexpr,
    BLOCK_N: tl.constexpr, QUANT: tl.constexpr, FP8_LIMIT: tl.constexpr,
):
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    s = tl.arange(0, SPLITS)
    partials = tl.load(Partial + s[:, None] * N + n[None, :])
    result = tl.sum(partials, axis=0).to(tl.bfloat16)
    if QUANT:
        value = result.to(tl.float32)
        absmax = tl.max(tl.abs(value), axis=0)
        scale = absmax * (1.0 / FP8_LIMIT)
        # Match AITER's scale arithmetic and saturating FP8 conversion.
        inv_scale = tl.inline_asm_elementwise(
            "v_rcp_f32 $0, $1", constraints="=v,v", args=[scale],
            dtype=tl.float32, is_pure=True, pack=1,
        )
        value = tl.where(absmax > 0.0, value * inv_scale, 0.0)
        tl.store(Output + n, tl.minimum(tl.maximum(value, -FP8_LIMIT), FP8_LIMIT))
        tl.store(SCALE, scale)
    else:
        tl.store(Output + n, result)


def woa_m1(x, weight, out, block_n, block_k, warps, *, scale=None, partial=None):
    """Write [1,2,1024] contiguous BF16, or the same row with one FP8 scale."""
    splits = INPUT // block_k
    if splits > 1 and partial is None:
        partial = torch.empty((splits, GROUPS * OUTPUT), dtype=torch.float32, device=x.device)
    if scale is not None and splits == 1:
        raise ValueError("Fused per-token quantization requires a split combine")
    _woa_m1_gemv[(OUTPUT // block_n, GROUPS, splits)](
        x, weight, out if splits == 1 else partial, INPUT, OUTPUT, block_n, block_k,
        num_warps=warps,
    )
    if splits > 1:
        block_n = GROUPS * OUTPUT if scale is not None else 128
        _woa_m1_combine[(GROUPS * OUTPUT // block_n,)](
            partial, out, scale, splits, GROUPS * OUTPUT, block_n,
            scale is not None, torch.finfo(out.dtype).max if scale is not None else 0.0,
            num_warps=8 if scale is not None else 4,
        )
    return out
