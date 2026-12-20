# SPDX-License-Identifier: MIT
# Derived from AITER ad0d5e20 csrc-independent Triton mHC reducer.
import triton
import triton.language as tl
from triton.language.extra.hip import libdevice


@triton.jit
def _dpp_sum(x, pattern: tl.constexpr):
    # Match the gfx942 AITER lane exchange and its VALU dependency delay.
    return tl.inline_asm_elementwise(
        "s_nop 1\nv_add_f32_dpp $0, $1, $1 " + pattern + " row_mask:0xf bank_mask:0xf",
        "=v,v",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _normalize_columns(x, eps):
    total = _dpp_sum(_dpp_sum(x, "row_ror:8"), "row_ror:4")
    return libdevice.fast_dividef(x, total + eps)


@triton.jit
def _normalize_rows(x, eps):
    total = _dpp_sum(_dpp_sum(x, "quad_perm:[2,3,0,1]"), "quad_perm:[1,0,3,2]")
    return libdevice.fast_dividef(x, total + eps)


@triton.jit
def _mhc_fused_post_pre_delayed_rmsnorm_reduce_kernel(
    partial_ptr,  # (T, NUM_KSPLIT, 32) fp32
    scale_ptr,  # (3,) fp32
    base_ptr,  # (24,) fp32
    next_pre_ptr,  # (T, 4) fp32
    post_out_ptr,  # (T, 4) fp32
    comb_out_ptr,  # (T, 4, 4) fp32
    layer_input_ptr,  # (T, H) bf16, rescaled in place
    norm_w_ptr,  # (H,) norm weight
    quant_ptr,
    quant_scale_ptr,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult,
    norm_eps,
    H: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    NUM_SINKHORN_ITERS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    FP8_MAX: tl.constexpr,
    VECTOR: tl.constexpr,
    USE_DPP: tl.constexpr,
):
    """Two independent four-wave programs per token, one for gates and one for normalization and FP8."""
    tl.static_assert(H % BLOCK_C == 0, "the norm loop has no column mask")
    KSPLIT_POW2: tl.constexpr = triton.next_power_of_2(NUM_KSPLIT)
    t = tl.program_id(0).to(tl.int64) // 2
    ks = tl.arange(0, KSPLIT_POW2)
    ks_mask = ks < NUM_KSPLIT
    row = (t * NUM_KSPLIT + ks) * 32  # this token's partial rows are contiguous
    r4 = tl.arange(0, 4)
    r16 = tl.arange(0, 16)

    if tl.program_id(0) % 2 == 0:
        pre_p = tl.sum(
            tl.load(
                partial_ptr + row[:, None] + r4[None, :], mask=ks_mask[:, None], other=0.0
            ),
            0,
        )
        post_p = tl.sum(
            tl.load(
                partial_ptr + row[:, None] + 4 + r4[None, :],
                mask=ks_mask[:, None],
                other=0.0,
            ),
            0,
        )
        comb_p = tl.sum(
            tl.load(
                partial_ptr + row[:, None] + 8 + r16[None, :],
                mask=ks_mask[:, None],
                other=0.0,
            ),
            0,
        )
        sq_r = tl.sum(tl.load(partial_ptr + row + 24, mask=ks_mask, other=0.0), 0)

        rstd = tl.math.rsqrt(sq_r * (1.0 / (4 * H)) + rms_eps)
        s0 = tl.load(scale_ptr)
        s1 = tl.load(scale_ptr + 1)
        s2 = tl.load(scale_ptr + 2)
        pre = tl.sigmoid(pre_p * rstd * s0 + tl.load(base_ptr + r4)) + hc_pre_eps
        tl.store(next_pre_ptr + t * 4 + r4, pre)
        post = tl.sigmoid(post_p * rstd * s1 + tl.load(base_ptr + 4 + r4)) * hc_post_mult
        tl.store(post_out_ptr + t * 4 + r4, post)

        # Sinkhorn in the reference's order: row softmax, + eps, / (colsum + eps), then
        # NUM_SINKHORN_ITERS - 1 rounds of / (rowsum + eps), / (colsum + eps); fast_dividef is the
        # hardware reciprocal (v_rcp_f32, 1 ulp) instead of the exact division sequence
        A = tl.reshape(comb_p * rstd * s2 + tl.load(base_ptr + 8 + r16), (4, 4))
        P = tl.exp(A - tl.max(A, axis=1)[:, None])
        P = libdevice.fast_dividef(P, tl.sum(P, axis=1)[:, None]) + hc_sinkhorn_eps
        if USE_DPP:
            # Replicate the 4x4 matrix in every 16-lane row. In each dimension
            # add opposite pairs first, matching the four-wave Triton reduction.
            lane = tl.arange(0, 256)
            mix = tl.gather(tl.reshape(P, (16,)), lane % 16, axis=0)
            mix = _normalize_columns(mix, hc_sinkhorn_eps)
            for _ in tl.static_range(NUM_SINKHORN_ITERS - 1):
                mix = _normalize_rows(mix, hc_sinkhorn_eps)
                mix = _normalize_columns(mix, hc_sinkhorn_eps)
            tl.store(comb_out_ptr + t * 16 + lane, mix, mask=lane < 16)
        else:
            P = libdevice.fast_dividef(P, tl.sum(P, axis=0)[None, :] + hc_sinkhorn_eps)
            for _ in range(NUM_SINKHORN_ITERS - 1):
                P = libdevice.fast_dividef(
                    P, tl.sum(P, axis=1)[:, None] + hc_sinkhorn_eps
                )
                P = libdevice.fast_dividef(
                    P, tl.sum(P, axis=0)[None, :] + hc_sinkhorn_eps
                )
            tl.store(comb_out_ptr + t * 16 + r16, tl.reshape(P, (16,)))

    else:
        sq_x = tl.sum(tl.load(partial_ptr + row + 25, mask=ks_mask, other=0.0), 0)
        rstd_n = tl.math.rsqrt(sq_x * (1.0 / H) + norm_eps)
        if VECTOR:
            cols = tl.arange(0, triton.next_power_of_2(H))
            live = cols < H
            xp = layer_input_ptr + t * H + cols
            xv = tl.load(xp, mask=live, other=0).to(tl.float32)
            w = tl.load(norm_w_ptr + cols, mask=live, other=0).to(tl.float32)
            rounded = ((xv * rstd_n) * w).to(tl.bfloat16)
            tl.store(xp, rounded, mask=live)
            values = rounded.to(tl.float32)
            absmax = tl.max(tl.abs(values), axis=0)
        else:
            lane_max = tl.full((BLOCK_C,), 0.0, tl.float32)
            for c0 in range(0, H, BLOCK_C):
                cols = c0 + tl.arange(0, BLOCK_C)
                xp = layer_input_ptr + t * H + cols
                xv = tl.load(xp).to(tl.float32)
                w = tl.load(norm_w_ptr + cols).to(tl.float32)
                rounded = ((xv * rstd_n) * w).to(tl.bfloat16)
                tl.store(xp, rounded)
                lane_max = tl.maximum(lane_max, tl.abs(rounded.to(tl.float32)))
            absmax = tl.max(lane_max, axis=0)

        scale = absmax * (1.0 / FP8_MAX)
        reciprocal = tl.inline_asm_elementwise(
            "v_rcp_f32 $0, $1",
            constraints="=v,v",
            args=[scale],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        tl.store(quant_scale_ptr + t, scale)
        # gfx942 AITER stores the negative finite limit (0xff) for an all-zero row.
        if VECTOR:
            scaled = values * reciprocal
            clamped = tl.where(
                scale > 0, tl.minimum(tl.maximum(scaled, -FP8_MAX), FP8_MAX), -FP8_MAX
            )
            tl.store(quant_ptr + t * H + cols, clamped, mask=live)
        else:
            for c0 in range(0, H, BLOCK_C):
                cols = c0 + tl.arange(0, BLOCK_C)
                values = tl.load(layer_input_ptr + t * H + cols).to(tl.float32)
                scaled = values * reciprocal
                clamped = tl.where(
                    scale > 0, tl.minimum(tl.maximum(scaled, -FP8_MAX), FP8_MAX), -FP8_MAX
                )
                tl.store(quant_ptr + t * H + cols, clamped)
