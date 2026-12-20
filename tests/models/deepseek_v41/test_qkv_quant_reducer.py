# SPDX-License-Identifier: MIT
"""The MI308X DPP sequence must preserve all four-wave reducer outputs."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires MI308X")
def test_dpp_matches_four_wave_reductions():
    props = torch.cuda.get_device_properties(0)
    if (
        getattr(props, "gcnArchName", "").split(":")[0] != "gfx942"
        or props.multi_processor_count != 80
    ):
        pytest.skip("requires 80-CU gfx942")

    from atom.model_ops.deepseek_v41.qkv_quant_reducer import (
        _mhc_fused_post_pre_delayed_rmsnorm_reduce_kernel as reduce_mhc,
    )

    gen = torch.Generator(device="cuda").manual_seed(127)
    hidden, splits = 5120, 160

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda")

    scale = rand(3)
    bias = rand(24)
    norm = rand(hidden).bfloat16()
    layer = rand(hidden).bfloat16()

    def run(partial, dpp):
        pre, post, comb = (torch.empty(n, device="cuda") for n in (4, 4, 16))
        data = layer.clone()
        codes = torch.empty_like(data, dtype=torch.float8_e4m3fnuz)
        step = torch.empty(1, device="cuda")
        reduce_mhc[(2,)](
            partial,
            scale,
            bias,
            pre,
            post,
            comb,
            data,
            norm,
            codes,
            step,
            1e-6,
            1e-6,
            1e-6,
            2.0,
            1e-6,
            H=hidden,
            NUM_KSPLIT=splits,
            NUM_SINKHORN_ITERS=20,
            BLOCK_C=1024,
            FP8_MAX=torch.finfo(codes.dtype).max,
            VECTOR=True,
            USE_DPP=dpp,
            num_warps=4,
        )
        return pre, post, comb, data, codes, step

    for i in range(64):
        partial = rand(splits, 32)
        partial[:, 24:26] = partial[:, 24:26].abs() * 32
        partial[:, :24] *= 2.0 ** (i % 13 - 6)
        if i == 0:
            partial.zero_()
        for expected, actual in zip(
            run(partial, False), run(partial, True), strict=True
        ):
            assert torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))
