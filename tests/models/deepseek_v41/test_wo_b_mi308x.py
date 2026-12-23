# SPDX-License-Identifier: MIT
"""Compare the single-row reduction and GEMV with the existing MI308X pair."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires MI308X")
def test_packed_reduction_and_gemv():
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle
    from aiter.ops.shuffle import shuffle_weight

    from atom.model_ops.deepseek_v41.wo_b_mi308x import combine_project
    from atom.model_ops.deepseek_v41.woa_m1 import (
        _woa_m1_combine,
        woa_m1_supported_device,
    )

    if not woa_m1_supported_device():
        pytest.skip("Requires 80-CU gfx942")

    rng = torch.Generator(device="cuda").manual_seed(1017)
    dtype = torch.float8_e4m3fnuz
    partial = torch.randn(2, 2048, device="cuda", generator=rng)
    w = torch.randn(5120, 2048, device="cuda", generator=rng).mul_(32).to(dtype)
    weight = shuffle_weight(w, layout=(16, 16))
    scale = torch.rand(5120, 1, device="cuda", generator=rng)
    q = torch.empty(1, 2048, device="cuda", dtype=dtype)
    s = torch.empty(1, 1, device="cuda")

    def reference():
        _woa_m1_combine[(1,)](partial, q, s, 2048, 240.0, num_warps=8)
        return gemm_a8w8_bpreshuffle(q, weight, s, scale, dtype=torch.bfloat16)

    with pytest.raises(ValueError):
        combine_project(partial[:, :-1], weight, scale)
    expected = reference()
    assert torch.equal(combine_project(partial, weight, scale), expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = combine_project(partial, weight, scale)
    for magnitude in (0.0, 0.001, 1.0, 1000.0):
        partial.normal_(generator=rng).mul_(magnitude)
        graph.replay()
        assert torch.equal(actual, reference())
