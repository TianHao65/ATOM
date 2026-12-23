# SPDX-License-Identifier: MIT
"""Check the target-only single-row Wqkv projection and its graph replay."""

from types import SimpleNamespace

import pytest
import torch


def test_non_target_rows():
    from atom.model_ops.deepseek_v41 import qkv_mi308x as qkv

    step = SimpleNamespace(decode=False, tentative=False, running_tokens=1)
    x, sx = torch.empty(1, 5120), torch.ones(1)
    assert qkv.try_project(None, x, sx, step, split=1) is None
    step.decode = True
    step.tentative = True
    assert qkv.try_project(None, x, sx, step, split=1) is None
    step.tentative = False
    assert qkv.try_project(None, None, sx, step, split=1) is None
    assert qkv.try_project(None, x, None, step, split=1) is None
    step.running_tokens = 2
    assert qkv.try_project(None, x, sx, step, split=1) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires MI308X")
def test_qkv_mi308x(monkeypatch):
    props = torch.cuda.get_device_properties(0)
    if (
        getattr(props, "gcnArchName", "").split(":")[0] != "gfx942"
        or props.multi_processor_count != 80
    ):
        pytest.skip("requires 80 CU gfx942")
    from aiter import QuantType, dtypes, get_hip_quant
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle
    from aiter.ops.shuffle import shuffle_weight

    import atom.config
    from atom.model_ops.deepseek_v41 import qkv_mi308x as qkv

    cfg = SimpleNamespace(
        runner_qualname="atom.model_engine.model_runner.ModelRunner",
        plugin_config=None,
        weight_sync_runner=False,
        enable_rapidserve=False,
        weight_cache_session=None,
    )
    monkeypatch.setattr(atom.config, "get_current_atom_config", lambda: cfg)
    gen = torch.Generator(device="cuda").manual_seed(812)

    def quantized(rows):
        values = torch.randn(
            rows, qkv.HIDDEN, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        return get_hip_quant(QuantType.per_Token)(values, quant_dtype=dtypes.fp8)

    w, sw = quantized(qkv.ROWS)
    packed = shuffle_weight(w, layout=(16, 16))
    linear = SimpleNamespace(
        quant_type=QuantType.per_Token,
        native_a8_group_rows=None,
        params_dtype=dtypes.fp8,
        runs_bf16=False,
        bias=None,
        input_size=5120,
        output_sizes=[1280, 512],
        weight=packed,
        weight_scale=sw,
    )
    step = SimpleNamespace(decode=True, tentative=False, running_tokens=1)
    x, sx = quantized(1)
    assert qkv.prepare(linear, "off") is None
    cfg.weight_sync_runner = True
    assert qkv.prepare(linear, "1") is None
    cfg.weight_sync_runner = False
    for mode in ("1", "split8"):
        project = qkv.prepare(linear, mode)
        assert project is not None
        assert project(linear, x.float(), sx, step) is None
        assert project(linear, x[None, None], sx, step) is None
        project(linear, x, sx, step)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = project(linear, x, sx, step)
            staged = project(linear, x[None], sx[None], step)
        assert staged.shape == (1, 1, qkv.ROWS)
        for _ in range(12):
            x_new, sx_new = quantized(1)
            x.copy_(x_new)
            sx.copy_(sx_new)
            graph.replay()
            expected = gemm_a8w8_bpreshuffle(x, packed, sx, sw, dtype=dtypes.bf16)
            assert torch.equal(staged[0], out)
            if mode == "1":
                assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
            else:
                torch.testing.assert_close(out, expected, atol=2e-3, rtol=0.01)
