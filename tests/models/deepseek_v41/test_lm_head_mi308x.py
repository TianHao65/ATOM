# SPDX-License-Identifier: MIT
"""Exercise both the opt-in head and the unmodified generic LM projection."""

from types import SimpleNamespace

import pytest
import torch


def test_unsupported_head(monkeypatch):
    from atom.model_ops.deepseek_v41 import lm_head_mi308x as lm

    monkeypatch.setenv("ATOM_DSV41_LM_HEAD_MI308X", "1")
    assert lm.pack_head(torch.empty(1, 5120)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires MI308X")
def test_head_projection(monkeypatch):
    props = torch.cuda.get_device_properties(0)
    if (
        getattr(props, "gcnArchName", "").split(":")[0] != "gfx942"
        or props.multi_processor_count != 80
    ):
        pytest.skip("requires 80 CU gfx942")
    import atom.config
    from atom.model_ops.deepseek_v41 import lm_head_mi308x as lm
    from atom.models.deepseek_v41.model import V41ParallelHead

    cfg = SimpleNamespace(
        runner_qualname="atom.model_engine.model_runner.ModelRunner",
        plugin_config=None,
        weight_sync_runner=False,
        enable_rapidserve=False,
        weight_cache_session=None,
    )
    monkeypatch.setattr(atom.config, "get_current_atom_config", lambda: cfg)
    gen = torch.Generator(device="cuda").manual_seed(861)

    def data(rows):
        return torch.randn(
            rows, lm.HIDDEN, dtype=torch.bfloat16, device="cuda", generator=gen
        )

    weight = data(lm.VOCAB_ROWS)
    head = SimpleNamespace(tp_size=4, weight=weight, bias=None)
    monkeypatch.delenv("ATOM_DSV41_LM_HEAD_MI308X", raising=False)
    V41ParallelHead.process_weights_after_loading(head)
    assert head._decode_weight is None
    monkeypatch.setenv("ATOM_DSV41_LM_HEAD_MI308X", "1")
    V41ParallelHead.process_weights_after_loading(head)
    assert head._decode_weight.shape == lm.PACKED
    for _ in range(64):
        x = data(1)
        actual = V41ParallelHead.local_logits(head, x)
        expected = torch.nn.functional.linear(x, weight)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    cfg.weight_sync_runner = True
    V41ParallelHead.process_weights_after_loading(head)
    assert head._decode_weight is None
