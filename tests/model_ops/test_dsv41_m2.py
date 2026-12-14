# SPDX-License-Identifier: MIT
"""CPU checks for the DeepSeek-V4.1 mixed-expert TP4 path."""

import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def test_mixed_experts_require_opt_in_and_fp4ptpc(atom_modules, monkeypatch):
    from atom import quant_spec as quant

    fp8 = torch.float8_e4m3fnuz
    monkeypatch.setattr(quant, "d_dtypes", {"fp8": fp8, "fp4x2": torch.uint8})
    shared = quant.LayerQuantConfig(quant.QuantType.per_Token, fp8)
    routed = quant.LayerQuantConfig(quant.QuantType.per_1x32, torch.uint8)
    hf = SimpleNamespace(model_type="deepseek_v41_text", fp4ptpc=True)
    monkeypatch.delenv("ATOM_DSV41_LUOCHENG_MOE", raising=False)
    assert not quant.fuses_ptpc_shared_into_m2(hf, shared, routed)
    monkeypatch.setenv("ATOM_DSV41_LUOCHENG_MOE", "mega_tp_m2")
    assert quant.fuses_ptpc_shared_into_m2(hf, shared, routed)
    assert not quant.fuses_ptpc_shared_into_m2(hf, shared, shared)
    hf.fp4ptpc = False
    assert not quant.fuses_ptpc_shared_into_m2(hf, shared, routed)
    hf.model_type = "deepseek_v4"
    assert not quant.dsv41_m2_requested(hf)


def test_shared_staging_requires_complete_checkpoint(atom_modules):
    staging = importlib.import_module("atom.model_ops.fused_moe.shared_expert_staging")
    obj = object.__new__(staging.SharedExpertStaging)
    obj.ptpc, obj.num_shared, obj.shared_lo = True, 1, 384
    layer = SimpleNamespace(prefix="layers.0.ffn.experts")
    weights = torch.tensor([[1.0, -0.0]]).to(torch.float8_e4m3fn)
    obj.staged = {
        "w13_weight": weights.clone(),
        "w13_weight_scale": torch.tensor([[2.0]]),
        "w2_weight": weights.clone(),
        "w2_weight_scale": torch.tensor([[3.0]]),
    }
    obj.loaded = set()
    with pytest.raises(RuntimeError, match="not loaded"):
        obj.take_ptpc(layer)
    obj.loaded = {
        (name, 384, shard)
        for name in obj.staged
        for shard in (("w1", "w3") if name.startswith("w13") else ("w2",))
    }
    w13, s13, w2, s2 = obj.take_ptpc(layer)
    assert w13.dtype == w2.dtype == torch.float8_e4m3fnuz
    assert (w13.float() * s13).tolist() == [2.0, 0.0]
    assert (w2.float() * s2).tolist() == [3.0, 0.0]
    with pytest.raises(RuntimeError, match="already consumed"):
        obj.take_ptpc(layer)


@pytest.mark.parametrize(
    "rows,prefill,fused",
    [(1, False, True), (1, True, False), (128, True, False), (2, False, False)],
)
def test_only_m1_decode_fuses_the_sum(atom_modules, monkeypatch, rows, prefill, fused):
    m2 = importlib.import_module("atom.model_ops.fused_moe.dsv41_mega_tp_m2")
    ctx = SimpleNamespace(context=SimpleNamespace(is_prefill=prefill))
    monkeypatch.setattr(m2, "get_forward_context", lambda: ctx)
    reduce = Mock(return_value="reduced")
    monkeypatch.setattr(m2, "tensor_model_parallel_all_reduce", reduce)
    layer = SimpleNamespace(
        mega_tp_m2=Mock(return_value="fused"),
        mega_tp_m2_local_forward=Mock(return_value="partial"),
    )
    x = torch.zeros((rows, 8), dtype=torch.bfloat16)
    method = object.__new__(m2.Dsv41M2Method)
    result = method.apply(layer, x, "weights", "ids")
    if fused:
        layer.mega_tp_m2.assert_called_once_with(x, "weights", "ids")
        layer.mega_tp_m2_local_forward.assert_not_called()
        reduce.assert_not_called()
        assert result == "fused"
    else:
        layer.mega_tp_m2.assert_not_called()
        layer.mega_tp_m2_local_forward.assert_called_once()
        reduce.assert_called_once_with("partial")
        assert result == "reduced"


def test_m2_allocates_unpadded_checkpoint_layers(atom_modules, monkeypatch):
    from conftest import atom_config_double

    from atom import quant_spec as quant
    from atom.config import use_custom_atom_config

    moe = atom_modules.moe
    m2 = importlib.import_module("atom.model_ops.fused_moe.dsv41_mega_tp_m2")
    hf = SimpleNamespace(model_type="deepseek_v41_text", fp4ptpc=True)
    cfg = atom_config_double(
        hf_config=hf,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        torch_dtype=torch.bfloat16,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    fp8 = torch.float8_e4m3fnuz
    monkeypatch.setattr(quant, "d_dtypes", {"fp8": fp8, "fp4x2": torch.uint8})
    shared = quant.LayerQuantConfig(quant.QuantType.per_Token, fp8)
    routed = quant.LayerQuantConfig(quant.QuantType.per_1x32, torch.uint8)
    spec = SimpleNamespace(
        online_quant=False,
        get_layer_quant_config=lambda key, **kw: shared if "shared" in key else routed,
    )
    monkeypatch.setenv("ATOM_DSV41_LUOCHENG_MOE", "mega_tp_m2")
    monkeypatch.setattr(m2, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(moe, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(moe, "init_aiter_topK_meta_data", Mock())
    monkeypatch.setattr(moe, "get_dp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(moe, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0))
    ps = importlib.import_module("aiter.dist.parallel_state")
    monkeypatch.setattr(ps, "get_prefill_context_model_parallel_world_size", lambda: 1)
    args = {
        "num_experts": 384,
        "top_k": 6,
        "hidden_size": 5120,
        "intermediate_size": 2304,
        "reduce_results": False,
        "quant_config": spec,
        "tp_size": 4,
        "dp_size": 1,
        "prefix": "layers.0.ffn.experts",
        "config": SimpleNamespace(n_shared_experts=1),
        "pad_align": 128,
        "enable_comm_fused": True,
        "mxfp4_fp8_activations": True,
    }
    with use_custom_atom_config(cfg), torch.device("meta"):
        layer = moe.FusedMoE(**args)
        assert isinstance(layer.quant_method, m2.Dsv41M2Method)
        assert layer.w13_weight.shape == (385, 1152, 2560)
        assert layer.w2_weight.shape == (385, 5120, 288)
        assert layer.shared_expert_staging.ptpc
        assert layer._comm_fused_moe is None
        spec.online_quant = True
        with pytest.raises(ValueError, match="Omit --online_quant_config"):
            moe.FusedMoE(**args)
        spec.online_quant = False
        args["tp_size"] = 2
        with pytest.raises(ValueError, match="TP4"):
            moe.FusedMoE(**args)
