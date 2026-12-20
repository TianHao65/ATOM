# SPDX-License-Identifier: MIT
"""CPU checks of the MI308X WKV dispatch and actual ATOM row views."""

from types import SimpleNamespace

import torch


def test_decode_wkv_rows(linear_modules, per_channel_config, monkeypatch):
    from atom.model_ops.engram.device import layer

    linear, group = linear_modules
    group.ranks = list(range(4))
    props = SimpleNamespace(gcnArchName="gfx942:sramecc+", multi_processor_count=80)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    monkeypatch.setattr(layer, "get_tp_group", lambda: group)
    monkeypatch.setattr(layer, "use_triton_gemm", lambda: False)
    # Keep the real parameter geometry without allocating a 150 MiB weight.
    with torch.device("meta"):
        op = layer.EngramOp(layer_id=1, quant_config=per_channel_config)
        op.wkv.weight = torch.nn.Parameter(
            torch.empty(25600, 6144, dtype=torch.float8_e4m3fnuz), requires_grad=False
        )
    keys = set(op.state_dict())
    x = SimpleNamespace(
        shape=(1, 6144), ndim=2, dtype=torch.bfloat16, is_cuda=True, device="cuda"
    )
    # Return the actual linear module at the boundary where the GEMM would run.
    monkeypatch.setattr(linear.ReplicatedLinear, "forward", lambda module, _: module)
    calls = []

    def gather(local, *, use_custom, dim):
        assert use_custom and dim == -1
        calls.append(local)
        return local

    group.all_gather = gather
    for rank in range(4):
        group.rank_in_group = rank
        view = op._project_wkv(x)
        assert view is op._project_wkv(x)
        assert view.output_size == 6400
        assert view.weight.shape == (6400, 6144)
        assert view.weight.storage_offset() == rank * 6400 * 6144
        assert view.weight_scale.shape == (6400, 1)
        assert view.weight_scale.storage_offset() == rank * 6400
        assert set(op.state_dict()) == keys
    assert len(calls) == 8
    op.process_weights_after_loading()
    assert op._project_wkv(x) is not view
    assert len(calls) == 9

    x.shape = (2, 6144)
    assert op._project_wkv(x) is op.wkv
    x.shape = (1, 6144)
    group.world_size = 1
    assert op._project_wkv(x) is op.wkv
    group.world_size = 4
    group.ranks = [0, 1]
    assert op._project_wkv(x) is op.wkv
    group.ranks = list(range(4))
    op.process_weights_after_loading()
    props.multi_processor_count = 304
    assert op._project_wkv(x) is op.wkv
    assert len(calls) == 9

    # The production staging wrapper prepends one batch axis.
    class Staged:
        ndim = 3
        shape = (1, 1, 6144)
        dtype = torch.bfloat16
        is_cuda = True
        device = "cuda"

        def __getitem__(self, index):
            assert index == 0
            return x

    def return_full_row(local, *, use_custom, dim):
        assert local.output_size == 6400 and use_custom and dim == -1
        return torch.empty((1, 25600), device="meta")

    group.ranks = list(range(4))
    group.world_size = 4
    props.multi_processor_count = 80
    group.all_gather = return_full_row
    assert op._project_wkv(Staged()).shape == (1, 1, 25600)
