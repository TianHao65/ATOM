# SPDX-License-Identifier: MIT
"""CPU coverage for combinations that use independent MI308X kernels."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ATOM = Path(__file__).resolve().parents[1] / "atom"


def _method(file, name, **deps):
    """Load the production dispatch logic without importing ROCm-only modules."""
    src = ATOM / file
    module = ast.parse(src.read_text())
    body = module
    if "class_name" in deps:
        cls = deps.pop("class_name")
        body = next(
            n for n in body.body if isinstance(n, ast.ClassDef) and n.name == cls
        )
    (fn,) = [
        f for f in ast.walk(body) if isinstance(f, ast.FunctionDef) and f.name == name
    ]
    referenced = {node.id for node in ast.walk(fn) if isinstance(node, ast.Name)}
    helpers = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name in referenced
        and node.name not in deps
        and node is not fn
    ]
    definitions = [*helpers, fn]
    for definition in definitions:
        definition.decorator_list = []
    scope = {"torch": torch, **deps}
    code = compile(ast.Module(body=definitions, type_ignores=[]), str(src), "exec")
    exec(code, scope)  # noqa: S102 - run checked-in source only.
    return scope[name]


@pytest.mark.parametrize(
    "rows,decode,tentative,enabled",
    [
        (1, True, False, True),
        (1, True, True, False),
        (2, True, False, False),
        (1, False, False, False),
    ],
)
def test_mhc_only_for_regular_single_token_decode(rows, decode, tentative, enabled):
    forward = _method("models/deepseek_v41/model.py", "forward", class_name="Block")
    block = Mock(hc_fuse_ptpc=True)
    block.prepare_attention.return_value = (None,) * 5
    state = SimpleNamespace(residual=torch.empty(rows, 4, 5120, dtype=torch.bfloat16))
    step = SimpleNamespace(decode=decode, tentative=tentative)
    forward(block, state, None, step, None)
    assert block.prepare_attention.call_args.kwargs["fuse_ptpc_quant"] is enabled


@pytest.mark.parametrize("post", [False, True])
def test_mhc_fp8_output_contract(post):
    shape = (1, 1, 4, 5120)
    residual = torch.empty(shape, dtype=torch.bfloat16)
    fake = _method("model_ops/deepseek_v41/mhc_pre_delayed.py", "_pre_delayed_fake")
    args = (residual, None, None, None, None, None)
    result = fake(
        *args, fuse_ptpc_quant=True, sublayer_output=residual if post else None
    )
    assert len(result) == (7 if post else 6)
    assert (
        result[-2].shape == (1, 1, 5120) and result[-2].dtype == torch.float8_e4m3fnuz
    )
    assert result[-1].shape == (1, 1, 1) and result[-1].dtype == torch.float32


@pytest.mark.parametrize(
    "rows,decode,expected",
    [
        (2048, False, (1, 1)),
        (8192, False, (1, 0)),
        (128, False, (0, 0)),
        (2048, True, (0, 0)),
    ],
)
def test_bf16_projection_after_csa(monkeypatch, rows, decode, expected):
    # Passing rope=None indicates that the CSA epilogue already rotated the output.
    # Meta tensors exercise the full dimensions without allocating GPU memory.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    per_token = SimpleNamespace(value=1)
    project = _method(
        "models/deepseek_v41/attention.py",
        "_project_out",
        QuantType=SimpleNamespace(per_Token=per_token),
    )
    with torch.device("meta"):
        output = torch.empty(1, rows, 16, 512, dtype=torch.bfloat16)
        wo_b = Mock(
            tp_size=4,
            reduce_results=True,
            params_dtype=torch.float8_e4m3fnuz,
            quant_type=per_token,
            weight=torch.empty(5120, 2048),
            return_value=torch.empty(1, rows, 5120, dtype=torch.bfloat16),
        )
        model = SimpleNamespace(
            heads=16,
            head_dim=512,
            groups=2,
            o_rank=1024,
            _decode_woa_fp8=False,
            _prefill_woa_bmm=Mock(),
            _prefill_wo_b_reduce=Mock(side_effect=lambda x: x),
            wo_a=SimpleNamespace(
                runs_bf16=True, weight=torch.empty(2048, 4096, dtype=torch.bfloat16)
            ),
            wo_b=wo_b,
        )
        step = SimpleNamespace(decode=decode, tentative=False)
        result = project(model, output, None, None, step)
    assert result.shape == (1, rows, 5120)
    assert (
        model._prefill_woa_bmm.call_count,
        model._prefill_wo_b_reduce.call_count,
    ) == expected
    assert bool(wo_b.call_args.kwargs.get("defer_tp_reduce")) == bool(expected[1])


@pytest.mark.parametrize("backend", ["enabled", "disabled", "absent", "declined"])
def test_prefill_wo_b_reduces_exactly_once(backend):
    tensor = torch.empty(2, 5)
    rccl = Mock(disabled=backend == "disabled")
    if backend == "declined":
        rccl.all_reduce.return_value = None
    comm = SimpleNamespace(pynccl_comm=rccl if backend != "absent" else None)
    fallback = Mock()
    reduce = _method(
        "model_ops/deepseek_v41/prefill_wob.py",
        "prefill_wo_b_reduce",
        get_tp_group=lambda: SimpleNamespace(device_communicator=comm),
        tensor_model_parallel_all_reduce=fallback,
    )
    result = reduce(tensor)
    assert rccl.all_reduce.call_count == int(backend in ("enabled", "declined"))
    assert fallback.call_count == int(backend != "enabled")
    assert result is (
        rccl.all_reduce.return_value if backend == "enabled" else fallback.return_value
    )
