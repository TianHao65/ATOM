"""Validate and time the exact production-shaped Q/KV fusion custom op."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from aiter.jit.utils.chip_info import get_gfx_runtime
from bench_decode_wq_b import (
    MODEL_ROOT, N, K, TILE, allocate, compile_candidate, execute, layer_states,
    measure, validate,
)
from bench_decode_wq_b_kv import graph_for, padding_parity
from production import wq_b_rope_kv


def arguments(state, pool):
    return (
        state.query.view(1, 1, K),
        state.weight,
        state.query_scale.view(1, 1, 1),
        state.weight_scale,
        state.cos,
        state.sin,
        state.position,
        state.kv.view(1, 1, 512),
        pool,
        state.step.batch_ids,
        state.step.slots,
        state.geometry.ring_start,
        state.geometry.slot_rows,
    )


def test_fake(state):
    _, pool = allocate(state)
    args = arguments(state, pool)
    op = torch.ops.aiter.dsv41_wq_b_q_rope_kv.default
    mutated = [
        a.name for a in op._schema.arguments if a.alias_info is not None and a.alias_info.is_write
    ]
    if mutated != ["pool"]:
        raise ValueError(f"Expected only a pool mutation, got {mutated}")
    with FakeTensorMode() as mode:
        simulated = [mode.from_tensor(x) if isinstance(x, torch.Tensor) else x for x in args]
        result = op(*simulated)
        if result.shape != (1, 1, N) or result.dtype != torch.bfloat16:
            raise ValueError(f"Unexpected fake result {result.shape}, {result.dtype}")
    return {"result_shape": list(result.shape), "result_dtype": str(result.dtype), "mutates": mutated}


def production_graph(states):
    pools = [allocate(state)[1] for state in states]

    def go():
        outputs = []
        for state, pool in zip(states, pools):
            fused = wq_b_rope_kv.dsv41_wq_b_q_rope_kv(*arguments(state, pool))
            outputs.append((fused.view(1, N), pool))
        return outputs

    go()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = go()
    return graph, outputs


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=40, choices=range(1, 41))
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--replays", type=int, default=64)
    options = parser.parse_args()
    if torch.cuda.device_count() != 1 or get_gfx_runtime() != "gfx942":
        raise RuntimeError("Expected exactly one assigned gfx942 GPU")
    config = json.loads((MODEL_ROOT / "config.json").read_text())["text_config"]
    states = layer_states(config, 0, options.layers)
    for state in states:
        state.step.slots = state.step.slots.to(torch.int32)
    fake_evidence = test_fake(states[0])
    print(f"Fake dispatch: {fake_evidence}", flush=True)
    q = compile_candidate()
    graphs = {
        "baseline": graph_for(states, lambda state, out: execute(state, out, None, True)),
        "fused-q-rope": graph_for(states, lambda state, out: execute(state, out, q, True)),
        "fused-q-and-kv": production_graph(states),
    }
    validation = validate(states, {
        "baseline": graphs["baseline"], "fused-q-rope": graphs["fused-q-and-kv"],
    })
    padding = padding_parity(states, graphs)
    print(f"Validation: bitwise={validation['bitwise_equal']}, idle slots={padding}", flush=True)
    operator_directory = Path(wq_b_rope_kv.__file__).resolve().parent
    result = {
        "params": {"M": 1, "K": K, "N": N, "layers": options.layers, "tile": TILE, "rank": 0,
                   "slot_dtype": "int32", "pos_dtype": "int64"},
        "source_sha256": {
            n: sha256((operator_directory / n).read_bytes()).hexdigest()
            for n in ("wq_b_rope_kv.py", "preshuffle_gemm_q_kv.py")
        },
        "fake": fake_evidence,
        "validation": validation,
        "padding_parity": padding,
        "latency": measure(graphs, options.layers, options.rounds, options.replays),
    }
    (Path("/results") / "decode-wq-b-kv-production.json").write_text(json.dumps(result, indent=2) + "\n")
    print({name: arm["p50_us_per_layer"] for name, arm in result["latency"].items()}, flush=True)


if __name__ == "__main__":
    main()
