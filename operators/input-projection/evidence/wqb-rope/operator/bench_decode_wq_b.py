"""Compare the actual M1 TP4 A8W8 wq_b and KV-ring chain with Q RoPE in the GEMV."""

from argparse import ArgumentParser
import hashlib
from importlib import import_module
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
import sys
import time
from types import SimpleNamespace

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle_flydsl
from aiter.ops.shuffle import shuffle_weight
from atom.model_ops.attentions.pool_layout.v4_pool_geometry import WindowParams
from atom.model_ops.deepseek_v41.rope_window import rope_quant_window
from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding
from atom.model_ops.utils import normalize_e4m3fn_to_e4m3fnuz

from checkpoint import Checkpoint, load_tp_slice


N, K, H, D, ROPE = 8192, 1280, 16, 512, 64
TRAINED_POSITION = 100_000
TOKEN_POSITIONS = (0, 127, 128, 99999, 100000)
BASE = {"kernelName": "flydsl_bpreshuflle_16x64x256_F8_F8_B16_0x4x0x2_default"}
TILE = {"tile_m": 16, "tile_n": 64, "tile_k": 256, "waves_per_eu": 4}
MODEL_ROOT = Path("/model")


def compile_candidate():
    module_name = "aiter.ops.flydsl.kernels.preshuffle_gemm_q_rope"
    source = Path(__file__).resolve().with_name("preshuffle_gemm_q_rope.py")
    spec = spec_from_file_location(module_name, source)
    module = module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.compile_preshuffle_gemm(N=N, K=K, q_rope=True, **TILE)


def rotaries(config):
    common = (ROPE, TRAINED_POSITION + 1)
    scaling = config["rope_scaling"]
    global_rope = RotaryEmbedding(
        *common, base=config["compress_rope_theta"],
        original_length=scaling["original_max_position_embeddings"],
        factor=scaling["factor"], beta_fast=scaling["beta_fast"],
        beta_slow=scaling["beta_slow"],
    ).cuda()
    window_rope = RotaryEmbedding(*common, base=config["rope_theta"]).cuda()
    return global_rope, window_rope


def layer_states(config, rank, count):
    checkpoint = Checkpoint(MODEL_ROOT)
    generator = torch.Generator(device="cuda").manual_seed(61027)
    global_rope, window_rope = rotaries(config)
    geometry = WindowParams(ring_start=19, slot_rows=384, ring_slots=128, ring_stride=128, run_rows=128)
    states = []
    for layer in range(count):
        key = f"layers.{layer}.attn.wq_b.weight"
        weight = load_tp_slice(
            MODEL_ROOT / checkpoint.index[key], key, rank, N, K,
            "F8_E4M3", torch.float8_e4m3fn,
        ).cuda()
        scale = checkpoint.tensor(f"layers.{layer}.attn.wq_b.weight_scale")[rank * N:(rank + 1) * N].contiguous()
        normalized, scale, _ = normalize_e4m3fn_to_e4m3fnuz(weight, scale)
        shuffled = shuffle_weight(normalized, layout=(16, 16))
        if shuffled.shape != (N, K) or scale.numel() != N:
            raise ValueError("Unexpected PTPC projection dimensions")
        rope = global_rope if config["compress_ratios"][layer] else window_rope
        rng = torch.randn((1, K), device="cuda", generator=generator)
        query = (rng * 30).to(torch.float8_e4m3fnuz)
        step = SimpleNamespace(
            batch_ids=torch.tensor([0], device="cuda", dtype=torch.int32),
            cu_seqlens_q=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
            slots=torch.tensor([1], device="cuda", dtype=torch.int64),
        )
        states.append(SimpleNamespace(
            query=query,
            query_scale=torch.tensor([0.02], device="cuda"),
            kv=torch.randn((1, D), device="cuda", generator=generator, dtype=torch.bfloat16),
            weight=shuffled,
            weight_scale=scale,
            cos=rope.cos_cache,
            sin=rope.sin_cache,
            position=torch.tensor([TRAINED_POSITION], device="cuda", dtype=torch.int64),
            geometry=geometry,
            step=step,
            dummy_query=torch.empty((1, 0, D), device="cuda", dtype=torch.bfloat16),
            dummy_i32=torch.empty((0,), device="cuda", dtype=torch.int32),
            dummy_bf16=torch.empty((0,), device="cuda", dtype=torch.bfloat16),
        ))
    return states


def allocate(state):
    projection = torch.empty((1, N), device="cuda", dtype=torch.bfloat16)
    pool = torch.full((2 * state.geometry.slot_rows, D), 9, device="cuda", dtype=torch.bfloat16)
    return projection, pool


def execute(state, outputs, compiled, include_kv):
    projection, pool = outputs
    if compiled is None:
        gemm_a8w8_bpreshuffle_flydsl(
            state.query, state.weight, state.query_scale, state.weight_scale, projection, BASE
        )
        q = projection.view(1, H, D)
    else:
        _run_compiled(
            compiled, projection.view(-1), projection.view(-1), state.dummy_i32,
            state.query.view(torch.int8).view(-1), state.weight.view(torch.int8).view(-1),
            state.query_scale.view(-1), state.weight_scale.view(-1), state.dummy_bf16,
            state.cos.view(-1), state.sin.view(-1), state.position,
            1, N, current_stream_arg(),
        )
        q = state.dummy_query
    if include_kv:
        rope_quant_window(
            q, state.kv, state.cos, state.sin, state.position, rope_dim=ROPE,
            ring=(pool, state.step, state.geometry),
        )
    elif compiled is None:
        rope_quant_window(q, None, state.cos, state.sin, state.position, rope_dim=ROPE)


def graphs(states, compiled, include_kv):
    controls = {"baseline": None, "fused-q-rope": compiled}
    captured = {}
    for name, op in controls.items():
        outputs = [allocate(state) for state in states]
        for state, target in zip(states, outputs):
            execute(state, target, op, include_kv)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for state, target in zip(states, outputs):
                execute(state, target, op, include_kv)
        captured[name] = graph, outputs
    return captured


def validate(states, captured):
    failures = []
    for pos in TOKEN_POSITIONS:
        for state in states:
            state.position.fill_(pos)
        for graph, _ in captured.values():
            graph.replay()
        torch.cuda.synchronize()
        expected = captured["baseline"][1]
        actual = captured["fused-q-rope"][1]
        for layer, ((q, cache), (q_new, cache_new)) in enumerate(zip(expected, actual)):
            q_diff = (q.view(torch.int16) != q_new.view(torch.int16))
            ring_diff = (cache.view(torch.int16) != cache_new.view(torch.int16)).count_nonzero().item()
            q_diff_count = q_diff.count_nonzero().item()
            write_row = states[layer].geometry.slot_rows + states[layer].geometry.ring_start + pos % 128
            cache_write_ok = cache[write_row, :].ne(9).any().item()
            if q_diff_count or ring_diff or not cache_write_ok:
                failures.append({
                    "position": pos, "layer": layer,
                    "q_bit_mismatches": q_diff_count,
                    "q_tail_bit_mismatches": q_diff.view(H, D)[:, -ROPE:].count_nonzero().item(),
                    "q_max_abs": (q.float() - q_new.float()).abs().max().item(),
                    "kv_pool_bit_mismatches": ring_diff, "kv_ring_write_observed": cache_write_ok,
                })
    return {"cases": len(states) * len(TOKEN_POSITIONS), "bitwise_equal": not failures, "failures": failures}


def measure(captured, layers, rounds, replays):
    measurements = dict((name, []) for name in captured)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for turn in range(rounds):
        order = list(captured)
        if turn % 2:
            order.reverse()
        for name in order:
            graph = captured[name][0]
            graph.replay()
            window_start = time.time()
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            measurements[name].append({
                "time_window_unix": [window_start, time.time()],
                "us_per_layer": start.elapsed_time(end) * 1000 / (replays * layers)
            })
    return {
        name: {"p50_us_per_layer": median(row["us_per_layer"] for row in runs), "rounds": runs}
        for name, runs in measurements.items()
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, choices=range(4), default=0)
    parser.add_argument("--layers", type=int, choices=range(1, 41), default=40)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--replays", type=int, default=64)
    options = parser.parse_args()
    if torch.cuda.device_count() != 1 or get_gfx_runtime() != "gfx942":
        raise RuntimeError("Expected exactly one assigned gfx942 GPU")
    config = json.loads((MODEL_ROOT / "config.json").read_text())["text_config"]
    states = layer_states(config, options.rank, options.layers)
    compiled = compile_candidate()
    captured = graphs(states, compiled, True)
    validation = validate(states, captured)
    print(f"Validation passed={validation['bitwise_equal']} across {validation['cases']} cases", flush=True)
    reference_module = import_module("aiter.ops.flydsl.kernels.preshuffle_gemm")
    sha256 = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    result = {
        "data": {
            "M": 1, "N": N, "K": K, "rank": options.rank, "layers": options.layers,
            "local_q_heads": H, "head_dim": D, "rope_dim": ROPE,
            "ring_rows": 128, "ring_validated_positions": TOKEN_POSITIONS, "cache_dtype": "bf16",
            "torch": torch.__version__, "flydsl": version("flydsl"),
            "baseline_kernel_config": BASE, "candidate_tiles": TILE,
            "ptl": json.loads(Path("/results/before-exec-ptl.json").read_text()),
            "baseline_source_sha256": sha256(reference_module.__file__),
            "candidate_source_sha256": sha256(Path(__file__).resolve().with_name("preshuffle_gemm_q_rope.py")),
            "checkpoint_index_sha256": sha256(MODEL_ROOT / "model.safetensors.index.json"),
        },
        "validation": validation,
        "projection_and_window": measure(captured, options.layers, options.rounds, options.replays)
    }
    if validation["bitwise_equal"]:
        captured.clear()
        result["projection_and_q_rope"] = measure(
            graphs(states, compiled, False), options.layers, options.rounds, options.replays
        )
    Path("/results/decode-wq-b.json").write_text(json.dumps(result, indent=2) + "\n")
    print({name: arm["p50_us_per_layer"] for name, arm in result["projection_and_window"].items()}, flush=True)


if __name__ == "__main__":
    main()
