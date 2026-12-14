"""Compare the actual M1 TP4 A8W8 wq_b and KV-ring chain with Q RoPE in the GEMV."""

from pathlib import Path
from statistics import median
import time
from types import SimpleNamespace

import torch

from aiter.ops.shuffle import shuffle_weight
from atom.model_ops.attentions.pool_layout.v4_pool_geometry import WindowParams
from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding
from atom.model_ops.utils import normalize_e4m3fn_to_e4m3fnuz

from checkpoint import Checkpoint, load_tp_slice


N, K, H, D, ROPE = 8192, 1280, 16, 512, 64
TRAINED_POSITION = 100_000
MODEL_ROOT = Path("/model")


def rotaries(config):
    common = (ROPE, TRAINED_POSITION + 1)
    scaling = config["rope_scaling"]
    global_rope = RotaryEmbedding(
        *common,
        base=config["compress_rope_theta"],
        original_length=scaling["original_max_position_embeddings"],
        factor=scaling["factor"],
        beta_fast=scaling["beta_fast"],
        beta_slow=scaling["beta_slow"],
    ).cuda()
    window_rope = RotaryEmbedding(*common, base=config["rope_theta"]).cuda()
    return global_rope, window_rope


def layer_states(config, rank, count):
    checkpoint = Checkpoint(MODEL_ROOT)
    generator = torch.Generator(device="cuda").manual_seed(61027)
    global_rope, window_rope = rotaries(config)
    geometry = WindowParams(
        ring_start=19, slot_rows=384, ring_slots=128, ring_stride=128, run_rows=128
    )
    states = []
    for layer in range(count):
        key = f"layers.{layer}.attn.wq_b.weight"
        weight = load_tp_slice(
            MODEL_ROOT / checkpoint.index[key],
            key,
            rank,
            N,
            K,
            "F8_E4M3",
            torch.float8_e4m3fn,
        ).cuda()
        scale = checkpoint.tensor(f"layers.{layer}.attn.wq_b.weight_scale")[
            rank * N : (rank + 1) * N
        ].contiguous()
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
        states.append(
            SimpleNamespace(
                query=query,
                query_scale=torch.tensor([0.02], device="cuda"),
                kv=torch.randn(
                    (1, D), device="cuda", generator=generator, dtype=torch.bfloat16
                ),
                weight=shuffled,
                weight_scale=scale,
                cos=rope.cos_cache,
                sin=rope.sin_cache,
                position=torch.tensor(
                    [TRAINED_POSITION], device="cuda", dtype=torch.int64
                ),
                geometry=geometry,
                step=step,
                dummy_query=torch.empty((1, 0, D), device="cuda", dtype=torch.bfloat16),
                dummy_i32=torch.empty((0,), device="cuda", dtype=torch.int32),
                dummy_bf16=torch.empty((0,), device="cuda", dtype=torch.bfloat16),
            )
        )
    return states


def allocate(state):
    projection = torch.empty((1, N), device="cuda", dtype=torch.bfloat16)
    pool = torch.full(
        (2 * state.geometry.slot_rows, D), 9, device="cuda", dtype=torch.bfloat16
    )
    return projection, pool


def measure(captured, layers, rounds, replays):
    measurements = dict((name, []) for name in captured)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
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
            measurements[name].append(
                {
                    "time_window_unix": [window_start, time.time()],
                    "us_per_layer": start.elapsed_time(end) * 1000 / (replays * layers),
                }
            )
    return {
        name: {
            "p50_us_per_layer": median(row["us_per_layer"] for row in runs),
            "rounds": runs,
        }
        for name, runs in measurements.items()
    }
