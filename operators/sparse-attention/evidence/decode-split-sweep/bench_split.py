#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Benchmark pinned gfx942 HIP attention split schedules at the TP4 C1 shape."""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import statistics

import torch
from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding


TP = 4
CONTEXT = 100_000
PAGE = 16
SEED = 20261202
MAX_ABS = 0.02
LIBRARY_SHA = "a0ef196c7d6655629d3c0105bb1b6224ac473352097bf2e3b3f9dbcbd8400273"
CONFIG_SHA = "58fbc3fed533c209d00a2720ef18f9388add04863d0f8b2c7a9db3184dfa5bd1"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_hip_wrapper(helper, library):
    spec = importlib.util.spec_from_file_location("upstream_hip_attention", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HipSparseAttnV4(str(library.resolve()))


def config_rope(config, compressed):
    rotary = config["qk_rope_head_dim"]
    if not compressed:
        return RotaryEmbedding(rotary, 102400, base=config["rope_theta"]).to("cuda")
    scaling = config["rope_scaling"]
    return RotaryEmbedding(
        rotary, 102400, base=config["compress_rope_theta"],
        original_length=scaling["original_max_position_embeddings"],
        factor=scaling["factor"], beta_fast=scaling["beta_fast"], beta_slow=scaling["beta_slow"],
    ).to("cuda")


def make_inputs(ratio, layout, model, seed):
    rng = random.Random(seed)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    window = model["sliding_window"]
    heads = model["num_attention_heads"] // TP
    dim = model["head_dim"]
    topk = model["index_topk"] if ratio else 0

    def bf16(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.5

    prefix_slots = []
    pool_rows = 1
    window_slots = list(range(window))
    ring_rows = window
    if topk and layout == "compact":
        prefix_slots = list(range(topk))
        pool_rows = topk
    if layout == "paged":
        if topk:
            visible = CONTEXT // ratio
            page_map = list(range(math.ceil(visible / PAGE)))
            rng.shuffle(page_map)
            for logical in sorted(rng.sample(range(visible), topk)):
                page, offset = divmod(logical, PAGE)
                prefix_slots.append(page_map[page] * PAGE + offset)
            pool_rows = len(page_map) * PAGE
        ring_rows = 4 * window
        offset = rng.randrange(1, window)
        window_slots = [window + (offset + row) % window for row in range(window)]

    def index_tensor(data):
        return torch.tensor(data, device="cuda", dtype=torch.int32)

    q = bf16(1, heads, dim)
    sink = torch.randn(heads, device="cuda", dtype=torch.float32, generator=generator) * 0.25
    return (
        q, bf16(pool_rows, dim), index_tensor(prefix_slots), index_tensor([0, topk]),
        bf16(ring_rows, dim), index_tensor(window_slots), index_tensor([0, window]), sink,
    )


def reference(attention, scale, rope, positions, prefix_count, window_count):
    q, prefix, prefix_slots, _, window, window_slots, _, sink = attention
    slots_prefix = prefix_slots[:prefix_count]
    slots_window = window_slots[:window_count]
    slots_prefix = slots_prefix[slots_prefix >= 0].long()
    slots_window = slots_window[slots_window >= 0].long()
    values = torch.cat((prefix.index_select(0, slots_prefix), window.index_select(0, slots_window))).float()
    scores = torch.cat(((q[0].float() @ values.T) * scale, sink[:, None]), dim=-1)
    weights = scores.softmax(dim=-1)[:, :-1]
    out = (weights @ values).to(q.dtype).unsqueeze(0)
    return rope(out.unsqueeze(0), positions, inverse=True).squeeze(0)


def error_stats(actual, expected):
    diff = (actual.float() - expected.float()).abs()
    return {
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "bf16_exact_fraction": (diff == 0).float().mean().item(),
    }


def event_us(replay, count, calls_per_graph):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(count):
        replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (count * calls_per_graph)


def verify_edge(hip, attention, baseline, splits, scale, rope, rope_args, positions):
    # Keep the serving capacities while shortening the live CSR endpoints.
    q, prefix, prefix_slots, prefix_ptr, window, window_slots, window_ptr, sink = attention
    prefix_n = min(prefix_slots.numel(), 129)
    window_n = 17
    prefix_slots = prefix_slots.clone()
    window_slots = window_slots.clone()
    prefix_slots[::11] = -1
    window_slots[::7] = -1
    prefix_ptr = prefix_ptr.clone()
    window_ptr = window_ptr.clone()
    prefix_ptr[-1] = prefix_n
    window_ptr[-1] = window_n
    inputs = (q, prefix, prefix_slots, prefix_ptr, window, window_slots, window_ptr, sink)
    expected = reference(inputs, scale, rope, positions, prefix_n, window_n)
    baseline_out = hip(*inputs, scale, num_splits=baseline, **rope_args)
    edges = {}
    for count in splits:
        q_edge = q.clone()
        out = q_edge if count > 1 else torch.empty_like(q_edge)
        args = (q_edge, *inputs[1:])
        hip(*args, scale, out=out, num_splits=count, **rope_args)
        edges[count] = {
            "reference": error_stats(out, expected),
            "pinned_schedule": error_stats(out, baseline_out),
            "in_place": count > 1,
        }
    return edges


def run_case(hip, ratio, layout, model, rope, args, seed):
    attention = make_inputs(ratio, layout, model, seed)
    q, prefix, prefix_slots, _, window, window_slots, _, _ = attention
    count = prefix_slots.numel() + window_slots.numel()
    _, heads, dim = q.shape
    baseline = hip.splits_for(1, heads, count, hip.num_cus)
    schedules = (8, 10, 16, 20) if ratio else (1, 4, 8)
    if baseline != schedules[-1]:
        raise RuntimeError(f"Expected pinned s={schedules[-1]} for ratio {ratio}, got s={baseline}")
    scale = dim ** -0.5
    positions = torch.full((1,), CONTEXT - 1, device="cuda", dtype=torch.int64)
    rope_args = {
        "cos_cache": rope.cos_cache,
        "sin_cache": rope.sin_cache,
        "positions": positions,
        "rope_dim": rope.rope_dim,
    }
    expected = reference(attention, scale, rope, positions, prefix_slots.numel(), window_slots.numel())
    outs = {splits: torch.empty_like(q) for splits in schedules}
    for splits in schedules:
        hip(*attention, scale, out=outs[splits], num_splits=splits, **rope_args)
    torch.cuda.synchronize()
    graphs = {}
    for splits in schedules:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(args.calls_per_graph):
                hip(*attention, scale, out=outs[splits], num_splits=splits, **rope_args)
        graph.replay()
        graphs[splits] = graph
    torch.cuda.synchronize()
    accuracy = {
        splits: {
            "reference": error_stats(outs[splits], expected),
            "pinned_schedule": error_stats(outs[splits], outs[baseline]),
        }
        for splits in schedules
    }
    edges = verify_edge(hip, attention, baseline, schedules, scale, rope, rope_args, positions)
    for entries in (accuracy, edges):
        for splits, metrics in entries.items():
            if not all(metrics[key]["max_abs"] <= MAX_ABS for key in ("reference", "pinned_schedule")):
                raise AssertionError(f"Incorrect output at ratio={ratio} layout={layout} splits={splits}: {metrics}")
    samples = {splits: [] for splits in schedules}
    for round_index in range(args.rounds):
        order = schedules if round_index % 2 == 0 else schedules[::-1]
        for splits in order:
            samples[splits].append(event_us(graphs[splits].replay, args.replays, args.calls_per_graph))
    medians = {splits: statistics.median(timings) for splits, timings in samples.items()}
    return {
        "compression_ratio": ratio, "layout": layout, "seed": seed,
        "prefix_rows": prefix_slots.numel(), "window_rows": window_slots.numel(),
        "prefix_pool_rows": prefix.shape[0], "window_pool_rows": window.shape[0],
        "baseline_splits": baseline,
        "workspace_bytes": {s: hip.ws_bytes(1, heads, s) for s in schedules},
        "correctness_graph": accuracy, "correctness_short_csr": edges,
        "round_means_us": samples, "median_us": medians,
        "change_percent": {splits: (value / medians[baseline] - 1) * 100 for splits, value in medians.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--upstream-helper", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--replays", type=int, default=200)
    parser.add_argument("--calls-per-graph", type=int, default=8)
    args = parser.parse_args()
    config_sha = sha256(args.model_config)
    library_sha = sha256(args.library)
    if config_sha != CONFIG_SHA or library_sha != LIBRARY_SHA:
        raise RuntimeError(f"Pinned model or HIP library mismatch: {config_sha}, {library_sha}")
    config = json.loads(args.model_config.read_bytes())
    model = config.get("text_config", config)
    if (
        model["num_attention_heads"] // TP, model["head_dim"], model["qk_rope_head_dim"],
        model["index_topk"], model["sliding_window"],
    ) != (16, 512, 64, 512, 128):
        raise RuntimeError("Checkpoint attention geometry differs from the profiled TP4 case")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose only the assigned GPU to this process")
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx942" or props.multi_processor_count != 80:
        raise RuntimeError(f"Expected an 80-CU gfx942 device, got {props}")
    hip = load_hip_wrapper(args.upstream_helper, args.library)
    ropes = {compressed: config_rope(model, compressed) for compressed in (False, True)}
    cases = []
    with torch.inference_mode():
        for ratio in (0, 2, 1):
            for index, layout in enumerate(("compact", "paged")):
                result = run_case(hip, ratio, layout, model, ropes[bool(ratio)], args, SEED + ratio * 2 + index)
                cases.append(result)
                print(json.dumps(result, sort_keys=True), flush=True)
    layer_map = model["compress_ratios"][:model["num_hidden_layers"]]
    result = {
        "model_config_sha256": config_sha,
        "library_sha256": library_sha,
        "upstream_helper_sha256": sha256(args.upstream_helper),
        "torch": str(torch.__version__), "hip": torch.version.hip,
        "gpu": props.name, "gfx": props.gcnArchName, "compute_units": props.multi_processor_count,
        "tp": TP, "tokens_per_rank": 1, "local_heads": 16, "head_dim": 512, "rope_dim": 64,
        "q_kv_dtype": "BF16", "context_tokens": CONTEXT,
        "layers_by_compression_ratio": {ratio: layer_map.count(ratio) for ratio in (0, 1, 2)},
        "inverse_rope_fused": True,
        "synthetic_data": True, "paged_layout_page_rows": PAGE,
        "rounds": args.rounds, "replays_per_round": args.replays, "calls_per_graph": args.calls_per_graph,
        "max_abs_error_threshold": MAX_ABS,
        "time_definition": "paired GPU event duration per HIP attention call, including stage and combine when split",
        "timed_output": "separate allocation to preserve Q across replays; in-place split tested with shortened CSR",
        "cases": cases,
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
