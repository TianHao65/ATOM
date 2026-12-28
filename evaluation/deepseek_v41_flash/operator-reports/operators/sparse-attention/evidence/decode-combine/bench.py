"""Replay Decode CSA split + combine on MI308X with the serving page layout."""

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


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "operator" / "assets"
HEADS, DIM, ROPE, WINDOW, K512 = 16, 512, 64, 128, 512
PAGE_TOKENS = 128
PAGE_BF16_ROWS = 320
CONTEXT = 100_000
SCALE = DIM ** -0.5
BASELINE_SHA = "a0ef196c7d6655629d3c0105bb1b6224ac473352097bf2e3b3f9dbcbd8400273"
CONFIG_SHA = "58fbc3fed533c209d00a2720ef18f9388add04863d0f8b2c7a9db3184dfa5bd1"
VARIANTS = ("pinned", "rebuilt", "paired", "narrow", "direct", "batch4", "half_heads")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_hips(variants):
    helper = ASSETS / "bench_sparse_attn_v4_gfx942.py"
    spec = importlib.util.spec_from_file_location("upstream_sparse_attention", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    paths = [ASSETS / "libsparse_attn_v4_gfx942.so"]
    paths.extend(ROOT / "build" / f"libcombine-{idx}.so" for idx in range(len(VARIANTS) - 1))
    if digest(paths[0]) != BASELINE_SHA:
        raise RuntimeError("Pinned baseline library changed")
    known_paths = dict(zip(VARIANTS, paths))
    return (
        {name: module.HipSparseAttnV4(str(known_paths[name])) for name in variants},
        {name: digest(known_paths[name]) for name in variants},
    )


def rope_table(model, compressed):
    if not compressed:
        return RotaryEmbedding(ROPE, 102400, base=model["rope_theta"]).to("cuda")
    scaling = model["rope_scaling"]
    return RotaryEmbedding(
        ROPE, 102400, base=model["compress_rope_theta"],
        original_length=scaling["original_max_position_embeddings"],
        factor=scaling["factor"], beta_fast=scaling["beta_fast"], beta_slow=scaling["beta_slow"],
    ).to("cuda")


def make_inputs(ratio, seed):
    rng = random.Random(seed)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    prefix_ids, pool_rows = [], 1
    if ratio:
        pages = list(range(math.ceil(CONTEXT / PAGE_TOKENS)))
        rng.shuffle(pages)
        owner = rng.randrange(3) if ratio == 2 else 3
        owner_offset = owner * (PAGE_TOKENS // 2)
        page_rows = PAGE_TOKENS // ratio
        for logical in sorted(rng.sample(range(CONTEXT // ratio), K512)):
            page, local_row = divmod(logical, page_rows)
            prefix_ids.append(pages[page] * PAGE_BF16_ROWS + owner_offset + local_row)
        pool_rows = len(pages) * PAGE_BF16_ROWS

    # One position at 100K covers the whole ring in time order across wrap.
    window_ids = [pos % WINDOW for pos in range(CONTEXT - WINDOW, CONTEXT)]

    def ids(value):
        return torch.tensor(value, device="cuda", dtype=torch.int32)

    def bf16(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.5

    sink = torch.randn(HEADS, device="cuda", dtype=torch.float32, generator=generator) * 0.25
    return (
        bf16(1, HEADS, DIM), bf16(pool_rows, DIM), ids(prefix_ids), ids([0, len(prefix_ids)]),
        bf16(WINDOW, DIM), ids(window_ids), ids([0, WINDOW]), sink,
    )


def with_edge(inputs, empty):
    query, pool, pids, pptr, ring, wids, wptr, sink = inputs
    pids, pptr, wids, wptr = pids.clone(), pptr.clone(), wids.clone(), wptr.clone()
    pids[::11] = -1
    wids[::7] = -1
    wids[2] = wids[1]
    pptr[-1] = 0 if empty else min(129, pids.numel())
    wptr[-1] = 0 if empty else 17
    return query, pool, pids, pptr, ring, wids, wptr, sink


def fp32_reference(inputs, rope, position):
    q, pool, pids, pptr, ring, wids, wptr, sink = inputs
    pids, wids = pids[:pptr[-1].item()], wids[:wptr[-1].item()]
    values = torch.cat((pool[pids[pids >= 0].long()], ring[wids[wids >= 0].long()])).float()
    logits = (q[0].float() @ values.T) * SCALE
    weights = torch.cat((logits, sink[:, None]), dim=-1).softmax(dim=-1)[:, :-1]
    bf16 = (weights @ values).to(q.dtype).unsqueeze(0)
    return rope(bf16.unsqueeze(0), position, inverse=True).squeeze(0)


def difference(actual, expected):
    error = (actual.float() - expected.float()).abs()
    return {
        "max_abs": error.max().item(),
        "mean_abs": error.mean().item(),
        "equal_bf16_bits": torch.equal(actual.view(torch.int16), expected.view(torch.int16)),
    }


def capture(hip, inputs, out, splits, rope_args, calls):
    hip(*inputs, SCALE, out=out, num_splits=splits, **rope_args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            hip(*inputs, SCALE, out=out, num_splits=splits, **rope_args)
    return graph


def check_edges(hips, inputs, splits, rope_args):
    results = {}
    for name, test in (("complete", inputs),
                       ("short_sentinel_duplicate", with_edge(inputs, False)),
                       ("empty", with_edge(inputs, True))):
        ref_q = test[0]
        outputs = {}
        for variant, hip in hips.items():
            q = ref_q.clone()
            graph = capture(hip, (q, *test[1:]), q, splits, rope_args, 1)
            # Serving aliases O to Q. Reset between checks so every replay
            # consumes the same input and overwrites the same output address.
            q.copy_(ref_q)
            graph.replay()
            first = q.clone()
            q.copy_(ref_q)
            graph.replay()
            if not torch.equal(q.view(torch.int16), first.view(torch.int16)):
                raise AssertionError(f"Graph replay changed {name} output for {variant}")
            outputs[variant] = difference(q, outputs["pinned_output"]) if variant != "pinned" else None
            if variant == "pinned":
                outputs["pinned_output"] = first
        del outputs["pinned_output"]
        results[name] = outputs
    return results


def event_us(graph, replays, calls):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (replays * calls)


def run_case(hips, ratio, seed, rope, args):
    inputs = make_inputs(ratio, seed)
    prefix_count = inputs[2].numel()
    want_splits = 20 if ratio else 8
    q = inputs[0]
    position = torch.full((1,), CONTEXT - 1, device="cuda", dtype=torch.int64)
    rope_args = dict(cos_cache=rope.cos_cache, sin_cache=rope.sin_cache, positions=position, rope_dim=ROPE)
    for hip in hips.values():
        if hip.splits_for(1, HEADS, prefix_count + WINDOW, hip.num_cus) != want_splits:
            raise AssertionError("Serving split count changed")
    variants = tuple(hips)
    outputs = {variant: torch.empty_like(q) for variant in variants}
    graphs = {
        variant: capture(hip, inputs, outputs[variant], want_splits, rope_args, args.calls)
        for variant, hip in hips.items()
    }
    for graph in graphs.values():
        for _ in range(20):
            graph.replay()
    reference = fp32_reference(inputs, rope, position)
    checks = {variant: difference(actual, outputs["pinned"]) for variant, actual in outputs.items()}
    reference_check = difference(outputs["pinned"], reference)
    if reference_check["max_abs"] > 0.02:
        raise AssertionError(f"Baseline FP32 reference check failed: {reference_check}")
    edges = check_edges(hips, inputs, want_splits, rope_args)
    samples = {variant: [] for variant in variants}
    for index in range(args.rounds):
        order = variants if not index % 2 else variants[::-1]
        for variant in order:
            samples[variant].append(event_us(graphs[variant], args.replays, args.calls))
    medians = {variant: statistics.median(timings) for variant, timings in samples.items()}
    return {
        "ratio": ratio, "seed": seed, "prefix_rows": prefix_count, "window_rows": WINDOW,
        "splits": want_splits, "workspace_bytes": hips["pinned"].ws_bytes(1, HEADS, want_splits),
        "normal_graph_check": checks, "short_empty_in_place_graph_checks": edges,
        "pinned_fp32_reference": reference_check,
        "round_means_us": samples, "median_us": medians,
        "change_vs_pinned_pct": {variant: (value / medians["pinned"] - 1) * 100 for variant, value in medians.items()},
        "change_vs_rebuilt_pct": {variant: (value / medians["rebuilt"] - 1) * 100 for variant, value in medians.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--replays", type=int, default=256)
    parser.add_argument("--calls", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261207, 20261208])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS[2:], default=VARIANTS[2:4])
    parser.add_argument("--source-dir", type=Path, default=ROOT / "src")
    args = parser.parse_args()
    if min(args.rounds, args.replays, args.calls) < 1:
        parser.error("Timing parameters must be positive")
    model_config = ASSETS / "config.json"
    if digest(model_config) != CONFIG_SHA:
        raise RuntimeError("Pinned checkpoint config changed")
    config = json.loads(model_config.read_text())
    model = config.get("text_config", config)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one assigned GPU")
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx942" or props.multi_processor_count != 80:
        raise RuntimeError(f"Expected gfx942 MI308X 80 CU, got {props}")
    hips, libraries = load_hips((*VARIANTS[:2], *args.variants))
    layer_map = model["compress_ratios"][:model["num_hidden_layers"]]
    cases = []
    with torch.inference_mode():
        ropes = {compressed: rope_table(model, compressed) for compressed in (False, True)}
        for seed in args.seeds:
            for ratio in (0, 2, 1):
                case = run_case(hips, ratio, seed, ropes[bool(ratio)], args)
                cases.append(case)
                print(json.dumps(case), flush=True)
    result = {
        "checkpoint_config_sha256": CONFIG_SHA, "library_sha256": libraries,
        "compiled_source_sha256": {p.name: digest(p) for p in args.source_dir.iterdir() if p.is_file()},
        "torch": str(torch.__version__), "hip": torch.version.hip, "gpu": props.name,
        "gfx": props.gcnArchName, "cu": props.multi_processor_count,
        "tp": 4, "tokens_per_rank": 1, "local_heads": HEADS, "head_dim": DIM, "rope_dim": ROPE,
        "q_kv_o_dtype": "bf16", "context_tokens": CONTEXT, "prefix_page_tokens": PAGE_TOKENS,
        "prefix_page_stride_bf16_rows": PAGE_BF16_ROWS, "compressed_owner_geometry": [64, 64, 64, 128],
        "weight_by_compression_ratio": {ratio: layer_map.count(ratio) for ratio in (0, 1, 2)},
        "local_operator_only": True, "synthetic_data": True, "fused_inverse_rope": True,
        "rounds": args.rounds, "replays_per_round": args.replays, "calls_per_graph": args.calls,
        "measurement": "Full split + combine HIP Graph GPU duration per call. Both kernels included.",
        "cases": cases,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
