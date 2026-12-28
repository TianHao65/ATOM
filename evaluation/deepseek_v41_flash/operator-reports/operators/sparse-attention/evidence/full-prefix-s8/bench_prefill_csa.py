#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare gfx942 HIP sparse attention libraries on the 100K Prefill shapes."""

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


BASELINE_SHA = "74e73f689d3c9e36189226eed388211033d90f2a7b1a40d7285bb8622f16fbc3"
CONFIG_SHA = "58fbc3fed533c209d00a2720ef18f9388add04863d0f8b2c7a9db3184dfa5bd1"
SPLIT_FALLBACK_SHA = "a0ef196c7d6655629d3c0105bb1b6224ac473352097bf2e3b3f9dbcbd8400273"
DEVICE = "cuda"
TP = 4
HEADS = 16
DIM = 512
ROPE = 64
WINDOW = 128
TOPK = 512
RATIO_TWO_OWNERS = 3
INDEX_BYTES_PER_ROW = 128 + 4
MAX_ABS_ERROR = 0.02


@dataclass(frozen=True)
class Case:
    name: str
    ratio: int
    start: int
    live: int
    allocated: int
    weight: int
    history: bool = False
    last_query: bool = False

    @property
    def queries(self):
        return 1 if self.last_query else self.allocated

    @property
    def query_positions(self):
        if self.last_query:
            return (self.start + self.live - 1,)
        return tuple(range(self.start, self.start + self.live))


CASES = (
    Case("first-swa", 0, 89856, 8192, 8192, 2),
    Case("first-csa", 2, 89856, 8192, 8192, 18),
    Case("final-swa", 0, 98048, 1952, 2048, 2, history=True),
    Case("final-csa", 2, 98048, 1952, 2048, 18, history=True),
    Case("decoder-tail", 1, 99872, 128, 128, 19),
    Case("decoder-last", 1, 99872, 128, 128, 1, last_query=True),
)
EDGE = Case("csr-edge-cases", 2, 98048, 17, 2048, 0)
LONG_EDGE = Case("long-swa-edge-cases", 2, 98048, 130, 2048, 0)
SHORT_EDGE = Case("short-csa-prefix", 2, 32, 130, 2048, 0)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, result):
    staging = path.with_name(path.name + ".tmp")
    staging.write_text(json.dumps(result, indent=2) + "\n")
    staging.replace(path)


def load_wrapper(path):
    spec = importlib.util.spec_from_file_location("upstream_prefill_csa_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HipSparseAttnV4


def rope_for(model, compressed):
    from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding

    if not compressed:
        return RotaryEmbedding(ROPE, 102400, base=model["rope_theta"]).to(DEVICE)
    scaling = model["rope_scaling"]
    return RotaryEmbedding(
        ROPE, 102400, base=model["compress_rope_theta"],
        original_length=scaling["original_max_position_embeddings"], factor=scaling["factor"],
        beta_fast=scaling["beta_fast"], beta_slow=scaling["beta_slow"],
    ).to(DEVICE)


def csr_arrays(rows, padded, capacity):
    values = np.full(capacity, -1, np.int32)
    ends = np.zeros(padded + 1, np.int32)
    cursor = 0
    for row, values_for_row in enumerate(rows):
        size = len(values_for_row)
        values[cursor:cursor + size] = values_for_row
        cursor += size
        ends[row + 1] = cursor
    ends[len(rows) + 1:] = cursor
    return values, ends


def make_indices(case, seed, page_tokens):
    rng = np.random.default_rng(seed)
    end = case.start + case.live
    pages = math.ceil(end / page_tokens) if case.ratio else 0
    page_stride = RATIO_TWO_OWNERS * (page_tokens // 2) + page_tokens
    page_map = rng.permutation(pages).astype(np.int32)
    ring_start = pages * page_stride
    if page_tokens == 128:
        # Name the FP8 index extent between the BF16 main pages and STATE.
        # A scoped pool uses only the prompt's page count and the slot-0 ring.
        ring_start += math.ceil(ring_start * INDEX_BYTES_PER_ROW / (DIM * 2))
        if case.ratio == 2:
            ring_start += 2 * WINDOW
        elif case.ratio == 1:
            ring_start += 20 * WINDOW
    prefix, extend = [], []
    for pos in case.query_positions:
        first = pos - WINDOW + 1 if case.history else max(case.start, pos - WINDOW + 1)
        history_positions = np.arange(first, case.start, dtype=np.int32)
        ring = ring_start + history_positions % WINDOW
        if case.ratio:
            visible = (pos + 1) // case.ratio
            selected = rng.choice(visible, size=min(visible, TOPK), replace=False)
            selected.sort()
            page_rows = page_tokens // case.ratio
            # Prefix pages interleave three ratio-2 owners and one ratio-1 owner.
            owner_offset = 0 if case.ratio == 2 else RATIO_TWO_OWNERS * (page_tokens // 2)
            rows = page_map[selected // page_rows] * page_stride + owner_offset + selected % page_rows
            ring = np.concatenate((rows, ring))
        row_indices = np.arange(max(first, case.start) - case.start, pos - case.start + 1, dtype=np.int32)
        prefix.append(ring)
        extend.append(row_indices)
    if case in (EDGE, LONG_EDGE):
        # Force empty, masked, duplicate and non-contiguous current-window paths.
        # Use an exactly 512-slot prefix with sentinels in several wave stripes.
        prefix[0] = prefix[0][:TOPK]
        prefix[11] = prefix[11][:TOPK]
        prefix[0][:] = -1
        extend[0][:] = -1
        extend[8][0:3] = [3, -1, 3]
        extend[9][:] = extend[9][::-1]
        prefix[11][::13] = -1
        prefix[12][1] = prefix[12][0]
    if case is LONG_EDGE:
        extend[65][17] = -1
        extend[80][1] = extend[80][0]
        extend[100][:] = extend[100][::-1]
    topk = TOPK if case.ratio else 0
    # QueryRows in the last layer narrows indptrs but retains both 128-row index buffers.
    pidx, pptr = csr_arrays(prefix, case.queries, case.allocated * (topk + WINDOW))
    eidx, eptr = csr_arrays(extend, case.queries, case.allocated * WINDOW)
    return (pidx, pptr, eidx, eptr), ring_start + WINDOW


def make_inputs(case, seed, page_tokens):
    (pidx, pptr, eidx, eptr), pool_rows = make_indices(case, seed, page_tokens)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    def randn(shape, dtype=torch.bfloat16, scale=0.5):
        return torch.randn(shape, dtype=dtype, device=DEVICE, generator=gen).mul_(scale)

    live = len(case.query_positions)
    positions = torch.zeros(case.queries, dtype=torch.int64, device=DEVICE)
    positions[:live] = torch.tensor(case.query_positions, dtype=torch.int64, device=DEVICE)
    q = randn((case.queries, HEADS, DIM))
    pool = randn((pool_rows, DIM))
    current = randn((case.allocated, DIM))
    sink = randn((HEADS,), torch.float32, scale=0.25)
    tensors = tuple(torch.as_tensor(t, device=DEVICE) for t in (pidx, pptr, eidx, eptr))
    return (q, pool, *tensors[:2], current, *tensors[2:], sink), positions, (pidx, pptr, eidx, eptr)


def sampled_reference(inputs, indices, case, rope):
    q, pool, _, _, current, _, _, sink = inputs
    pidx, pptr, eidx, eptr = indices
    positions = case.query_positions
    count = len(positions)
    rows = sorted({i for i in (0, 1, 2, 8, 9, 11, 12, 15, 16, 63, 126, 127, 128, 129,
                               count // 2, count - 2, count - 1) if 0 <= i < count})
    if case is LONG_EDGE:
        rows = sorted({*rows, 65, 80, 100})
    results = []
    scale = DIM ** -0.5
    for i in rows:
        p = pidx[pptr[i]:pptr[i + 1]]
        e = eidx[eptr[i]:eptr[i + 1]]
        p = torch.tensor(p[p >= 0], dtype=torch.long, device=DEVICE)
        e = torch.tensor(e[e >= 0], dtype=torch.long, device=DEVICE)
        kv = torch.cat((pool.index_select(0, p), current.index_select(0, e))).float()
        logits = q[i].float() @ kv.T * scale
        probs = torch.cat((logits, sink[:, None]), dim=-1).softmax(dim=-1)[:, :-1]
        # The fused epilogue rounds attention to BF16 before inverse RoPE.
        out = (probs @ kv).to(q.dtype)
        pos = positions[i]
        pair = out[:, -ROPE:].float().reshape(HEADS, ROPE // 2, 2)
        cos = rope.cos_cache[pos].float()
        sin = rope.sin_cache[pos].float()
        even, odd = pair.unbind(dim=-1)
        out[:, -ROPE:] = torch.stack((even * cos + odd * sin, odd * cos - even * sin), -1).reshape(HEADS, ROPE)
        results.append(out)
    return torch.tensor(rows, device=DEVICE), torch.stack(results), rows


def diff_stats(a, b):
    diff = (a.float() - b.float()).abs()
    return {
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "bf16_exact_fraction": (diff == 0).float().mean().item(),
    }


def event_us(call, iterations):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    before = time.time()
    start.record()
    for _ in range(iterations):
        call()
    end.record()
    end.synchronize()
    return {
        "start_unix": before, "end_unix": time.time(),
        "gpu_us": start.elapsed_time(end) * 1000 / iterations,
    }


def run_case(case, wrappers, rope, seed, rounds, calls, page_tokens):
    inputs, positions, indices = make_inputs(case, seed, page_tokens)
    q, _, cidx, _, _, sidx, _, _ = inputs
    avg_keys = (cidx.numel() + sidx.numel()) // case.queries
    splits = {
        name: hip.splits_for(case.queries, HEADS, avg_keys, hip.num_cus)
        for name, hip in wrappers.items()
    }
    expected_splits = 20 if case.last_query else 1
    if any(count != expected_splits for count in splits.values()):
        raise RuntimeError(f"{case.name} expected split count {expected_splits}, got {splits}")
    rows, ref, sample_rows = sampled_reference(inputs, indices, case, rope)
    outputs = {name: torch.empty_like(q) for name in wrappers}
    scale = DIM ** -0.5
    rope_args = {"cos_cache": rope.cos_cache, "sin_cache": rope.sin_cache, "positions": positions, "rope_dim": ROPE}

    def launch(name):
        wrappers[name](*inputs, scale, out=outputs[name], num_splits=splits[name], **rope_args)

    for name in wrappers:
        launch(name)
    torch.cuda.synchronize()
    mode = "eager" if case.queries >= 2048 else "graph-replay"
    graphs = {}
    if mode == "graph-replay":
        for name in wrappers:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch(name)
            graph.replay()
            graphs[name] = graph
        torch.cuda.synchronize()

    accuracy = {}
    for name, output in outputs.items():
        sample = diff_stats(output.index_select(0, rows), ref)
        whole = diff_stats(output, outputs["baseline"])
        padded_zero = output[len(case.query_positions):].count_nonzero().item() == 0
        bitwise_match = output.view(torch.int16).equal(outputs["baseline"].view(torch.int16))
        accuracy[name] = {
            "sampled_fp32_reference": sample, "all_rows_vs_baseline": whole,
            "padded_zero": padded_zero, "bitwise_match": bitwise_match,
            "passes": padded_zero and sample["max_abs"] <= MAX_ABS_ERROR and bitwise_match,
        }
    if not accuracy["baseline"]["passes"]:
        raise AssertionError(f"Baseline reference check failed on {case.name}: {accuracy['baseline']}")

    times = {}
    if case.weight:
        eligible = [name for name in wrappers if accuracy[name]["passes"]]
        count = calls if mode == "eager" else max(calls, 40)
        for name in eligible:
            for _ in range(3):
                graphs[name].replay() if graphs else launch(name)
        torch.cuda.synchronize()
        times = {name: [] for name in eligible}
        for r in range(rounds):
            order = eligible if r % 2 == 0 else eligible[::-1]
            for name in order:
                runner = graphs[name].replay if graphs else lambda: launch(name)
                times[name].append(event_us(runner, count))
    medians = {name: statistics.median(v["gpu_us"] for v in data) for name, data in times.items()}
    return {
        "case": case.name, "compression_ratio": case.ratio, "layer_weight": case.weight,
        "window_history": case.history, "source_first_position": case.start,
        "context_end_exclusive": case.start + case.live,
        "query_rows": case.queries, "live_query_rows": len(case.query_positions),
        "extend_source_rows": case.allocated,
        "prefix_entries_by_capacity": cidx.numel(), "extend_entries_by_capacity": sidx.numel(),
        "prefix_live_entries": int(indices[1][-1]), "extend_live_entries": int(indices[3][-1]),
        "working_set_allocated_bytes": sum(t.numel() * t.element_size() for t in (*inputs, *outputs.values())),
        "splits": splits, "launch_mode": mode,
        "sampled_query_rows": sample_rows, "correctness": accuracy,
        "rounds": times, "p50_gpu_us": medians,
        "p50_gpu_change_pct": {name: 100 * (v / medians["baseline"] - 1) for name, v in medians.items()},
    }


def weighted_profile(rows):
    active = [row for row in rows if row["layer_weight"]]
    if sum(row["layer_weight"] for row in active) != 60:
        return None
    common = set.intersection(*(set(row["p50_gpu_us"]) for row in active))
    # Sum equally indexed rounds before taking the median to retain within-run variation.
    totals = {}
    for name in sorted(common):
        windows = [
            sum(row["layer_weight"] * row["rounds"][name][r]["gpu_us"] / 1000 for row in active)
            for r in range(len(active[0]["rounds"][name]))
        ]
        totals[name] = {"round_gpu_ms": windows, "p50_gpu_ms": statistics.median(windows)}
    for data in totals.values():
        data["change_pct_vs_baseline"] = 100 * (data["p50_gpu_ms"] / totals["baseline"]["p50_gpu_ms"] - 1)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--split-fallback", type=Path, required=True)
    parser.add_argument("--candidate", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--upstream-helper", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=[c.name for c in (*CASES, EDGE, LONG_EDGE, SHORT_EDGE)])
    parser.add_argument("--long-edge", action="store_true", help="Validate long noncontiguous SWA rows")
    parser.add_argument("--page-tokens", type=int, choices=(16, 128), default=16)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--calls", type=int, default=10, help="Timed calls per large Prefill round")
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    if min(args.rounds, args.calls) < 1:
        parser.error("--rounds and --calls must be positive")
    libraries = {"baseline": args.baseline}
    for candidate in args.candidate:
        name, sep, path = candidate.partition("=")
        if not name or not sep or not path or name in libraries:
            parser.error(f"Expected a unique NAME=PATH candidate, got {candidate!r}")
        libraries[name] = Path(path)
    if (sha256(args.baseline) != BASELINE_SHA or sha256(args.model_config) != CONFIG_SHA
            or sha256(args.split_fallback) != SPLIT_FALLBACK_SHA):
        raise RuntimeError("Pinned baseline HIP library or FP4PTPC model config differs")
    model = json.loads(args.model_config.read_bytes())
    model = model.get("text_config", model)
    geometry = tuple(model[k] for k in ("head_dim", "qk_rope_head_dim", "sliding_window", "index_topk"))
    if geometry != (DIM, ROPE, WINDOW, TOPK) or model["num_attention_heads"] != TP * HEADS:
        raise RuntimeError("Checkpoint attention geometry differs from the profiled TP4 run")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose only the assigned GPU")
    prop = torch.cuda.get_device_properties(0)
    if prop.gcnArchName.split(":")[0] != "gfx942" or prop.multi_processor_count != 80:
        raise RuntimeError(f"Expected one selected 80-CU gfx942 device, got {prop}")
    wrapper = load_wrapper(args.upstream_helper)
    wrappers = {name: wrapper(str(path.resolve())) for name, path in libraries.items()}
    split_fallback = wrapper(str(args.split_fallback.resolve()))
    fallback_wrappers = dict.fromkeys(wrappers, split_fallback)
    ropes = {kind: rope_for(model, kind) for kind in (False, True)}
    result = {
        "gpu": prop.name, "arch": prop.gcnArchName, "compute_units": prop.multi_processor_count,
        "hip": torch.version.hip, "torch": str(torch.__version__),
        "libraries": {name: {"path": str(path), "sha256": sha256(path)} for name, path in libraries.items()},
        "decoder_last_library": {"path": str(args.split_fallback), "sha256": SPLIT_FALLBACK_SHA},
        "upstream_helper_sha256": sha256(args.upstream_helper), "model_config_sha256": CONFIG_SHA,
        "tp_shape": TP, "heads_local": HEADS, "head_dim": DIM, "rope_dim": ROPE,
        "topk": TOPK, "swa_window": WINDOW, "page_tokens": args.page_tokens,
        "bf16_page_slot_stride": RATIO_TWO_OWNERS * (args.page_tokens // 2) + args.page_tokens,
        "kv_row_stride_bf16_elements": DIM,
        "inputs": "Synthetic BF16 Q/KV and distinct logical Top-k positions with a permuted page map",
        "timing": "Warm fixed buffers, alternating arm order, CUDA/HIP events, host setup excluded",
        "seed": args.seed, "rounds": args.rounds, "calls": args.calls, "max_abs_error": MAX_ABS_ERROR,
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        cases = (*CASES, EDGE, SHORT_EDGE)
        if args.long_edge or LONG_EDGE.name in (args.case or ()):
            cases = (*cases, LONG_EDGE)
        for i, case in enumerate(cases):
            if args.case and case.name not in args.case:
                continue
            selected = fallback_wrappers if case.last_query else wrappers
            row = run_case(
                case, selected, ropes[bool(case.ratio)], args.seed + i,
                args.rounds, args.calls, args.page_tokens,
            )
            result["cases"].append(row)
            print(json.dumps({k: row[k] for k in ("case", "correctness", "p50_gpu_us")}), flush=True)
            write_json(args.output, result)
    result["weighted_60_call_profile"] = weighted_profile(result["cases"])
    write_json(args.output, result)
    if any(not info["passes"] for row in result["cases"] for info in row["correctness"].values()):
        raise SystemExit("A candidate failed its numerical check. See the output JSON.")


if __name__ == "__main__":
    main()
