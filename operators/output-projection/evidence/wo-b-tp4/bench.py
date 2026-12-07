#!/usr/bin/env python3
"""Measure matching DeepSeek-V4.1 wo_b TP4 collectives on gfx942."""

import argparse
import gzip
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
from aiter import dtypes, gemm_a8w8_bpreshuffle
from aiter.dist.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from aiter.ops.shuffle import shuffle_weight
from safetensors import safe_open


TP = 4
N = 5120
K_LOCAL = 2048


def checkpoint_weights(model, layers, rank, device):
    from atom.model_ops.utils import normalize_e4m3fn_to_e4m3fnuz

    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    weights = []
    for layer in range(layers):
        key = f"layers.{layer}.attn.wo_b.weight"
        scale_key = key + "_scale"
        with safe_open(model / index[key], framework="pt", device="cpu") as shard:
            weight = shard.get_slice(key)
            if weight.get_shape() != [N, TP * K_LOCAL]:
                raise ValueError(f"Unexpected checkpoint shape for {key}")
            local = weight[:, rank * K_LOCAL:(rank + 1) * K_LOCAL].contiguous().to(device)
        with safe_open(model / index[scale_key], framework="pt", device="cpu") as shard:
            scale = shard.get_tensor(scale_key).to(device)
        if local.dtype != torch.float8_e4m3fn or scale.shape != (N, 1):
            raise ValueError(f"Unexpected checkpoint encoding for {key}")
        local, scale, _ = normalize_e4m3fn_to_e4m3fnuz(local, scale)
        weights.append((shuffle_weight(local, layout=(16, 16)), scale))
    return weights


def replace_activations(q, scale, rank, seed):
    generator = torch.Generator(device=q.device).manual_seed(seed + rank)
    signal = torch.randn(q.shape, device=q.device, generator=generator, dtype=torch.bfloat16)
    abs_max = signal.float().abs().amax(dim=-1, keepdim=True)
    scale.copy_(abs_max / torch.finfo(q.dtype).max)
    q.copy_((signal.float() / scale).to(q.dtype))


def capture(call):
    group = get_tp_group()
    graph = torch.cuda.CUDAGraph()
    with group.graph_capture() as context:
        for _ in range(3):
            call()
        context.stream.synchronize()
        dist.barrier()
        with torch.cuda.graph(graph, stream=context.stream):
            output = call()
    graph.replay()
    torch.cuda.synchronize()
    return graph, output


def trace_pair(arms, output_dir, rank, scope):
    result = {}
    for label, (graph, _) in arms.items():
        dist.barrier()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profile:
            graph.replay()
            torch.cuda.synchronize()
        path = output_dir / f"{scope}.{label}.rank{rank}.trace.json.gz"
        profile.export_chrome_trace(str(path))
        with gzip.open(path, "rt") as trace_file:
            trace = json.load(trace_file)
        result[label] = sorted({
            event["name"] for event in trace["traceEvents"] if event.get("cat") == "kernel"
        })
    return result


def samples(arms, rounds, replays, launches):
    times = {arm: [] for arm in arms}
    for iteration in range(rounds):
        order = tuple(arms) if iteration % 2 == 0 else tuple(reversed(arms))
        for label in order:
            graph, _ = arms[label]
            dist.barrier()
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            times[label].append(start.elapsed_time(end) * 1000 / (replays * launches))
    return times


def parity(control, candidate):
    count = 0
    largest = 0
    for reference, observed in zip(control, candidate, strict=True):
        count += torch.count_nonzero(reference.view(torch.int16) != observed.view(torch.int16)).item()
        largest = max(largest, (reference.float() - observed.float()).abs().max().item())
    return {"bit_mismatches": count, "max_abs_difference": largest,
            "elements": sum(value.numel() for value in control)}


def decode(args, rank, device, communicator):
    ca = communicator.ca_comm
    fly = ca._fly_oneshot
    if fly is None or not ca.lamport_enabled:
        raise RuntimeError("Both the HIP Lamport and FlyDSL one-shot paths must initialize")
    weights = checkpoint_weights(args.model, args.layers, rank, device)
    q = torch.empty((args.layers, 1, K_LOCAL), dtype=dtypes.fp8, device=device)
    scale = torch.empty((args.layers, 1, 1), dtype=torch.float32, device=device)
    replace_activations(q, scale, rank, seed=4127)
    sample = torch.empty((1, N), dtype=torch.bfloat16, device=device)
    if not ca._should_fly_oneshot(sample, use_new=True, open_fp8_quant=False):
        raise RuntimeError("FlyDSL one-shot did not qualify for Decode wo_b")

    def run():
        return tuple(
            communicator.all_reduce(gemm_a8w8_bpreshuffle(
                q[layer], weight, scale[layer], w_scale, dtype=torch.bfloat16,
            ))
            for layer, (weight, w_scale) in enumerate(weights)
        )

    try:
        ca._fly_oneshot = None
        baseline = capture(run)
    finally:
        ca._fly_oneshot = fly
    arms = {"lamport": baseline, "flydsl_oneshot": capture(run)}
    timing = samples(arms, args.rounds, args.replays, launches=args.layers)
    comparisons = []
    for seed in (4127, 5513, 11123):
        replace_activations(q, scale, rank, seed=seed)
        for graph, _ in arms.values():
            graph.replay()
        torch.cuda.synchronize()
        comparisons.append({"seed": seed, **parity(baseline[1], arms["flydsl_oneshot"][1])})
    return {
        "m": 1, "n": N, "k_local": K_LOCAL, "output_bytes": N * 2,
        "checkpoint_layers": args.layers,
        "inputs": "Seeded synthetic per-token E4M3FNUZ rows with FP32 scales",
        "samples_us_per_layer": timing, "parity": comparisons,
        "kernel_names": trace_pair(arms, args.output.parent, rank, "decode"),
    }


def prefill(args, rank, device, communicator):
    ca = communicator.ca_comm
    rccl = communicator.pynccl_comm
    if rccl is None or rccl.disabled:
        raise RuntimeError("Expected the TP RCCL communicator")
    results = []
    for rows in (8192, 2048):
        rng = torch.Generator(device=device).manual_seed(827 + rank)
        local = torch.randn((rows, N), dtype=torch.bfloat16, generator=rng, device=device)
        if not ca.should_custom_plain_ar(local, prefill_support=False):
            raise RuntimeError(f"Custom BF16 all-reduce is ineligible for {rows} rows")
        arms = {
            "rccl": capture(lambda: (rccl.all_reduce(local),)),
            "custom_bf16": capture(lambda: (ca.custom_all_reduce(local),)),
        }
        timing = samples(arms, args.rounds, args.replays, launches=1)
        reference = local.float()
        dist.all_reduce(reference)
        reference = (reference.to(torch.bfloat16),)
        results.append({
            "m": rows, "n": N, "output_bytes": rows * N * 2,
            "inputs": "Rank-distinct seeded BF16 wo_b-shaped outputs",
            "samples_us_per_collective": timing,
            "parity": parity(arms["rccl"][1], arms["custom_bf16"][1]),
            "parity_vs_fp32_rank_sum": {
                name: parity(reference, output) for name, (_, output) in arms.items()
            },
            "kernel_names": trace_pair(arms, args.output.parent, rank, f"prefill-m{rows}"),
        })
    return results


def aggregate(rank_results, key):
    first = rank_results[0][key]
    return {
        arm: median(max(values[key][arm][index] for values in rank_results)
                    for index in range(len(first[arm])))
        for arm in first
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("decode", "prefill"), required=True)
    parser.add_argument("--model", type=Path, default=Path("/model"))
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--replays", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.layers <= 40 or args.rounds < 2 or args.replays < 1:
        parser.error("Use 1–40 checkpoint layers, at least two rounds and at least one replay")
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != TP or int(os.environ["RANK"]) != rank:
        parser.error("Use four local torchrun ranks")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    info = torch.cuda.get_device_properties(device)
    if not info.gcnArchName.startswith("gfx942") or "MI308X" not in info.name:
        raise RuntimeError(f"Expected MI308X gfx942, found {info.name} / {info.gcnArchName}")
    init_distributed_environment(world_size=TP, rank=rank, local_rank=rank)
    try:
        initialize_model_parallel(tensor_model_parallel_size=TP)
        communicator = get_tp_group().device_communicator
        routine = decode if args.mode == "decode" else prefill
        results = routine(args, rank, device, communicator)
        all_results = [None] * TP
        dist.all_gather_object(all_results, results)
        if rank == 0:
            if args.mode == "decode":
                aggregate_us = aggregate(all_results, "samples_us_per_layer")
            else:
                aggregate_us = {
                    f"M={case['m']}": aggregate(
                        [results[index] for results in all_results], "samples_us_per_collective",
                    )
                    for index, case in enumerate(all_results[0])
                }
            args.output.write_text(json.dumps({
                "mode": args.mode, "tp": TP, "device": info.name, "arch": info.gcnArchName,
                "pytorch": torch.__version__, "hip": torch.version.hip,
                "rounds": args.rounds, "graph_replays_per_round": args.replays,
                "aggregation": "P50 of the slowest rank in each matched round",
                "slowest_rank_p50_us": aggregate_us, "ranks": all_results,
            }, indent=2) + "\n", encoding="utf-8")
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
