#!/usr/bin/env python3
"""Measure paged FP8 prefill Indexer score, stable K512, and TP all-gather."""

import argparse
import inspect
import json
import os
from pathlib import Path
from statistics import median
import time

import torch
import torch.distributed as dist
from aiter import dtypes
from aiter.ops.topk import top_k_per_row_decode
from aiter.ops.triton.attention.pa_mqa_logits import deepgemm_fp8_paged_mqa_logits


HEADS = 32
DIM = 128
TOPK = 512
PAGE_ROWS = 8
MODEL_PAGE_TOKENS = 16
RATIO = 2


def setup_input(rows, live_rows, context, device):
    generator = torch.Generator(device=device).manual_seed(5713)
    num_pages = (context + MODEL_PAGE_TOKENS - 1) // MODEL_PAGE_TOKENS
    width = num_pages * PAGE_ROWS
    physical_pages = num_pages + 64
    page = torch.empty(
        physical_pages, PAGE_ROWS * (DIM + 4), device=device, dtype=torch.uint8
    )
    key = torch.randn(
        physical_pages, PAGE_ROWS, DIM, dtype=torch.bfloat16,
        device=device, generator=generator,
    ).to(dtypes.fp8)
    # The FP8 cache writer stores [page, dim_tile, key_row, 16 bytes].
    packed = key.view(torch.uint8).reshape(
        physical_pages, PAGE_ROWS, DIM // 16, 16
    ).transpose(1, 2).reshape(physical_pages, PAGE_ROWS * DIM)
    page[:, : PAGE_ROWS * DIM] = packed
    scales = 0.005 + 0.01 * torch.rand(
        physical_pages, PAGE_ROWS, device=device, generator=generator
    )
    page[:, PAGE_ROWS * DIM :] = scales.view(torch.uint8)
    page_order = torch.randperm(
        physical_pages, device=device, generator=generator, dtype=torch.int32
    )[:num_pages]
    table = page_order.expand(rows, num_pages).contiguous()
    table[live_rows:] = 0
    ends = torch.zeros(rows, device=device, dtype=torch.int32)
    ends[:live_rows] = torch.arange(
        context - live_rows + 1, context + 1, device=device, dtype=torch.int32
    ) // RATIO
    query = torch.randn(
        rows, 1, HEADS, DIM, device=device, generator=generator, dtype=torch.bfloat16
    ).to(dtypes.fp8)
    weights = torch.randn(rows, HEADS, device=device, generator=generator) * 0.01
    return query, page.view(physical_pages, PAGE_ROWS, 1, DIM + 4), weights, ends, table, width


def make_arm(inputs, scores, output, row_slice, gather=False, **knobs):
    query, cache, weights, ends, table, width = inputs
    query, weights = query[row_slice], weights[row_slice]
    ends, table = ends[row_slice], table[row_slice]
    count = query.shape[0]
    scores, selected = scores[:count], output[row_slice]

    def run():
        deepgemm_fp8_paged_mqa_logits(
            query, cache, weights, scores, ends, table, width,
            Preshuffle=True, KVBlockSize=PAGE_ROWS, **knobs,
        )
        top_k_per_row_decode(
            scores, 1, ends, selected, count, scores.stride(0), scores.stride(1),
            k=TOPK, stable=True,
        )
        if gather:
            # This rank writes into its own slot, then RCCL fills other ranks' slots.
            dist.all_gather_into_tensor(output, selected)

    return run


def samples_us(arms, rounds, iterations):
    samples = {name: {"event_us": [], "wall_us": []} for name in arms}
    for step in range(rounds):
        order = tuple(arms) if step % 2 == 0 else tuple(reversed(arms))
        for name in order:
            if dist.is_initialized():
                dist.barrier()
            torch.cuda.synchronize()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            wall_start = time.perf_counter_ns()
            start_event.record()
            for _ in range(iterations):
                arms[name]()
            end_event.record()
            end_event.synchronize()
            wall_us = (time.perf_counter_ns() - wall_start) / (1_000 * iterations)
            event_us = 1_000 * start_event.elapsed_time(end_event) / iterations
            samples[name]["event_us"].append(event_us)
            samples[name]["wall_us"].append(wall_us)
    return samples


def measure(rows, live_rows, context, device, rank, world, args):
    inputs = setup_input(rows, live_rows, context, device)
    width = inputs[-1]
    all_rows = slice(0, rows)
    scores = torch.empty(rows, width, dtype=torch.float32, device=device)
    baseline_out = torch.empty(rows, TOPK, dtype=torch.int32, device=device)
    candidate_out = torch.empty_like(baseline_out)
    baseline = make_arm(inputs, scores, baseline_out, all_rows)
    arms = {"replicated": baseline}
    configs = {"replicated": {}}
    if args.tune:
        configs.update({f"split{split}": {"SplitKV": split} for split in (1, 4, 8)})
        configs.update({f"chunk{chunk}": {"ChunkK": chunk} for chunk in (128, 512)})
        for name, knobs in configs.items():
            if name != "replicated":
                arms[name] = make_arm(inputs, scores, candidate_out, all_rows, **knobs)
    if world == 4:
        if rows % world:
            raise ValueError("This benchmark needs an equal-size row slot on each rank")
        stride = rows // world
        local = slice(rank * stride, (rank + 1) * stride)
        arms["tp4_contiguous"] = make_arm(inputs, scores, candidate_out, local, gather=True)
        configs["tp4_contiguous"] = {"rows_per_rank": stride}
    baseline()
    parity = {}
    candidate_errors = {}
    for name in tuple(arms)[1:]:
        try:
            arms[name]()
        except Exception as exc:
            if world > 1:
                raise
            candidate_errors[name] = f"{type(exc).__name__}: {exc}"
            del arms[name]
            continue
        failed = torch.count_nonzero(candidate_out != baseline_out).to(torch.int64)
        if world > 1:
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        parity[name] = failed.item()
        if parity[name]:
            del arms[name]
    samples = samples_us(arms, args.rounds, args.iterations)
    return {
        "scheduled_rows": rows,
        "live_rows": live_rows,
        "input_context": context,
        "index_context_ratio": RATIO,
        "physical_logits_width": width,
        "visible_key_range": [(context - live_rows + 1) // RATIO, context // RATIO],
        "configs": configs,
        "candidate_errors": candidate_errors,
        "max_rank_index_mismatches": parity,
        "rank_samples_us": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", default=8, type=int)
    parser.add_argument("--iterations", default=12, type=int)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.rounds < 2 or args.iterations < 1:
        parser.error("Use at least two rounds and one iteration")
    rank = int(os.getenv("LOCAL_RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    if world not in (1, 4):
        parser.error("Run with one GPU for tuning or four for TP4")
    if world == 1 and not args.tune:
        parser.error("Use --tune when running on one GPU")
    if world == 4 and args.tune:
        parser.error("Run the scorer tuning on one GPU and row sharding on four")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if world == 4:
        dist.init_process_group("nccl", device_id=device)
    try:
        info = torch.cuda.get_device_properties(device)
        if not info.gcnArchName.startswith("gfx942"):
            raise ValueError(f"Expected gfx942, received {info.gcnArchName}")
        local = [measure(*shape, device, rank, world, args)
                 for shape in [(8192, 8192, 98048), (2048, 1952, 100000)]]
        complete = [local] if world == 1 else [None] * world
        if world > 1:
            dist.all_gather_object(complete, local)
        if rank == 0:
            for index, shape in enumerate(local):
                arms = shape["rank_samples_us"]
                shape["max_rank_median_us"] = {
                    arm: {
                        metric: median([
                            max(result[index]["rank_samples_us"][arm][metric][round_id]
                                for result in complete)
                            for round_id in range(args.rounds)
                        ])
                        for metric in arms[arm]
                    }
                    for arm in arms
                }
            result = {
                "device": info.name,
                "arch": info.gcnArchName,
                "hip": torch.version.hip,
                "torch": torch.__version__,
                "scorer_path": inspect.getfile(inspect.unwrap(deepgemm_fp8_paged_mqa_logits)),
                "world_size": world,
                "rounds": args.rounds,
                "calls_per_round": args.iterations,
                "index_heads": HEADS,
                "index_dim": DIM,
                "index_k": TOPK,
                "index_page_rows": PAGE_ROWS,
                "preshuffle": True,
                "fp8_dtype": str(dtypes.fp8),
                "data": "synthetic replicated input with causal bounds and permuted physical pages",
                "ranks": complete,
            }
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
