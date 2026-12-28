"""Compare S8's Prefill row partition and Decode selector with stable references."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from aiter import dtypes
from aiter.dist.parallel_state import (
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from aiter.ops.topk import top_k_per_row_decode
from atom.model_ops.deepseek_v41.ballot_topk import try_ballot_topk
from atom.model_ops.deepseek_v41.index_plane import IndexUnits
from atom.model_ops.deepseek_v41.paged_scoring import score_topk_quantized
from atom.model_ops.deepseek_v41.unit_table import unit_table
from atom.model_ops.indexer import RowSplit

PAGE_TOKENS = 128
RATIO = 2
UNIT_ROWS = 8
UNITS_PER_PAGE = PAGE_TOKENS // (RATIO * UNIT_ROWS)
HEADS = 32
DIM = 128
TOPK = 512
SEED = 5713
PREFILL_SHAPES = [(8192, 8192, 98048), (2048, 1952, 100000)]
DECODE_WIDTHS = [(16384, 16384), (51200, 50000), (102400, 100000)]


def check_prefill(rows, live, context, rank):
    device = torch.device("cuda", rank)
    rng = torch.Generator(device=device).manual_seed(SEED)
    num_pages = (context + PAGE_TOKENS - 1) // PAGE_TOKENS
    pool_pages = num_pages + 64
    num_units = pool_pages * UNITS_PER_PAGE
    keys = torch.randn(
        num_units, UNIT_ROWS, DIM, dtype=torch.bfloat16, device=device, generator=rng
    ).to(dtypes.fp8)
    # Each eight-row index block stores 16-byte FP8 tiles followed by eight FP32 scales.
    block_bytes = torch.empty(num_units, UNIT_ROWS * (DIM + 4), dtype=torch.uint8, device=device)
    preshuffled = keys.view(torch.uint8).reshape(num_units, UNIT_ROWS, DIM // 16, 16)
    block_bytes[:, : UNIT_ROWS * DIM] = preshuffled.transpose(1, 2).reshape(num_units, -1)
    scales = 0.005 + 0.01 * torch.rand(num_units, UNIT_ROWS, device=device, generator=rng)
    block_bytes[:, UNIT_ROWS * DIM :] = scales.view(torch.uint8)
    cache = IndexUnits(block_bytes.view(num_units, UNIT_ROWS, DIM + 4), None)

    pages = torch.randperm(pool_pages, dtype=torch.int32, device=device, generator=rng)
    page_table = pages[:num_pages].reshape(1, -1)
    batch_ids = torch.zeros(rows, dtype=torch.int32, device=device)
    batch_ids[live:] = -1
    tables = unit_table(page_table, batch_ids, UNITS_PER_PAGE)
    visible = torch.zeros(rows, dtype=torch.int32, device=device)
    positions = torch.arange(context - live + 1, context + 1, dtype=torch.int32, device=device)
    visible[:live] = positions // RATIO

    query = torch.randn(rows, HEADS, DIM, dtype=torch.bfloat16, device=device, generator=rng).to(dtypes.fp8)
    weights = torch.randn(rows, HEADS, device=device, generator=rng) * 0.01
    inputs = (query, weights, cache, tables, visible)
    reference, _ = score_topk_quantized(*inputs, topk=TOPK)
    split = RowSplit.of(rows, rank, 4, group="tp")
    candidate, _ = score_topk_quantized(*inputs, topk=TOPK, row_split=split)
    live_ids = candidate[:live]
    out_of_range = (live_ids < 0) | (live_ids >= visible[:live, None])
    return {
        "rank": rank, "rows": rows, "live": live, "context": context,
        "width": tables.shape[1] * UNIT_ROWS, "local_rows": split.stride,
        "ids_compared": candidate.numel(),
        "mismatches": int((candidate != reference).sum().item()),
        "out_of_range": int(out_of_range.sum().item()),
        "unordered": int((live_ids[:, 1:] <= live_ids[:, :-1]).sum().item()),
        "invalid_padding": int((candidate[live:] != -1).sum().item()),
        "global_id_sha256": hashlib.sha256(candidate.cpu().numpy().tobytes()).hexdigest(),
    }


def check_decode(rank):
    device = torch.device("cuda", rank)
    rng = torch.Generator(device=device).manual_seed(SEED)
    results = []
    for width, live in DECODE_WIDTHS:
        logits = torch.randn(1, width, device=device, generator=rng).mul_(4).round_()
        lengths = torch.tensor([live], dtype=torch.int32, device=device)
        reference = torch.empty(1, TOPK, dtype=torch.int32, device=device)
        candidate = torch.empty_like(reference)
        if not try_ballot_topk(logits, lengths, candidate):
            raise ValueError(f"Ballot dispatch declined width {width}")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            if not try_ballot_topk(logits, lengths, candidate):
                raise ValueError(f"Ballot graph dispatch declined width {width}")
        replays = []
        for length in (live, 1, 511, 512, 513, live - 1, live):
            lengths.fill_(length)
            top_k_per_row_decode(logits, 1, lengths, reference, 1, width, 1, k=TOPK, stable=True)
            graph.replay()
            replays.append({"live": length, "mismatches": int((reference != candidate).sum().item())})
        results.append({"width": width, "graph_replays": replays})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 4:
        parser.error("Launch four TP ranks.")
    torch.cuda.set_device(rank)
    init_distributed_environment(world_size=4, rank=rank, local_rank=rank, distributed_init_method="env://")
    initialize_model_parallel(tensor_model_parallel_size=4)
    try:
        prefill = [None] * 4
        decode = [None] * 4
        dist.all_gather_object(prefill, [check_prefill(*shape, rank) for shape in PREFILL_SHAPES])
        dist.all_gather_object(decode, check_decode(rank))
        if rank == 0:
            error_fields = ("mismatches", "unordered", "out_of_range", "invalid_padding")
            errors = sum(row[field] for arm in prefill for row in arm for field in error_fields)
            errors += sum(row["mismatches"] for arm in decode for shape in arm for row in shape["graph_replays"])
            identical_ranks = all(len({arm[i]["global_id_sha256"] for arm in prefill}) == 1 for i in range(len(PREFILL_SHAPES)))
            passed = errors == 0 and identical_ranks
            report = {
                "pass": passed, "seed": SEED, "heads": HEADS, "head_dim": DIM, "topk": TOPK,
                "model_page_tokens": PAGE_TOKENS, "compressed_rows_per_unit": UNIT_ROWS,
                "units_per_page": UNITS_PER_PAGE, "ranks": prefill, "decode_ballot_per_rank": decode,
            }
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            if not passed:
                raise ValueError("See the per-rank ID checks in the result file.")
    finally:
        destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
