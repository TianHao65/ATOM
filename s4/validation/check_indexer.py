"""Check the official FP8 paged scorer against its unpartitioned output on four ranks."""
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
from atom.model_ops.deepseek_v41.index_plane import IndexUnits
from atom.model_ops.deepseek_v41.paged_scoring import score_topk_paged
from atom.model_ops.deepseek_v41.unit_table import unit_table

PAGE_TOKENS = 128
RATIO = 2
UNIT_ROWS = 8
UNITS_PER_PAGE = PAGE_TOKENS // (RATIO * UNIT_ROWS)
HEADS = 32
DIM = 128
TOPK = 512
SEED = 5713
PREFILL_SHAPES = [(8192, 8192, 98048), (2048, 1952, 100000)]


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

    query = torch.randn(rows, HEADS, DIM, dtype=torch.bfloat16, device=device, generator=rng)
    weights = torch.randn(rows, HEADS, device=device, generator=rng).to(torch.bfloat16)
    weights[0].zero_()  # One tie-dense live row, plus any padded rows.
    inputs = (query, weights, cache, tables, visible)
    opts = dict(topk=TOPK, weights_scale=DIM**-0.5 * HEADS**-0.5)
    # Both sides run the real V4.1 query quantization, score and stable K512 selector.
    reference, _ = score_topk_paged(*inputs, **opts)
    candidate, _ = score_topk_paged(*inputs, prefill_tp_rank=rank, **opts)
    live_ids = candidate[:live]
    out_of_range = (live_ids < 0) | (live_ids >= visible[:live, None])
    return {
        "rank": rank, "rows": rows, "live": live, "context": context,
        "width": tables.shape[1] * UNIT_ROWS, "local_rows": rows // 4,
        "ids_compared": candidate.numel(),
        "mismatches": int((candidate != reference).sum().item()),
        "out_of_range": int(out_of_range.sum().item()),
        "unordered": int((live_ids[:, 1:] <= live_ids[:, :-1]).sum().item()),
        "tie_order_mismatches": int((candidate[0] != torch.arange(TOPK, device=device)).sum().item()),
        "invalid_padding": int((candidate[live:] != -1).sum().item()),
        "global_id_sha256": hashlib.sha256(candidate.cpu().numpy().tobytes()).hexdigest(),
    }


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
        gathered = [None] * 4
        mine = [check_prefill(*shape, rank) for shape in PREFILL_SHAPES]
        dist.all_gather_object(gathered, mine)
        if rank == 0:
            errors = ("mismatches", "unordered", "out_of_range", "invalid_padding", "tie_order_mismatches")
            passed = all(not row[e] for arm in gathered for row in arm for e in errors)
            passed &= all(len({arm[i]["global_id_sha256"] for arm in gathered}) == 1 for i in range(len(mine)))
            report = dict(passed=passed, seed=SEED, heads=HEADS, head_dim=DIM, topk=TOPK, page_tokens=PAGE_TOKENS, ranks=gathered)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            if not passed:
                raise RuntimeError("See numerical comparison")
    finally:
        destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
