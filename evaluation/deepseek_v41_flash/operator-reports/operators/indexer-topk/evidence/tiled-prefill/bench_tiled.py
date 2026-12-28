"""Compare exact tiled Prefill Indexer with the current per-rank scorer."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

from baseline import PAGE_ROWS, TOPK, make_arm, samples_us, setup_input
from baseline import deepgemm_fp8_paged_mqa_logits, top_k_per_row_decode


@triton.jit
def pack_tile(scores, selected, merge_scores, merge_ids, OFFSET: tl.constexpr,
              TILE: tl.constexpr, SCORE_WIDTH: tl.constexpr, MERGE_WIDTH: tl.constexpr,
              K: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, K)
    index = tl.load(selected + row * K + col)
    valid = (index >= 0) & (index < SCORE_WIDTH)
    values = tl.load(scores + row * SCORE_WIDTH + index, valid, other=-float('inf'))
    dst = row * MERGE_WIDTH + TILE * K + col
    tl.store(merge_scores + dst, values)
    tl.store(merge_ids + dst, tl.where(valid, index + OFFSET, -1))


@triton.jit
def restore_indices(merge_ids, selected, result, MERGE_WIDTH: tl.constexpr,
                    K: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, K)
    offset = row * K + col
    index = tl.load(selected + offset)
    ids = tl.load(merge_ids + row * MERGE_WIDTH + index,
                  (index >= 0) & (index < MERGE_WIDTH), other=-1)
    tl.store(result + offset, ids)


def tiled_arm(inputs, row_slice, tile_width, result):
    query, cache, weights, ends, table, width = inputs
    query, weights = query[row_slice], weights[row_slice]
    ends, table = ends[row_slice], table[row_slice]
    count = query.shape[0]
    num_tiles = triton.cdiv(width, tile_width)
    merge_width = num_tiles * TOPK
    merge_scores = torch.empty((count, merge_width), dtype=torch.float32, device=query.device)
    merge_ids = torch.empty_like(merge_scores, dtype=torch.int32)
    selected = torch.empty((count, TOPK), dtype=torch.int32, device=query.device)
    merged = torch.empty_like(selected)
    merge_ends = torch.where(ends >= TOPK, merge_width, ends).contiguous()
    storage = torch.empty(count * tile_width, dtype=torch.float32, device=query.device)
    tiles = []
    for tile, offset in enumerate(range(0, width, tile_width)):
        span = min(tile_width, width - offset)
        if span < TOPK or span % PAGE_ROWS:
            raise ValueError(f'Unsupported last tile width {span}')
        tile_table = table[:, offset // PAGE_ROWS:(offset + span) // PAGE_ROWS].contiguous()
        tile_ends = (ends - offset).clamp(min=0, max=span).contiguous()
        scores = storage[:count * span].view(count, span)
        tiles.append((tile, offset, span, tile_table, tile_ends, scores))

    def run():
        for tile, offset, span, tile_table, tile_ends, scores in tiles:
            deepgemm_fp8_paged_mqa_logits(
                query, cache, weights, scores, tile_ends, tile_table, span,
                Preshuffle=True, KVBlockSize=PAGE_ROWS,
            )
            top_k_per_row_decode(
                scores, 1, tile_ends, selected, count, span, 1, k=TOPK, stable=True,
            )
            pack_tile[(count,)](
                scores, selected, merge_scores, merge_ids, offset, tile, span, merge_width, TOPK,
            )
        top_k_per_row_decode(
            merge_scores, 1, merge_ends, merged, count, merge_width, 1, k=TOPK, stable=True,
        )
        restore_indices[(count,)](merge_ids, merged, result, merge_width, TOPK)

    scratch_bytes = sum(tensor.nbytes for tensor in (storage, merge_scores, merge_ids, selected, merged))
    return run, scratch_bytes


def measure(rows, live_rows, context, rank, rounds, iterations):
    inputs = setup_input(rows, live_rows, context, torch.device('cuda'))
    width = inputs[-1]
    count = rows // 4
    row_slice = slice(rank * count, (rank + 1) * count)
    scores = torch.empty((count, width), dtype=torch.float32, device='cuda')
    baseline_out = torch.empty((rows, TOPK), dtype=torch.int32, device='cuda')
    baseline = make_arm(inputs, scores, baseline_out, row_slice)
    baseline()
    reference = baseline_out[row_slice]
    arms = {'current': baseline}
    variants = {'current': {'scratch_bytes': scores.nbytes}}
    for tile_width in (8192, 16384, 32768):
        name = f'tile-{tile_width}'
        result = torch.empty_like(reference)
        run, scratch_bytes = tiled_arm(inputs, row_slice, tile_width, result)
        run()
        mismatches = int(torch.count_nonzero(reference != result).item())
        variants[name] = {'scratch_bytes': scratch_bytes, 'id_mismatches': mismatches}
        if not mismatches:
            arms[name] = run
    records = samples_us(arms, rounds, iterations)
    for name, values in records.items():
        variants[name].update(event_us=values['event_us'], p50_us=median(values['event_us']))
    return {
        'scheduled_rows': rows, 'live_rows': live_rows, 'rank_slot': rank,
        'rows_per_rank': count, 'context': context, 'fp32_logits_width': width,
        'topk': TOPK, 'cache_page_rows': PAGE_ROWS, 'variants': variants,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rank-slot', type=int, default=3, choices=range(4))
    parser.add_argument('--rounds', type=int, default=8)
    parser.add_argument('--iterations', type=int, default=12)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    results = {
        'torch': torch.__version__, 'rocm': torch.version.hip,
        'device': torch.cuda.get_device_name(0), 'rounds': args.rounds,
        'iterations': args.iterations,
        'shapes': [measure(*shape, args.rank_slot, args.rounds, args.iterations)
                   for shape in ((8192, 8192, 98048), (2048, 1952, 100000))],
    }
    args.output.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
