# Evaluate tiled FP8 scoring with exact K512

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/indexer-topk-tp4.md)

This trial is archived. The integrated launcher keeps the faster control path. The fastest tile still increased latency at both target shapes. Full model validation is pending.

| Historical comparison | Before | After | Change |
|---|---:|---:|---:|
| Rank-local ms for 2,048 × 49,024 | 3.855 | 4.340 | +12.59% |

The measurements below apply to the original experiments. See the [December 14 integrated serving results](../serving/integrated-20261214/README.md). Integrated GSM8K validation is pending.

**PTL was `Enabled / VECTOR,F8` throughout the benchmark.** TianHao65/ATOM
tested a tiled composition of the existing AITER scorer and stable radix
selector. [Original FP8 scorer](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gluon/pa_mqa_logits.py#L572) · [Original stable radix selector](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/csrc/kernels/topk_per_row_kernels.cu#L4443) · [Tiled prototype](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/tiled-prefill/bench_tiled.py)

## What

For each key tile, score the same causal rows, retain the tile's stable
K512 IDs and scores, and merge the candidates with a final stable K512.
The prototype reuses a tile-sized FP32 score plane. The staging cost
includes the per-tile selectors, candidate packing and final merge.

## Data

The operator test used node 34 GPU 2, MI308X gfx942, the pinned image
`cfd987217fc4`, ATOM `5f6bdb75`, and AITER `ad0d5e20`. It modeled the
last TP4 rank's query rows at the two DeepSeek-V4.1-Flash-1017-FP4PTPC
`97cc9b32` serving shapes. It used 32 heads × 128 dimensions, E4M3FNUZ Q/K,
eight compressed keys per page, causal row bounds and permuted physical
pages. Both arms timed the rank-local score and selection using eight
alternating rounds with 12 calls per round. The TP4 ID all-gather sits
after this timed section in serving.
[Run receipt](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/tiled-prefill/run.json)

## Benchmarking and Profiling

| Scheduled rows / context | Rank-local rows × score width | Current K512 (ms) | 8,192-key tiles (ms) | 16,384-key tiles (ms) | 32,768-key tiles (ms) |
|---|---|---:|---:|---:|---:|
| 8,192 / 98,048 | 2,048 × 49,024 | 3.855 | 4.911 | 4.606 | 4.340 (+12.59%) |
| 2,048 / 100,000, 1,952 live | 512 × 50,000 | 0.850 | 1.291 | 1.104 | 0.977 (+15.00%) |

The 32,768-key configuration used 280 and 70 MiB of score and merge
scratch per rank. The current full score planes use 383 and 97.66 MiB.
The 8,192-key configuration reduced scratch to 120 and 32 MiB and had
the highest latency. The staged implementation regressed latency on both
sizes. [Per-round timing and scratch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/tiled-prefill/results.json)

## Validation

Each variant matched all selected int32 IDs in order, including padded
rows in the 2,048-row shape. All 68 monitor samples qualified for PTL and
recorded zero foreign GPU contexts. The owned container was released.
Matched 100K/1.5K serving and GSM8K remain pending for this operator-only
trial. [PTL and ownership](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/tiled-prefill/guard.jsonl) · [Cleanup](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/tiled-prefill/cleanup.json)
