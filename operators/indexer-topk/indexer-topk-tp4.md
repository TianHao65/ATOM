# Ballot indexer top-k on DeepSeek-V4.1-Flash

**PTL was verified as `Enabled / VECTOR,F8` on all four MI308X GPUs, node 52
GPU 0–3.** Read-only checks matched PCI BDF, state, and format before server
launch, during serving and profiling, and after cleanup. [PTL audit](evidence/ptl-enabled/audit.json)

## What

The ATOM adapter routes stable K=512 indexer selection on the gfx942 FP8
paged index cache to AITER Ballot during non-tentative, single-token Decode.
Ballot uses wave ballots and popcount during radix counting. The baseline uses
AITER FlyDSL for 16,384-column rows and HIP radix selection for longer rows.
The Ballot arm loads the pinned library through `ATOM_DSV41_BALLOT_TOPK_LIB`.
Both arms use ATOM Triton sparse attention. [ATOM adapter](https://github.com/TianHao65/ATOM/commit/e26da2ae6e2b7a85bd8cde2a9f67f8238a3f276f) · [AITER Ballot kernel](https://github.com/ROCm/aiter/commit/7f36447ac7a235d15d8de7b4598c2c167d85da67)

## Data

| Parameter | Setting |
|---|---|
| Model and topology | DeepSeek-V4.1-Flash-1017 `08c8657`, TP4 Base, C1, DSpark off |
| Model formats | Native FP8 PTPC for FFN experts, BF16 KV cache, FP8 paged index cache |
| Runtime | Image `cfd987217fc4`, ROCm 7.2.4, PyTorch 2.10.0, AITER `ad0d5e20`, tested ATOM overlay `b2b8a1b` |
| Serving | 100,000 input / 150 output tokens, eight matched requests per start, batch-1 Decode graph, profiler off |
| Profile | Separate matched 100,000 input / 24 output request per arm, two Prefill chunks and 24 Decode graph replays per rank |
| Prefix cache | 90,000-token shared prefix prime, 89,984 cached tokens for each measured request |
| Selector shape | Batch 1, `next_n=1`, `stable=True`, FP32 logits, int32 output `[1, 512]` |

## Benchmarking and Profiling

### 100K/150 serving

Each arm had an independent server start. Every official request contributes
to its row. GPU guards sampled no foreign process in the timed request windows.

| Comparison, C1 | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 E2E (ms) |
|---|---:|---:|---:|---:|
| ATOM baseline → AITER Ballot | 79.82 → 82.98 (+3.96%) | 616.38 → 617.53 (+0.19%) | 7.691 → 7.300 (−5.08%) | 1,770.17 → 1,705.46 (−3.66%) |

The independent PTL-enabled ATOM control recorded **1,765.00 ms** P50 E2E,
a **0.29%** difference from the first ATOM start. [Matched request evidence](evidence/ptl-enabled/audit.json)

### 100K/24 selector profile

Each rank executed eight K512 selectors per Decode graph. The Ballot arm
used seven unsplit calls and one split call. Prefill used 12 HIP radix calls
per rank over both chunks in each arm. The table uses rank 0 GPU kernel
durations across the 24 Decode replays. Physical widths for the call groups
are inferred from the scorer and selector order and configured index geometry.

| Inferred physical columns | Calls per replay | ATOM P50 (µs/call) | AITER Ballot P50 (µs/call) |
|---:|---:|---:|---:|
| 16,384 | 4 | 24.419 | 20.379 |
| 51,200 | 3 | 59.879 | 38.399 |
| 102,400 | 1 | 93.920 | 59.639 |

| Rank 0 graph measurement | ATOM baseline → AITER Ballot |
|---|---:|
| P50 sum of eight K512 kernels (µs/replay) | 367.59 → 245.23 |
| P50 span of the entire Decode graph (ms/replay) | 7.862 → 7.744 |

The K512 sum covers the tagged selector kernels. The Ballot 100K/24 profiled
request overlapped a sampled external KFD compute queue on GPU 2 (rank 2) at
03:42:37.712 UTC. The profile timings are observations from those captures.
The serving table uses its own timing window. [Trace hashes, selector statistics and guard sample](evidence/ptl-enabled/audit.json)

The rank 0 screenshots show the 8,192-row Prefill radix selector at context
98,048 and the first 51,200-column K512 call in Decode graph replay 13.
The Decode call is attributed to layer 2 from model order.
[Trace hashes and verified slice positions](evidence/ptl-enabled/perfetto/capture-manifest.json)

#### Prefill

**Before**

![Prefill before](evidence/ptl-enabled/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F7493e71bc5f1d6de74c330e2219ba24d5b2770d6%2Foperators%2Fsparse-attention%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-before.trace.json.gz&visStart=4893160001808163&visEnd=4893160007808163&table=slice&ts=4893160002808163&dur=4939698)

**After**

![Prefill after](evidence/ptl-enabled/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F2e428f1df085b8cb79401ad19157645d3e9e2a74%2Foperators%2Findexer-topk%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-after.trace.json.gz&visStart=4893931528141212&visEnd=4893931534141212&table=slice&ts=4893931529141212&dur=4902337)

#### Decode

**Before**

![Decode before](evidence/ptl-enabled/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F7493e71bc5f1d6de74c330e2219ba24d5b2770d6%2Foperators%2Fsparse-attention%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-before.trace.json.gz&visStart=4893160652791652&visEnd=4893160653031652&table=slice&ts=4893160652836652&dur=62279)

**After**

![Decode after](evidence/ptl-enabled/perfetto/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F2e428f1df085b8cb79401ad19157645d3e9e2a74%2Foperators%2Findexer-topk%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-after.trace.json.gz&visStart=4893932145648394&visEnd=4893932145888394&table=slice&ts=4893932145693394&dur=34079)

### Whole-model baseline profile

The baseline 100K/24 rank 0 profile sums GPU kernel, copy and fill durations
over both Prefill chunks and 24 Decode graphs, including stream overlap. Generic
GEMMs, normalization and other shared kernels are grouped under projections
and other GPU work.

| Kernel family | GPU work (ms) | Share |
|---|---:|---:|
| Sparse attention and inverse RoPE | 194.69 | 25.02% |
| Projections and other GPU work | 179.22 | 23.03% |
| MoE routing and expert kernels | 145.43 | 18.69% |
| mHC | 103.88 | 13.35% |
| Indexer scoring and selection | 75.12 | 9.65% |
| TP collectives | 72.95 | 9.38% |
| Embedding and Engram kernels | 4.37 | 0.56% |
| Device copies and fills | 2.14 | 0.28% |
| Sampling kernels | 0.28 | 0.04% |
| **Total** | **778.07** | **100%** |

[Baseline kernel-family evidence](evidence/ptl-enabled/audit.json)

## Validation

- All eight serving request pairs matched prompt hashes, cache-hit counts and
  output lengths. Greedy SSE output hashes matched on 1/8 pairs. Model-level
  accuracy remains unmeasured.
- Trace hashes were checked for all four ranks in both arms. Every Decode graph
  contained the expected eight scoring calls, one K2048 block-ranking call,
  four candidate lifts and 40 MoE routing top-k calls.
- Cleanup records confirm release of the owned containers and test port.
  [Paired request and trace audit](evidence/ptl-enabled/audit.json)

## Prefill FP8 Indexer

**PTL was `Enabled / VECTOR,F8`** on node 52 MI308X GPU 4 for the scorer sweep
and GPU 4–7 for the TP4 run.

### What

The V4.1 Indexer is replicated across TP ranks. The candidate has each rank
score one contiguous query-row partition against the full local FP8 key
cache. An in-place RCCL all-gather assembles the stable K512 IDs in original
query-row order. The serving adapter targets the two measured C1, ratio-2
Prefill shapes in layers 2, 8, and 14. Both the score and the selector
use the existing AITER kernels.

### Data

| Parameter | Setting |
|---|---|
| Target geometry | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, TP4 C1 Prefill |
| Runtime | MI308X gfx942, image `cfd987217fc4`, AITER `ad0d5e20`, PyTorch 2.10.0, ROCm 7.2.4 |
| Indexer geometry | 32 heads × 128 dims, FP8 E4M3FNUZ, FP32 logits, stable K512 int32 IDs |
| Cache layout | 16-token model pages, eight compressed keys per preshuffled page, ratio 2 |
| First chunk | 8,192 live rows, context 98,048, logits width 49,024 |
| Final chunk | 1,952 live rows padded to 2,048, context 100,000, logits width 50,000 |
| Timing | Eight alternating rounds × 12 eager calls after parity warmup with seeded synthetic FP8 inputs, causal row bounds, and permuted physical pages |

### Benchmarking and Profiling

The TP4 table reports the median of each round's slowest rank. Each rank
scores 2,048 or 512 rows, respectively. Candidate times include all-gather
into the 16 MiB or 4 MiB final ID tensor.

| Prefill shape | Replicated score + K512 | TP4 row partition + all-gather | Change |
|---|---:|---:|---:|
| 8,192 live rows, 49,024 columns | 15.393 ms | 4.041 ms | −73.74% |
| 1,952/2,048 rows, 50,000 columns | 3.712 ms | 1.064 ms | −71.35% |

The single-GPU scorer sweep found `ChunkK=512` saved 1.81% and 1.84% against
the default on the two shapes. `ChunkK=128` and `SplitKV=1/4/8` increased
latency on both. The TP4 row-partition experiment uses the default scorer
parameters. [Benchmark evidence](evidence/prefill-row-partition/results.json)

### Validation

All evaluated configurations matched stable K512 IDs exactly. All
266 guard samples across both runs had qualifying PTL, and all pre-result
samples had empty foreign-process lists. Two samples taken 2.04 s and 2.82 s
after the TP4 results were written contained VRAM entries with unresolved
ownership and empty compute-queue lists. Both containers were removed and
their GPU processes were released. [Benchmark source](evidence/prefill-row-partition/bench_prefill_indexer.py) · [Run evidence](evidence/prefill-row-partition/results.json)

[Attention follow-up 100K serving results](../../README.md#attention-follow-up-100k-serving)
