# FP8 Indexer Scoring and Top-k Selection

**Prefill splits the rows. Decode narrows the search.** The [TP4 Prefill scorer](#prefill-fp8-indexer) distributes query rows across ranks and gathers the selected IDs. [Decode](#decode-ballot) uses a Wave-Ballot selector. Reusing candidate blocks for K512 reduced the [layer 20 replay](../../serving/integrated-20261224.md#operator-checks) from 55.622 to 48.776 µs.

> **[#4384 vs. ATOM main](../../serving/pr-main-20261224.md)** · Stable starts. TTFT fell by 44.99 ms (7.74%). All eight prompts reached the first token sooner than on either main start. [All starts](../../serving/pr-main-20261224.md#all-starts)

> **#4384 `3b48a999` validation.** Both GSM8K arms used the replicated scorer. The split scorer matched all 10,485,760 K512 IDs per rank across the two target shapes. [GSM8K scores and coverage](../../serving/pr-main-20261224.md#pr-head-switch-validation) · [Target-shape check](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4384/indexer-checks.json)

> **Projection comparison.** Eight layers run the fused FP8 query and Wave-Ballot selector per Decode step in both builds. [Layer IDs and Indexer path](../README.md#indexer-and-sparse-attention) · [Serving results](../../serving/README.md)

**PTL was `Enabled / VECTOR,F8` on node 52 MI308X GPUs 0–3 for serving,
GPU 4 for the Prefill scorer sweep, and GPUs 4–7 for the isolated TP4
Prefill run.** [Serving device audit](evidence/ptl-enabled/audit.json) · [Prefill operator device audit](evidence/prefill-row-partition/results.json)

Tianxing Wu (`@Chi-Chu319`) wrote the original AITER Decode Ballot Top-k kernel.
TianHao65/ATOM added the Prefill TP4 row partition using AITER's FP8 scorer.
[Original HIP Ballot Top-k kernel](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L893) · [AITER paged FP8 MQA logits kernel](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gluon/pa_mqa_logits.py#L572) · [ATOM row-partition adapter](../../evidence/attention-followup/atom-attention.patch#L156) · [Report overview](../../README.md)

## What

- **S2 · Decode Wave-Ballot Top-k.** `ATOM_DSV41_BALLOT_TOPK_LIB` dispatches stable K512
  selection on the FP8 paged index cache to AITER's wave-ballot radix
  kernel for non-tentative, single-token Decode. The baseline uses AITER
  FlyDSL at 16,384 columns and HIP radix at longer widths. Both arms use
  ATOM Triton sparse attention. [ATOM Ballot launcher](https://github.com/TianHao65/ATOM/blob/e26da2ae6e2b7a85bd8cde2a9f67f8238a3f276f/atom/model_ops/deepseek_v41/ballot_topk.py#L35) · [Split Ballot kernel for long rows](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L916)
- **S4 · Prefill TP4 query-row partition.** Each rank scores a contiguous slice of
  query rows against its full local FP8 key cache. An in-place RCCL
  all-gather assembles stable K512 int32 IDs in the original query order.
  The serving adapter uses the existing AITER kernels at the two measured
  C1 ratio-2 shapes in layers 2, 8, and 14. [Stable radix Top-k kernel](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/csrc/kernels/topk_per_row_kernels.cu#L4443)

The later tiled scorer reused the S4 selection order to reduce scratch.
Even its fastest tile increased rank-local latency at both Prefill shapes.
[Tiled scoring and exact K512 trial](#prefill-tiled-fp8-scoring-and-exact-k512)

## Data

The table gives the workloads for the original Decode Ballot comparison
and the Prefill row-partition tests. Both used MI308X gfx942, image
`cfd987217fc4`, ROCm 7.2.4, PyTorch 2.10.0 and AITER `ad0d5e20`.

| Parameter | Decode Ballot | Prefill TP4 row partition |
|---|---|---|
| Checkpoint | DeepSeek-V4.1-Flash-1017 `08c8657`, online FP8 PTPC for FFN experts | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` |
| ATOM | Tested overlay `b2b8a1b` | `5f6bdb75` with attention overlays |
| Model serving | TP4 Base, C1, DSpark off, BF16 KV and FP8 paged index cache | TP4 C1, DSpark off, BF16 KV and FP8 paged index cache |
| Serving timing | 100K input / 150 output, eight matched requests per independent start, M1 Decode graph, profiler off | 100K input / 1.5K output, eight matched requests per independent start for the combined candidate, profiler off |
| Cache and profile | 90K prefix prime, 89,984 cached tokens per timed request, separate 100K/24 profiles per arm with two Prefill chunks and 24 Decode replays | Same prefix and profile geometry, plus one 100K/1.5K warmup per start |
| Indexer geometry | `next_n=1`, stable K512, FP32 logits and int32 output `[1,512]` | 32 heads × 128 dimensions, FP8 E4M3FNUZ Q/K, FP32 logits, stable K512 int32 IDs, eight compressed keys per preshuffled 16-token cache page |
| Prefill shapes | — | 8,192 rows at context 98,048, width 49,024. 1,952 live rows padded to 2,048 at context 100,000, width 50,000. |
| Isolated timing | — | Eight alternating rounds × 12 eager calls after parity warmup, with seeded synthetic FP8 input, causal bounds, and permuted physical pages |

[Ballot run audit](evidence/ptl-enabled/audit.json) · [100K/150 serving and quantization settings](../sparse-attention/evidence/ptl-enabled/benchmark-setup.json) · [Prefill benchmark source](evidence/prefill-row-partition/bench_prefill_indexer.py) · [Combined serving configuration](../../evidence/attention-followup/paired-serving.json)

## Benchmarking and Profiling

### Cumulative TP4 serving steps

S2 and S4 are separate 100K/1.5K starts from the cumulative series.
S4 includes both HIP CSA and Prefill row partitioning on top of S2.
Both used DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` on node 52 GPUs
0–3 with TP4 C1, DSpark off, BF16 KV and FP8 index cache. Each start
timed eight requests with 89,984 cached input tokens after a 90K prefix
prime. S4 also ran a 100K/1.5K warmup before timing.

| Stage | Enabled functionality | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s |
|---|---|---:|---:|---:|---:|
| S2 | Fused MoE and Decode Wave-Ballot Top-k, with ATOM Triton attention | 588.77 | 6.838 | 10.836 | 137.20 |
| S4 | Fused MoE, Decode Wave-Ballot Top-k, HIP CSA and Prefill TP4 query-row partitioning | 464.07 | 6.737 | 10.589 | 141.71 |

Each S2 rank executed eight Ballot selectors per M1 replay. Each S4
rank also executed three partitioned score, selection, and ID gather
chains per Prefill chunk. Both steps used the original output projection.
[S2 timings and dispatch](../../evidence/operator-steps/decode-indexer-topk.json) · [S4 timings and dispatch](../../evidence/operator-steps/prefill-indexer-row-partition.json) · [All cumulative steps](../../README.md#attention-follow-up-100k-serving)

### Prefill FP8 Indexer

Isolated latency is the median of each round's slowest rank. The candidate
scores 2,048 or 512 rows per rank and includes all-gather into the 16 MiB
or 4 MiB final ID tensor, respectively.

| Prefill shape | Replicated score + K512 | TP4 row partition + all-gather | Change |
|---|---:|---:|---:|
| 8,192 live rows, 49,024 columns | 15.393 ms | 4.041 ms | −73.74% |
| 1,952/2,048 rows, 50,000 columns | 3.712 ms | 1.064 ms | −71.35% |

On one GPU, `ChunkK=512` saved 1.81% and 1.84% on the two shapes. `ChunkK=128`
and `SplitKV=1/4/8` increased latency on both. The TP4 run used the default
scorer configuration. [Isolated benchmark evidence](evidence/prefill-row-partition/results.json)

In the 100K/24 combined serving profile, the six rank-0 Prefill Indexer
chains took **60.78 → 16.90 ms** across the two chunks, including candidate
ID all-gather. The paired 100K/1.5K serving results cover both Prefill row
partitioning and Decode output projection fusion. [Four-rank kernel audit](../../evidence/attention-followup/attention-chains.json) · [Combined serving results](../../README.md#attention-follow-up-100k-serving)

### Decode Ballot

This 100K/150 comparison on checkpoint `08c8657` changed only the Decode
selector. Each arm used a fresh start and timed all eight requests.
GPU guards sampled no foreign process during timing.

| Concurrency | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (ms) |
|---:|---|---|---|---|
| 1 | 79.82 → 82.98 (+3.96%) | 616.38 → 617.53 (+0.19%) | 7.691 → 7.300 (−5.08%) | 1,770.17 → 1,705.46 (−3.66%) |

The independent ATOM control recorded 1,765.00 ms P50 ETE, within 0.29%
of the first control. [Matched serving requests and controls](evidence/ptl-enabled/audit.json)

The rank-0 100K/24 profile includes eight stable K512 selectors per Decode
replay. Ballot uses seven unsplit calls and one split call. Workload order
and index geometry identify each inferred physical width.

| Physical columns | Calls per replay | ATOM P50 (µs/call) | AITER Ballot P50 (µs/call) |
|---:|---:|---:|---:|
| 16,384 | 4 | 24.419 | 20.379 |
| 51,200 | 3 | 59.879 | 38.399 |
| 102,400 | 1 | 93.920 | 59.639 |

Rank-0 P50 summed K512 kernel time went from 367.59 to 245.23 µs per replay.
The full GPU graph span went from 7.862 to 7.744 ms. In the whole-model
baseline profile, Indexer scoring and selection accounted for 75.12 ms
of summed GPU work (9.65% of 778.07 ms, including stream overlap).
One foreign compute queue on GPU 2 overlapped the Ballot profile.
[Selector statistics, full baseline breakdown, and profile guard](evidence/ptl-enabled/audit.json)

### Perfetto

Both pairs show rank 0 from complete 100K/24 traces. The Prefill pair shows
8,192 rows at context 98,048 and zero-based layer 2, inferred from model
order, in the combined serving runs. The Decode pair shows the first
51,200-column K512 call on replay 13, also attributed to layer 2, in the
Ballot comparison. [Prefill capture manifest](../../evidence/attention-followup/perfetto/capture-manifest.json) · [Decode capture manifest](evidence/ptl-enabled/perfetto/capture-manifest.json)

#### Prefill

**Before**

![Prefill before](../../evidence/attention-followup/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-before.trace.json.gz&visStart=5321973600459566&visEnd=5321973618534312&table=slice&ts=5321973600959566&dur=12165887)

**After**

![Prefill after](../../evidence/attention-followup/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-after.trace.json.gz&visStart=5324468415395743&visEnd=5324468433470489&table=slice&ts=5324468415895743&dur=2981049)

#### Decode

**Before**

![Decode before](evidence/ptl-enabled/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F7493e71bc5f1d6de74c330e2219ba24d5b2770d6%2Foperators%2Fsparse-attention%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-before.trace.json.gz&visStart=4893160652791652&visEnd=4893160653031652&table=slice&ts=4893160652836652&dur=62279)

**After**

![Decode after](evidence/ptl-enabled/perfetto/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F2e428f1df085b8cb79401ad19157645d3e9e2a74%2Foperators%2Findexer-topk%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-after.trace.json.gz&visStart=4893932145648394&visEnd=4893932145888394&table=slice&ts=4893932145693394&dur=34079)

## Validation

- **GSM8K on the FP4PTPC checkpoint.** S1 and S2 each scored 1,224/1,319
  (92.80%) strict and 1,223/1,319 (92.72%) flexible. S3 and S4 each scored
  1,223/1,319 (92.72%) strict and 1,222/1,319 (92.65%) flexible. Each
  stage pair produced 1,319 identical completion texts with 3-shot prompts,
  C1, temperature 0 and a 256-token cap. S2 loaded the Ballot library on
  all four ranks. S4's short prompts took the original Prefill path. The
  isolated K512 parity check below covers the long-context S4 shapes.
  [Stage protocol, scores, per-question checksums, dispatch and PTL](../../evidence/gsm8k/stage-accuracy.json)
- **Prefill.** Every tested isolated configuration produced identical stable
  K512 IDs. All 266 monitoring samples qualified for PTL. Two VRAM-only
  records with unresolved ownership and empty compute queues occurred 2.04 s
  and 2.82 s after the results were written. The combined model candidate
  confirmed three scoring, selection, and ID gather chains per Prefill chunk
  on every rank. [Prefill operator audit](evidence/prefill-row-partition/results.json) · [Serving trace audit](../../evidence/attention-followup/attention-chains.json)
- **Decode Ballot.** The eight serving pairs matched prompt hashes, cache
  hits, and output lengths. Greedy SSE hashes matched in 1/8 pairs. Verified
  four-rank traces recorded the eight scoring calls, one K2048 block-ranking
  call, four candidate lifts, and 40 MoE routing top-k calls per Decode
  replay. The earlier `08c8657` serving pair has no model-level accuracy
  score. [Paired request and trace audit](evidence/ptl-enabled/audit.json)
- Cleanup records show that the owned containers, test processes, and serving
  ports were released. [Ballot audit](evidence/ptl-enabled/audit.json) · [Combined serving audit](../../evidence/attention-followup/paired-serving.json)

## Prefill Tiled FP8 Scoring and Exact K512

**PTL was `Enabled / VECTOR,F8` throughout the benchmark.** TianHao65/ATOM
tested a tiled composition of the existing AITER scorer and stable radix
selector. [Original FP8 scorer](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gluon/pa_mqa_logits.py#L572) · [Original stable radix selector](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/csrc/kernels/topk_per_row_kernels.cu#L4443) · [Tiled prototype](evidence/tiled-prefill/bench_tiled.py)

### What

For each key tile, score the same causal rows, retain the tile's stable
K512 IDs and scores, and merge the candidates with a final stable K512.
The prototype reuses a tile-sized FP32 score plane. The staging cost
includes the per-tile selectors, candidate packing and final merge.

### Data

The operator test used node 34 GPU 2, MI308X gfx942, the pinned image
`cfd987217fc4`, ATOM `5f6bdb75`, and AITER `ad0d5e20`. It modeled the
last TP4 rank's query rows at the two DeepSeek-V4.1-Flash-1017-FP4PTPC
`97cc9b32` serving shapes. It used 32 heads × 128 dimensions, E4M3FNUZ Q/K,
eight compressed keys per page, causal row bounds and permuted physical
pages. Both arms timed the rank-local score and selection using eight
alternating rounds with 12 calls per round. The TP4 ID all-gather sits
after this timed section in serving.
[Run receipt](evidence/tiled-prefill/run.json)

### Benchmarking and Profiling

| Scheduled rows / context | Rank-local rows × score width | Current K512 (ms) | 8,192-key tiles (ms) | 16,384-key tiles (ms) | 32,768-key tiles (ms) |
|---|---|---:|---:|---:|---:|
| 8,192 / 98,048 | 2,048 × 49,024 | 3.855 | 4.911 | 4.606 | 4.340 (+12.59%) |
| 2,048 / 100,000, 1,952 live | 512 × 50,000 | 0.850 | 1.291 | 1.104 | 0.977 (+15.00%) |

The 32,768-key configuration used 280 and 70 MiB of score and merge
scratch per rank. The current full score planes use 383 and 97.66 MiB.
The 8,192-key configuration reduced scratch to 120 and 32 MiB and had
the highest latency. The staged implementation regressed latency on both
sizes. [Per-round timing and scratch](evidence/tiled-prefill/results.json)

### Validation

Each variant matched all selected int32 IDs in order, including padded
rows in the 2,048-row shape. All 68 monitor samples qualified for PTL and
recorded zero foreign GPU contexts. The owned container was released.
Matched 100K/1.5K serving and GSM8K remain pending for this operator-only
trial. [PTL and ownership](evidence/tiled-prefill/guard.jsonl) · [Cleanup](evidence/tiled-prefill/cleanup.json)
