# Compressed Sparse Attention (CSA)

**Apply inverse RoPE inside sparse attention.** The HIP epilogue removes a separate pass over the output. At C1, [isolated Decode GPU time](#isolated-sparse-attention-and-inverse-rope) fell from 793.32 to 644.49 µs per step. [Prefill](#prefill-csa-tp4-serving) also uses direct addressing when sliding-window slots are contiguous.

> **Projection comparison.** Each Decode replay includes 40 split stages and 40 combines. The first two layers use eight splits and the remaining layers use twenty. [Attention profile](../README.md#indexer-and-sparse-attention) · [Serving results](../../serving/README.md)

**PTL was `Enabled / VECTOR,F8` on MI308X.** The original HIP comparison
used node 52, GPUs 0–3 for serving, GPU 4 for isolated timing and the
split sweep, and GPU 1 for adapter validation.
[Serving PTL telemetry](evidence/ptl-enabled/ptl-telemetry.json) · [Operator and adapter PTL receipts](evidence/ptl-enabled/operator-ptl.json) · [Split-sweep PTL receipts](evidence/decode-split-sweep/results.json)

Silo provided the HIP CSA implementation evaluated here. The original code
is from AITER's `tianxing/ballot-indexer-topk` branch at `3dcbc414`.
TianHao65/ATOM contributed the tested contiguous-window Prefill variant.
[Original AITER HIP CSA kernel and design notes](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L4-L27) · [Tested contiguous-window implementation](evidence/prefill-csa-study/prefill_4wave_linear.cu#L107-L139) · [Report overview](../../README.md)

## What

**S3 · HIP sparse attention and inverse RoPE.** Original ATOM uses Triton
attention followed by inverse RoPE. With `ATOM_DSV41_HIP_SPARSE_ATTN_LIB`,
ATOM passes compressed and sliding-window KV, CSR indices, the sink and
active RoPE tables to AITER. The HIP kernel applies inverse RoPE in the
BF16 epilogue. The C1 Decode sweep tests the split schedule for SWA and CSA+SWA. The S3 serving result uses the FP4PTPC combined repeat. [S3 serving result and run conditions](../../serving/tp4-100k.md#combined-tp4-serving)
[Original Prefill kernel](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L237) · [Original Decode split and combine kernels](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L282-L404) · [Upstream operator benchmark](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/op_tests/op_benchmarks/hip/bench_sparse_attn_v4_gfx942.py) · [ATOM adapter patch](evidence/atom-adapter.patch) · [FP8 Indexer Scoring and Top-k Selection](../indexer-topk/indexer-topk-tp4.md)

**S6 · Prefill sliding-window KV addressing.** When the window's slots are
consecutive, the kernel computes their addresses directly. It preserves
the CSR path for irregular windows. [Prefill S5 → S6 serving pair](#prefill-csa-tp4-serving)

The later experiments examine full-prefix traversal in Prefill and the
split-KV combine in Decode. The Prefill trial includes serving and GSM8K.
The Decode trial ends at the operator comparison.
[Prefill full-prefix KV traversal](#prefill-full-prefix-kv-traversal) · [Decode split-KV combine layout](#decode-split-kv-combine-layout)

## Data

The settings below cover the original 100K/150 online-PTPC serving
comparison and its operator tests. The FP4PTPC S5 → S6 pair uses the
100K/1.5K protocol in the Prefill serving section.

| Parameter | Setting |
|---|---|
| Platform | MI308X gfx942, 80 CUs, NUMA 0, TP4, C1, DSpark off |
| Serving checkpoint | DeepSeek-V4.1-Flash-1017 `08c8657`, online FP8 PTPC FFN experts, BF16 KV, FP8 index cache |
| Attention | 16 local Q heads, one latent KV head, head dim 512, RoPE width 64, SWA window 128, Indexer K512 |
| Layer schedule | 2 SWA-only layers, 18 ratio-2 CSA+SWA layers, 20 ratio-1 CSA+SWA layers |
| Runtime | Image `cfd987217fc4`, PyTorch 2.10.0, ROCm 7.2.4, AITER `ad0d5e20`, ATOM base `5f6bdb75` and overlay `b2b8a1b` |
| Serving | 100K input / 150 output, 90K prefix prime, 89,984 cached input tokens per request, 8 matched timed requests per start, profiler off, graph capture size 1 |
| Serving limits | Maximum context 102,400, 64 sequence slots, 8,192-token Prefill chunks, 16-token pages |
| Profiling | Separate matched 100K input / 24 output request with the same prefix |
| Isolated operator | Synthetic BF16 Q and paged KV, checkpoint RoPE, Decode batches 1/4/8 and bounded Prefill rows |
| Decode split sweep | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` geometry and RoPE, one BF16 query row and BF16 KV, 128 SWA keys and 512 compressed keys for each CSA ratio, fused inverse RoPE |

[Exact serving settings](evidence/ptl-enabled/benchmark-setup.json) · [Split-sweep settings and library digest](evidence/decode-split-sweep/results.json)

## Benchmarking and Profiling

### End-to-end serving

Both 100K/150 tables use the first ATOM start on checkpoint `08c8657`
as their reference. The first comparison enables HIP CSA alone. The
second also enables the Decode Ballot selector. Each row includes all
eight timed requests. The two candidate repeats had no sampled foreign
GPU activity during timing.

**ATOM → HIP sparse attention (repeat)**

| Concurrency | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (ms) |
|---:|---|---|---|---|
| 1 | 79.82 → 88.03 (+10.29%) | 616.38 → 528.22 (−14.30%) | 7.691 → 7.249 (−5.75%) | 1,770.17 → 1,612.64 (−8.90%) |

**ATOM → HIP sparse attention + Ballot top-k (repeat)**

| Concurrency | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (ms) |
|---:|---|---|---|---|
| 1 | 79.82 → 88.73 (+11.16%) | 616.38 → 531.74 (−13.73%) | 7.691 → 7.140 (−7.16%) | 1,770.17 → 1,594.30 (−9.93%) |

Adding Ballot to the repeated HIP configuration reduced P50 ETE by **1.14%**
and TPOT by **1.50%**. The second ATOM start recorded 621.28 ms TTFT,
7.570 ms/token TPOT, and 1,765.00 ms ETE (−0.29%). Against that start, the
HIP and HIP + Ballot P50 ETE changes were −8.63% and −9.67%.
[Requests and output hashes for all seven starts](evidence/ptl-enabled/serving.json)

The first HIP start had a 5.973 s TTFT on seed 1005 and a 29.411 s streaming
gap on seed 1006. It averaged 6,343.678 ms ETE and 23.63 tok/s across all eight
requests. All four GPUs showed 0% GFX activity in 12 of 15 gap samples, with
qualifying PTL and zero observed external queues during the gap. The stall
location remains unresolved. The first HIP + Ballot start delivered
88.66 tok/s and observed an external GPU 1 queue during seeds 1005 and 1006
and during profiling.
[First-start observations](evidence/ptl-enabled/first-start-anomalies.json)

The S3 → S5 comparison used HIP CSA in both arms and measured
the addition of TP4 Indexer row partitioning and Decode output projection
at 100K/1.5K. [S3 → S5 serving comparison](../../serving/tp4-100k.md) · [Cumulative 100K serving results](../../README.md#attention-follow-up-100k-serving)

### Isolated sparse attention and inverse RoPE

Timing takes the median of eight alternating GPU-event rounds with 200
graph replays for Decode or 10 eager calls for Prefill. The Decode rows
weight 38 CSA+SWA and 2 SWA-only layers. The Prefill row weights the 8,192-row
and 1,952-live-row chunks and the decoder's bounded replay.

| Shape and phase | ATOM Triton + inverse RoPE | AITER HIP fused | Latency change |
|---|---:|---:|---:|
| Decode C1, µs/step | 793.32 | 644.49 | −18.76% |
| Decode C4, µs/step | 929.14 | 826.09 | −11.09% |
| Decode C8, µs/step | 1,155.03 | 926.07 | −19.82% |
| Prefill layer-weighted sum, ms | 103.33 | 84.16 | −18.55% |

[Per-shape timings](evidence/microbench.json) · [Operator benchmark](evidence/bench_atom_sparse_attention.py)

### Prefill CSA kernel experiments

The sweep used image `cfd987217fc4`, ROCm 7.2.4 and
PyTorch 2.10.0. The HIP libraries used `-O3 --offload-arch=gfx942 -std=c++17 -shared -fPIC`.
[Benchmark](evidence/prefill-csa-study/bench_prefill_csa.py) · [Paired-query kernel](evidence/prefill-csa-study/sparse_attn_v4_prefill_pair_gfx942.cu) · [Four-wave kernels](evidence/prefill-csa-study/prefill_4wave.cu) · [Tested contiguous SWA slot check and address calculation](evidence/prefill-csa-study/prefill_4wave_linear.cu#L107-L139)

**PTL was `Enabled / VECTOR,F8` on node 52, GPU 4.** The test used one
80-CU MI308X with the TP4 per-rank BF16 geometry from DeepSeek-V4.1-Flash-1017-FP4PTPC
`97cc9b32`. Local Q has 16 heads of 512 dimensions with 64 inverse-RoPE
dimensions, 512 compressed keys where applicable, and a 128-token sliding
window. The first chunk has 8,192 queries through context 98,048. The second
has 1,952 live queries in 2,048 allocated rows through context 100,000.
Bounded replay uses 128 queries for 19 layers and one query for the last
layer. Synthetic inputs use contiguous windows and permuted compressed KV
pages with 16 tokens per page and a 40-row BF16 slot stride.
[Benchmark and run audit](evidence/prefill-csa-study/run-877f34929260.json)

Paired-query SWA loads the overlap of neighboring windows into shared LDS
while retaining independent compressed-prefix walks. The other candidates
specialize the existing four-wave kernel for 16 heads. One makes the wave
and slot predicates uniform. The other also partitions KV LDS loads by each
wave's output dimensions. The reference is AITER HIP `3dcbc414` with fused
inverse RoPE. [Baseline Prefill kernel](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L237)

The table reports median GPU-event **µs per call** from eight alternating
rounds. The aggregate uses the trace's 2/18 SWA/CSA layer weights for each
chunk, plus the 19 bounded-replay calls and the final query. It is an
isolated operator estimate. A rebuild of the reference source measured
84.717 ms, matching the pinned baseline at the displayed precision.

| Prefill shape | Pinned HIP | Paired-query SWA reuse | Uniform 16-head tiles | Per-wave LDS slices |
|---|---:|---:|---:|---:|
| 8,192 rows, SWA only | 855.90 | 1,002.07 | 850.96 | 850.43 |
| 8,192 rows, CSA+SWA | 3,598.76 | 4,574.13 | 3,578.15 | 3,576.85 |
| 1,952 of 2,048 rows, SWA only | 219.37 | 267.10 | 217.83 | 217.33 |
| 1,952 of 2,048 rows, CSA+SWA | 884.03 | 1,158.30 | 877.43 | 877.27 |
| 128-row bounded replay, CSA+SWA | 97.92 | 98.05 | 97.42 | 96.90 |
| Final query, 128 current KV rows | 16.77 | 16.73 | 16.80 | 16.77 |
| **60-call weighted GPU time (ms)** | 84.717 | 107.630 (+27.05%) | 84.243 (−0.56%) | 84.162 (−0.66%) |

The paired-query code object used 227 VGPRs and 21 KiB LDS per 256-thread
group. The pinned one-query kernel used 150 VGPRs and 20 KiB. Keeping two
queries and two accumulators live increases register pressure and can
reduce residency. The compressed-prefix work still runs independently
for each query, so the sliding-window load reuse covers only part of the
work. The code objects had zero VGPR spills. [Code-object and timing audit](evidence/prefill-csa-study/run-877f34929260.json)

All candidates passed the independent FP32 sample checks, full-output
comparisons, zero padding, and masked/duplicate CSR validation. Paired-query
SWA was bitwise equal to the baseline in all tested cases. The one-query
specializations' largest baseline difference was 0.0001221. The monitor
recorded 36 qualifying PTL samples, zero foreign GPU contexts, and clean
resource release. [Validation evidence](evidence/prefill-csa-study/run-877f34929260.json)

#### Continuous sliding-window addresses

The wave-local variant checks each 64–128-entry current-window CSR row
once. For consecutive slots it computes KV addresses directly. Rows with
missing, duplicate, or reordered slots use CSR loads. The compressed history
keeps its original CSR traversal and online softmax order.

| Independent launch | Pinned HIP | Paired-query SWA reuse | Uniform 16-head tiles | Per-wave LDS slices | Continuous SWA addresses |
|---|---:|---:|---:|---:|---:|
| Seed 20261204, repeat sweep | 84.650 ms | 107.553 ms (+27.06%) | 84.184 ms (-0.55%) | 84.122 ms (-0.62%) | — |
| Seed 20261204, address calculation | 84.792 ms | — | — | 84.243 ms (-0.65%) | 83.296 ms (-1.76%) |
| Seed 20261205, address calculation repeat | 84.866 ms | — | — | — | 83.433 ms (-1.69%) |

These launches used 12 alternating rounds. Continuous SWA addresses
passed the long-row tests with missing, repeated and reversed slots. The
largest absolute difference from pinned HIP was 0.0002441. One teardown
sample in the repeat sweep showed VRAM accounting with no compute queues
0.924 s after the final timed invocation. All timed windows sampled no
foreign compute, and every PTL readback qualified.
[Repeat sweep](evidence/prefill-csa-study/run-4dffc803e827.json) · [Continuous SWA addresses](evidence/prefill-csa-study/run-dca3a6f0f27e.json) · [Address calculation repeat](evidence/prefill-csa-study/run-3b618e063c29.json)

### Prefill CSA TP4 serving

Both arms used node 52 MI308X GPUs 0–3 with PTL
`Enabled / VECTOR,F8` and DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`.
S5, the control, enabled Ballot, HIP CSA, M2 MoE, TP4 Prefill Indexer and
fused M1 output projection. S6 selected the
continuous-window HIP library for Prefill with at least 128 rows and 16
local heads. The original library handled Decode and the final one-query
Prefill call. [Phase-scoped ATOM adapter](evidence/prefill-csa-study/serving/atom-prefill-adapter.patch)

The S6 baseline for the mHC and output projection experiments came from a separate start on node 34. [S6–S8 comparison](../../serving/attention-projections-tp4-100k.md#benchmarking-and-profiling)

Each node 52 server start warmed the same 90K prefix and target
100K/1.5K shape, then timed eight matched C1 requests with 89,984 cache
hits and 1,500 output tokens each. DSpark was off, with BF16 KV and FP8
index cache. The table includes all requests. [Paired benchmark](evidence/prefill-csa-study/serving/paired-serving.json)

| Concurrency | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) |
|---:|---|---|---|---|
| 1 | 115.38 → 148.44 (+28.65%) | 459.79 → 458.31 (−0.32%) | 6.463 → 6.423 (−0.61%) | 10.157 → 10.086 (−0.70%) |

The control recorded one 6.092 s TTFT and three inter-output gaps of
4.675–6.871 s across two other requests. These gaps reduced the control's
aggregate throughput and limit the ETE comparison. PTL qualified during
the sampled gaps and the monitor found no foreign selected-card contexts.
The timed requests ran with the profiler off. [Streaming gap telemetry](evidence/prefill-csa-study/serving/stream-gaps.json)

Separate 100K/24 profiles showed that the candidate ran **20 specialized
calls for the 8,192-row chunk and 39 for the final chunk on each rank**.
Rank 0's sum of Prefill CSA and inverse RoPE GPU time was **85.46 →
84.45 ms (−1.18%)**. All four ranks saved
**0.90–1.18 ms**. All Decode replays used the
original split and combine dispatch. [Four-rank audit](evidence/prefill-csa-study/serving/paired-serving.json)

Both arms passed the arithmetic smoke test. Three of eight greedy SSE
output hashes matched. The separate GSM8K evaluation appears under
[Validation](#validation). All 144
PTL boundary and runtime snapshots qualified, the serving monitors found
zero foreign contexts, and the two owned containers and port were released.
[Control runtime](evidence/prefill-csa-study/serving/combined-attention-runtime.json) · [Candidate runtime](evidence/prefill-csa-study/serving/prefill-csa-runtime.json)

#### Prefill at 8,192 rows

The selected rank-0 kernel is the third attention call, attributed to layer
2 by model order. The two views share the same time scale and use the full
original GPU traces. [Capture manifest and trace hashes](evidence/prefill-csa-study/serving/perfetto/capture-manifest.json)

**Before**

![Prefill before](evidence/prefill-csa-study/serving/perfetto/prefill-before.png)

[Open Prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F204235249b6188ed3694df76bbf7eeed93a8f8dc%2Foperators%2Fsparse-attention%2Fevidence%2Fprefill-csa-study%2Fserving%2Fperfetto%2Frank0-before.trace.json.gz&visStart=5412768464154856&visEnd=5412768474154856&table=slice&ts=5412768464854856&dur=3553773)

**After**

![Prefill after](evidence/prefill-csa-study/serving/perfetto/prefill-after.png)

[Open Prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F204235249b6188ed3694df76bbf7eeed93a8f8dc%2Foperators%2Fsparse-attention%2Fevidence%2Fprefill-csa-study%2Fserving%2Fperfetto%2Frank0-after.trace.json.gz&visStart=5413397886714005&visEnd=5413397896714005&table=slice&ts=5413397887414005&dur=3507533)

### Decode split-count sweep

Times are median GPU-event microseconds per call, including split and
combine when applicable. The tests ran 12 alternating rounds of 200 graph
replays with eight calls per graph. Each case repeated the same synthetic
rows and addresses. Paged cases mapped distinct logical keys in a 100K
context through shuffled 16-row pages. SWA used a wrapped 128-row ring.

| C1 Decode shape | KV slot layout | 1 split | 4 splits | 8 splits | 10 splits | 16 splits | 20 splits |
|---|---|---:|---:|---:|---:|---:|---:|
| SWA only | Compact | 19.648 | 10.282 | **9.007** | — | — | — |
| SWA only | Wrapped ring | 19.623 | 10.295 | **8.925** | — | — | — |
| Ratio-2 CSA + SWA | Compact | — | — | 15.973 | 14.183 | 13.389 | **11.892** |
| Ratio-2 CSA + SWA | Paged | — | — | 15.958 | 14.202 | 13.360 | **11.825** |
| Ratio-1 CSA + SWA | Compact | — | — | 15.964 | 14.192 | 13.423 | **11.883** |
| Ratio-1 CSA + SWA | Paged | — | — | 15.969 | 14.295 | 13.438 | **11.831** |

The current 8-split SWA and 20-split CSA+SWA schedules were fastest in all
six cases. Four splits increased SWA latency by 14.2–15.4% versus eight.
Sixteen splits increased CSA+SWA latency by 12.6–13.6% versus twenty.
[Per-round results](evidence/decode-split-sweep/results.json) · [Benchmark script](evidence/decode-split-sweep/bench_split.py)

### Rank 0 profile

The 100K/24 traces compare the first ATOM and HIP-attention starts. Both
executed 60 attention calls over two Prefill chunks and 40 per Decode graph.
The first ATOM start ran 59 Triton CSA Prefill calls per rank, with
171.37–171.87 ms of total Triton kernel work per rank.
[Per-phase and per-replay measurements](evidence/ptl-enabled/attention-profile.json) · [All-rank GPU measurements](evidence/ptl-enabled/model-gpu-work.json)

| Metric | ATOM baseline → AITER HIP sparse attention |
|---|---:|
| Prefill attention and inverse RoPE, sum of both chunks | 172.748 → 85.542 ms (−50.48%) |
| Prefill main-stream span, sum of both chunks | 571.766 → 484.327 ms (−15.29%) |
| Decode attention and inverse RoPE, P50 per replay | 0.914 → 0.535 ms (−41.52%) |
| Decode GPU graph span, P50 per replay | 7.862 → 7.473 ms (−4.95%) |

The screenshots select the third attention call in model order, attributed
to layer 2, for the 8,192-token Prefill chunk at context 98,048 and for M1
Decode graph replay 13.
[Capture manifest and original trace hashes](evidence/ptl-enabled/perfetto/capture-manifest.json)

#### Prefill

**Before**

![Prefill before](evidence/ptl-enabled/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F7493e71bc5f1d6de74c330e2219ba24d5b2770d6%2Foperators%2Fsparse-attention%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-before.trace.json.gz&visStart=4893160007673825&visEnd=4893160017673825&table=slice&ts=4893160008373825&dur=7095186)

**After**

![Prefill after](evidence/ptl-enabled/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F7493e71bc5f1d6de74c330e2219ba24d5b2770d6%2Foperators%2Fsparse-attention%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-after.trace.json.gz&visStart=4893511663713152&visEnd=4893511673713152&table=slice&ts=4893511664413152&dur=3565254)

#### Decode

**Before**

![Decode before](evidence/ptl-enabled/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F7493e71bc5f1d6de74c330e2219ba24d5b2770d6%2Foperators%2Fsparse-attention%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-before.trace.json.gz&visStart=4893160652889972&visEnd=4893160653049972&table=slice&ts=4893160652914972&dur=11599)

**After**

![Decode after](evidence/ptl-enabled/perfetto/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F7493e71bc5f1d6de74c330e2219ba24d5b2770d6%2Foperators%2Fsparse-attention%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-after.trace.json.gz&visStart=4893512224201804&visEnd=4893512224361804&table=slice&ts=4893512224226804&dur=9039)

### GPU work by kernel family

Each percentage is a share of summed GPU kernel and copy time on rank 0,
including work that overlapped across streams. The denominator covers
both Prefill chunks and 24 Decode graphs in the 100K/24 profile.
The projections row includes generic GEMMs and other common kernels.

| Family | ATOM baseline, ms (share) | HIP sparse attention, ms (share) |
|---|---:|---:|
| Sparse attention and inverse RoPE | 194.69 (25.02%) | 98.37 (14.62%) |
| Projections and other GPU work | 179.22 (23.03%) | 178.27 (26.49%) |
| MoE routing and expert kernels | 145.43 (18.69%) | 145.07 (21.56%) |
| mHC | 103.88 (13.35%) | 103.70 (15.41%) |
| Indexer scoring and selection | 75.12 (9.65%) | 74.88 (11.13%) |
| TP collectives | 72.95 (9.38%) | 66.10 (9.82%) |
| Embedding and Engram kernels | 4.37 (0.56%) | 4.73 (0.70%) |
| Device copies and fills | 2.14 (0.28%) | 1.58 (0.23%) |
| Sampling kernels | 0.28 (0.04%) | 0.27 (0.04%) |
| **Total** | **778.07 (100%)** | **672.97 (100%)** |

The separate combined-repeat profile recorded two Lamport all-reduce
events lasting 4.141 s and 1.568 s. The serving repeat used the profiler off.
[All-rank GPU measurements](evidence/ptl-enabled/model-gpu-work.json)

## Validation

- **GSM8K on the FP4PTPC checkpoint.** The cumulative stages used all 1,319
  questions, 3-shot prompts, C1, temperature 0 and a 256-token cap.
  For S2 → S3 (HIP CSA), strict match went from 1,224/1,319 (92.80%) to
  1,223/1,319 (92.72%) and flexible extract from 1,223/1,319 (92.72%) to
  1,222/1,319 (92.65%). For S5 → S6 (Prefill window addressing), strict
  match went from 1,238/1,319 (93.86%) to 1,218/1,319 (92.34%) and
  flexible extract from 1,237/1,319 (93.78%) to 1,217/1,319 (92.27%).
  S2 and S5 scored on node 34, S3 and S6 on node 52. The S6 startup
  records identify the Prefill library. The four-rank 100K/24 profiles
  in the S6 serving section verify its long-context dispatch.
  [Stage protocol, scores, per-question checksums, dispatch and PTL](../../evidence/gsm8k/stage-accuracy.json)
- All seven serving starts passed the prompt smoke test and completed 56
  measured requests with the expected prefix hits and output lengths. The
  two ATOM starts had 0/8 identical greedy SSE output hashes. Model-level
  accuracy remains unmeasured for this earlier `08c8657` comparison.
  [Serving receipts](evidence/ptl-enabled/serving.json)
- All 24 original rank traces matched the capture hashes. Every HIP arm rank
  executed 59 unsplit and 961 split-stage/combine calls. Each Ballot arm rank
  executed 192 stable K512 selectors. [Dispatch evidence](evidence/ptl-enabled/dispatch.json)
- All 18 isolated BF16 cases passed with a maximum absolute error of
  0.001465 at a 0.02 threshold and zero-valued output for all padded rows.
  The six adapter cases passed in eager mode. Four split cases matched
  exactly under graph replay, and two unsplit Prefill cases had a maximum
  absolute error of 0.0004883. [Isolated validation](evidence/microbench.json) · [Adapter validation](evidence/adapter-validation.json)
- All 22 split-sweep combinations passed at a 0.02 threshold. The maximum
  absolute error against the FP32 reference after BF16 output and inverse
  RoPE was 0.000977 under graph replay and 0.001953 with shortened and
  masked CSR lists. Timing preserved Q with separate outputs. Split edge
  cases checked the serving adapter's in-place output behavior.
  [Sweep validation](evidence/decode-split-sweep/results.json)
- All 201 serving PTL snapshots and 27 split-sweep guard samples qualified.
  The sweep observed zero foreign GPU contexts. The owned containers and GPU
  processes exited, and the serving port was released.
  [Serving cleanup](evidence/ptl-enabled/ptl-telemetry.json) · [Sweep cleanup](evidence/decode-split-sweep/results.json)

## Prefill Full-Prefix KV Traversal

**PTL was `Enabled / VECTOR,F8` for all included measurements.**
TianHao65/ATOM adapted Tianxing Wu's AITER HIP sparse attention kernel.
[Original HIP kernel](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L237) ·
[S8 kernel](evidence/prefill-csa-study/prefill_4wave_linear.cu) ·
[Candidate source](evidence/full-prefix-s8/prefill_csa_full_prefix.cu)

### What

An eligible 512-slot prefix uses one validity check across four waves and
then processes 32 unmasked tiles of 16 keys each. Other
prefix lengths or negative slots use the same CSR traversal as S8. The
candidate keeps BF16 MFMA and the same KV and softmax order. The code
object uses 156 VGPRs, 68 SGPRs, and adds 16 bytes of LDS with zero spills.
[Code object metadata](evidence/full-prefix-s8/code-object-resources.json)

### Data

The full-prefix serving pair used node 52 GPUs 4–7, MI308X gfx942, TP4 C1,
DSpark off, BF16 KV, and FP8 index cache. Both starts ran checkpoint
`97cc9b32`, ATOM `5f6bdb75` with the S8 overlays, ROCm 7.2.4, and AITER
`ad0d5e20`. Each arm timed eight matched 100K input / 1.5K output
requests with 89,984 cached tokens per request after the target-shape
warmup. The candidate swapped the Prefill CSA library.

This shape uses 16 local heads, head dimension 512, inverse RoPE dimension
64, K512, and a 128-token SWA. A 128-token KV page contains 320 BF16 rows
across the four KV owners, with 64 rows per ratio-2 owner and 128 for the
ratio-1 owner. Each BF16 KV row is 512 elements. The synthetic single-GPU
test uses that physical layout and permuted pages. It alternates 12 rounds
per seed on node 52 GPU 0.
[Serving PAGE layout](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/model_ops/attentions/pool_layout/v41_pool_geometry.py#L276-L309) ·
[Operator benchmark](evidence/full-prefix-s8/bench_prefill_csa.py)

### Benchmarking and Profiling

| Workload | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s |
|---|---:|---:|---:|---:|
| 100K/1.5K, S8 → Full-prefix CSA | 437.91 → 427.24 (−2.44%) | 6.459 → 6.315 (−2.22%) | 10.119 → 9.893 (−2.23%) | 142.85 → 151.97 (+6.39%) |

All eight pairs improved TTFT and had identical output hashes. The S8
start had a 2.94 s streaming gap on seed 1002. Throughput includes the
full timed window of each arm. For the seven other paired request windows,
summed throughput was 148.07 → 151.83 tok/s. The separate 100K/24 captures
showed similar Decode graph spans of 6.44 ms.
[Matched-run audit](../../evidence/attention-s8-followup/prefill-csa-serving-audit.json)

| Operator workload | S8 → Full-prefix CSA |
|---|---:|
| 8,192 rows, CSA+SWA | 3,559.54 → 3,404.13 µs (−4.37%) |
| 1,952 live of 2,048 rows, CSA+SWA | 875.75 → 843.12 µs (−3.73%) |
| 128-row bounded replay, CSA+SWA | 96.55 → 91.48 µs (−5.25%) |
| Weighted 60-call operator time | 83.687 → 80.203 ms (−4.16%) |

The independent seed measured a 4.17% weighted reduction. In the 100K/24
serving profiles, each rank saved 4.29–4.77 ms of Prefill CSA GPU work
across both chunks and bounded replay.
[First operator run](evidence/full-prefix-s8/page128/full-prefix-page128.json) ·
[Operator repeat](evidence/full-prefix-s8/page128-repeat/full-prefix-page128.json)

#### Perfetto

Rank 0, inferred layer 2, at 8,192 Prefill rows and context 98,048.
[Capture manifest](https://raw.githubusercontent.com/TianHao65/ATOM/af808580fdae1701990c51e0e1d5488dbe82d258/perfetto/attention-s8-followup-ptl52/capture-manifest.json) ·
[Trace checksums](https://raw.githubusercontent.com/TianHao65/ATOM/af808580fdae1701990c51e0e1d5488dbe82d258/perfetto/attention-s8-followup-ptl52/SHA256SUMS)

**Before · S8**

![Prefill before](https://raw.githubusercontent.com/TianHao65/ATOM/af808580fdae1701990c51e0e1d5488dbe82d258/perfetto/attention-s8-followup-ptl52/prefill-before.png)

[Open Prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Faf808580fdae1701990c51e0e1d5488dbe82d258%2Fperfetto%2Fattention-s8-followup-ptl52%2Fs8.rank0.trace.json.gz&visStart=5750748702548981&visEnd=5750748708548981&table=slice&ts=5750748703788234&dur=3521494)

**After · Full-prefix CSA**

![Prefill after](https://raw.githubusercontent.com/TianHao65/ATOM/af808580fdae1701990c51e0e1d5488dbe82d258/perfetto/attention-s8-followup-ptl52/prefill-after.png)

[Open Prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Faf808580fdae1701990c51e0e1d5488dbe82d258%2Fperfetto%2Fattention-s8-followup-ptl52%2Fprefill-csa.rank0.trace.json.gz&visStart=5753405565855659&visEnd=5753405571855659&table=slice&ts=5753405567191032&dur=3329253)

### Validation

The candidate reproduced every BF16 bit pattern on all nine tested shapes
and edge cases, including padded rows, negative sentinels, and duplicate
slot IDs.
[Bit-pattern audit](evidence/full-prefix-s8/page128-bitwise/full-prefix-page128-bitwise.json)

#### GSM8K

Independent server starts on node 34 GPUs 4–7 scored 1,319 matched
3-shot prompts, C1, temperature 0 and a 256-token generation cap.
PTL readbacks qualified throughout scoring.

| Arm | Strict match | Flexible extract |
|---|---:|---:|
| S8 | 1,218/1,319 (92.34%) | 1,217/1,319 (92.27%) |
| S8 + full-prefix CSA | 1,218/1,319 (92.34%) | 1,217/1,319 (92.27%) |

All 1,319 response texts matched exactly. The scheduling logs and CSR
rules give an upper bound of 461 prefix slots for the ratio-2 encoder,
which uses the general path. In ratio-1 Decode bounded replay, 810
prompts contained rows eligible for the 512-slot path in layers 20–38.
That coverage is inferred from scheduling and CSR construction. The
operator checks above cover the larger long-context shapes.

Early combined performance and scoring attempts returned many short
responses. Independent scoring produced the table above, and a separate
candidate start on node 52 returned the same 1,319 response texts.
[Scoring and dispatch audit](../../evidence/attention-s8-followup/prefill-csa-gsm8k-audit.json) ·
[S8 question scores and PTL](../../evidence/attention-s8-followup/gsm8k/s8) ·
[Candidate question scores and PTL](../../evidence/attention-s8-followup/gsm8k/prefill-csa) ·
[Scoring retries](../../evidence/attention-s8-followup/prefill-csa-gsm8k-retries.json)

## Decode Split-KV Combine Layout

**PTL was `Enabled / VECTOR,F8` throughout both runs.** TianHao65/ATOM
tested alternative combine mappings on top of Tianxing Wu's AITER HIP CSA
implementation at `3dcbc414`. [Original split and combine kernels](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L282-L404)

### What

The original 32 workgroups reduce split-KV partials over 16 output dimensions
each. The paired-tile candidate processes two adjacent dimension tiles per
wave using the same per-head softmax weights. Four alternatives use 8 output
dimensions per workgroup, specialize the original 32-workgroup mapping for
M1, load four splits at a time, or assign eight heads per workgroup. Each
variant preserves the split stage, FP32 accumulation, sink handling and BF16
rounding before fused inverse RoPE. [Paired-tile and 8-dimension patch](evidence/decode-combine/round-1.patch) · [M1 and head-mapping patch](evidence/decode-combine/round-2.patch)

### Data

| Parameter | Setting |
|---|---|
| Device and runtime | Node 34 GPU 0, MI308X gfx942 with 80 CUs, ROCm 7.2.4, image `cfd987217fc4`, PyTorch 2.10.0 |
| Model geometry | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, TP4 C1, M1 per rank, 16 local Q heads, head dim 512, RoPE width 64 |
| KV and selection | BF16 Q/KV/O, 100K context, 128-row wrapped SWA ring, 512 selected compressed KV rows for ratio 1 or 2 |
| Physical layout | Permuted 128-token pages, interleaving three 64-row ratio-2 owners and one 128-row ratio-1 owner in a 320-row BF16 stride |
| Dispatch | 8 splits for SWA and 20 for CSA+SWA. The device library retains the original dispatch for other shapes |
| Timing protocol | Pinned serving library and same-toolchain rebuild. Two input seeds per shape, 16 alternating rounds of 256 HIP Graph replays, 8 calls per graph |

The independent operator timing uses synthetic BF16 Q/KV and physical slot
addresses for the serving geometry. Both split and combine kernels are timed.
The weighted totals use 2 SWA, 18 ratio-2 and 20 ratio-1 calls per token.
[Benchmark source](evidence/decode-combine/bench.py) · [Compiler](evidence/decode-combine/compiler.txt) · [Round 1 digests](evidence/decode-combine/SHA256SUMS) · [Round 2 digests](evidence/decode-combine/round2-SHA256SUMS)

### Benchmarking and Profiling

| Variant | SWA 8-split (µs/call) | Ratio-2 CSA 20-split (µs/call) | Ratio-1 CSA 20-split (µs/call) | Weighted change vs pinned |
|---|---:|---:|---:|---:|
| Pinned HIP CSA | 8.983–9.024 | 11.588–11.766 | 11.641–11.766 | — |
| Same-toolchain rebuild | 8.953–8.986 | 11.633–11.701 | 11.614–11.718 | −1.02% to +0.75% |
| Paired output tiles | 9.750–9.780 | 23.736–23.767 | 23.743–23.806 | +98.31% to +98.79% |
| 8 dimensions per workgroup | **8.661–8.684** | 13.147–13.211 | 12.882–13.228 | +10.13% to +11.82% |
| M1-specialized 32 workgroups | 9.004–9.037 | 11.709–11.833 | 11.728–11.770 | +0.66% to +1.51% |
| Four-split load groups | 9.466–9.498 | 12.423–12.464 | 12.464–12.481 | +7.01% to +7.11% |
| Eight heads per workgroup | 9.006–9.010 | 11.662–11.716 | 11.674–11.694 | +0.24% to +0.72% |

Weighted changes use the pinned control from the same round and seed. The
paired output mapping used 128 VGPRs and a 344-byte private segment per
lane at 20 splits. The original used 118 VGPRs and no scratch. The
8-dimension workgroups saved 0.323–0.340 µs on each of the two SWA-only
layers and added 1.12–1.48 µs per call at 20 splits. The eight-head variant
was close to the rebuilt control and both seeds were slower than the pinned
baseline. [Round 1 timing](evidence/decode-combine/bench-round-1.json) · [Round 2 timing](evidence/decode-combine/bench-round-2.json) · [Code object metadata](evidence/decode-combine/code-object-resources.json)

### Validation

All tested variants matched the pinned BF16 bits for both seeds across
SWA-only and both compressed layouts. They also matched with in-place graph
replay on shortened CSR, negative sentinels, duplicate slots and empty
sources. The second run checked in-place complete inputs. The pinned library
differed from the FP32 reference by at most 0.0009765625. All 91 runtime
samples qualified for PTL and recorded zero foreign selected-card contexts.
Both owned containers and their GPU processes were released. [Per-case numerical checks](evidence/decode-combine/bench-round-2.json) · [PTL and cleanup receipts](evidence/decode-combine/ptl-ownership.json)

The variants regressed the weighted 40-layer Decode workload, so the
experiment ended at operator A/B. Matched 100K/1.5K serving and baseline and
candidate GSM8K strict/flex comparisons remain pending.
