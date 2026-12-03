# Compressed Sparse Attention (CSA)

**PTL was `Enabled / VECTOR,F8` on MI308X node 52.** Serving used GPU 0–3,
isolated timing and the split sweep used GPU 4, and adapter validation used GPU 1.
[Serving PTL telemetry](evidence/ptl-enabled/ptl-telemetry.json) · [Operator and adapter PTL receipts](evidence/ptl-enabled/operator-ptl.json) · [Split-sweep PTL receipts](evidence/decode-split-sweep/results.json)

## What

Set `ATOM_DSV41_HIP_SPARSE_ATTN_LIB` to run AITER HIP sparse attention in ATOM.
The adapter passes compressed and window KV, CSR indices, the sink, and
active RoPE tables. The gfx942 kernel fuses inverse RoPE into the BF16
epilogue. The C1 Decode sweep tests the split schedule for SWA and CSA+SWA.
[AITER HIP kernel](https://github.com/ROCm/aiter/commit/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550) · [ATOM adapter patch](evidence/atom-adapter.patch) · [FP8 Indexer Scoring and Top-k Selection](../indexer-topk/indexer-topk-tp4.md)

## Data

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

Both 100K/150 tables use the first ATOM start as the reference and all eight
timed requests from each start. The two candidate repeats had no sampled
foreign GPU activity during timing.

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

Both arms of the later 100K/1.5K serving comparison used HIP CSA. That comparison
measured the added TP4 Indexer row partition and Decode output projection.
[Attention follow-up 100K serving results](../../README.md#attention-follow-up-100k-serving)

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

The 100K/24 rank-0 baseline and HIP-only traces sum GPU kernel and copy
times over both Prefill chunks and 24 Decode graphs, including overlap between
streams. The projections row includes generic GEMMs and other common kernels.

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

- All seven serving starts passed the prompt smoke test and completed 56
  measured requests with the expected prefix hits and output lengths. The
  two ATOM starts had 0/8 identical greedy SSE output hashes. Model-level
  accuracy remains unmeasured. [Serving receipts](evidence/ptl-enabled/serving.json)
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
