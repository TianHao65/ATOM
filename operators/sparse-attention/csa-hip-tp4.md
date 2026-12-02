# gfx942 HIP sparse attention on DeepSeek-V4.1-Flash

**PTL was `Enabled / VECTOR,F8` on all four serving GPUs (node 52, GPU 0–3).**
The selected PTL readbacks matched across 201 snapshots. The isolated operator
run used GPU 4 and the adapter check used GPU 1 on the same node, both with
matching `Enabled / VECTOR,F8` readbacks before and after their runs.
[Serving PTL telemetry](evidence/ptl-enabled/ptl-telemetry.json) ·
[Single-GPU PTL evidence](evidence/ptl-enabled/operator-ptl.json)

## What

The ATOM adapter passes the compressed and window KV sources, CSR indices,
sink and active RoPE tables to AITER's gfx942 HIP kernel. The kernel fuses
inverse RoPE into the BF16 epilogue. Set `ATOM_DSV41_HIP_SPARSE_ATTN_LIB` to
enable the adapter. The serving test also measures its interaction with the
Ballot K512 selector.
[AITER attention kernel](https://github.com/ROCm/aiter/commit/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550) ·
[Ballot top-k report](../indexer-topk/indexer-topk-tp4.md) ·
[ATOM adapter patch](evidence/atom-adapter.patch)

In 100K/150 TP4 C1 serving, the repeated HIP-only arm reduced P50 E2E
by **8.90%** and the repeated combined arm by
**9.93%**. The two ATOM baseline starts differed by **0.29%**.

## Data

| Parameter | Setting |
|---|---|
| Platform | Node 52 GPU 0–3, MI308X gfx942, 80 CUs, NUMA 0, TP4, C1, DSpark off |
| Model | DeepSeek-V4.1-Flash-1017 `08c8657`, native online FP8 PTPC for FFN experts, BF16 KV, FP8 index cache |
| Attention shape | 16 local Q heads, one latent KV head, D=512, RoPE=64, sliding window=128, indexer K=512 |
| Layer schedule | 2 SWA-only layers, 18 ratio-2 CSA+SWA layers and 20 ratio-1 CSA+SWA layers |
| Runtime | Image `cfd987217fc4`, PyTorch 2.10.0, ROCm 7.2.4, AITER runtime `ad0d5e20`, ATOM overlay `b2b8a1b` |
| Serving | 100,000 input / 150 output tokens, 90K prefix prime, 8 matched timed requests with the profiler off, graph capture size 1 |
| Serving limits | Maximum model length 102,400, 64 sequence slots, 8,192-token Prefill chunks, 16-token pages |
| Profiling | Separate 100,000 input / 24 output request with the same prefix and profile prompt across arms |
| Isolated operator | Node 52 GPU 4, synthetic BF16 Q and paged KV with the TP4 head shape and checkpoint RoPE, Decode batches 1/4/8 and bounded Prefill row counts |

The runner reads selected GPU identity, PTL state and format immediately
before model-server launch. Separate read-only samples record PTL and GPU
metrics during timing. Each arm uses an independent service start.

## Benchmarking and Profiling

### End-to-end serving

The rows use the first ATOM start as their common baseline. The HIP-only and
combined results come from independent repeats. Both repeats completed without
sampled foreign GPU activity in the timed request windows. Each row includes
all eight measured requests from its start.

| Comparison, C1 | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 E2E (ms) |
|---|---:|---:|---:|---:|
| ATOM → HIP sparse attention (repeat) | 79.82 → 88.03 (+10.29%) | 616.38 → 528.22 (−14.30%) | 7.691 → 7.249 (−5.75%) | 1770.17 → 1612.64 (−8.90%) |
| ATOM → HIP sparse attention + Ballot top-k (repeat) | 79.82 → 88.73 (+11.16%) | 616.38 → 531.74 (−13.73%) | 7.691 → 7.140 (−7.16%) | 1770.17 → 1594.30 (−9.93%) |

Adding Ballot to the repeated HIP-attention configuration changed P50 E2E by
**−1.14%** and P50 TPOT by
**−1.50%**.
Using the second ATOM start as the reference gives P50 E2E changes of
**−8.63%** for HIP attention
and **−9.67%** for both optimizations.
[Paired timings and output hashes for all seven starts](evidence/ptl-enabled/serving.json) ·
[Exact workload and enabled flags](evidence/ptl-enabled/benchmark-setup.json)

### ATOM baseline repeat

Both current baseline starts used the same eight prompts and each prompt hit
89,984 cached tokens. They bracketed the first four-arm comparison. P50 E2E
changed by **−0.29%** across the two starts.

| Node 52 baseline | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 E2E (ms) |
|---|---:|---:|---:|
| First start | 616.38 | 7.691 | 1,770.17 |
| Independent repeat | 621.28 | 7.570 | 1,765.00 |

The four ranks in the first baseline ran 59 Triton CSA Prefill calls each.
Their summed kernel times ranged from **171.37 to 171.87 ms**.
[All-rank GPU measurements](evidence/ptl-enabled/model-gpu-work.json)

### Isolated sparse attention and inverse RoPE

Timing uses the median of eight alternating GPU-event rounds, each with 200
graph replays for Decode or 10 eager calls for Prefill. The Decode rows weight
38 CSA+SWA and 2 SWA-only layers. The Prefill sum weights the 8,192-row and
1,952-live-row encoder chunks and the decoder's bounded replay.

| Shape and phase | ATOM Triton + inverse RoPE | AITER HIP fused | Latency change |
|---|---:|---:|---:|
| Decode C1, µs/step | 793.32 | 644.49 | −18.76% |
| Decode C4, µs/step | 929.14 | 826.09 | −11.09% |
| Decode C8, µs/step | 1,155.03 | 926.07 | −19.82% |
| Prefill layer-weighted sum, ms | 103.33 | 84.16 | −18.55% |

[Per-shape timings](evidence/microbench.json) ·
[Operator benchmark](evidence/bench_atom_sparse_attention.py)

### First-start incidents

The first HIP-only start recorded a 5.973 s TTFT on seed 1005 and a
29.411 s gap between streamed chunks on seed 1006. That run's complete
eight-request E2E mean was 6,343.678 ms and throughput was 23.63 tok/s.
Twelve of the fifteen sampled points in the long streaming gap had 0% GFX
activity on all four GPUs. The PTL state and format readbacks matched and
no external GPU process was observed during the gap. The exact server
stall location remains unresolved.

In the first combined start, an external GPU 1 queue was observed during
requests 1005 and 1006 and in the profiling stage. The source timings remain
in the record, including the full first-run throughput.
[First-start observations](evidence/ptl-enabled/first-start-anomalies.json)

| First start, all eight requests | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 E2E (ms) | Output tok/s |
|---|---:|---:|---:|---:|
| HIP sparse attention, two long-tail requests | 530.88 | 7.507 | 1,665.78 | 23.63 |
| HIP sparse attention + Ballot, observed GPU overlap | 530.98 | 7.011 | 1,576.65 | 88.66 |

### Rank 0 profile

The original 100K/24 traces compare the first ATOM and HIP-attention starts.
Both arms executed 60 attention calls across two Prefill chunks and 40 calls
per Decode graph. The HIP path fused inverse RoPE, including in split combine.

| Metric | ATOM baseline → AITER HIP sparse attention |
|---|---:|
| Prefill attention and inverse RoPE, sum of both chunks | 172.748 → 85.542 ms (−50.48%) |
| Prefill main-stream span, sum of both chunks | 571.766 → 484.327 ms (−15.29%) |
| Decode attention and inverse RoPE, P50 per replay | 0.914 → 0.535 ms (−41.52%) |
| Decode GPU graph span, P50 per replay | 7.862 → 7.473 ms (−4.95%) |

[Per-phase and per-replay measurements](evidence/ptl-enabled/attention-profile.json)

The screenshots select the third attention call in model order, attributed to
layer 2, for the 8,192-token Prefill chunk at context 98,048 and for Decode graph
replay 13. The native import diagnostics and original file hashes are recorded
in the capture manifest.
[Capture manifest](evidence/ptl-enabled/perfetto/capture-manifest.json)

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

## Decode split-count sweep

**PTL was `Enabled / VECTOR,F8` on node 52 GPU 4.** This follow-up used an
80-CU MI308X, the same HIP library as the combined serving run, and attention
shapes and RoPE tables from DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`. The
paired tests used one query row, 16 local query heads, head dimension 512,
RoPE width 64, and BF16 Q and KV. Pure SWA read 128 keys. The two CSA ratios
read 512 compressed keys and 128 SWA keys each. All calls fused inverse RoPE.

| C1 Decode shape | KV slot layout | 1 split | 4 splits | 8 splits | 10 splits | 16 splits | 20 splits |
|---|---|---:|---:|---:|---:|---:|---:|
| SWA only | Compact | 19.648 | 10.282 | **9.007** | — | — | — |
| SWA only | Wrapped ring | 19.623 | 10.295 | **8.925** | — | — | — |
| Ratio-2 CSA + SWA | Compact | — | — | 15.973 | 14.183 | 13.389 | **11.892** |
| Ratio-2 CSA + SWA | Paged | — | — | 15.958 | 14.202 | 13.360 | **11.825** |
| Ratio-1 CSA + SWA | Compact | — | — | 15.964 | 14.192 | 13.423 | **11.883** |
| Ratio-1 CSA + SWA | Paged | — | — | 15.969 | 14.295 | 13.438 | **11.831** |

Times are GPU-event microseconds per call, including both split and combine
when applicable. Each cell is the median of 12 alternating rounds with
200 graph replays and eight calls per graph. The paged cases select distinct
logical keys from a 100K context, mapped through shuffled 16-row pages. The
SWA source uses a wrapped 128-row ring. Inputs are synthetic, and repeated
replays keep the same rows and addresses within a case.

The current schedule was fastest in all six cases. Four-way splitting slowed
SWA by 14.2–15.4%, and 16-way splitting slowed CSA+SWA by 12.6–13.6%.
The larger split schedules trade more FP32 partials for more parallel key
processing. For these C1 shapes the current 8-way SWA and 20-way CSA+SWA
schedule is retained. The serving experiment therefore uses the same CSA
dispatch in both arms.

All 22 schedule/shape combinations passed numerical checks. The largest
absolute difference from the FP32 reference after BF16 output and inverse
RoPE was 0.000977 under graph replay and 0.001953 with shortened CSR lists
and masked entries, at a 0.02 threshold. Timing used separate output
allocations to preserve Q across replays. The edge checks used the serving
adapter's in-place output for split schedules. All 27 in-run guard samples
confirmed the required PTL readback and no foreign GPU contexts. The owned
container and GPU processes were released.
[Measurements, settings and PTL receipts](evidence/decode-split-sweep/results.json) ·
[Benchmark script](evidence/decode-split-sweep/bench_split.py)

## Validation

- All seven service starts passed the prompt smoke check and completed all
  56 timed requests. Every timed request hit 89,984 cached tokens and
  generated exactly 150 tokens. [Timed results](evidence/ptl-enabled/serving.json)
- All owned serving containers exited and the test port was released.
  [PTL snapshots and cleanup](evidence/ptl-enabled/ptl-telemetry.json)
- All 24 original rank traces matched the capture hashes. Every HIP arm rank
  executed 59 unsplit and 961 split-stage/combine calls. Each Ballot arm
  rank executed 192 stable K512 selectors. [Dispatch evidence](evidence/ptl-enabled/dispatch.json)
- All 18 isolated BF16 cases passed. The largest absolute error with fused
  inverse RoPE was 0.001465 at a threshold of 0.02, and all padded output
  rows were zero. [Isolated validation](evidence/microbench.json)
- The six actual adapter cases passed in eager mode. The four split cases
  matched exactly under graph replay. The two unsplit Prefill cases reached
  a maximum absolute error of 0.0004883. [Adapter validation](evidence/adapter-validation.json)
- The two original ATOM starts had 0/8 identical greedy SSE output hashes.
  Model-level accuracy remains unmeasured. [Paired outputs](evidence/ptl-enabled/serving.json)

[Attention follow-up 100K serving results](../../README.md#attention-follow-up-100k-serving)
