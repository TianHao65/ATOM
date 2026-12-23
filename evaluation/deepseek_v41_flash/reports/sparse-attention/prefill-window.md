# Address contiguous sliding-window KV during prefill

[December 23 serving results](../serving/integrated-20261223/README.md) · [Prefill shapes and control](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#prefill)

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/csa-hip-tp4.md) · [AITER `b74467e1`](https://github.com/TianHao65/aiter/commit/b74467e100e2d0e77e16fcb277a23a0fef4de444) · [S5 → S6 validation](../validation/README.md)

The integrated launcher sets `ATOM_DSV41_HIP_CSA=1`. This path is part of the CSA provider. Irregular windows use CSR addressing.

| Historical comparison | Before | After | Change |
|---|---:|---:|---:|
| Weighted ms for 60 calls, first address sweep | 84.792 | 83.296 | −1.76% |

The measurements below apply to the original experiments. See the [December 14 integrated serving results](../serving/integrated-20261214/README.md). Integrated GSM8K validation is pending.

## What

For contiguous sliding windows, derive each KV address from the first row. When the window wraps or contains padding, use the original CSR lookup. The integrated AITER provider checks the window on device.

## Data

Measured on 2026-12-03 with image `cfd987217fc4`, ROCm 7.2.4, and
PyTorch 2.10.0. The HIP libraries used `-O3 --offload-arch=gfx942 -std=c++17 -shared -fPIC`.
[Benchmark](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/bench_prefill_csa.py) · [Paired-query kernel](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/sparse_attn_v4_prefill_pair_gfx942.cu) · [Four-wave kernels](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave.cu) · [Tested contiguous SWA slot check and address calculation](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L107-L139)

**PTL was `Enabled / VECTOR,F8` on node 52, GPU 4.** The test used one
80-CU MI308X with the TP4 per-rank BF16 geometry from DeepSeek-V4.1-Flash-1017-FP4PTPC
`97cc9b32`. Local Q has 16 heads of 512 dimensions with 64 inverse-RoPE
dimensions, 512 compressed keys where applicable, and a 128-token sliding
window. The first chunk has 8,192 queries through context 98,048. The second
has 1,952 live queries in 2,048 allocated rows through context 100,000.
Bounded replay uses 128 queries for 19 layers and one query for the last
layer. Synthetic inputs use contiguous windows and permuted compressed KV
pages with 16 tokens per page and a 40-row BF16 slot stride.
[Benchmark and run audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/run-877f34929260.json)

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
work. The code objects had zero VGPR spills. [Code-object and timing audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/run-877f34929260.json)

All candidates passed the independent FP32 sample checks, full-output
comparisons, zero padding, and masked/duplicate CSR validation. Paired-query
SWA was bitwise equal to the baseline in all tested cases. The one-query
specializations' largest baseline difference was 0.0001221. The monitor
recorded 36 qualifying PTL samples, zero foreign GPU contexts, and clean
resource release. [Validation evidence](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/run-877f34929260.json)

## Benchmarking and Profiling

### Contiguous sliding-window addresses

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
[Repeat sweep](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/run-4dffc803e827.json) · [Continuous SWA addresses](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/run-dca3a6f0f27e.json) · [Address calculation repeat](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/run-3b618e063c29.json)

### Prefill CSA TP4 serving

On 2026-12-03, both arms used node 52 MI308X GPU 0–3 with PTL
`Enabled / VECTOR,F8` and DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`.
S5, the control, enabled Ballot, HIP CSA, M2 MoE, TP4 Prefill Indexer and
fused M1 output projection. S6 selected the
continuous-window HIP library for Prefill with at least 128 rows and 16
local heads. The original library handled Decode and the final one-query
Prefill call. [Phase-scoped ATOM adapter](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/serving/atom-prefill-adapter.patch)

The homepage S6 row comes from a separate December 4 start on node 34, where S6 served as the baseline for S7 and S8. [December 4 S6–S8 comparison](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/serving/attention-projections-tp4-100k.md#benchmarking-and-profiling)

Each December 3 server start warmed the same 90K prefix and target
100K/1.5K shape, then timed eight matched C1 requests with 89,984 cache
hits and 1,500 output tokens each. DSpark was off, with BF16 KV and FP8
index cache. The table includes all requests. [Paired benchmark](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/serving/paired-serving.json)

| Concurrency | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) |
|---:|---|---|---|---|
| 1 | 115.38 → 148.44 (+28.65%) | 459.79 → 458.31 (−0.32%) | 6.463 → 6.423 (−0.61%) | 10.157 → 10.086 (−0.70%) |

The control recorded one 6.092 s TTFT and three inter-output gaps of
4.675–6.871 s across two other requests. These gaps reduced the control's
aggregate throughput and limit the ETE comparison. PTL qualified during
the sampled gaps and the monitor found no foreign selected-card contexts.
The timed requests ran with the profiler off. [Streaming gap telemetry](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/serving/stream-gaps.json)

Separate 100K/24 profiles showed that the candidate ran **20 specialized
calls for the 8,192-row chunk and 39 for the final chunk on each rank**.
Rank 0's sum of Prefill CSA and inverse RoPE GPU time was **85.46 →
84.45 ms (−1.18%)**. All four ranks saved
**0.90–1.18 ms**. All Decode replays used the
original split and combine dispatch. [Four-rank audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/serving/paired-serving.json)

Both arms passed the arithmetic smoke test. Three of eight greedy SSE
output hashes matched. The separate GSM8K evaluation appears under
[Validation](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/csa-hip-tp4.md#validation). All 144
PTL boundary and runtime snapshots qualified, the serving monitors found
zero foreign contexts, and the two owned containers and port were released.
[Control runtime](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/serving/combined-attention-runtime.json) · [Candidate runtime](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/serving/prefill-csa-runtime.json)

#### Prefill at 8,192 rows

The selected rank-0 kernel is the third attention call, attributed to layer
2 by model order. The two views share the same time scale and use the full
original GPU traces. [Capture manifest and trace hashes](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/serving/perfetto/capture-manifest.json)

**Before**

![Prefill before](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/serving/perfetto/prefill-before.png)

[Open Prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F204235249b6188ed3694df76bbf7eeed93a8f8dc%2Foperators%2Fsparse-attention%2Fevidence%2Fprefill-csa-study%2Fserving%2Fperfetto%2Frank0-before.trace.json.gz&visStart=5412768464154856&visEnd=5412768474154856&table=slice&ts=5412768464854856&dur=3553773)

**After**

![Prefill after](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/serving/perfetto/prefill-after.png)

[Open Prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F204235249b6188ed3694df76bbf7eeed93a8f8dc%2Foperators%2Fsparse-attention%2Fevidence%2Fprefill-csa-study%2Fserving%2Fperfetto%2Frank0-after.trace.json.gz&visStart=5413397886714005&visEnd=5413397896714005&table=slice&ts=5413397887414005&dur=3507533)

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
  [Stage protocol, scores, per-question checksums, dispatch and PTL](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/gsm8k/stage-accuracy.json)
