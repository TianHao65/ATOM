# Fuse HIP compressed sparse attention and inverse RoPE

[December 23 serving results](../serving/integrated-20261223/README.md) · [Split counts and layer coverage](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#indexer-and-sparse-attention)

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/csa-hip-tp4.md) · [AFDEAPAC/ATOM #1](https://github.com/AFDEAPAC/ATOM/pull/1) · [AFDEAPAC/aiter #2](https://github.com/AFDEAPAC/aiter/pull/2) · [AITER `b74467e1`](https://github.com/TianHao65/aiter/commit/b74467e100e2d0e77e16fcb277a23a0fef4de444) · [S2 → S3 validation](../validation/README.md)

The integrated launcher sets `ATOM_DSV41_HIP_CSA=1`. The December 9 A/B test changed the CSA switch. Strict GSM8K fell by six answers. Count the two PRs once.

| Historical comparison | Before | After | Change |
|---|---:|---:|---:|
| Rank 0 µs per decode step, paired CSA PRs | 1,200.99 | 573.74 | −52.23% |

The measurements below apply to the original experiments. See the [December 14 integrated serving results](../serving/integrated-20261214/README.md). Integrated GSM8K validation is pending.

## What

Set `ATOM_DSV41_HIP_CSA=1` at server startup to use AITER HIP compressed sparse attention with inverse RoPE fused into its BF16 output. The switch defaults to `0`. It covers the 16-local-head DeepSeek-V4.1 path with BF16 KV and BF16 `wo_a` in Prefill and Decode. FP8/packed KV, unsupported layouts or an older AITER installation use ATOM’s existing implementation. The ATOM and vLLM attention callers share the same handling. [AITER dependency](https://github.com/AFDEAPAC/aiter/pull/2)

Tianxing Wu contributed the original HIP kernels. The Prefill path also uses TianHao65/ATOM’s checked contiguous sliding-window addressing. [Original AITER kernel](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu) · [Prefill design and measurements](https://github.com/TianHao65/ATOM/blob/e73f961949a04e7ffe3a69fefa37b3bec6ecee3d/operators/sparse-attention/csa-hip-tp4.md#continuous-sliding-window-addresses)

On the matched 100K/1.5K serving run, throughput rose 9.92% and P50 ETE fell 9.05%. On the full GSM8K pass, enabling CSA scored six fewer strict matches and five fewer flexible matches.

## Data

**MI308X gfx942 (80 CUs), PTL `Enabled / VECTOR,F8`, TP4, C1, DSpark off.** DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, BF16 KV, FP8 Indexer cache, 128-token KV pages. The 40 layers have 16 local Q heads, one latent KV head, D=512 and RoPE width 64. Two layers use SWA-128 alone. The other 38 also read K512 compressed KV. Both arms used ATOM `b27a7fec`, AITER’s CSA change `e91b7ada`, and the same expert path. Only `ATOM_DSV41_HIP_CSA` changed between runs. [Checkpoint](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/blob/97cc9b32c970864edce0f3fc186d3042b04e3a36/config.json) · [Run settings and paired requests](https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/ete.json)

The AITER PR targets AFDEAPAC’s `dsv41-gfx942-gemm-tuned-configs` (`c9d76dab`). That base predates `spec_verify_pick`, which ATOM imports even with DSpark off. Full serving therefore used ROCm/aiter `e62e1a7e` plus AITER PR #2’s kernel, Python wrapper and JIT entry on both sides. The supplied patch applies to that base. The Alibaba delivery image revision is unconfirmed. [Startup evidence](https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/validation/base-compatibility.json) · [Sampling API](https://github.com/ROCm/aiter/pull/8708) · [Tested AITER backport](https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/validation/aiter-e62e1a7e-csa.patch)

## Benchmarking and Profiling

Each arm primed a 90K prefix, ran a target-shape warmup, then served eight identical 100K input / 1,500 output requests on node 52 GPUs 0–3 with profiling off. Every timed request reused 89,984 tokens. Throughput uses all 12,000 output tokens and full elapsed time. Latencies are request medians.

| C | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) |
|---:|---:|---:|---:|---:|
| 1 · off → on | 131.94 → 145.02 (+9.92%) | 586.50 → 493.08 (−15.93%) | 7.191 → 6.565 (−8.70%) | 11.363 → 10.334 (−9.05%) |

All eight request pairs had lower TTFT, TPOT and ETE with CSA enabled. 2/8 timed response hashes matched. [Individual requests, hashes and telemetry windows](https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/ete.json) · [Read-only PTL receipts](https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/ete-ptl.jsonl.gz)

A separate 100K/24 request on hjbog-srdc-34 GPUs 0, 1, 2, 3 measured attention plus inverse RoPE. Prefill sums both chunks (8,192 live rows, then 1,952 live rows in a 2,048-row bucket). Decode takes the median over 24 M1 replays. Ranks run in parallel.

| GPU work | Rank 0, off → on | Time saved per rank | Rank-0 launches, off → on |
|---|---:|---:|---:|
| Prefill, both chunks (ms) | 174.00 → 83.94 (−51.76%) | 90.06–90.84 ms | 121 → 61 |
| Decode, one step (µs) | 1,200.99 → 573.74 (−52.23%) | 622.45–630.80 µs | 118 → 80 |

[Four-rank operator timings](https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/perfetto/operator-comparison.json) · [Full traces and SHA-256](https://github.com/TianHao65/ATOM/tree/f44a67d075faa2d2f51b1c791d9e619757b2feb3/perfetto) · [Profile PTL and pairing receipts](https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/validation/profile-receipts.json)

The CSA-on startup observed external GPU contexts in nine samples. The guards recorded zero external contexts in either captured request’s profiling window.

### Perfetto · Prefill and Decode, before and after

Rank 0, first compressed-KV layer (layer 2 by model order). Prefill uses the 8,192-row chunk. Decode uses replay 13. Blue areas select the original GPU launches. The baseline Prefill selection also spans an intervening window-cache write (4.92 µs), excluded from the operator totals.

**Prefill · before**

![Prefill before](https://raw.githubusercontent.com/TianHao65/ATOM/4bc8f3d2cfe04bad39a1890e14091ecaf5b3749a/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F4bc8f3d2cfe04bad39a1890e14091ecaf5b3749a%2Fperfetto%2Fbefore.rank0.trace.json.gz&visStart=5945183672725829&visEnd=5945183684725829&table=slice&ts=5945183675110068&dur=7197681)

**Prefill · after**

![Prefill after](https://raw.githubusercontent.com/TianHao65/ATOM/4bc8f3d2cfe04bad39a1890e14091ecaf5b3749a/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F4bc8f3d2cfe04bad39a1890e14091ecaf5b3749a%2Fperfetto%2Fafter.rank0.trace.json.gz&visStart=5944856710180993&visEnd=5944856722180993&table=slice&ts=5944856714444263&dur=3473459)

**Decode · before**

![Decode before](https://raw.githubusercontent.com/TianHao65/ATOM/4bc8f3d2cfe04bad39a1890e14091ecaf5b3749a/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F4bc8f3d2cfe04bad39a1890e14091ecaf5b3749a%2Fperfetto%2Fbefore.rank0.trace.json.gz&visStart=5945184264574419&visEnd=5945184264694419&table=slice&ts=5945184264619439&dur=11559)

**Decode · after**

![Decode after](https://raw.githubusercontent.com/TianHao65/ATOM/4bc8f3d2cfe04bad39a1890e14091ecaf5b3749a/perfetto/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F4bc8f3d2cfe04bad39a1890e14091ecaf5b3749a%2Fperfetto%2Fafter.rank0.trace.json.gz&visStart=5944857205648613&visEnd=5944857205768613&table=slice&ts=5944857205701073&dur=8319)

## Validation

Both arms used all 1,319 `openai/gsm8k` questions on node 52 GPUs 0–3, identical 3-shot prompts, greedy decoding, C1 and a 256-token cap. Both filters were checked per question against the raw completions.

| Switch | GSM8K strict match | GSM8K flexible extract |
|---|---:|---:|
| Off | 1,223/1,319 (92.72%) | 1,222/1,319 (92.65%) |
| On | 1,217/1,319 (92.27%) | 1,217/1,319 (92.27%) |

Strict match fell by 0.45 percentage points and flexible extract by 0.38 points. On strict match, 27 questions were correct only with CSA enabled and 33 only with it disabled. The scoring windows recorded zero external GPU contexts.

[Protocol](https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/gsm8k-protocol.json) · [Aggregate scores](https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/gsm.json) · [Per-question exact match and completion hashes](https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/gsm8k-per-question.csv.gz) · [PTL receipts](https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/gsm-ptl.jsonl.gz)

A separate four-rank replay used the exact three-shot prompt for GSM8K question 0. Its 551 tokens occupied a 1,024-row Prefill bucket. Each rank ran the HIP path for all 40 Prefill calls and all 40 calls in each of 58 Decode replays. The four-rank traces show zero standard-attention fallbacks. The five numerical operator fixtures cover the long-request shapes separately. [GSM8K prompt, PTL and per-rank dispatch](https://github.com/TianHao65/ATOM/tree/f44a67d075faa2d2f51b1c791d9e619757b2feb3/coverage)

ATOM’s environment and attention adapter suites passed **189 tests** in the serving image. They cover default/off behavior, missing provider, unsupported layouts, Prefill/Decode live rows and application of inverse RoPE exactly once. The full-model measurements here use the ATOM server. [ATOM regression command and output](https://github.com/TianHao65/ATOM/tree/f44a67d075faa2d2f51b1c791d9e619757b2feb3/validation)

Four GPU regression cases passed on the AITER PR base, including fragmented/empty CSR rows, partial head tiles, optional inverse RoPE and graph replay. The maximum absolute difference versus ATOM across the five target-shape fixtures was 0.000977 BF16 output units (tolerance 0.02). [Raw operator results, test receipts and benchmark](https://github.com/TianHao65/ATOM/tree/f44a67d075faa2d2f51b1c791d9e619757b2feb3/operator)

<details>
<summary>Earlier operator study and tuning results</summary>

**PTL was `Enabled / VECTOR,F8` on MI308X.** The original HIP comparison
used node 52, GPUs 0–3 for serving, GPU 4 for isolated timing and the
split sweep, and GPU 1 for adapter validation.
[Serving PTL telemetry](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/ptl-telemetry.json) · [Operator and adapter PTL receipts](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/operator-ptl.json) · [Split-sweep PTL receipts](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-split-sweep/results.json)

Silo provided the HIP CSA implementation evaluated here. The original code
is from AITER's `tianxing/ballot-indexer-topk` branch at `3dcbc414`.
TianHao65/ATOM contributed the tested contiguous-window Prefill variant.
[Original AITER HIP CSA kernel and design notes](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L4-L27) · [Tested contiguous-window implementation](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L107-L139) · [Report overview](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md)

## What

**S3 · HIP sparse attention and inverse RoPE.** Original ATOM uses Triton
attention followed by inverse RoPE. With `ATOM_DSV41_HIP_SPARSE_ATTN_LIB`,
ATOM passes compressed and sliding-window KV, CSR indices, the sink and
active RoPE tables to AITER. The HIP kernel applies inverse RoPE in the
BF16 epilogue. The C1 Decode sweep tests the split schedule for SWA and CSA+SWA. The S3 entry on the homepage comes from the December 1 FP4PTPC combined repeat. [S3 serving result and run conditions](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/serving/tp4-100k.md#combined-tp4-serving)
[Original Prefill kernel](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L237) · [Original Decode split and combine kernels](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L282-L404) · [Upstream operator benchmark](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/op_tests/op_benchmarks/hip/bench_sparse_attn_v4_gfx942.py) · [ATOM adapter patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/atom-adapter.patch) · [FP8 Indexer Scoring and Top-k Selection](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/indexer-topk-tp4.md)

**S6 · Prefill sliding-window KV addressing.** When the window's slots are
consecutive, the kernel computes their addresses directly. It preserves
the CSR path for irregular windows. [Prefill S5 → S6 serving pair](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/csa-hip-tp4.md#prefill-csa-tp4-serving)

The later experiments examine full-prefix traversal in Prefill and the
split-KV combine in Decode. The Prefill trial includes serving and GSM8K.
The Decode trial ends at the operator comparison.
[Prefill full-prefix KV traversal](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/csa-hip-tp4.md#prefill-full-prefix-kv-traversal) · [Decode split-KV combine layout](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/csa-hip-tp4.md#decode-split-kv-combine-layout)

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

[Exact serving settings](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/benchmark-setup.json) · [Split-sweep settings and library digest](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-split-sweep/results.json)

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
[Requests and output hashes for all seven starts](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/serving.json)

The first HIP start had a 5.973 s TTFT on seed 1005 and a 29.411 s streaming
gap on seed 1006. It averaged 6,343.678 ms ETE and 23.63 tok/s across all eight
requests. All four GPUs showed 0% GFX activity in 12 of 15 gap samples, with
qualifying PTL and zero observed external queues during the gap. The stall
location remains unresolved. The first HIP + Ballot start delivered
88.66 tok/s and observed an external GPU 1 queue during seeds 1005 and 1006
and during profiling.
[First-start observations](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/first-start-anomalies.json)

The December 2 S3 → S5 comparison used HIP CSA in both arms and measured
the addition of TP4 Indexer row partitioning and Decode output projection
at 100K/1.5K. [S3 → S5 serving comparison](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/serving/tp4-100k.md) · [Cumulative 100K serving results](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md#attention-follow-up-100k-serving)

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

[Per-shape timings](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/microbench.json) · [Operator benchmark](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/bench_atom_sparse_attention.py)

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
[Per-round results](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-split-sweep/results.json) · [Benchmark script](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-split-sweep/bench_split.py)

### Rank 0 profile

The 100K/24 traces compare the first ATOM and HIP-attention starts. Both
executed 60 attention calls over two Prefill chunks and 40 per Decode graph.
The first ATOM start ran 59 Triton CSA Prefill calls per rank, with
171.37–171.87 ms of total Triton kernel work per rank.
[Per-phase and per-replay measurements](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/attention-profile.json) · [All-rank GPU measurements](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/model-gpu-work.json)

| Metric | ATOM baseline → AITER HIP sparse attention |
|---|---:|
| Prefill attention and inverse RoPE, sum of both chunks | 172.748 → 85.542 ms (−50.48%) |
| Prefill main-stream span, sum of both chunks | 571.766 → 484.327 ms (−15.29%) |
| Decode attention and inverse RoPE, P50 per replay | 0.914 → 0.535 ms (−41.52%) |
| Decode GPU graph span, P50 per replay | 7.862 → 7.473 ms (−4.95%) |

The screenshots select the third attention call in model order, attributed
to layer 2, for the 8,192-token Prefill chunk at context 98,048 and for M1
Decode graph replay 13.
[Capture manifest and original trace hashes](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/perfetto/capture-manifest.json)

#### Prefill

**Before**

![Prefill before](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F7493e71bc5f1d6de74c330e2219ba24d5b2770d6%2Foperators%2Fsparse-attention%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-before.trace.json.gz&visStart=4893160007673825&visEnd=4893160017673825&table=slice&ts=4893160008373825&dur=7095186)

**After**

![Prefill after](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F7493e71bc5f1d6de74c330e2219ba24d5b2770d6%2Foperators%2Fsparse-attention%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-after.trace.json.gz&visStart=4893511663713152&visEnd=4893511673713152&table=slice&ts=4893511664413152&dur=3565254)

#### Decode

**Before**

![Decode before](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F7493e71bc5f1d6de74c330e2219ba24d5b2770d6%2Foperators%2Fsparse-attention%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-before.trace.json.gz&visStart=4893160652889972&visEnd=4893160653049972&table=slice&ts=4893160652914972&dur=11599)

**After**

![Decode after](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/perfetto/decode-after.png)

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
[All-rank GPU measurements](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/model-gpu-work.json)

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
- All seven serving starts passed the prompt smoke test and completed 56
  measured requests with the expected prefix hits and output lengths. The
  two ATOM starts had 0/8 identical greedy SSE output hashes. Model-level
  accuracy remains unmeasured for this earlier `08c8657` comparison.
  [Serving receipts](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/serving.json)
- All 24 original rank traces matched the capture hashes. Every HIP arm rank
  executed 59 unsplit and 961 split-stage/combine calls. Each Ballot arm rank
  executed 192 stable K512 selectors. [Dispatch evidence](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/dispatch.json)
- All 18 isolated BF16 cases passed with a maximum absolute error of
  0.001465 at a 0.02 threshold and zero-valued output for all padded rows.
  The six adapter cases passed in eager mode. Four split cases matched
  exactly under graph replay, and two unsplit Prefill cases had a maximum
  absolute error of 0.0004883. [Isolated validation](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/microbench.json) · [Adapter validation](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/adapter-validation.json)
- All 22 split-sweep combinations passed at a 0.02 threshold. The maximum
  absolute error against the FP32 reference after BF16 output and inverse
  RoPE was 0.000977 under graph replay and 0.001953 with shortened and
  masked CSR lists. Timing preserved Q with separate outputs. Split edge
  cases checked the serving adapter's in-place output behavior.
  [Sweep validation](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-split-sweep/results.json)
- All 201 serving PTL snapshots and 27 split-sweep guard samples qualified.
  The sweep observed zero foreign GPU contexts. The owned containers and GPU
  processes exited, and the serving port was released.
  [Serving cleanup](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/ptl-telemetry.json) · [Sweep cleanup](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-split-sweep/results.json)

</details>
