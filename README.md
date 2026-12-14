# DeepSeek-V4.1 Flash 1017 · Query normalization and projection

[ROCm/ATOM #4386](https://github.com/ROCm/ATOM/pull/4386) · December 14, 2026 · MI308X · [Metrics JSON](metrics.json) · [Workbook](ATOM-4386-MI308X-20261214.xlsx)

The isolated 40-layer chain took 421.83 → 352.82 µs (-16.36%) versus the original PR. At 100K input with a warm prefix, output throughput changed by +1.46% and TPOT by -1.63% versus main.

## What

This change targets one-token Decode on MI308X with TP4, BF16 KV and a per-token FP8 query projection. It combines Q/KV RMSNorm, Q quantization, `wq_b`, forward Q RoPE and the KV window write. The kernel also returns the FP8 latent and scale used by the Indexer. Native ATOM and the vLLM bridge share the eligibility checks.

Enable with `ATOM_DSV41_DECODE_WQ_B_Q_KV=1`. The switch stays off by default while validation is limited to this 80-CU gfx942 configuration. Prefill, multi-row Decode, tentative steps and unsupported layouts retain their existing paths. AITER [#7219](https://github.com/ROCm/aiter/pull/7219) introduced [`current_stream_arg`](https://github.com/ROCm/aiter/commit/83476281f4ccae485a3934336d7308ab2127b341). An unavailable FlyDSL backend or stream helper leaves fusion disabled.

We compared official ATOM [`10fb33f8`](https://github.com/TianHao65/ATOM/commit/10fb33f8de3674b70d7cdd7ed8a4b349f9efa368) with [`4b7ec190`](https://github.com/TianHao65/ATOM/commit/4b7ec1904244a773fc7bbd53d888754bc568c4ce). The isolated three-way test also includes the original [`ba4ac34f`](https://github.com/TianHao65/ATOM/commit/ba4ac34fdba3d5a435059e7e0f522662eeba272b) kernel with external normalization. The three launches on main are dual RMSNorm with FP8 quantization, preshuffled FP8 GEMM and the RoPE/window update. The original PR reduced these to two launches. This revision uses one.

## Data

DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` on four AMD Instinct MI308X GPUs, TP4, PTL `Enabled / VECTOR,F8`. ROCm 7.2.4, PyTorch 2.10.0, Triton 3.9, [AITER e62e1a7e](https://github.com/ROCm/aiter/commit/e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0) and FlyDSL 0.5.5. BF16 KV, FP8 Indexer cache, online PTPC FP8 routed experts and DSpark off.

Each arm used one server start per protocol. Reported latencies are request medians. Throughput includes every output token over the complete timed windows. Negative latency changes are faster. These serving results are observations from a single pair of starts.

### Warm-prefix serving

On GPUs 0–3, each server primed 90,000 tokens, warmed up once at full length and served eight matched timed requests with 100,000 input tokens, 89,984 cached tokens and 1,500 output tokens each. The output hashes agreed on 2/8 requests.

| C | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) |
|---:|---:|---:|---:|---:|
| 1 | 135.32 → 137.29 (+1.46%) | 582.68 → 583.65 (+0.17%) | 7.002 → 6.888 (-1.63%) | 11.080 → 10.909 (-1.54%) |

[Requests, QPS, QPS/GPU and measurements](serving/ete.json) · [Serving PTL checks](serving/ete-ptl.jsonl.gz)

### End-to-end input length and concurrency

GPUs 4–7. We varied input length at C1 and client concurrency at 1K input. Each shape generated 128 tokens per request with zero prefix hits. Each shape ran one warmup wave and three measured waves. Each arm completed 264 warmup and 792 timed requests. K = 1,024 tokens. All requests in each measured wave overlapped during generation. Client concurrency and instantaneous Decode batch size can differ. C1 TPOT fell by 1.45%–5.26% across the ten lengths. For C2–128, throughput changes ranged from −0.51% to +0.17%. Multi-row batches fall back to the regular path. Throughput CV stayed within 5% for every shape on both arms.

| Input | C | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) |
|---:|---:|---:|---:|---:|---:|
| 1K | 1 | 131.22 → 137.31 (+4.65%) | 101.51 → 100.71 (-0.79%) | 6.866 → 6.547 (-4.64%) | 0.973 → 0.932 (-4.16%) |
| 2K | 1 | 129.23 → 134.62 (+4.17%) | 120.24 → 118.64 (-1.33%) | 6.833 → 6.551 (-4.12%) | 0.988 → 0.951 (-3.76%) |
| 4K | 1 | 120.22 → 123.12 (+2.41%) | 204.92 → 203.82 (-0.53%) | 6.805 → 6.577 (-3.35%) | 1.070 → 1.040 (-2.85%) |
| 8K | 1 | 102.73 → 105.73 (+2.92%) | 370.12 → 369.71 (-0.11%) | 6.879 → 6.621 (-3.74%) | 1.244 → 1.211 (-2.65%) |
| 16K | 1 | 79.24 → 80.82 (+1.99%) | 734.47 → 733.88 (-0.08%) | 6.951 → 6.692 (-3.72%) | 1.618 → 1.584 (-2.11%) |
| 32K | 1 | 53.47 → 54.70 (+2.30%) | 1,487.85 → 1,485.67 (-0.15%) | 7.094 → 6.721 (-5.26%) | 2.389 → 2.340 (-2.05%) |
| 64K | 1 | 32.34 → 32.66 (+1.01%) | 3,061.70 → 3,060.57 (-0.04%) | 6.997 → 6.761 (-3.38%) | 3.950 → 3.919 (-0.79%) |
| 128K | 1 | 17.48 → 17.60 (+0.69%) | 6,407.10 → 6,403.28 (-0.06%) | 7.087 → 6.820 (-3.77%) | 7.320 → 7.270 (-0.68%) |
| 256K | 1 | 8.63 → 8.68 (+0.50%) | 13,925.87 → 13,876.26 (-0.36%) | 7.209 → 6.891 (-4.42%) | 14.838 → 14.751 (-0.59%) |
| 512K | 1 | 3.89 → 3.90 (+0.16%) | 31,978.08 → 31,974.86 (-0.01%) | 7.065 → 6.963 (-1.45%) | 32.877 → 32.858 (-0.06%) |
| 1K | 2 | 238.36 → 238.76 (+0.17%) | 124.87 → 124.08 (-0.63%) | 7.463 → 7.467 (+0.06%) | 1.072 → 1.072 (-0.04%) |
| 1K | 4 | 365.98 → 366.21 (+0.06%) | 249.25 → 242.27 (-2.80%) | 9.056 → 9.061 (+0.06%) | 1.396 → 1.392 (-0.26%) |
| 1K | 8 | 566.64 → 566.36 (-0.05%) | 415.91 → 402.64 (-3.19%) | 11.049 → 11.105 (+0.51%) | 1.819 → 1.812 (-0.37%) |
| 1K | 16 | 797.77 → 797.61 (-0.02%) | 505.23 → 505.03 (-0.04%) | 16.255 → 16.014 (-1.48%) | 2.558 → 2.569 (+0.44%) |
| 1K | 32 | 1,056.96 → 1,054.65 (-0.22%) | 851.65 → 841.67 (-1.17%) | 23.349 → 23.117 (-0.99%) | 3.837 → 3.914 (+2.01%) |
| 1K | 64 | 1,263.09 → 1,259.74 (-0.27%) | 1,571.06 → 1,628.40 (+3.65%) | 37.847 → 37.709 (-0.37%) | 6.484 → 6.550 (+1.02%) |
| 1K | 128 | 1,461.63 → 1,454.12 (-0.51%) | 3,249.11 → 3,215.52 (-1.03%) | 62.433 → 63.493 (+1.70%) | 11.171 → 11.219 (+0.43%) |

The 512K run uses a 524,544-token model limit, 128 sequence slots, 8,192-token Prefill chunks and Decode graph sizes 1 through 128 in powers of two. The 100K warm-prefix test uses the original 102,400-token limit, 64 sequence slots and a single-row graph. Both arms match within each protocol. Only ordinary single-row Decode is eligible for this optimization.

[Wave-level measurements](sweep/README.md) · [Full CSV](sweep/results.csv) · [Configuration](sweep/protocol.json) · [PTL checks](sweep/ptl.jsonl.gz)

### Isolated Decode

One MI308X with rank 0 weights. BF16 Q and KV inputs come from a packed 1,792-element row. The FP8 projection has M=1, N=8,192 and K=1,280, with 16 heads, a 64-channel rotary tail and a 128-row ring. All three arms replayed the same seeded inputs at position 100,000. Each layer kept one input pair while we varied positions, slots and padding in the numerical tests. We measured twelve rounds with all six execution orders repeated twice.

| Work per graph | Main (µs) | Original PR (µs) | Five operations (µs) | Δ vs main | Δ vs original PR |
|---|---:|---:|---:|---:|---:|
| Layer 10 alone | 16.76 | 15.82 | 10.45 | -37.69% | -33.96% |
| 40 layers | 448.38 | 421.83 | 352.82 | -21.31% | -16.36% |

[All timings and 4 GiB check](operator/chain.json) · [Operator shape coverage](operator/README.md) · [Operator PTL checks](operator/ptl.jsonl.gz)

## Benchmarking and Profiling

On 23 one-token graph replays per rank, the input chain dropped from 120 to 40 launches per step. Summed GPU durations across 40 layers fell to 344.96–351.92 µs from 587.36–590.36 µs per rank per step. Layer 10 on rank 0 measured 14.76 → 8.72 (-40.92%) µs. These are medians across the matched replays.

| Rank | Layer 10 (µs) | 40-layer chain (µs) |
|---:|---:|---:|
| 0 | 14.76 → 8.72 (-40.92%) | 588.25 → 344.96 (-41.36%) |
| 1 | 14.60 → 8.96 (-38.62%) | 588.73 → 351.92 (-40.22%) |
| 2 | 14.72 → 8.80 (-40.21%) | 587.36 → 348.00 (-40.75%) |
| 3 | 14.92 → 8.92 (-40.21%) | 590.36 → 347.88 (-41.07%) |

The four images show the tenth attention layer (zero-based index 9) on rank 0. Prefill shows the first 8,192-token chunk. Decode shows replay 13. Each profile used 100,000 input tokens, 89,984 cached and 24 generated. The indexer kernels between normalization and projection in other layers are excluded from the sum.

### Layer 10, rank 0, Decode replay 13

| Main GPU kernel | Time (µs) | Candidate GPU kernel | Time (µs) |
|---|---:|---|---:|
| `fused_qk_rmsnorm_group_quant_kernel` | 4.399 | `qknr_kernel_0` | 8.639 |
| `kernel_gemm_0` | 5.599 | Included above | |
| `_rope_window_kernel` | 4.839 | Included above | |
| **Total** | **14.837** | **Total** | **8.639** |

This sample saves 6.198 µs in summed HIP kernel time. Perfetto reports overlapping complete events in the original Kineto traces. The selected slices match the original timestamps. The selection manifest retains the importer diagnostics. Read-only PTL and ownership samples bracket both subsecond captures.

[Per-rank measurements](perfetto/operator-comparison.json) · [Complete trace hashes](perfetto/capture.json) · [Selections](perfetto/capture-manifest.json) · [PTL checks](perfetto/ptl.jsonl.gz)

**Prefill · before**

![Prefill · before](https://raw.githubusercontent.com/TianHao65/ATOM/6a0d554590c1215af01a230326cf0face2508c43/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F6a0d554590c1215af01a230326cf0face2508c43%2Fperfetto%2Fbefore.rank0.trace.json.gz&visStart=6372747135570369&visEnd=6372747137570369&table=slice&ts=6372747136332229&dur=43879)

**Decode · before**

![Decode · before](https://raw.githubusercontent.com/TianHao65/ATOM/6a0d554590c1215af01a230326cf0face2508c43/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F6a0d554590c1215af01a230326cf0face2508c43%2Fperfetto%2Fbefore.rank0.trace.json.gz&visStart=6372747584947838&visEnd=6372747585037838&table=slice&ts=6372747584985419&dur=4399)

**Prefill · after**

![Prefill · after](https://raw.githubusercontent.com/TianHao65/ATOM/6a0d554590c1215af01a230326cf0face2508c43/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F6a0d554590c1215af01a230326cf0face2508c43%2Fperfetto%2Fafter.rank0.trace.json.gz&visStart=6373732151063351&visEnd=6373732153063351&table=slice&ts=6373732151833151&dur=39639)

**Decode · after**

![Decode · after](https://raw.githubusercontent.com/TianHao65/ATOM/6a0d554590c1215af01a230326cf0face2508c43/perfetto/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F6a0d554590c1215af01a230326cf0face2508c43%2Fperfetto%2Fafter.rank0.trace.json.gz&visStart=6373732596480870&visEnd=6373732596570870&table=slice&ts=6373732596521551&dur=8639)

## Validation

The local pytest summary recorded 23,066 passed, 2,452 skipped and 5 expected failures. The MI308X graph replay test passed. The isolated 40-layer comparison matched projected Q, FP8 Q, its scale and the KV ring bit for bit at all 13 test points, including padding. The separate write above 4 GiB left all other rows unchanged.

Both arms ran all 1,319 GSM8K test questions with 3-shot prompts, C1, greedy decoding at temperature 0 and a 256-token limit. Prompt hashes, model, evaluator, dataset, seeds and stop rules matched. The candidate scored three fewer correct answers on both metrics (−0.23 percentage points). For either scoring rule, 25 questions were correct only on main and 22 only on the candidate.

| Version | Strict-match exact match | Flexible-extract exact match |
|---|---:|---:|
| Official parent | 1,230/1,319 (93.25%) | 1,229/1,319 (93.18%) |
| Five operations | 1,227/1,319 (93.03%) | 1,226/1,319 (92.95%) |

On a separately traced 3-shot GSM8K prompt, all four ranks kept the ordinary Prefill path and ran the fused kernel in every layer of all 58 Decode replays. We verified dispatch on this prompt only. The scored runs used profiling off. Generation hashes agreed on 406/1,319 questions.

[Protocol](serving/gsm8k-protocol.json) · [Aggregate scores](serving/gsm.json) · [Per-question results](serving/gsm8k-per-question.csv.gz) · [PTL checks](serving/gsm-ptl.jsonl.gz) · [GSM8K dispatch](validation/gsm8k-dispatch.json) · [CPU tests](validation/cpu.json)
