# DeepSeek-V4.1 Flash 1017 · Query normalization and projection

[ROCm/ATOM #4386](https://github.com/ROCm/ATOM/pull/4386) · December 14–16, 2026 · MI308X · [Metrics JSON](metrics.json) · [Three-version workbook](ATOM-4386-PTL34-20261216.xlsx) · [Original workbook](ATOM-4386-MI308X-20261214.xlsx)

The isolated 40-layer chain took 421.83 → 352.82 µs (-16.36%) versus the original PR. At 100,000 input tokens and C1, median end-to-end latency with five operations changed by **-1.54% vs no PR** and **-3.39% vs three operations** in round 1. Round 2 measured **-3.56% vs no PR** and **-1.06% vs three operations**.

## What

This change targets one-token Decode on MI308X with TP4, BF16 KV and a per-token FP8 query projection. It combines Q/KV RMSNorm, Q quantization, `wq_b`, forward Q RoPE and the KV window write. The kernel also returns the FP8 latent and scale used by the Indexer. Native ATOM and the vLLM bridge share the eligibility checks.

Enable with `ATOM_DSV41_DECODE_WQ_B_Q_KV=1`. The switch stays off by default while validation is limited to this 80-CU gfx942 configuration. Prefill, multi-row Decode, tentative steps and unsupported layouts retain their existing paths. AITER [#7219](https://github.com/ROCm/aiter/pull/7219) introduced [`current_stream_arg`](https://github.com/ROCm/aiter/commit/83476281f4ccae485a3934336d7308ab2127b341). An unavailable FlyDSL backend or stream helper leaves fusion disabled.

The three launches on main are dual RMSNorm with FP8 quantization, preshuffled FP8 GEMM and the RoPE/window update. The original PR reduced these to two launches. This revision uses one.

## Data

DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` on four AMD Instinct MI308X GPUs, TP4, PTL `Enabled / VECTOR,F8`. ROCm 7.2.4, PyTorch 2.10.0, Triton 3.9, [AITER e62e1a7e](https://github.com/ROCm/aiter/commit/e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0) and FlyDSL 0.5.5. BF16 KV, FP8 Indexer cache, online PTPC FP8 routed experts and DSpark off.

The no-PR version is unmodified ATOM [`10fb33f8`](https://github.com/ROCm/ATOM/commit/10fb33f8de3674b70d7cdd7ed8a4b349f9efa368). The three-operation version [`64a504d8`](https://github.com/TianHao65/ATOM/commit/64a504d806248e2ec35bf8337a4f737bc2d77152) brings the original [`ba4ac34f`](https://github.com/TianHao65/ATOM/commit/ba4ac34fdba3d5a435059e7e0f522662eeba272b) kernel onto that same base. The five-operation version is [`4b7ec190`](https://github.com/TianHao65/ATOM/commit/4b7ec1904244a773fc7bbd53d888754bc568c4ce). Both PR builds enabled `ATOM_DSV41_DECODE_WQ_B_Q_KV=1`.

### End-to-end serving

At 100,000 input tokens and C1, median end-to-end latency with five operations changed by **-1.54% vs no PR** and **-3.39% vs three operations** in round 1. Round 2 measured **-3.56% vs no PR** and **-1.06% vs three operations**.

| Round | Version | E2E (s) | TTFT (ms) | TPOT (ms/token) | Output tok/s | QPS | QPS/GPU |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | No PR | **11.080** | 582.68 | 7.002 | 135.32 | 0.09021 | 0.02255 |
| 1 | Three operations | **11.292** | 583.24 | 7.144 | 132.95 | 0.08864 | 0.02216 |
| 1 | Five operations | **10.909** | 583.65 | 6.888 | 137.29 | 0.09153 | 0.02288 |
| 2 | No PR | **11.344** | 582.90 | 7.177 | 132.25 | 0.08817 | 0.02204 |
| 2 | Three operations | **11.057** | 581.90 | 6.988 | 135.57 | 0.09038 | 0.02260 |
| 2 | Five operations | **10.940** | 582.85 | 6.909 | 136.07 | 0.09071 | 0.02268 |

The original three-operation version changed latency by +1.91% and -2.52% vs no PR. Each round used independent server starts. Two starts per version provide limited evidence about run-to-run variation. Output hashes for no PR and five operations agreed on 2/8 and 5/8 warm requests in rounds 1 and 2. Input IDs matched throughout. Different generated tokens can change MoE routing and influence small performance differences.

GPUs 0–3 served C1 with 100,000 input tokens, 89,984 cached tokens and 1,500 generated tokens. Each server primed a 90,000-token prefix, warmed up once at the full shape and served eight timed requests. Latency is the median per request from start through the end of the response stream. Throughput covers the complete timed window. Negative latency changes mean faster responses.

[Detailed report](three-way/README.md) · [Original two-version latency and throughput table](https://github.com/TianHao65/ATOM/blob/71efcd72cad034c69422b26cde993eba97d5670d/README.md#end-to-end-input-length-and-concurrency) · [Excel workbook](ATOM-4386-PTL34-20261216.xlsx) · [Round 1 CSV](three-way/results.csv) · [Round 2 CSV](three-way/round2-results.csv)

### Input length and concurrency

GPUs 4–7 served 128 generated tokens per request with zero prefix hits. We varied input length at C1 and client concurrency at 1K input. Each of the 17 shapes used one warmup and three measured waves. Each version completed 264 warmup and 792 timed requests per round. In the sweep tables, K means 1,024 tokens. Client concurrency can differ from the Decode batch size. Only eligible single-row Decode steps use the fusion. At 512K/C1 the E2E improvement over main was below 0.1% in both rounds. We saw no consistent E2E benefit at higher concurrency. In round 2, E2E at C2 and C4 was 2.13% and 1.39% higher than main.

† Review round 1, Three operations 2K/C1 (6.10% CV). For three operations at 2K/C1, the E2E median was 962.60 ms then 961.55 ms. Wave throughput CV was 6.10% then 0.003%. Both rounds retain every timed wave. All 51 second-round sweep results met the 5% threshold.

The two TP4 groups shared one host. In round 2, all eight five-operation warm requests and all five-operation C2–128 waves coincided with server startup on the other GPU group. Startup also overlapped several no-PR windows. No external GPU context was observed on the selected cards during the performance windows. Host activity and different generated tokens can affect comparisons. All requests are retained. [Timing windows](three-way/windows.json)

<details>
<summary>Round 1 · Median E2E and changes for 17 shapes</summary>

| Input | C | No PR (s) | Three (s) | Five (s) | Three vs no PR | Five vs no PR | Five vs three | Max CV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1 | 0.973 | 0.946 | 0.932 | -2.77% | -4.16% | -1.43% | 3.60% |
| 2K † | 1 | 0.988 | 0.963 | 0.951 | -2.57% | -3.76% | -1.21% | 6.10% |
| 4K | 1 | 1.070 | 1.052 | 1.040 | -1.73% | -2.85% | -1.14% | 3.90% |
| 8K | 1 | 1.244 | 1.276 | 1.211 | +2.60% | -2.65% | -5.12% | 3.78% |
| 16K | 1 | 1.618 | 1.614 | 1.584 | -0.28% | -2.11% | -1.84% | 0.89% |
| 32K | 1 | 2.389 | 2.366 | 2.340 | -0.93% | -2.05% | -1.13% | 0.80% |
| 64K | 1 | 3.950 | 3.962 | 3.919 | +0.29% | -0.79% | -1.07% | 0.53% |
| 128K | 1 | 7.320 | 7.301 | 7.270 | -0.26% | -0.68% | -0.43% | 0.30% |
| 256K | 1 | 14.838 | 14.778 | 14.751 | -0.41% | -0.59% | -0.18% | 0.27% |
| 512K | 1 | 32.877 | 32.876 | 32.858 | -0.00% | -0.06% | -0.05% | 0.14% |
| 1K | 2 | 1.072 | 1.072 | 1.072 | -0.05% | -0.04% | +0.01% | 0.26% |
| 1K | 4 | 1.396 | 1.413 | 1.392 | +1.23% | -0.26% | -1.47% | 0.55% |
| 1K | 8 | 1.819 | 1.814 | 1.812 | -0.29% | -0.37% | -0.07% | 1.27% |
| 1K | 16 | 2.558 | 2.567 | 2.569 | +0.33% | +0.44% | +0.11% | 1.35% |
| 1K | 32 | 3.837 | 3.870 | 3.914 | +0.86% | +2.01% | +1.14% | 1.61% |
| 1K | 64 | 6.484 | 6.447 | 6.550 | -0.58% | +1.02% | +1.61% | 1.50% |
| 1K | 128 | 11.171 | 11.244 | 11.219 | +0.65% | +0.43% | -0.22% | 0.57% |

[All metrics](three-way/results.json) · [Pairwise changes](three-way/changes.csv) · [Settings](three-way/protocol.json) · [Warm PTL](three-way/warm-ptl.jsonl.gz) · [Sweep PTL](three-way/sweep-ptl.jsonl.gz)

</details>

<details>
<summary>Round 2 · Median E2E and changes for 17 shapes</summary>

| Input | C | No PR (s) | Three (s) | Five (s) | Three vs no PR | Five vs no PR | Five vs three | Max CV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1 | 0.950 | 0.942 | 0.935 | -0.85% | -1.54% | -0.69% | 0.10% |
| 2K | 1 | 0.966 | 0.962 | 0.953 | -0.49% | -1.42% | -0.94% | 0.08% |
| 4K | 1 | 1.055 | 1.050 | 1.041 | -0.50% | -1.36% | -0.86% | 0.05% |
| 8K | 1 | 1.226 | 1.221 | 1.212 | -0.44% | -1.15% | -0.71% | 0.09% |
| 16K | 1 | 1.599 | 1.593 | 1.586 | -0.36% | -0.85% | -0.48% | 0.03% |
| 32K | 1 | 2.355 | 2.348 | 2.342 | -0.33% | -0.56% | -0.23% | 0.05% |
| 64K | 1 | 3.932 | 3.924 | 3.921 | -0.20% | -0.28% | -0.08% | 0.05% |
| 128K | 1 | 7.320 | 7.282 | 7.278 | -0.52% | -0.58% | -0.06% | 0.09% |
| 256K | 1 | 14.804 | 14.768 | 14.784 | -0.24% | -0.13% | +0.11% | 0.14% |
| 512K | 1 | 32.914 | 32.872 | 32.902 | -0.13% | -0.04% | +0.09% | 0.05% |
| 1K | 2 | 1.120 | 1.072 | 1.144 | -4.23% | +2.13% | +6.64% | 4.41% |
| 1K | 4 | 1.440 | 1.400 | 1.460 | -2.81% | +1.39% | +4.32% | 2.53% |
| 1K | 8 | 1.806 | 1.819 | 1.841 | +0.76% | +1.96% | +1.19% | 1.70% |
| 1K | 16 | 2.565 | 2.590 | 2.625 | +0.96% | +2.33% | +1.36% | 2.28% |
| 1K | 32 | 3.865 | 3.858 | 3.942 | -0.19% | +2.00% | +2.19% | 1.83% |
| 1K | 64 | 6.574 | 6.522 | 6.526 | -0.79% | -0.74% | +0.05% | 0.87% |
| 1K | 128 | 11.171 | 11.277 | 11.316 | +0.95% | +1.30% | +0.35% | 0.96% |

[All metrics](three-way/round2.json) · [Pairwise changes](three-way/round2-changes.csv) · [Settings](three-way/round2-protocol.json) · [Warm PTL](three-way/round2-warm-ptl.jsonl.gz) · [Sweep PTL](three-way/round2-sweep-ptl.jsonl.gz)

</details>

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

All three versions completed 1,319 matched GSM8K questions with 3-shot prompts, greedy decoding, temperature 0, C1 and a 256-token generation limit. We verified the dataset, evaluator, checkpoint, prompts and stopping rules, then recomputed both scores per question. Five operations scored three fewer correct answers than main under both rules (−0.23 percentage points). On strict match, 25 questions were correct only on main and 22 only on the five-operation version. Five operations tied the original fusion on strict match and scored one fewer on flexible extract. The feature stays off by default.

| Version | Strict-match exact match | Flexible-extract exact match |
|---|---:|---:|
| No PR | 1,230/1,319 (93.25%) | 1,229/1,319 (93.18%) |
| Three operations | 1,227/1,319 (93.03%) | 1,227/1,319 (93.03%) |
| Five operations | 1,227/1,319 (93.03%) | 1,226/1,319 (92.95%) |

A separate capture of the same first GSM8K prompt showed 40 three-operation launches and 40 separate dual-normalization launches per Decode step for 58 steps per rank. Five operations used 40 fused launches and no separate normalization per step for 58 steps per rank. All four ranks kept the regular Prefill path. This dispatch check covers the traced question. Scoring ran with profiling off.

[Protocol](three-way/gsm8k-protocol.json) · [Aggregate scores](three-way/gsm8k.json) · [Per-question scores](three-way/gsm8k-per-question.csv.gz) · [Scored PTL receipts](three-way/gsm8k-ptl.jsonl.gz) · [Three-operation dispatch](three-way/three-dispatch.json) · [Dispatch PTL](three-way/three-dispatch-ptl.jsonl.gz) · [Five-operation dispatch](validation/gsm8k-dispatch.json) · [CPU tests](validation/cpu.json)
