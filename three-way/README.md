# ATOM #4386 · End-to-end serving and GSM8K

December 14–16, 2026 · [PR](https://github.com/ROCm/ATOM/pull/4386) · [Excel](../ATOM-4386-PTL34-20261216.xlsx) · [Operator and profile results](../README.md)

At 100,000 input tokens and C1, median end-to-end latency with five operations changed by **-1.54% vs no PR** and **-3.39% vs three operations** in round 1. Round 2 measured **-3.56% vs no PR** and **-1.06% vs three operations**.

The no-PR version is unmodified ATOM [`10fb33f8`](https://github.com/ROCm/ATOM/commit/10fb33f8de3674b70d7cdd7ed8a4b349f9efa368). The three-operation version [`64a504d8`](https://github.com/TianHao65/ATOM/commit/64a504d806248e2ec35bf8337a4f737bc2d77152) brings the original [`ba4ac34f`](https://github.com/TianHao65/ATOM/commit/ba4ac34fdba3d5a435059e7e0f522662eeba272b) kernel onto that same base. The five-operation version is [`4b7ec190`](https://github.com/TianHao65/ATOM/commit/4b7ec1904244a773fc7bbd53d888754bc568c4ce). Both PR builds enabled `ATOM_DSV41_DECODE_WQ_B_Q_KV=1`.

## Protocol

All measurements used PTL34 with MI308X TP4 and PTL `Enabled / VECTOR,F8`. We used DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, [AITER e62e1a7e](https://github.com/ROCm/aiter/commit/e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0), FlyDSL 0.5.5, PyTorch 2.10.0, ROCm 7.2.4 and Triton 3.9. KV used BF16, the Indexer cache used FP8, and routed experts used online PTPC FP8. DSpark was off.

Each version used the same four physical GPUs per workload in both rounds. Round 1 used the first complete windows on December 14–15. Round 2 ran three operations, five operations, then unmodified main. Each version started fresh servers with the same software, prompts and settings as round 1. We kept these two rounds separate.

The sweep threshold was 5% CV across the three wave throughput values. For the warm prefix the limits were 5% CV for each latency metric and 100 ms between streamed content chunks. We report all observations. The JSON files include the exact checks and hashes.

## Warm prefix

GPUs 0–3 served C1 with 100,000 input tokens, 89,984 cached tokens and 1,500 generated tokens. Each server primed a 90,000-token prefix, warmed up once at the full shape and served eight timed requests. Latency is the median per request from start through the end of the response stream. Throughput covers the complete timed window. Negative latency changes mean faster responses.

| Round | Version | E2E (s) | TTFT (ms) | TPOT (ms/token) | Output tok/s | QPS | QPS/GPU |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | No PR | **11.080** | 582.68 | 7.002 | 135.32 | 0.09021 | 0.02255 |
| 1 | Three operations | **11.292** | 583.24 | 7.144 | 132.95 | 0.08864 | 0.02216 |
| 1 | Five operations | **10.909** | 583.65 | 6.888 | 137.29 | 0.09153 | 0.02288 |
| 2 | No PR | **11.344** | 582.90 | 7.177 | 132.25 | 0.08817 | 0.02204 |
| 2 | Three operations | **11.057** | 581.90 | 6.988 | 135.57 | 0.09038 | 0.02260 |
| 2 | Five operations | **10.940** | 582.85 | 6.909 | 136.07 | 0.09071 | 0.02268 |

The original three-operation version changed latency by +1.91% and -2.52% vs no PR. Each round used independent server starts. Two starts per version provide limited evidence about run-to-run variation. Output hashes for no PR and five operations agreed on 2/8 and 5/8 warm requests in rounds 1 and 2. Input IDs matched throughout. Different generated tokens can change MoE routing and influence small performance differences.

[First round](results.csv) · [Changes](changes.csv) · [Checks](protocol.json) · [PTL samples](warm-ptl.jsonl.gz)

[Second round](round2-results.csv) · [Changes](round2-changes.csv) · [Checks](round2-protocol.json) · [PTL samples](round2-warm-ptl.jsonl.gz)

## Length and concurrency

GPUs 4–7 served 128 generated tokens per request with zero prefix hits. We varied input length at C1 and client concurrency at 1K input. Each of the 17 shapes used one warmup and three measured waves. Each version completed 264 warmup and 792 timed requests per round. In the sweep tables, K means 1,024 tokens. Client concurrency can differ from the Decode batch size. Only eligible single-row Decode steps use the fusion. At 512K/C1 the E2E improvement over main was below 0.1% in both rounds. We saw no consistent E2E benefit at higher concurrency. In round 2, E2E at C2 and C4 was 2.13% and 1.39% higher than main.

The sweep used a 524,544-token limit, 128 slots and Decode graphs for powers of two through 128. The warm prefix used a 102,400-token limit, 64 slots and a single-row graph. Both used 8,192-token Prefill chunks. Max CV is the largest wave throughput CV across the three versions. The per-shape CSV includes TTFT, TPOT, E2E, throughput, QPS and QPS/GPU. All requests in each timed wave overlapped during generation.

† Review round 1, Three operations 2K/C1 (6.10% CV). For three operations at 2K/C1, the E2E median was 962.60 ms then 961.55 ms. Wave throughput CV was 6.10% then 0.003%. Both rounds retain every timed wave. All 51 second-round sweep results met the 5% threshold.

The two TP4 groups shared one host. In round 2, all eight five-operation warm requests and all five-operation C2–128 waves coincided with server startup on the other GPU group. Startup also overlapped several no-PR windows. No external GPU context was observed on the selected cards during the performance windows. Host activity and different generated tokens can affect comparisons. All requests are retained. [Timing windows](windows.json)

### Round 1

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

[Full measurements](results.json) · [PTL samples](sweep-ptl.jsonl.gz)

### Round 2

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

[Full measurements](round2.json) · [PTL samples](round2-sweep-ptl.jsonl.gz) · [Three-operation repeat](repeat.json)

## Request evidence

| Round | Version | Warm prefix | Sweep | Sweep waves |
|---:|---|---|---|---|
| 1 | No PR | [Requests](main-warm-requests.jsonl.gz) | [Requests](main-sweep-requests.jsonl.gz) | [Waves](main-waves.json) |
| 1 | Three operations | [Requests](three-warm-requests.jsonl.gz) | [Requests](three-sweep-requests.jsonl.gz) | [Waves](three-waves.json) |
| 1 | Five operations | [Requests](five-warm-requests.jsonl.gz) | [Requests](five-sweep-requests.jsonl.gz) | [Waves](five-waves.json) |
| 2 | No PR | [Requests](round2-main-warm-requests.jsonl.gz) | [Requests](round2-main-sweep-requests.jsonl.gz) | [Waves](round2-main-waves.json) |
| 2 | Three operations | [Requests](repeat-warm-requests.jsonl.gz) | [Requests](repeat-sweep-requests.jsonl.gz) | [Waves](repeat-waves.json) |
| 2 | Five operations | [Requests](round2-five-warm-requests.jsonl.gz) | [Requests](round2-five-sweep-requests.jsonl.gz) | [Waves](round2-five-waves.json) |

## Validation

The first three-operation ETE window finished before the interrupted evaluation. Three subsequent samples detected external GPU contexts during that evaluation. We excluded the interrupted evaluation and started scoring from question one on the second server. The scored receipts below cover the three complete runs. Both rounds use PTL34 exclusively.

All three versions completed 1,319 matched GSM8K questions with 3-shot prompts, greedy decoding, temperature 0, C1 and a 256-token generation limit. We verified the dataset, evaluator, checkpoint, prompts and stopping rules, then recomputed both scores per question. Five operations scored three fewer correct answers than main under both rules (−0.23 percentage points). On strict match, 25 questions were correct only on main and 22 only on the five-operation version. Five operations tied the original fusion on strict match and scored one fewer on flexible extract. The feature stays off by default.

| Version | Strict-match exact match | Flexible-extract exact match |
|---|---:|---:|
| No PR | 1,230/1,319 (93.25%) | 1,229/1,319 (93.18%) |
| Three operations | 1,227/1,319 (93.03%) | 1,227/1,319 (93.03%) |
| Five operations | 1,227/1,319 (93.03%) | 1,226/1,319 (92.95%) |

A separate capture of the same first GSM8K prompt showed 40 three-operation launches and 40 separate dual-normalization launches per Decode step for 58 steps per rank. Five operations used 40 fused launches and no separate normalization per step for 58 steps per rank. All four ranks kept the regular Prefill path. This dispatch check covers the traced question. Scoring ran with profiling off.

[Protocol](gsm8k-protocol.json) · [Aggregate scores](gsm8k.json) · [Per-question scores](gsm8k-per-question.csv.gz) · [Scored PTL receipts](gsm8k-ptl.jsonl.gz) · [Three-operation dispatch](three-dispatch.json) · [Dispatch PTL](three-dispatch-ptl.jsonl.gz) · [Five-operation dispatch](../validation/gsm8k-dispatch.json)
