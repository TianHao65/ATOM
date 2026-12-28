# Ordered FP8 input projection for one decode row

Rank 0 spent **314.603 → 250.123 µs (−20.50%)** per decode step on 40 input projections. A dedicated FP8 kernel replaces the general GEMM, with one launch per layer.

**Whole-model results** · These measurements include all optimizations active in each build.

MI308X × 4 · TP4 · C1 · 100,000 input · 89,984 cached · 1,500 output · DSpark off · P50 latencies

| Metric | [S0](../fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json) | [main](../../serving/pr-main-20261224.md#stable-starts) | [Latest](../../serving/integrated-20261224.md) |
|---|---:|---:|---:|
| Output<br>tok/s | 126.67 | 138.70 | **200.55** |
| TTFT ms | 613.67 | 581.52 | **398.80** |
| TPOT ms | 7.411 | 6.817 | **4.726** |
| QPS | 0.08445 | 0.09247 | **0.13370** |
| E2E (s) | 11.727 | 10.802 | **7.486** |

| Change | Latest vs. S0 | Latest vs. main |
|---|---:|---:|
| tok/s & QPS | **+58.33%** | **+44.59%** |
| TTFT | −35.01% | −31.42% |
| TPOT | −36.24% | −30.68% |
| E2E | −36.16% | −30.69% |

S0 is the unoptimized build. Official main is ROCm/ATOM [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522). Latest is the tested integration of `ca1512a` (ATOM) and `620b037` (AITER). All builds used the same eight inputs. GPU sets, software versions, expert formats and warmups differed. S0 retains the slow first request (1.46 s TTFT). [Compare the three configurations](../../serving/README.md#original-atom-and-latest-build)

[Operator walkthrough](../../operators/README.md) · [Matched serving results](../../serving/README.md#matched-serving-results) · [Reproduction](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/deepseek-v4.1-flash-1017-evaluation-guide.md#tracked-repositories)

<details>
<summary>Matched serving comparisons for the projections and the combined build</summary>

| Serving metric | [Projection pair](../../serving/README.md#december-23--ordered-input-and-fused-output) | [Combined build](../../serving/integrated-20261224.md) |
|---|---:|---:|
| Output (tok/s) | 187.91 → **197.66** (+5.19%) | 193.59 → **200.55** (+3.60%) |
| TTFT P50 (ms) | 394.97 → **395.67** (+0.18%) | 399.39 → **398.80** (−0.15%) |
| TPOT P50 (ms) | 5.051 → **4.788** (−5.19%) | 4.899 → **4.726** (−3.54%) |
| QPS (req/s) | 0.125273 → **0.131771** (+5.19%) | 0.129061 → **0.133703** (+3.60%) |
| E2E P50 (s) | 7.966 → **7.575** (−4.91%) | 7.743 → **7.486** (−3.32%) |

Each column uses its own baseline. The projection comparison averaged two starts per build on GPUs 0–3. The combined comparison used the stable repeat on GPUs 2–5. Its first reference start exceeded the 5% TTFT variation limit. The projection build reached **197.66 tok/s**, up **56.04%** from S0 across the two stacks.

</details>

[Operator map](../README.md) · [Serving report](../../serving/README.md) · [Evaluation guide](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/deepseek-v4.1-flash-1017-evaluation-guide.md) · [Input from mHC and FP8 quantization](qkv-input-tp4.md) · [Query and KV window](wqb-rope-tp4.md)

## What

The [mHC reducer](qkv-input-tp4.md) already produces a quantized activation. With one Decode row, the remaining work is a single matrix-vector product. The optimized path targets that shape while keeping one launch per layer.

[ATOM `ef373a5`](https://github.com/TianHao65/ATOM/commit/ef373a55c4467c179142ba15ae84aea7830a8d2e) replaces the single-row FlyDSL GEMM with an [ordered HIP projection](https://github.com/TianHao65/ATOM/blob/274a5eeda8852b99bf8d7a258a99e1ae4461cc74/atom/model_ops/deepseek_v41/qkv_mi308x.hip). [`274a5ee`](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74) preserves the leading request axis on graph replay. The kernel keeps the original accumulation order and writes the same Q and KV layout.

The [dispatcher](https://github.com/TianHao65/ATOM/blob/274a5eeda8852b99bf8d7a258a99e1ae4461cc74/atom/model_ops/deepseek_v41/qkv_mi308x.py) accepts a contiguous FP8 row of width 5,120 with shape `[1, 5120]` or `[1, 1, 5120]`. The 1,792 outputs split into 1,280 Q and 512 KV values. The following [five-operation kernel](https://github.com/TianHao65/ATOM/blob/274a5eeda8852b99bf8d7a258a99e1ae4461cc74/atom/model_ops/deepseek_v41/decode_query_window.py) remains a separate launch in both builds.

## Data

[DeepSeek-V4.1-Flash-1017-FP4PTPC](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/tree/97cc9b32c970864edce0f3fc186d3042b04e3a36) · MI308X × 4 · PTL `Enabled / VECTOR,F8` · TP4 · C1 · BF16 KV · FP8 index cache · Mixed A8W4 experts · Speculative decoding off

ATOM [`9a33bc0`](https://github.com/TianHao65/ATOM/commit/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d) → [`274a5ee`](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74) with AITER [`49a234a`](https://github.com/TianHao65/aiter/commit/49a234a9e08ca58f2ec0362d59ada9224bc13f5c) on both sides. [Code changes](https://github.com/TianHao65/ATOM/compare/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d...274a5eeda8852b99bf8d7a258a99e1ae4461cc74) · [Launch settings](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/performance.json)

The [launcher](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/server_tp4.sh) sets `ATOM_DSV41_WQKV_MI308X=1` for the optimized path. The 100K profile generated 24 tokens and captured 23 single-row decode steps on each rank. We sum the relevant GPU durations within each step, then take the median.

## Benchmarking and Profiling

On rank 0, the median across 23 steps fell from **314.603 to 250.123 µs per step (−20.50%)** for all 40 projections. The measurement excludes mHC, quantization of the projection input and the following query/window kernel.

[Per-rank measurements](../../evidence/integrated-20261223/modules.csv) · [Full kernel sequence](../../evidence/integrated-20261223/rank0-sequence.csv) · [Per-step timings](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/kernels.json)

The [matched serving run](../../serving/README.md#benchmarking-and-profiling) measures **both projections together** with profiling off. Each build ran two starts of eight requests each, at 100,000 input tokens, 89,984 cache hits and 1,500 output tokens. All 16 paired generations matched.

### Perfetto

Rank 0, decode replay 12 of 23, layer 10 (zero-based, inferred from execution order). The FP8 GEMM took 7.719 µs in the reference and the ordered projection took 6.159 µs in the optimized trace.

![Decode input before on rank 0](../../perfetto/integrated-20261223/decode-input-before.png)

[Open decode input before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F4d45d9bd333a6c8853c33dbb3f4982346e6f1ea7%2Fperfetto%2Fintegrated-20261223%2Frank0-before.trace.json.gz&visStart=7148326438547552&visEnd=7148326438579552&table=slice&ts=7148326438559693&dur=7719)

![Decode input after on rank 0](../../perfetto/integrated-20261223/decode-input-after.png)

[Open decode input after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F4d45d9bd333a6c8853c33dbb3f4982346e6f1ea7%2Fperfetto%2Fintegrated-20261223%2Frank0-after.trace.json.gz&visStart=7149355609010569&visEnd=7149355609042569&table=slice&ts=7149355609023490&dur=6159)

[Capture manifest and SHA-256 hashes](../../perfetto/integrated-20261223/capture-manifest.json) · [Reference trace](../../perfetto/integrated-20261223/rank0-before.trace.json.gz) · [Optimized trace](../../perfetto/integrated-20261223/rank0-after.trace.json.gz)

## Validation

The ordered prototype matched all 1,146,880 BF16 values bit for bit against FlyDSL across 40 layers and 16 probes per layer. Median isolated time fell from 7.833 to 6.505 µs per call. The [integrated test](https://github.com/TianHao65/ATOM/blob/274a5eeda8852b99bf8d7a258a99e1ae4461cc74/tests/models/deepseek_v41/test_qkv_mi308x.py) also exercises graph replay with the request axis. The alternative [Split8 experiment](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/README.md#alternative-reduction-order) changed outputs and is excluded here. [Isolated measurements and numerical checks](../../evidence/integrated-20261223/projection-checks.json)

| GSM8K test split | Strict match | Flexible extract |
|---|---:|---:|
| Reference `9a33bc0` | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |
| Optimized `274a5ee` | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |

Both builds produced identical text on all 1,319 questions under the same 3-shot prompts, greedy decoding at temperature 0, C1 and a 256-token cap. PTL remained `Enabled / VECTOR,F8` throughout both scored runs. In a separate replay of question 0, all four ranks ran both new projections in every layer for each of 58 decode steps.

[Protocol](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-protocol.json) · [Scores](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k.json) · [Per-question results](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-per-question.csv.gz) · [GSM8K PTL receipts](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-ptl.jsonl.gz) · [Dispatch by rank](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/kernels.json)
