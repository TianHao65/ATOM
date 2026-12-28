# Fuse the output reduction, FP8 quantization and wo_b projection

Rank 0 spent **641.048 → 481.120 µs (−24.95%)** per decode step on output projections. Folding the reduction and FP8 quantization into `wo_b` removed one launch per layer.

**Whole-model results** · These measurements include all optimizations active in each build.

MI308X × 4 · TP4 · C1 · 100,000 input · 89,984 cached · 1,500 output · DSpark off · P50 latencies

| Metric | [Original](../fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json) | [main](../../serving/pr-main-20261224.md#stable-starts) | [Opt](../../serving/integrated-20261224.md) |
|---|---:|---:|---:|
| Output<br>tok/s | 126.67 | 138.70 | **200.55** |
| TTFT ms | 613.67 | 581.52 | **398.80** |
| TPOT ms | 7.411 | 6.817 | **4.726** |
| QPS | 0.08445 | 0.09247 | **0.13370** |
| E2E (s) | 11.727 | 10.802 | **7.486** |

| Optimized | vs. original | vs. main |
|---|---:|---:|
| tok/s & QPS | **+58.33%** | **+44.59%** |
| TTFT | −35.01% | −31.42% |
| TPOT | −36.24% | −30.68% |
| E2E | −36.16% | −30.69% |

Original ATOM [`5f6bdb75`](https://github.com/ROCm/ATOM/commit/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4) · Upstream main [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522) · Optimized ATOM `ca1512a` + AITER `620b037`

Same eight inputs, different GPU sets, software, expert formats and warmups. Original ATOM includes the first request (1.46 s TTFT). [Compare the three configurations](../../serving/README.md#original-atom-and-latest-build)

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

Each column uses its own baseline. The projection comparison averaged two starts per build on GPUs 0–3. The combined comparison used the stable repeat on GPUs 2–5. Its first reference start exceeded the 5% TTFT variation limit. The projection build reached **197.66 tok/s**, up **56.04%** from original ATOM.

</details>

[Operator map](../README.md) · [Serving report](../../serving/README.md) · [Evaluation guide](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/deepseek-v4.1-flash-1017-evaluation-guide.md) · [Grouped GEMV and FP8 reduction](woa-m1-tp4.md) · [TP4 output reduction](wo-b-tp4.md)

## What

The packed `wo_a` projection produces two partial sums. A separate kernel used to reduce and quantize them, write an FP8 row and its scale to memory, and leave `wo_b` to read them back. Moving this work into `wo_b` removes the intermediate FP8 write and read.

[ATOM `fad1d2f`](https://github.com/TianHao65/ATOM/commit/fad1d2f932c655096d60f08144982a841e913e4f) keeps the [packed `wo_a` GEMV](https://github.com/TianHao65/ATOM/blob/274a5eeda8852b99bf8d7a258a99e1ae4461cc74/atom/model_ops/deepseek_v41/woa_m1.py). It reads two groups of 4,096 BF16 values on each rank. Its two FP32 partials of length 2,048 go directly to [`wo_b_mi308x`](https://github.com/TianHao65/ATOM/blob/274a5eeda8852b99bf8d7a258a99e1ae4461cc74/atom/model_ops/deepseek_v41/wo_b_mi308x.hip). The kernel adds them, rounds to BF16, computes one FP8 scale for the row and projects to 5,120 BF16 values. The [TP4 all-reduce](https://github.com/TianHao65/ATOM/blob/274a5eeda8852b99bf8d7a258a99e1ae4461cc74/atom/model_ops/deepseek_v41/wo_b_mi308x.py) still follows.

| Launch | Reference | Optimized |
|---|---|---|
| 1 | `_woa_m1_packed_gemv` | `_woa_m1_packed_gemv` |
| 2 | `_woa_m1_combine` with FP8 quantization | `wo_b_mi308x` with reduction and FP8 quantization |
| 3 | `kernel_gemm_0` for `wo_b` | Removed |

## Data

[DeepSeek-V4.1-Flash-1017-FP4PTPC](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/tree/97cc9b32c970864edce0f3fc186d3042b04e3a36) · MI308X × 4 · PTL `Enabled / VECTOR,F8` · TP4 · C1 · BF16 KV · FP8 index cache · Mixed A8W4 experts · Speculative decoding off

ATOM [`9a33bc0`](https://github.com/TianHao65/ATOM/commit/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d) → [`274a5ee`](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74) with AITER [`49a234a`](https://github.com/TianHao65/aiter/commit/49a234a9e08ca58f2ec0362d59ada9224bc13f5c) on both sides. [Code changes](https://github.com/TianHao65/ATOM/compare/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d...274a5eeda8852b99bf8d7a258a99e1ae4461cc74) · [Launch settings](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/performance.json)

The [launcher](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/server_tp4.sh) sets `ATOM_DSV41_WOB_MI308X=1` for the optimized path. The 100K profile generated 24 tokens and captured 23 single-row decode steps on each rank. We sum the relevant GPU durations within each step, then take the median.

## Benchmarking and Profiling

On rank 0, the median across 23 steps fell from **641.048 to 481.120 µs per step (−24.95%)** for all 40 layers. The measurement starts at the packed GEMV and ends before TP reduction. The output chain drops from 120 to 80 kernels, accounting for all 40 fewer launches per forward.

[Per-rank measurements](../../evidence/integrated-20261223/modules.csv) · [Full kernel sequence](../../evidence/integrated-20261223/rank0-sequence.csv) · [Per-step timings](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/kernels.json)

The [matched serving run](../../serving/README.md#benchmarking-and-profiling) measures **both projections together** with profiling off. Each build ran two starts of eight requests each, at 100,000 input tokens, 89,984 cache hits and 1,500 output tokens. All 16 paired generations matched.

### Perfetto

Rank 0, decode replay 12 of 23, layer 10 (zero-based, inferred from execution order). The three original kernels took 15.917 µs of GPU time. The two optimized kernels took 11.718 µs. The blue selections span 15.919 and 11.719 µs including gaps.

![Decode output before on rank 0](../../perfetto/integrated-20261223/decode-output-before.png)

[Open decode output before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F4d45d9bd333a6c8853c33dbb3f4982346e6f1ea7%2Fperfetto%2Fintegrated-20261223%2Frank0-before.trace.json.gz&visStart=7148326438575612&visEnd=7148326438617612&table=slice&ts=7148326438588653&dur=6599)

![Decode output after on rank 0](../../perfetto/integrated-20261223/decode-output-after.png)

[Open decode output after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F4d45d9bd333a6c8853c33dbb3f4982346e6f1ea7%2Fperfetto%2Fintegrated-20261223%2Frank0-after.trace.json.gz&visStart=7149355609036029&visEnd=7149355609078029&table=slice&ts=7149355609051170&dur=6559)

[Capture manifest and SHA-256 hashes](../../perfetto/integrated-20261223/capture-manifest.json) · [Reference trace](../../perfetto/integrated-20261223/rank0-before.trace.json.gz) · [Optimized trace](../../perfetto/integrated-20261223/rank0-after.trace.json.gz)

## Validation

The four-wave prototype matched all 819,200 BF16 output values across 40 layers and four inputs per layer on the rank 0 shards. Median isolated chain time fell from 13.255 to 11.807 µs, excluding TP reduction. The [integrated test](https://github.com/TianHao65/ATOM/blob/274a5eeda8852b99bf8d7a258a99e1ae4461cc74/tests/models/deepseek_v41/test_wo_b_mi308x.py) checks equality against the original reduction and GEMV during graph replay. [Isolated measurements and numerical checks](../../evidence/integrated-20261223/projection-checks.json)

| GSM8K test split | Strict match | Flexible extract |
|---|---:|---:|
| Reference `9a33bc0` | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |
| Optimized `274a5ee` | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |

Both builds produced identical text on all 1,319 questions under the same 3-shot prompts, greedy decoding at temperature 0, C1 and a 256-token cap. PTL remained `Enabled / VECTOR,F8` throughout both scored runs. In a separate replay of question 0, all four ranks ran both new projections in every layer for each of 58 decode steps.

[Protocol](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-protocol.json) · [Scores](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k.json) · [Per-question results](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-per-question.csv.gz) · [GSM8K PTL receipts](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-ptl.jsonl.gz) · [Dispatch by rank](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/kernels.json)
