# Fuse decode `wq_b`, query RoPE and KV writes

The fused query path combines normalization, quantization, projection, RoPE and KV writes. Moving weight reads earlier cut the 40-layer Q/KV replay from **349.501 to 273.162 µs (−21.84%)**.

**Whole-model results** · These measurements include all optimizations active in each build.

MI308X × 4 · TP4 · C1 · 100,000 input · 89,984 cached · 1,500 output · DSpark off · P50 latencies

| Metric | [S0](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json) | [main](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/pr-main-20261224.md#stable-starts) | [Latest](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/integrated-20261224.md) |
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

S0 is the unoptimized build. Official main is ROCm/ATOM [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522). Latest is the tested integration of `ca1512a` (ATOM) and `620b037` (AITER). All builds used the same eight inputs. GPU sets, software versions, expert formats and warmups differed. S0 retains the slow first request (1.46 s TTFT). [Compare the three configurations](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#original-atom-and-latest-build)

[Operator walkthrough](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md) · [Matched serving results](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#matched-serving-results) · [Reproduction](../../deepseek-v4.1-flash-1017-evaluation-guide.md#tracked-repositories)

<details>
<summary>Matched serving comparisons for the projections and the combined build</summary>

| Serving metric | [Projection pair](../serving/integrated-20261223/README.md) | [Combined build](../serving/integrated-20261224/README.md) |
|---|---:|---:|
| Output (tok/s) | 187.91 → **197.66** (+5.19%) | 193.59 → **200.55** (+3.60%) |
| TTFT P50 (ms) | 394.97 → **395.67** (+0.18%) | 399.39 → **398.80** (−0.15%) |
| TPOT P50 (ms) | 5.051 → **4.788** (−5.19%) | 4.899 → **4.726** (−3.54%) |
| QPS (req/s) | 0.125273 → **0.131771** (+5.19%) | 0.129061 → **0.133703** (+3.60%) |
| E2E P50 (s) | 7.966 → **7.575** (−4.91%) | 7.743 → **7.486** (−3.32%) |

Each column uses its own baseline. The projection comparison averaged two starts per build on GPUs 0–3. The combined comparison used the stable repeat on GPUs 2–5. Its first reference start exceeded the 5% TTFT variation limit. The projection build reached **197.66 tok/s**, up **56.04%** from S0 across the two stacks.

</details>

**Query and KV data flow.** The [three-operation kernel](#three-operation-fusion) combines the query projection, Q RoPE and KV window write. The [five-operation kernel](#five-operation-fusion) also normalizes Q/KV and quantizes Q. [Weight prefetch](#qkv-prefetch) overlaps the projection loads with the Q reduction. The projection and cache writes stay in the same launch.

[Serving with both projection changes](../serving/integrated-20261223/README.md) · [Five-operation query and KV window](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#query-and-kv-window)

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/wqb-rope-tp4.md) · [ROCm/ATOM #4386](https://github.com/ROCm/ATOM/pull/4386)

<a id="december-24--qkv-prefetch"></a>

## Q/KV prefetch

The integrated kernel starts four K64 `wq_b` weight reads after Q RMSNorm and before the peak reduction. A production-shape graph replay across 40 layers fell from 349.501 to 273.162 µs (−21.84%). The isolated serving repeat gained 0.71% throughput with mixed A8W4 experts. [Integrated report](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/serving/integrated-20261224.md) · [Numerical check](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/operators/query02.json)

<a id="december-24--4386-against-main"></a>

## [#4386](https://github.com/ROCm/ATOM/pull/4386) against main

TPOT fell by 0.62%. The throughput gain was 0.33% to 0.71% across the two main comparisons. The comparison uses online PTPC FP8 experts, TP4 and C1, with 100K input and 1,500 output tokens.

| Build | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) |
|---|---:|---:|---:|---:|
| Main [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522) | 138.70 | 581.52 | 6.817 | 10.802 |
| [`8976ab95`](https://github.com/ROCm/ATOM/commit/8976ab954196d64463109ceda2878f614bf7fcc3) | 139.42 (+0.52%) | 582.13 (+0.11%) | 6.775 (−0.62%) | 10.739 (−0.58%) |

One PR start and two main starts passed the timing checks. [All starts, including the excluded runs](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/serving/pr-main-20261224.md#all-starts) · [Excel](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/evidence/pr-main-20261224/pr-comparison.xlsx) · [GSM8K status for this main comparison](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/serving/pr-main-20261224.md#validation)

In a switch comparison at `8976ab95`, switching the fusion on changed GSM8K strict match from 1,226/1,319 to 1,219/1,319 and flexible extract from 1,226/1,319 to 1,218/1,319. A separate replay recorded the fused kernel in all 40 layers in each of 58 decode steps on every rank. [Protocol](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4386/gsm8k/protocol.json) · [Scores](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4386/gsm8k/scores.json) · [Per-question evidence](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4386/gsm8k/per-question.csv.gz) · [PTL](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4386/gsm8k/ptl.jsonl.gz) · [Dispatch](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4386/gsm8k/dispatch.json)

<a id="december-16--five-operation-update"></a>

## Five-operation fusion

The [#4386](https://github.com/ROCm/ATOM/pull/4386) study compares the original projection, RoPE and KV write fusion with a kernel that also handles Q/KV RMSNorm and FP8 Q quantization. Both PR builds use the same ATOM base, AITER `e62e1a7e` and online PTPC FP8 experts. The mixed-expert integration used AITER `0077ce21` and MXFP4 routed experts. [Results with three and five operations](../serving/integrated-20261218/README.md)

| Warm prefix · E2E P50 | No PR | Three operations | Five operations | Five vs no PR | Five vs three |
|---|---:|---:|---:|---:|---:|
| Round 1 | 11.080 s | 11.292 s | **10.909 s** | −1.54% | −3.39% |
| Round 2 | 11.344 s | 11.057 s | **10.940 s** | −3.56% | −1.06% |

The 1K–512K input sweep at C1 and the C1–128 concurrency sweep at 1K input each generated 128 tokens per request. At 512K the E2E gain over main was below 0.1% in both rounds. Higher concurrency showed no consistent benefit. The two TP4 groups shared one host. Some timed requests coincided with server startup on the other group, including the second-round five-operation warm requests and C2–128 waves.

[Report](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/README.md) · [Excel](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/ATOM-4386-PTL34-20261216.xlsx) · [Round 1 CSV](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/results.csv) · [Round 2 CSV](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/round2-results.csv) · [Timing windows](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/windows.json)

| #4386 configuration | ATOM | Strict match | Flexible extract |
|---|---|---:|---:|
| No PR | [`10fb33f8`](https://github.com/TianHao65/ATOM/commit/10fb33f8de3674b70d7cdd7ed8a4b349f9efa368) | 1,230/1,319 | 1,229/1,319 |
| Three operations | [`64a504d8`](https://github.com/TianHao65/ATOM/commit/64a504d806248e2ec35bf8337a4f737bc2d77152) | 1,227/1,319 | 1,227/1,319 |
| Five operations | [`4b7ec190`](https://github.com/TianHao65/ATOM/commit/4b7ec1904244a773fc7bbd53d888754bc568c4ce) | 1,227/1,319 | 1,226/1,319 |

All three runs used matching 3-shot prompts, greedy decoding at temperature 0, C1 and a 256-token cap. The five-operation version scored three fewer correct answers than main under both rules. Separate traces of the first question confirmed 40 fused calls per Decode step on all four ranks for 58 steps. Only the three-operation build also launched 40 separate normalization and quantization kernels per step.

[Protocol](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/gsm8k-protocol.json) · [Scores](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/gsm8k.json) · [Per question](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/gsm8k-per-question.csv.gz) · [PTL](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/gsm8k-ptl.jsonl.gz) · [Three-operation trace audit](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/three-dispatch.json) · [Five-operation trace audit](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/validation/gsm8k-dispatch.json)

<a id="december-10--original-three-operation-study"></a>

## Three-operation fusion

The original study used `ATOM_DSV41_DECODE_WQ_B_Q_KV=1`. Its three-operation kernel fuses the projection, Q RoPE and KV write. This comparison uses a different base revision from the five-operation experiment.

| Measurement | Before | After | Change |
|---|---:|---:|---:|
| Rank 0 µs per Decode step, original three-operation #4386 | 410.76 | 310.80 | −24.34% |

The measurements below isolate the three-operation kernel. A separate integrated study compares the three- and five-operation kernels on matched GSM8K prompts. [Three-operation integration](../serving/integrated-20261214/README.md) · [Five-operation integration](../serving/integrated-20261218/README.md)

## What

**MI308X · PTL `Enabled / VECTOR,F8` · TP4 C1.**

Set `ATOM_DSV41_DECODE_WQ_B_Q_KV=1` to compute the one-token FP8 query projection, rotate Q and update the BF16 sliding-window KV ring in one launch on MI308X. This folds the input-side Q RoPE and ring store into `wq_b`. The switch defaults to 0. The model-local FlyDSL implementation uses the installed 16×16×32 FP8 MFMA and the same K accumulation order as the official preshuffled GEMM. It rotates the last 64 channels after BF16 rounding and uses a 64-bit ring offset. [Original projection/window experiments by TianHao65](https://github.com/TianHao65/ATOM/blob/e73f961949a04e7ffe3a69fefa37b3bec6ecee3d/operators/input-projection/wqb-rope-tp4.md) · [Existing ATOM window writer](https://github.com/ROCm/ATOM/blob/9a59c3c087bd62af576b2edef3be3667b70f88ca/atom/model_ops/deepseek_v41/rope_window.py)

## Data

The tested checkpoint is DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`. Each TP4 rank uses M=1, N=8,192, K=1,280, 16 local Q heads of width 512, RoPE width 64 and a 128-row BF16 window. The quantized projection input and weights use E4M3FNUZ. Each of 128 query workgroups computes 64 output channels with four wave64s. An additional workgroup writes the KV window on 80-CU gfx942.

The control is official ATOM `9a59c3c0`. The candidate adds just this PR and enables `ATOM_DSV41_DECODE_WQ_B_Q_KV=1`. Both serve DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` with BF16 KV, FP8 Indexer cache, DSpark off and online routed-expert conversion. The runtime is ROCm 7.2.4, PyTorch 2.10.0, AITER `e62e1a7e` and FlyDSL 0.5.5. Node 34 GPUs 4–7 served the timing and profile requests. GPUs 0–3 ran GSM8K. [PR commit](https://github.com/TianHao65/ATOM/commit/ba4ac34fdba3d5a435059e7e0f522662eeba272b) · [Serving protocol](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/protocol/serving.json) · [Matched requests and settings](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/serving/ete.json)

## Benchmarking and Profiling

Each arm ran a 90K prefix prime and a target-shape warmup, then eight paired 100K input / 1,500 output requests with profiling off. Each timed request reused 89,984 tokens. Latencies are request medians. Throughput covers all 12,000 output tokens over the full timed window.

| C | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) |
|---:|---:|---:|---:|---:|
| 1 · parent → PR | 128.81 → 130.67 (+1.44%) | 584.79 → 585.87 (+0.19%) | 7.360 → 7.278 (-1.11%) | 11.619 → 11.496 (-1.05%) |

TTFT improved in 4/8 pairs, TPOT in 6/8 and ETE in 6/8. 4/8 response text hashes matched. [Per-request timings](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/serving/ete.json) · [Serving PTL and ownership samples](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/serving/ete-ptl.jsonl.gz)

A separate parent restart measured 584.13 ms TTFT, 7.041 ms/token TPOT, 11.139 s ETE and 134.62 output tok/s. [Both parent starts](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/control/repeat.json)

Independent restart pair on the same four cards, eight more requests per arm.

| C | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) |
|---:|---:|---:|---:|---:|
| 1 · repeat parent → repeat PR | 134.62 → 133.88 (-0.55%) | 584.13 → 585.04 (+0.16%) | 7.041 → 7.038 (-0.04%) | 11.139 → 11.134 (-0.04%) |

[Repeat request timings](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/repeat/ete.json) · [Repeat PTL receipts](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/repeat/ete-ptl.jsonl.gz)

The first comparison lowered P50 ETE by 1.05%. The independent repeat lowered it by 0.04%, and repeat throughput moved from 134.62 to 133.88 output tok/s. The two parent starts differed by 4.13% in ETE. These measurements resolve the GPU-time saving for the query and window chain. End-to-end throughput varied across starts.

The matched 100K/24 profiles cover 23 M=1 graph replays per rank. The 40 query projections and forward RoPE/window updates took **406.68–414.12 → 310.16–312.44 µs/rank/step** (rank 0, 410.76 → 310.80 µs). Each graph went from 80 GPU launches in this chain to 40. Both Prefill chunks retained the projection followed by the standalone window kernel on all four ranks. [Four-rank timings](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/perfetto/operator-comparison.json)

[Four-rank operator timing](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/perfetto/operator-comparison.json) · [Capture receipts](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/perfetto/profile-receipts.json) · [Complete traces, images and hashes](https://github.com/TianHao65/ATOM/tree/3c426818990597ce820bb47aa67d288688878e59/wqb/perfetto)

### Perfetto · Prefill and Decode

The 100K/24 profile used the same prefix and prompt on both versions. Each link opens the original rank-0 GPU event.
Rank 0, first attention layer by model order. Prefill shows the fallback query projection and standalone RoPE/window kernel in the 8,192-row chunk. Decode shows the corresponding M=1 projection and window update in replay 13. Each view opens the complete original trace.

**Prefill · before**

![Prefill · before](https://raw.githubusercontent.com/TianHao65/ATOM/5db3d5f6e683bff1e4e36ff65d6bd1c808665c43/wqb/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F5db3d5f6e683bff1e4e36ff65d6bd1c808665c43%2Fwqb%2Fperfetto%2Fbefore.rank0.trace.json.gz&visStart=6018450475523357&visEnd=6018450477523357&table=slice&ts=6018450476314816&dur=383962)

**Prefill · after**

![Prefill · after](https://raw.githubusercontent.com/TianHao65/ATOM/5db3d5f6e683bff1e4e36ff65d6bd1c808665c43/wqb/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F5db3d5f6e683bff1e4e36ff65d6bd1c808665c43%2Fwqb%2Fperfetto%2Fafter.rank0.trace.json.gz&visStart=6022004261461709&visEnd=6022004263461709&table=slice&ts=6022004262256029&dur=378321)

**Decode · before**

![Decode · before](https://raw.githubusercontent.com/TianHao65/ATOM/5db3d5f6e683bff1e4e36ff65d6bd1c808665c43/wqb/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F5db3d5f6e683bff1e4e36ff65d6bd1c808665c43%2Fwqb%2Fperfetto%2Fbefore.rank0.trace.json.gz&visStart=6018451113475436&visEnd=6018451113565436&table=slice&ts=6018451113515057&dur=5759)

**Decode · after**

![Decode · after](https://raw.githubusercontent.com/TianHao65/ATOM/5db3d5f6e683bff1e4e36ff65d6bd1c808665c43/wqb/perfetto/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F5db3d5f6e683bff1e4e36ff65d6bd1c808665c43%2Fwqb%2Fperfetto%2Fafter.rank0.trace.json.gz&visStart=6022004899012390&visEnd=6022004899102390&table=slice&ts=6022004899053471&dur=7839)

## Validation

On node 34 GPU 7, seven alternating rounds of 64 graph replays over 40 checkpoint layers measured **8.625 → 7.902 µs/layer (−8.37%)** for the projection, forward Q RoPE and BF16 window write. The submitted four-wave FlyDSL kernel matched the original BF16 query and window bit for bit in 200 layer/position cases (0, 127, 128, 99,999 and 100,000). The verified window write crossed the 4 GiB boundary at byte offset 4,294,986,752. A padded row left the cache untouched. An earlier two-wave Triton implementation rounded one projection channel one BF16 ULP differently on a synthetic input. The submitted kernel uses AITER's per-lane K accumulation order and passes that strict graph regression. [Timings and target-shape checks](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/validation/wqb.json) [Strict synthetic graph test](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/validation/strict-graph-test.log) · [K-order numerical diagnosis](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/validation/k-order-numerical-study.json) [Operator PTL receipts](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/validation/checkpoint-ptl.jsonl.gz)
ATOM’s full CPU unit-test script on the submitted code recorded 22,067 passed, 2,390 skipped and three expected failures. [CPU-only precheck](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/validation/cpu-precheck.json)

GSM8K used all 1,319 test questions with 3-shot prompts, greedy decoding, C1 and a 256-token generation cap. The tokenizer, evaluator, seeds, stop rules and prompt hashes matched.

| Version | Strict exact match | Flexible exact match |
|---|---:|---:|
| Official parent | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |
| PR enabled | 1,233/1,319 (93.48%) | 1,233/1,319 (93.48%) |

411/1,319 generated responses matched exactly. [Evaluation protocol](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/serving/gsm8k-protocol.json) · [Aggregate scores](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/serving/gsm.json) · [Per-question scores and hashes](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/serving/gsm8k-per-question.csv.gz) · [PTL receipts](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/serving/gsm-ptl.jsonl.gz)

On a separately captured GSM8K question, all four ranks used the fused Q projection and ring update in all 40 layers of every M1 Decode replay. [GSM8K dispatch receipt](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/wqb/validation/gsm8k-dispatch.json)

<details>
<summary>Operator tuning, controls and trace evidence</summary>

**PTL was `Enabled / VECTOR,F8` for all included measurements.**
TianHao65/ATOM adapted AITER's preshuffled GEMM and ATOM's sliding-window
writer for the gfx942 single-token TP4 path.
[Original AITER GEMM](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/flydsl/kernels/preshuffle_gemm.py) · [Original ATOM RoPE and window writer](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/model_ops/deepseek_v41/rope_window.py) · [Report overview](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md)

## What

This post-S8 comparison starts from four-wave Decode mHC. The control
runs the FP8 query projection (`wq_b`) followed by a kernel that applies
Q RoPE and updates the KV window. Both candidates fuse Q RoPE into
`wq_b`, rounding to BF16 before rotating the last 64 channels of each Q head.

- **Q RoPE epilogue** keeps a separate kernel for the KV window update.
- **Q RoPE + KV window write** adds one workgroup to the projection launch.
  It rotates and quantizes the KV row, then writes the dequantized BF16
  data to the sliding-window ring. The dispatch uses int32 slot metadata
  and marks the KV pool as mutable for graph capture.

[Q RoPE patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/operator/q-rope-epilogue.patch) · [Q + KV dispatch patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/q-kv/q-kv-served.patch) · [Q + KV kernel](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/q-kv/preshuffle_gemm_q_kv.py)

## Data

| Parameter | Setting |
|---|---|
| Checkpoint | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` |
| Runtime | ATOM `5f6bdb75`, AITER `ad0d5e20`, FlyDSL 0.5.3, ROCm 7.2.4, image `cfd987217fc4` |
| Serving control | S8 with four-wave Decode mHC, TP4 C1, DSpark off, BF16 KV, FP8 index cache |
| `wq_b` per rank | M=1, N=8,192, K=1,280, E4M3FNUZ input and weights, BF16 output |
| Projection geometry | 16 local heads × 512 channels, RoPE width 64, 16×64×256 GEMM tile, four waves per execution unit |
| Window geometry | One BF16 latent KV head, 128 rows per SWA ring |
| Operator protocol | Node 34 GPU 1 and GPU 5, 40 rank-0 checkpoint layers, 11 alternating rounds, 64 HIP Graph replays per round |
| Serving protocol | Node 52 GPUs 0–3, eight matched 100K input / 1.5K output requests, 89,984 cached input tokens per request |

## Benchmarking and Profiling

| Operator trial | Timed chain | P50 baseline (µs/layer) | P50 candidate (µs/layer) | Change |
|---|---|---:|---:|---:|
| Q RoPE epilogue | Projection, Q RoPE and KV window write | 8.812 | 8.571 | −2.74% |
| Q RoPE epilogue | Projection and Q RoPE | 7.657 | 5.855 | −23.53% |
| Q RoPE + KV window write | Projection, Q RoPE and KV window write | 8.805 | 5.945 | −32.48% |
| Q RoPE + KV window write, final ABI | Projection, Q RoPE and KV window write | 8.781 | 5.956 | −32.17% |

The production-wrapper retest measured 8.496 µs/layer for the Q RoPE
epilogue in the same rounds as the Q RoPE + KV variant. The combined
launch saved 2.860 µs/layer in the median paired comparison, about
0.114 ms across the model's 40 layers.
[Q RoPE samples](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/operator/decode-wq-b.json) · [Q + KV production-wrapper samples](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/q-kv/decode-wq-b-kv-production.json)

### End-to-End Serving

Each row compares eight complete requests per arm, with matching prompts
and cache hits. The Q RoPE epilogue uses the first four-wave mHC control
start. The Q + KV variant uses a restart of the same control recipe.

| Trial, control → candidate | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s |
|---|---:|---:|---:|---:|
| Q RoPE epilogue | 439.08 → 433.85 | 6.373 → 6.336 | 9.997 → 9.940 | 150.11 → 150.85 |
| **Q RoPE + KV window write** | **438.56 → 439.23** | **6.316 → 6.203 (−1.79%)** | **9.911 → 9.735 (−1.77%)** | **151.30 → 153.70 (+1.59%)** |

**Q RoPE epilogue.** All eight output hashes matched. Comparing the two
arm medians gives a 56 ms lower ETE. Pairing requests by prompt gives a
17 ms higher median ETE difference. The control restarts differed by
86 ms. In the 100K/24 traces, the longer GEMM outweighed the shorter
KV-only launch, adding 6.52–10.92 µs of projection and window-write
GPU work per token across the four ranks.
[Q RoPE matched requests](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/q-rope-serving-pair.json) · [Control repeat](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-next/control-repeat.json)

**Q RoPE + KV window write.** All eight pairs improved TPOT and ETE and
matched the SSE text hashes. The median per-request ETE reduction was
150 ms. P50 TTFT increased by 0.67 ms.
[Q + KV matched requests](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/q-kv-serving-pair.json)

The separate 100K/24 profiles show 40 → 0 standalone window kernels per
Decode graph replay on every rank. The projection, Q RoPE and window
write chain moved from 412.66–419.40 to 241.70–245.60 µs/token across
the four ranks. Decode graph spans moved from 6.562–6.567 to
6.394–6.399 ms.
[Q RoPE trace audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/decode-wq-b-four-rank-audit.json) · [Q + KV control trace audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/q-kv-control-four-rank-audit.json) · [Q + KV candidate trace audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/decode-wq-b-kv-four-rank-audit.json)

### Decode Serving Perfetto

These rank-0 100K/24 Decode views show the Q projection and window
kernel in M1 replay 13. The order of the CSA split stages identifies
the sample as layer 2. The candidate applies Q RoPE in `wq_b` and
uses the window kernel for BF16 KV updates.
[Capture manifest](https://raw.githubusercontent.com/TianHao65/ATOM/2a770f311cb4b1433236aee973d806efa76bf630/perfetto/attention-next/q-rope-serving/capture-manifest.json) · [SHA-256 checksums](https://raw.githubusercontent.com/TianHao65/ATOM/2a770f311cb4b1433236aee973d806efa76bf630/perfetto/attention-next/q-rope-serving/SHA256SUMS)

**Before · Q projection and shared Q/KV window kernel**

![Decode before · Q projection and shared Q/KV window kernel](https://raw.githubusercontent.com/TianHao65/ATOM/2a770f311cb4b1433236aee973d806efa76bf630/perfetto/attention-next/q-rope-serving/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F2a770f311cb4b1433236aee973d806efa76bf630%2Fperfetto%2Fattention-next%2Fq-rope-serving%2Ftraces%2Fbefore.rank0.trace.json.gz&visStart=5759947642511832&visEnd=5759947642601832&table=slice&ts=5759947642551832&dur=5799)

**After · Fused Q RoPE projection and KV-only window kernel**

![Decode after · Fused Q RoPE projection and KV-only window kernel](https://raw.githubusercontent.com/TianHao65/ATOM/2a770f311cb4b1433236aee973d806efa76bf630/perfetto/attention-next/q-rope-serving/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F2a770f311cb4b1433236aee973d806efa76bf630%2Fperfetto%2Fattention-next%2Fq-rope-serving%2Ftraces%2Fafter.rank0.trace.json.gz&visStart=5760320493880957&visEnd=5760320493970957&table=slice&ts=5760320493920957&dur=6119)

### Decode Q and KV Fusion Serving Perfetto

The rank-0 100K/24 traces show `wq_b` in M1 replay 13.
The order of the Decode CSA split stages identifies layer 2. The
control runs the projection and window kernel separately. The
candidate applies Q RoPE and writes the BF16 KV ring in the
projection launch.
[Capture manifest](https://raw.githubusercontent.com/TianHao65/ATOM/dd0a8458410a744682598400fadca9b828eac658/perfetto/attention-next/q-kv-serving/capture-manifest.json) · [SHA-256 checksums](https://raw.githubusercontent.com/TianHao65/ATOM/dd0a8458410a744682598400fadca9b828eac658/perfetto/attention-next/q-kv-serving/SHA256SUMS)

**Before · Q projection and window kernel**

![Decode before · Q projection and window kernel](https://raw.githubusercontent.com/TianHao65/ATOM/dd0a8458410a744682598400fadca9b828eac658/perfetto/attention-next/q-kv-serving/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fdd0a8458410a744682598400fadca9b828eac658%2Fperfetto%2Fattention-next%2Fq-kv-serving%2Ftraces%2Fbefore.rank0.trace.json.gz&visStart=5761274145479394&visEnd=5761274145569394&table=slice&ts=5761274145519394&dur=5599)

**After · Q projection with Q RoPE and KV window write**

![Decode after · Q projection with Q RoPE and KV window write](https://raw.githubusercontent.com/TianHao65/ATOM/dd0a8458410a744682598400fadca9b828eac658/perfetto/attention-next/q-kv-serving/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fdd0a8458410a744682598400fadca9b828eac658%2Fperfetto%2Fattention-next%2Fq-kv-serving%2Ftraces%2Fafter.rank0.trace.json.gz&visStart=5761645286688605&visEnd=5761645286778605&table=slice&ts=5761645286728605&dur=6279)

## Validation

Both operator variants reproduced the exact BF16 Q and KV pool bits for
40 layers at positions 0, 127, 128, 99,999 and 100,000. The combined
launch also checked the no-write property for dummy rows. The int32-slot
prototype used the production custom operator and verified its FakeTensor
output shape. All runtime samples qualified for PTL, with zero foreign GPU
contexts and owned containers released.
[Q RoPE PTL, dispatch and cleanup](https://github.com/TianHao65/ATOM/tree/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/operator/) · [Q + KV PTL, dispatch and cleanup](https://github.com/TianHao65/ATOM/tree/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/q-kv/)

The first serving start exposed a FlyDSL ABI overflow during graph capture.
The large BF16 pool's flattened extent exceeded signed 32-bit range. The
final wrapper passes a one-element view with the same base address into
FlyDSL and declares the full pool mutable at the PyTorch boundary. The
kernel rebases the addressed KV row with 64-bit arithmetic. The final ABI
test reproduced the initial encoder error on CPU, then verified four
correct GPU graph writes beyond the signed 32-bit element limit and passed
all 200 ordinary query and ring comparisons again.
[Rejected start](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/q-kv/rejected-serving-start.json) · [ABI encoding check](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/q-kv/large-pool/large-pool-abi.json) · [Large-offset GPU replay and PTL](https://github.com/TianHao65/ATOM/tree/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/wqb-rope/q-kv/large-pool/)

### GSM8K

Independent node 34 starts scored all 1,319 questions with 3-shot prompts,
C1, temperature 0 and a 256-token cap. The control and the combined
Q + KV candidate used GPUs 4–7. The Q RoPE epilogue used GPUs 0–3.
PTL was `Enabled / VECTOR,F8` throughout scoring.

| Arm | Strict match | Flexible extract |
|---|---:|---:|
| Four-wave mHC control | 1,225/1,319 (92.87%) | 1,224/1,319 (92.80%) |
| Q RoPE epilogue | 1,225/1,319 (92.87%) | 1,224/1,319 (92.80%) |
| Q RoPE + KV window write | 1,225/1,319 (92.87%) | 1,224/1,319 (92.80%) |

Both variants reproduced all 1,319 response texts. Each scoring server
recorded its fused operation on every rank during M1 Decode graph
capture. The scored C1 requests replay that single-token graph.
[Evaluation protocol](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-next/gsm8k/control/EVAL_PROTOCOL.json) · [Control scores, questions and PTL](https://github.com/TianHao65/ATOM/tree/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-next/gsm8k/control/) · [Q RoPE scores, questions and PTL](https://github.com/TianHao65/ATOM/tree/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-next/gsm8k/decode-q-rope/) · [Q + KV scores, questions and PTL](https://github.com/TianHao65/ATOM/tree/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-next/gsm8k/decode-q-kv/)

</details>
