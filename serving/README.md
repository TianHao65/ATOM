# DeepSeek-V4.1-Flash-1017 serving on MI308X

**200.55 output tok/s** on four MI308X GPUs. The integrated build delivers **44.59% more throughput than official main** and **58.33% more than the original ATOM build (S0)**.

MI308X × 4 · TP4 · C1 · 100,000 input · 89,984 cached · 1,500 output · DSpark off · P50 latencies

| Metric | [S0](../operators/fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json) | [main](pr-main-20261224.md#stable-starts) | [Latest](integrated-20261224.md) |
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

S0 is the unoptimized build. Official main is ROCm/ATOM [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522). Latest is the tested integration of `ca1512a` (ATOM) and `620b037` (AITER). All builds used the same eight inputs. GPU sets, software versions, expert formats and warmups differed. S0 retains the slow first request (1.46 s TTFT). [Compare the three configurations](#original-atom-and-latest-build)

[Report home](../README.md) · [Combined serving report](integrated-20261224.md) · [Decode operators](../operators/README.md) · [Evaluation guide](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/deepseek-v4.1-flash-1017-evaluation-guide.md) · [Earlier measurements](#earlier-measurements)

## Original ATOM and latest build

The integrated build reached **200.55 tok/s**. That is **44.59% above official main at `918343dc`** and **58.33% above the original S0 build**. These figures compare complete serving configurations. Use the matched tests below to isolate each set of changes.

| Serving configuration | S0 | Official main | Latest |
|---|---|---|---|
| ATOM | `5f6bdb75` | [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522) | `ca1512a` |
| AITER | `ad0d5e20` | [`130008b1`](https://github.com/ROCm/aiter/commit/130008b1c226477b97acdcf0a54c7e162444ceb5) | `620b037` |
| Routed experts | Online PTPC FP8 | Online PTPC FP8 | MXFP4 with FP8 activations |
| MI308X on node 52 | GPUs 0–3 | GPUs 4–7 | GPUs 2–5 |
| Warmup after smoke check | Prefix prime | Prefix prime and full 100K/1.5K request | Prefix prime and full 100K/1.5K request |
| Timed starts | One | Two | One stable repeat (`all-r2`) |

All three builds used checkpoint `97cc9b32`, TP4, C1, DSpark off, BF16 KV and an FP8 Indexer cache. PTL readbacks showed `Enabled / VECTOR,F8`. The same eight input hashes matched in order on every start. Each request had 100,000 input tokens, 89,984 cache hits and 1,500 output tokens.

**Official main** ran without the PR switches or integration patches. The two starts, `updated-one` and `updated-two`, reached 138.44 and 138.97 tok/s. The main column averages their per-start median latencies and full-window rates with equal weight. For each start, QPS is eight requests divided by the elapsed time, including TTFT. The output rate is QPS × 1,500. Changes use unrounded values.

[Official main report](pr-main-20261224.md#stable-starts) · [Source and settings](../evidence/pr-main-20261224/summary.json) · [Runs](../evidence/pr-main-20261224/runs.csv) · [Requests](../evidence/pr-main-20261224/requests.csv) · [PTL samples](../evidence/pr-main-20261224/ptl.csv)

The first S0 request took 1,464.13 ms to return its first token. Its inclusion brings the TTFT coefficient of variation to 39.12%, above the later 5% stability limit. The table retains that request to preserve the original measurement.

[Original S0 timings and PTL](../operators/fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json) · [S0–S8 progression](../README.md#attention-follow-up-100k-serving) · [Latest eight requests](../evidence/integrated-20261224/requests.csv) · [Latest measurements](../evidence/integrated-20261224/performance.json) · [Latest PTL](../evidence/integrated-20261224/serving-ptl.jsonl.gz)

### Validation across builds

The S0 and combined evaluations used all 1,319 GSM8K questions with the same prompt hashes, 3-shot prompts, greedy decoding at temperature 0, C1 and a 256-token cap. The scores come from separate evaluations of the two stacks. Full GSM8K scores for the official main snapshot are pending.

| Build | Strict match | Flexible extract |
|---|---:|---:|
| Original ATOM (S0) | 1,213/1,319 (91.96%) | 1,212/1,319 (91.89%) |
| Official main (`918343dc`) | Pending | Pending |
| Latest integration | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |

- S0 · [Protocol, scores and dispatch](../evidence/gsm8k/stage-accuracy.json) · [Per-question results](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/validation/gsm8k-per-question.csv.gz) · [PTL](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/validation/gsm8k-ptl.csv.gz)
- Latest · [Protocol](../evidence/integrated-20261224/gsm8k/combined/protocol.json) · [Scores](../evidence/integrated-20261224/gsm8k/combined/scores.json) · [Per-question results](../evidence/integrated-20261224/gsm8k/combined/per-question.csv.gz) · [PTL](../evidence/integrated-20261224/gsm8k/combined/ptl.jsonl.gz) · [100K and GSM8K dispatch](../evidence/integrated-20261224/profiles/combined-dispatch.json)

The separate GSM8K replay covered the 40-layer decode path and layer 20 Indexer candidate reuse on every rank. [Full replay counts and numerical checks](integrated-20261224.md)

## Matched serving results

| Comparison | Baseline → optimized | What it measures |
|---|---:|---|
| [Mixed experts and fused TP reduction](../operators/fused-moe/fused-a8w4-moe-tp4.md#end-to-end-serving) | 126.67 → **134.85 tok/s** (+6.46%) | S0 → S1 keeps routed weights in MXFP4 and combines the Down projection with TP reduction |
| [Three to five Q/KV operations](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261218/README.md) | 158.77 → **163.56 tok/s** (+3.02%) | Fold Q/KV RMSNorm and FP8 query quantization into the kernel that projects Q, applies RoPE and writes KV |
| [Input and output projections](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/README.md) | 187.91 → **197.66 tok/s** (+5.19%) | Dedicated `wqkv_a` and fused `wo_b` with the five-operation Q/KV kernel present in both builds |
| [Q/KV prefetch only](../serving/integrated-20261224.md#benchmarking-and-profiling) | 193.59 → **194.96 tok/s** (+0.71%) | Start the weight reads inside the existing fused kernel |
| [Prefetch, packed mHC, FP8 reuse and K512](../serving/integrated-20261224.md) | 193.59 → **200.55 tok/s** (+3.60%) | Reuse packed attention weights, the GateUp input and Indexer candidates alongside Q/KV prefetch |

Read each row against its own control. Other changes between builds include sparse attention, the Indexer, Engram and routing. The projection build is the control for the last two rows. It measured 197.66 tok/s on GPUs 0–3 and 193.59 tok/s on GPUs 2–5. The combined gain includes prefetch. The percentages do not add up to the full-stack gain.

<details>
<summary>Matched serving comparisons for the projections and the combined build</summary>

| Serving metric | [Projection pair](#december-23--ordered-input-and-fused-output) | [Combined build](integrated-20261224.md) |
|---|---:|---:|
| Output (tok/s) | 187.91 → **197.66** (+5.19%) | 193.59 → **200.55** (+3.60%) |
| TTFT P50 (ms) | 394.97 → **395.67** (+0.18%) | 399.39 → **398.80** (−0.15%) |
| TPOT P50 (ms) | 5.051 → **4.788** (−5.19%) | 4.899 → **4.726** (−3.54%) |
| QPS (req/s) | 0.125273 → **0.131771** (+5.19%) | 0.129061 → **0.133703** (+3.60%) |
| E2E P50 (s) | 7.966 → **7.575** (−4.91%) | 7.743 → **7.486** (−3.32%) |

Each column uses its own baseline. The projection comparison averaged two starts per build on GPUs 0–3. The combined comparison used the stable repeat on GPUs 2–5. Its first reference start exceeded the 5% TTFT variation limit. The projection build reached **197.66 tok/s**, up **56.04%** from S0 across the two stacks.

</details>

<a name="december-24--combined-build"></a>

## Combined build

The matched repeat reached **193.59 → 200.55 output tokens/s (+3.60%)** and **7.743 → 7.486 s E2E P50** at TP4, C1, 100K input and 1.5K output with DSpark off. The four MI308X GPUs reported PTL `Enabled / VECTOR,F8`. Both combined starts exceeded 200 tokens/s. The combined report includes the early reference start with high TTFT variation and the full GSM8K comparison, with 1,220/1,319 on both filters for both arms. [Integrated report](integrated-20261224.md)

**Standalone PRs.** The stable main comparisons show 7.74% lower TTFT for #4384, 3.06% lower TPOT for #4385 and 0.52% higher throughput for #4386. In the switch test on #4385 `6d38a453`, one enabled start and zero disabled starts passed stability checks. [Main comparison](pr-main-20261224.md) · [PR head GSM8K and coverage](pr-main-20261224.md#pr-head-switch-validation) · [#4385 retest on `6d38a453`](pr-main-20261224.md#4385-serving-retest) · [#4385 retest on `e00fbfd3`](https://github.com/TianHao65/ATOM/blob/ac0835220f6f4dd646bb339f8ec7293a3c7c963a/4385/review-e00fbfd3/README.md)

<a name="december-23--ordered-input-and-fused-output"></a>

## Ordered input and fused output

### What

The projection build served **197.66 output tokens/s** at 100K input and 1.5K output. The [ordered input projection](../operators/input-projection/wqkv-a-mi308x.md) and [fused output projection](../operators/output-projection/wo-ab-mi308x.md) together saved **391 ms per request**. Both builds already used the five-operation query and KV-window kernel.

### Data

[DeepSeek-V4.1-Flash-1017-FP4PTPC](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/tree/97cc9b32c970864edce0f3fc186d3042b04e3a36) · MI308X × 4 · PTL `Enabled / VECTOR,F8` · TP4 · C1 · BF16 KV · FP8 index cache · Mixed A8W4 experts · Speculative decoding off

ATOM [`9a33bc0`](https://github.com/TianHao65/ATOM/commit/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d) → [`274a5ee`](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74) with AITER [`49a234a`](https://github.com/TianHao65/aiter/commit/49a234a9e08ca58f2ec0362d59ada9224bc13f5c) on both sides. [Code changes](https://github.com/TianHao65/ATOM/compare/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d...274a5eeda8852b99bf8d7a258a99e1ae4461cc74) · [Launch settings](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/performance.json)

[ATOM](https://github.com/TianHao65/ATOM/tree/dsv41-flash-mi308x-opt) and [AITER](https://github.com/TianHao65/aiter/tree/dsv41-flash-mi308x-opt) use the same branch name `dsv41-flash-mi308x-opt`. The [launcher](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/server_tp4.sh) loads the pinned provider files over the image's AITER `e62e1a7e` and rebuilds Top-6 routing. Both builds use ROCm 7.2.4 and FlyDSL 0.5.5.

### Benchmarking and Profiling

On node 52, GPUs 0–3, each start ran a smoke test, a prefix prime, one warmup and eight timed requests with profiling off. Every request had 100,000 input tokens, 89,984 cache hits and 1,500 output tokens. The projection comparison averages the two start medians for each latency and the two full-window rates for throughput. All 16 paired generations matched.

| Start in run order | Output tokens/s | TTFT (ms) | TPOT (ms/token) | E2E (s) |
|---|---:|---:|---:|---:|
| Reference 1 | 185.83 | 395.63 | 5.117 | 8.065 |
| Optimized 1 | 197.39 | 396.00 | 4.789 | 7.573 |
| Optimized 2 | 197.92 | 395.33 | 4.788 | 7.576 |
| Reference 2 | 189.99 | 394.31 | 4.985 | 7.867 |

One earlier reference start exceeded the 5% latency CV threshold. An early two-dimensional input guard also caused a fallback. Both are documented separately. The other four GPUs were active during timing. The selected devices had no external contexts during the matched runs.

[Excel](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/integrated.xlsx) · [Start summaries](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/timings.csv) · [All 32 requests](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/requests.csv) · [PTL receipts](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/ptl.jsonl.gz) · [Excluded starts](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/excluded.json)

#### Decode

In a separate 100K/24 profile on GPUs 4–7 each rank captured 23 decode steps. Forward kernel count fell from **731 to 691 per rank per step**. The rank 0 median forward span fell from 4,995.861 to 4,765.062 µs. The four rank medians ranged from 4,990–4,996 to 4,760–4,765 µs.

| Rank 0, summed over 40 layers per step | Reference | Optimized | GPU time saved |
|---|---:|---:|---:|
| [Input projection and Perfetto](../operators/input-projection/wqkv-a-mi308x.md#perfetto) | 314.603 µs | 250.123 µs | 64.480 µs |
| [Output projections and Perfetto](../operators/output-projection/wo-ab-mi308x.md#perfetto) | 641.048 µs | 481.120 µs | 159.928 µs |

[Execution order and module timings](../operators/README.md) · [Four-rank kernel index](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/kernels.json) · [Per-layer CSV](../evidence/integrated-20261223/layers.csv)

#### Prefill

The service reports 89,984 cached tokens. ATOM [replays one 128-token block](https://github.com/TianHao65/ATOM/blob/274a5eeda8852b99bf8d7a258a99e1ae4461cc74/atom/model_engine/block_manager.py#L2228-L2243) to rebuild state, so the forward pass schedules 10,144 rows. The first chunk has 8,192 rows. The last 1,952 run at a [padded height](https://github.com/TianHao65/ATOM/blob/274a5eeda8852b99bf8d7a258a99e1ae4461cc74/atom/model_engine/run_labels.py#L60-L74) of 2,048. Neither single-row projection ran during prefill.

The following control shows the input GEMM preceding the 11th captured Q/KV RMSNorm in the first chunk on rank 0. It took 330.121 µs and 331.401 µs in these two individual calls. The serving comparison above measures TTFT.

![Prefill before on rank 0](../perfetto/integrated-20261223/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F4d45d9bd333a6c8853c33dbb3f4982346e6f1ea7%2Fperfetto%2Fintegrated-20261223%2Frank0-before.trace.json.gz&visStart=7148326155155259&visEnd=7148326156955259&table=slice&ts=7148326155890199&dur=330121)

![Prefill after on rank 0](../perfetto/integrated-20261223/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F4d45d9bd333a6c8853c33dbb3f4982346e6f1ea7%2Fperfetto%2Fintegrated-20261223%2Frank0-after.trace.json.gz&visStart=7149355328814710&visEnd=7149355330614710&table=slice&ts=7149355329549010&dur=331401)

[Capture manifest and SHA-256 hashes](../perfetto/integrated-20261223/capture-manifest.json) · [Reference trace](../perfetto/integrated-20261223/rank0-before.trace.json.gz) · [Optimized trace](../perfetto/integrated-20261223/rank0-after.trace.json.gz)

### Validation

| GSM8K test split | Strict match | Flexible extract |
|---|---:|---:|
| Reference `9a33bc0` | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |
| Optimized `274a5ee` | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |

Both builds produced identical text on all 1,319 questions under the same 3-shot prompts, greedy decoding at temperature 0, C1 and a 256-token cap. PTL remained `Enabled / VECTOR,F8` throughout both scored runs. In a separate replay of question 0, all four ranks ran both new projections in every layer for each of 58 decode steps.

[Protocol](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-protocol.json) · [Scores](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k.json) · [Per-question results](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-per-question.csv.gz) · [GSM8K PTL receipts](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-ptl.jsonl.gz) · [Dispatch by rank](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/kernels.json)

<a name="earlier-measurements"></a>

## Related builds

| Study | Output tokens/s | TTFT (ms) | TPOT (ms/token) | E2E (s) |
|---|---:|---:|---:|---:|
| [Five-operation Q/KV](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261218/README.md) | 163.56 | 398.04 | 5.841 | 9.153 |
| [Three-operation Q/KV](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261214/README.md) | 161.62 | 399.53 | 5.875 | 9.205 |
| [S8](attention-projections-tp4-100k.md) | 153.56 | 435.54 | 6.223 | 9.763 |

Each report documents its own stack and aggregation. Only the projection pair isolates the two projection changes together.

[S0–S8 progression](../README.md#attention-follow-up-100k-serving) · [S3 vs S5](tp4-100k.md) · [AFDEAPAC vs S8](tp4-serving-operator-comparison.md) · [MI325X porting assessment, untested](attention-mi325x-304cu.md)
