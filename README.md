# DeepSeek-V4.1-Flash serving and operator performance

**Original ATOM (S0)** · Dec 1 · **Official main and latest build** · Dec 24, 2026

MI308X × 4 · TP4 · C1 · 100,000 input · 89,984 cached · 1,500 output · DSpark off · P50 latencies

| Metric | [S0](operators/fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json) | [main](serving/pr-main-20261224.md#stable-starts) | [Latest](serving/integrated-20261224.md) |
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

**Official main** · ROCm/ATOM [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522), measured Dec 24. Both starts passed the stability checks. The latest integration saved **3.315 s** per request vs. main and **4.241 s** vs. S0 at the median.

All runs used the same eight inputs. GPU sets, software versions, expert precision and warmup differed. S0 includes the slow first request (1.46 s TTFT). [Compare the three configurations](serving/README.md#original-atom-and-latest-build)

<details>
<summary>Same-day comparisons for the Dec 23 projections and Dec 24 integration</summary>

The Dec 23 build reached **197.66 tok/s (+56.04% vs. S0)**. The table below uses each day’s own control to isolate the additional changes.

| Serving metric | [Dec 23 · Projections](serving/README.md#december-23--ordered-input-and-fused-output) | [Dec 24 · Latest](serving/integrated-20261224.md) |
|---|---:|---:|
| Output (tok/s) | 187.91 → **197.66** (+5.19%) | 193.59 → **200.55** (+3.60%) |
| TTFT P50 (ms) | 394.97 → **395.67** (+0.18%) | 399.39 → **398.80** (−0.15%) |
| TPOT P50 (ms) | 5.051 → **4.788** (−5.19%) | 4.899 → **4.726** (−3.54%) |
| QPS (req/s) | 0.125273 → **0.131771** (+5.19%) | 0.129061 → **0.133703** (+3.60%) |
| E2E P50 (s) | 7.966 → **7.575** (−4.91%) | 7.743 → **7.486** (−3.32%) |

Each column shows the same-day baseline → optimized result. Dec 23 averages two starts per build on GPUs 0–3. Dec 24 uses the stable repeat on GPUs 2–5.

</details>

[December 24 integrated report](serving/integrated-20261224.md) · [PR comparison](serving/pr-main-20261224.md) · [PR validation](serving/pr-main-20261224.md#pr-head-switch-validation) · [Decode structure](operators/README.md) · [Evaluation guide](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/deepseek-v4.1-flash-1017-evaluation-guide.md) · [Dashboard JSON](https://raw.githubusercontent.com/TianHao65/ATOM/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/dashboard.json) · [Comparison CSV](https://raw.githubusercontent.com/TianHao65/ATOM/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/pr-comparisons.csv)

## December 24 · Integrated serving on MI308X

The latest result uses the stable repeat. Both optimized starts exceeded 200 tok/s. The earlier reference missed the TTFT stability limit.

The combined build adds Q/KV weight prefetch, packed attention mHC weights, prequantized MoE input and Indexer candidate reuse. The full GSM8K comparison scored **1,220/1,319 (92.49%)** on both filters and both arms, with identical text for every question. The earlier reference start exceeded the TTFT variation limit. [All starts, validation and profiles](serving/integrated-20261224.md)

## December 23, 2026 · DeepSeek-V4.1-Flash-1017

The ordered FP8 input projection and fused output projection saved **391 ms per request** in the matched Dec 23 comparison.

[FP4PTPC checkpoint](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/tree/97cc9b32c970864edce0f3fc186d3042b04e3a36) · TP4 · C1 · 100,000 input tokens · 89,984 cache hits · 1,500 generated tokens · Speculative decoding off · PTL `Enabled / VECTOR,F8`

ATOM [`9a33bc0`](https://github.com/TianHao65/ATOM/commit/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d) → [`274a5ee`](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74) with AITER [`49a234a`](https://github.com/TianHao65/aiter/commit/49a234a9e08ca58f2ec0362d59ada9224bc13f5c) on both sides. Both builds include the five-operation query and KV-window kernel. The table averages two independent starts per build, with eight timed requests per start. All 16 paired outputs matched.

[December 23 serving report](serving/README.md#december-23--ordered-input-and-fused-output) · [December 23 Excel](https://raw.githubusercontent.com/TianHao65/ATOM/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/integrated.xlsx) · [Per-start measurements](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/timings.csv) · [Requests](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/requests.csv) · [PTL receipts](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/ptl.jsonl.gz) · [All integrated reports](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/README.md)

### Decode optimizations

[Execution diagram](operators/README.md) · [Module timings](operators/README.md#module-timings) · [Layer 10](operators/README.md#layer-10) · [Implementation by module](operators/README.md#implementation-by-module) · [Prefill control](serving/README.md#prefill)

| Projection | Rank 0 GPU time per step across 40 layers | Change |
|---|---:|---:|
| [Ordered FP8 `wqkv_a`](operators/input-projection/wqkv-a-mi308x.md) | 314.603 → 250.123 µs | −20.50% |
| [Fuse `wo_a` reduction, FP8 quantization and `wo_b`](operators/output-projection/wo-ab-mi308x.md) | 641.048 → 481.120 µs | −24.95% |

The separate 100K profile recorded **731 → 691 kernels per forward step** on each rank. Each layer retains the packed `wo_a` GEMV and drops one launch after it. [Input Perfetto](operators/input-projection/wqkv-a-mi308x.md#perfetto) · [Output Perfetto](operators/output-projection/wo-ab-mi308x.md#perfetto) · [Four-rank kernel measurements](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/kernels.json)

![December 23 decode structure on MI308X with one fewer output launch per layer](serving/decode-20261223.png)

### Validation

| GSM8K | Strict match | Flexible extract |
|---|---:|---:|
| Reference | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |
| Optimized | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |

All 1,319 generations matched with 3-shot prompts, C1, greedy decoding at temperature 0 and a 256-token cap. Both optimized projections ran in all 40 layers on all four ranks during a separate replay of the first GSM8K question.

[Protocol](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-protocol.json) · [Scores](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k.json) · [Per-question results](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-per-question.csv.gz) · [GSM8K PTL receipts](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-ptl.jsonl.gz)

## December 24 · Individual ATOM PRs against main

Each PR ran separately on four MI308X GPUs with TP4, C1 and online PTPC FP8 experts. The integrated builds use mixed A8W4 experts. Each request used 100,000 input tokens, 89,984 cache hits and 1,500 output tokens.

| ATOM build | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) |
|---|---:|---:|---:|---:|
| Main [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522) | 138.70 | 581.52 | 6.817 | 10.802 |
| [#4384](https://github.com/ROCm/ATOM/pull/4384) · Prefill Indexer TP4 · [`3b48a999`](https://github.com/ROCm/ATOM/commit/3b48a999102788e833e2e8e28fcb46e4690ed554) | 139.51 (+0.58%) | **536.53 (−7.74%)** | 6.811 (−0.08%) | 10.746 (−0.52%) |
| [#4385](https://github.com/ROCm/ATOM/pull/4385) · Decode `wo_a` + FP8 · [`2f8f2280`](https://github.com/ROCm/ATOM/commit/2f8f2280896c20d3b7dac6dde328ac0ecc00eab2) | **142.91 (+3.03%)** | 581.39 (−0.02%) | 6.608 (−3.06%) | 10.489 (−2.90%) |
| [#4386](https://github.com/ROCm/ATOM/pull/4386) · Decode Q/KV fusion · [`8976ab95`](https://github.com/ROCm/ATOM/commit/8976ab954196d64463109ceda2878f614bf7fcc3) | 139.42 (+0.52%) | 582.13 (+0.11%) | 6.775 (−0.62%) | 10.739 (−0.58%) |

The table compares one stable start per PR with the mean of two main starts. Four additional PR starts missed the stability limits. Including those starts lowered the pooled throughput of each PR below main. The main-versus-PR pairs await matched GSM8K. A separate full GSM8K comparison toggled each operator on its PR head. The four-start #4385 retest on `6d38a453` had one qualifying enabled start and zero qualifying disabled starts, leaving a stable throughput gain unverified.

[All nine starts and selection criteria](serving/pr-main-20261224.md#all-starts) · [Excel](evidence/pr-main-20261224/pr-comparison.xlsx) · [PR head GSM8K and coverage](serving/pr-main-20261224.md#pr-head-switch-validation) · [#4385 serving retest](serving/pr-main-20261224.md#4385-serving-retest)

## Serving history

| Measurement | Output tokens/s | TPOT P50 (ms/token) | E2E P50 (s) |
|---|---:|---:|---:|
| [Dec 24 · Combined build, matched repeat](serving/integrated-20261224.md) | **200.55** | **4.726** | **7.486** |
| [Dec 23 · Ordered input and fused output](serving/README.md#december-23--ordered-input-and-fused-output) | 197.66 | 4.788 | 7.575 |
| [Dec 18 · Five-operation query and window](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261218/README.md) | 163.56 | 5.841 | 9.153 |
| [Dec 14 · Three-operation query and window](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261214/README.md) | 161.62 | 5.875 | 9.205 |
| [Dec 4 · S8](serving/attention-projections-tp4-100k.md) | 153.56 | 6.223 | 9.763 |

The builds and aggregation methods changed between dates. Each improvement uses the reference from its own comparison.

## Historical results and operator reports

**MI308X measurements on this page used PTL `Enabled / VECTOR,F8`.**

[S0–S8 serving results](#attention-follow-up-100k-serving) · [Operator reports](#operator-reports) · [AFDEAPAC vs S8 operator comparison](serving/tp4-serving-operator-comparison.md) · [TP4 serving report](serving/tp4-100k.md) · [MI325X 304 CU porting assessment (untested)](serving/attention-mi325x-304cu.md) · [Report standard](REPORT_STANDARD.md)

## Attention follow-up 100K serving

**S8, the final stage in the December 1–4 series,** reached **435.54 ms P50 TTFT**, **6.223 ms/token P50 TPOT**, **9.763 s P50 ETE** and **153.56 output tok/s**. Against S6 in the December 4 comparison, the two projection changes reduced TTFT by 5.11%, TPOT by 5.04% and ETE by 5.06%. Throughput covers all eight requests. The S6 run had a 2.24 s streaming gap. [S6–S8 serving results and Perfetto](serving/attention-projections-tp4-100k.md)

**Workload.** DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, TP4 C1, DSpark off, BF16 KV and FP8 index cache. Each configuration timed eight profiler-off requests with 100,000 input tokens, 89,984 cached input tokens and 1,500 generated tokens per request.

**Stage comparisons.** Each row adds one operation to the preceding configuration. S0–S5 were measured on node 52, GPUs 0–3, across December 1–3. S2 and S4 had separate server starts. S6–S8 were measured together on node 34, GPUs 0–3, on December 4. Use the matched comparisons in the linked reports to attribute a change to an operator.

| Stage | Module and added operation | Operator report | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s | GSM8K exact match (strict / flex) |
|---|---|---|---:|---:|---:|---:|---:|
| S0 | Original ATOM | — | 613.67 | 7.411 | 11.727 | 126.67 | 91.96% / 91.89% |
| S1 | MoE · Fused A8W4 routed expert compute and TP reduction | [Fused A8W4 MoE](operators/fused-moe/fused-a8w4-moe-tp4.md#end-to-end-serving) | 594.47 | 6.937 | 10.988 | 134.85 | 92.80% / 92.72% |
| S2 | Indexer · Decode Wave-Ballot Top-k | [Decode Top-k](operators/indexer-topk/indexer-topk-tp4.md#cumulative-tp4-serving-steps) | 588.77 | 6.838 | 10.836 | 137.20 | 92.80% / 92.72% |
| S3 | CSA · HIP sparse attention and inverse RoPE | [HIP CSA and inverse RoPE](operators/sparse-attention/csa-hip-tp4.md#what) | 502.92 | 6.557 | 10.363 | 143.56 | 92.72% / 92.65% |
| S4 | Indexer · Prefill TP4 query-row partitioning | [Prefill Indexer](operators/indexer-topk/indexer-topk-tp4.md#cumulative-tp4-serving-steps) | 464.07 | 6.737 | 10.589 | 141.71 | 92.72% / 92.65% |
| S5 | Attention output projection · Decode grouped GEMV with fused FP8 quantization | [Output projection and FP8 quantization](operators/output-projection/woa-m1-tp4.md#serving-profile) | 457.63 | 6.303 | 9.908 | 151.28 | 93.86% / 93.78% |
| S6 | CSA · Prefill contiguous sliding-window KV addressing | [Prefill CSA](operators/sparse-attention/csa-hip-tp4.md#prefill-csa-tp4-serving) | 458.98 | 6.553 | 10.284 | 139.48 | 92.34% / 92.27% |
| S7 | Attention input projection · Decode mHC/RMSNorm with fused FP8 quantization | [Decode Q/KV input projection](operators/input-projection/qkv-input-tp4.md#serving-impact) | 456.90 | 6.236 | 9.804 | 152.86 | 92.34% / 92.27% |
| S8 | Attention output projection · Prefill BF16 grouped BMM | [Prefill output projection](operators/output-projection/woa-m1-tp4.md#serving-impact) | 435.54 | 6.223 | 9.763 | 153.56 | 92.34% / 92.27% |

**GSM8K.** Each stage used all 1,319 test questions, 3-shot prompts, C1, temperature 0 and a 256-token generation cap. S8 scored 1,218/1,319 strict and 1,217/1,319 flexible. The short prompts used the original Prefill Indexer and `wo_a` paths. The operator reports include numerical checks on the long shapes. S1 and S6 use single-server repeats. The audit identifies earlier short-output runs and the initial S3 run excluded for PTL. [Stage scores, coverage and PTL receipts](evidence/gsm8k/stage-accuracy.json)

## Operator reports

[December 23 module breakdown](operators/README.md) · [Ordered input projection](operators/input-projection/wqkv-a-mi308x.md) · [Fused output projection](operators/output-projection/wo-ab-mi308x.md)

The studies below retain their original baselines, measurements and traces.

### Attention

| Report | Verified operator result |
|---|---|
| [S2 / S4 · FP8 Indexer scoring and Top-k selection](operators/indexer-topk/indexer-topk-tp4.md) | Rank-0 100K/24 profiles. Eight Decode K512 selectors took 367.59 → 245.23 µs/replay with online FP8 PTPC on `08c8657` (a foreign queue overlapped the candidate profile on GPU 2). In a separate FP4PTPC run, six Prefill chains took 60.78 → 16.90 ms including the ID all-gather. |
| [S3 / S6 · Compressed sparse attention (CSA)](operators/sparse-attention/csa-hip-tp4.md) | HIP attention with inverse RoPE took 793.32 → 644.49 µs per layer-weighted C1 Decode step in the isolated test. Contiguous sliding-window KV addressing reduced the isolated 60-call Prefill latency by 1.69–1.77% across two seeds. |
| [S5 · Decode output projection and FP8 quantization](operators/output-projection/woa-m1-tp4.md) | `wo_a` and quantization across 40 layers took 0.661 → 0.461 ms per M1 replay (rank-0 P50). |
| [S7 · Decode Q/KV input projection and FP8 quantization](operators/input-projection/qkv-input-tp4.md) | The M1 input projection chain from mHC through `wqkv_a` took 29.035 → 26.894 µs/layer with the single-wave reducer in the isolated test. |
| [S8 · Prefill BF16 grouped output projection](operators/output-projection/woa-m1-tp4.md#prefill-bf16-grouped-output-projection) | Isolated `wo_a` plus quantization took 1,575.694 → 735.446 µs/call at 8,192 rows and 400.081 → 197.635 µs/call at 2,048 rows. |

[Decode FP8 Query Projection with Q RoPE and KV Window Write](operators/input-projection/wqb-rope-tp4.md) · [TP4 Attention Output Projection All-Reduce](operators/output-projection/wo-b-tp4.md)

### Mixture of Experts

| Report | Verified operator result |
|---|---|
| [S1 · Fused MoE with A8W4 routed experts](operators/fused-moe/fused-a8w4-moe-tp4.md) | One Decode row took 32.99 → 24.94 µs from routed inputs through TP reduction. The checkpoint-layer probe used TP4, H=5,120, local I=576, E385 and K7. |
