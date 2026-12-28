# DeepSeek-V4.1-Flash serving and operator performance

**200.55 output tok/s** on four MI308X GPUs. The integrated build delivers **44.59% more throughput than official main** and **58.33% more than the original ATOM build (S0)**.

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

S0 is the unoptimized build. Official main is ROCm/ATOM [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522). Latest is the tested integration of `ca1512a` (ATOM) and `620b037` (AITER). All builds used the same eight inputs. GPU sets, software versions, expert formats and warmups differed. S0 retains the slow first request (1.46 s TTFT). [Compare the three configurations](serving/README.md#original-atom-and-latest-build)

[Combined build](serving/integrated-20261224.md) · [PR comparison](serving/pr-main-20261224.md) · [PR validation](serving/pr-main-20261224.md#pr-head-switch-validation) · [Operator walkthrough](operators/README.md) · [Evaluation guide](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/deepseek-v4.1-flash-1017-evaluation-guide.md) · [Dashboard JSON](https://raw.githubusercontent.com/TianHao65/ATOM/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/dashboard.json) · [Comparison CSV](https://raw.githubusercontent.com/TianHao65/ATOM/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/pr-comparisons.csv)

## How the model gets faster

The [S0–S8 study](./README.md#attention-follow-up-100k-serving) started with online FP8 experts. Mixed experts and a fused TP reduction reduced expert computation and communication. Sharded Indexer scoring, sparse attention and grouped projections then reduced the cost of processing the prompt and generating each token. **S8 reached 153.56 tok/s.**

The integrated path takes those changes further. It combines five query and KV operations, specializes the two single-row projections, then reuses data inside attention, the Indexer and the experts. The tables below separate GPU measurements from end-to-end serving results.

| Part of the request | Bottleneck | Optimization |
|---|---|---|
| [Prefill](operators/README.md#prefill) | Repeated Indexer scoring and KV address work | Distribute the query rows across four GPUs. Use contiguous KV windows and grouped output projections for long prompt chunks. |
| [Attention input](operators/input-projection/wqkv-a-mi308x.md) | General GEMM on one decode row | Pack mHC weights and use an ordered FP8 input projection. |
| [Query and cache](operators/README.md#query-and-kv-window) | Separate normalization, projection, rotation and cache writes | Fuse the five operations and start loading `wq_b` weights before the peak reduction. |
| [Sparse attention](operators/README.md#indexer-and-sparse-attention) | Repeated selection and reduction work | Reuse candidate blocks for K512 and combine sparse attention splits with inverse RoPE. |
| [Attention output](operators/output-projection/wo-ab-mi308x.md) | A separate kernel reduces `wo_a` partials and quantizes them | Do both inside `wo_b`. The TP reduction still follows. |
| [Experts](operators/README.md#routing-and-experts) | GateUp quantizes a row that FFN mHC can already produce | Share the FP8 row and combine Down with the TP reduction. |

[Execution order](operators/README.md) · [Module timings](operators/README.md#module-timings) · [Layer 10](operators/README.md#layer-10) · [Implementation by module](operators/README.md#implementation-by-module) · [Prefill control](serving/README.md#prefill)

<a name="december-24--integrated-serving-on-mi308x"></a>

## Which changes account for the gain?

| Comparison | Baseline → optimized | What it measures |
|---|---:|---|
| [Mixed experts and fused TP reduction](./operators/fused-moe/fused-a8w4-moe-tp4.md#end-to-end-serving) | 126.67 → **134.85 tok/s** (+6.46%) | S0 → S1 keeps routed weights in MXFP4 and combines the Down projection with TP reduction |
| [Three to five Q/KV operations](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261218/README.md) | 158.77 → **163.56 tok/s** (+3.02%) | Fold Q/KV RMSNorm and FP8 query quantization into the kernel that projects Q, applies RoPE and writes KV |
| [Input and output projections](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/README.md) | 187.91 → **197.66 tok/s** (+5.19%) | Dedicated `wqkv_a` and fused `wo_b` with the five-operation Q/KV kernel present in both builds |
| [Q/KV prefetch only](./serving/integrated-20261224.md#benchmarking-and-profiling) | 193.59 → **194.96 tok/s** (+0.71%) | Start the weight reads inside the existing fused kernel |
| [Prefetch, packed mHC, FP8 reuse and K512](./serving/integrated-20261224.md) | 193.59 → **200.55 tok/s** (+3.60%) | Reuse packed attention weights, the GateUp input and Indexer candidates alongside Q/KV prefetch |

Read each row against its own control. Other changes between builds include sparse attention, the Indexer, Engram and routing. The projection build is the control for the last two rows. It measured 197.66 tok/s on GPUs 0–3 and 193.59 tok/s on GPUs 2–5. The combined gain includes prefetch. The percentages do not add up to the full-stack gain.

The first combined start reached 202.58 tok/s. Its paired reference exceeded the TTFT variation limit. The headline uses the [complete stable repeat](serving/integrated-20261224.md#benchmarking-and-profiling).

The [projection profile](operators/README.md#projection-changes) went from 731 to 691 launches per step. The [combined profile](operators/README.md#combined-build) went from 691 to 690. The second comparison shows why launch counts alone miss the benefit of weight prefetch and data reuse.

<details>
<summary>Matched serving comparisons for the projections and the combined build</summary>

| Serving metric | [Projection pair](serving/README.md#december-23--ordered-input-and-fused-output) | [Combined build](serving/integrated-20261224.md) |
|---|---:|---:|
| Output (tok/s) | 187.91 → **197.66** (+5.19%) | 193.59 → **200.55** (+3.60%) |
| TTFT P50 (ms) | 394.97 → **395.67** (+0.18%) | 399.39 → **398.80** (−0.15%) |
| TPOT P50 (ms) | 5.051 → **4.788** (−5.19%) | 4.899 → **4.726** (−3.54%) |
| QPS (req/s) | 0.125273 → **0.131771** (+5.19%) | 0.129061 → **0.133703** (+3.60%) |
| E2E P50 (s) | 7.966 → **7.575** (−4.91%) | 7.743 → **7.486** (−3.32%) |

Each column uses its own baseline. The projection comparison averaged two starts per build on GPUs 0–3. The combined comparison used the stable repeat on GPUs 2–5. Its first reference start exceeded the 5% TTFT variation limit. The projection build reached **197.66 tok/s**, up **56.04%** from S0 across the two stacks.

</details>

## Validation

Both the projection build and the combined build scored **1,220/1,319 (92.49%)** under strict match and flexible extraction. All 1,319 generations matched between those two builds. The full evaluation used 3-shot prompts, greedy decoding, C1 and a 256-token cap. A separate replay confirmed the optimized decode path on every rank.

[Scores and coverage](serving/integrated-20261224.md#validation) · [Protocol](evidence/integrated-20261224/gsm8k/combined/protocol.json) · [Per-question scores](evidence/integrated-20261224/gsm8k/combined/per-question.csv.gz) · [PTL readings](evidence/integrated-20261224/gsm8k/combined/ptl.jsonl.gz) · [S0 and main status](serving/README.md#validation-across-builds)

<a name="december-24--individual-atom-prs-against-main"></a>

<details>
<summary>Standalone PRs against official main</summary>

Each PR ran separately on four MI308X GPUs with TP4, C1 and online PTPC FP8 experts. The integrated builds use mixed A8W4 experts. Each request used 100,000 input tokens, 89,984 cache hits and 1,500 output tokens.

| ATOM build | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) |
|---|---:|---:|---:|---:|
| Main [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522) | 138.70 | 581.52 | 6.817 | 10.802 |
| [#4384](https://github.com/ROCm/ATOM/pull/4384) · Prefill Indexer TP4 · [`3b48a999`](https://github.com/ROCm/ATOM/commit/3b48a999102788e833e2e8e28fcb46e4690ed554) | 139.51 (+0.58%) | **536.53 (−7.74%)** | 6.811 (−0.08%) | 10.746 (−0.52%) |
| [#4385](https://github.com/ROCm/ATOM/pull/4385) · Decode `wo_a` + FP8 · [`2f8f2280`](https://github.com/ROCm/ATOM/commit/2f8f2280896c20d3b7dac6dde328ac0ecc00eab2) | **142.91 (+3.03%)** | 581.39 (−0.02%) | 6.608 (−3.06%) | 10.489 (−2.90%) |
| [#4386](https://github.com/ROCm/ATOM/pull/4386) · Decode Q/KV fusion · [`8976ab95`](https://github.com/ROCm/ATOM/commit/8976ab954196d64463109ceda2878f614bf7fcc3) | 139.42 (+0.52%) | 582.13 (+0.11%) | 6.775 (−0.62%) | 10.739 (−0.58%) |

The table compares one stable start per PR with the mean of two main starts. Four additional PR starts missed the stability limits. Including those starts lowered the pooled throughput of each PR below main. The main-versus-PR pairs await matched GSM8K. A separate full GSM8K comparison toggled each operator on its PR head. The four-start #4385 retest on `6d38a453` had one qualifying enabled start and zero qualifying disabled starts, leaving a stable throughput gain unverified.

[All nine starts and selection criteria](serving/pr-main-20261224.md#all-starts) · [Excel](evidence/pr-main-20261224/pr-comparison.xlsx) · [PR head GSM8K and coverage](serving/pr-main-20261224.md#pr-head-switch-validation) · [#4385 serving retest](serving/pr-main-20261224.md#4385-serving-retest)

</details>

<a name="december-23-2026--deepseek-v41-flash-1017"></a>

<details>
<summary>Projection controls, GPU timings and validation</summary>

[FP4PTPC checkpoint](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/tree/97cc9b32c970864edce0f3fc186d3042b04e3a36) · TP4 · C1 · 100,000 input tokens · 89,984 cache hits · 1,500 generated tokens · Speculative decoding off · PTL `Enabled / VECTOR,F8`

ATOM [`9a33bc0`](https://github.com/TianHao65/ATOM/commit/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d) → [`274a5ee`](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74) with AITER [`49a234a`](https://github.com/TianHao65/aiter/commit/49a234a9e08ca58f2ec0362d59ada9224bc13f5c) on both sides. Both builds include the five-operation query and KV-window kernel. The table averages two independent starts per build, with eight timed requests per start. All 16 paired outputs matched.

[Projection report](serving/README.md#december-23--ordered-input-and-fused-output) · [Projection workbook](https://raw.githubusercontent.com/TianHao65/ATOM/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/integrated.xlsx) · [Per-start measurements](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/timings.csv) · [Requests](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/requests.csv) · [PTL receipts](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/ptl.jsonl.gz) · [All integrated reports](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/README.md)

### Decode optimizations

[Execution order](operators/README.md) · [Module timings](operators/README.md#module-timings) · [Layer 10](operators/README.md#layer-10) · [Implementation by module](operators/README.md#implementation-by-module) · [Prefill control](serving/README.md#prefill)

| Projection | Rank 0 GPU time per step across 40 layers | Change |
|---|---:|---:|
| [Ordered FP8 `wqkv_a`](operators/input-projection/wqkv-a-mi308x.md) | 314.603 → 250.123 µs | −20.50% |
| [Fuse `wo_a` reduction, FP8 quantization and `wo_b`](operators/output-projection/wo-ab-mi308x.md) | 641.048 → 481.120 µs | −24.95% |

The separate 100K profile recorded **731 → 691 kernels per forward step** on each rank. Each layer retains the packed `wo_a` GEMV and drops one launch after it. [Input Perfetto](operators/input-projection/wqkv-a-mi308x.md#perfetto) · [Output Perfetto](operators/output-projection/wo-ab-mi308x.md#perfetto) · [Four-rank kernel measurements](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/kernels.json)

### Projection validation

| GSM8K | Strict match | Flexible extract |
|---|---:|---:|
| Reference | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |
| Optimized | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |

All 1,319 generations matched with 3-shot prompts, C1, greedy decoding at temperature 0 and a 256-token cap. Both optimized projections ran in all 40 layers on all four ranks during a separate replay of the first GSM8K question.

[Protocol](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-protocol.json) · [Scores](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k.json) · [Per-question results](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-per-question.csv.gz) · [GSM8K PTL receipts](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/gsm8k-ptl.jsonl.gz)

</details>

<a name="serving-history"></a>

<a name="historical-results-and-operator-reports"></a>

## Operator reports

[Projection module breakdown](operators/README.md) · [Ordered input projection](operators/input-projection/wqkv-a-mi308x.md) · [Fused output projection](operators/output-projection/wo-ab-mi308x.md)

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

## Attention follow-up 100K serving

The S0–S8 study tracks the changes that established the original serving baseline. Read the steps by feature. S0–S5 ran on node 52 and S6–S8 on node 34. The S6 run had a 2.24 s stream gap. Use the [matched S6–S8 tests](serving/attention-projections-tp4-100k.md) for the attention comparison.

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

[S0–S8 serving results](#attention-follow-up-100k-serving) · [Operator reports](#operator-reports) · [AFDEAPAC vs S8 operator comparison](serving/tp4-serving-operator-comparison.md) · [TP4 serving report](serving/tp4-100k.md) · [MI325X 304 CU porting assessment (untested)](serving/attention-mi325x-304cu.md) · [Report standard](REPORT_STANDARD.md)

<details>
<summary>Serving results by implementation</summary>

| Measurement | Output tokens/s | TPOT P50 (ms/token) | E2E P50 (s) |
|---|---:|---:|---:|
| [Combined build, matched repeat](serving/integrated-20261224.md) | **200.55** | **4.726** | **7.486** |
| [Ordered input and fused output](serving/README.md#december-23--ordered-input-and-fused-output) | 197.66 | 4.788 | 7.575 |
| [Five-operation query and window](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261218/README.md) | 163.56 | 5.841 | 9.153 |
| [Three-operation query and window](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261214/README.md) | 161.62 | 5.875 | 9.205 |
| [S8](serving/attention-projections-tp4-100k.md) | 153.56 | 6.223 | 9.763 |

The builds and aggregation methods vary. Each measured gain uses its own control.

</details>
