# DeepSeek-V4.1-Flash-1017 operator reports

**200.55 output tok/s** on four MI308X GPUs. The integrated build delivers **44.59% more throughput than official main** and **58.33% more than the original ATOM build (S0)**.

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

[Evaluation guide](../deepseek-v4.1-flash-1017-evaluation-guide.md) · [S0–S8 GSM8K evidence](validation/README.md) · [Dashboard JSON](../dashboard.json) · [PR comparisons](../pr-comparisons.csv)

## Optimization path

The [S0–S8 study](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/README.md#attention-follow-up-100k-serving) started with online FP8 experts. Mixed experts and a fused TP reduction reduced expert computation and communication. Sharded Indexer scoring, sparse attention and grouped projections then reduced the cost of processing the prompt and generating each token. **S8 reached 153.56 tok/s.**

The integrated path takes those changes further. It combines five query and KV operations, specializes the two single-row projections, then reuses data inside attention, the Indexer and the experts. The tables below separate GPU measurements from end-to-end serving results.

[Execution order and module timings](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md) · [Layer 10 example](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#layer-10) · [Serving comparisons](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#matched-serving-results)

### Prefill

| Work | Change | Result |
|---|---|---|
| Indexer | [Shard query rows across TP4](indexer/prefill-tp4.md) and gather the selected IDs | Rank 0 over two chunks, 60.84 → 16.70 ms |
| Sparse attention | Use [contiguous KV windows](sparse-attention/prefill-window.md) and specialize the [full 512-slot prefix](sparse-attention/prefill-full-prefix.md) | Full-prefix replay across 60 calls, 83.687 → 80.203 ms |
| Output | Use [BF16 grouped BMM](output-projection/prefill-woa.md) and [RCCL reduction](output-projection/prefill-wob-rccl.md) | Grouped projection plus quantization at 8,192 rows, 1,575.694 → 735.446 µs |

### Decode

Each step projects a single row, attends to cached tokens and routes the result to the experts. The [five-operation query path](input-projection/decode-wqb-rope-kv.md#five-operation-fusion) and [HIP sparse attention](sparse-attention/hip-csa.md) are shared by the projection and combined builds.

The two projection kernels reduce the cost of entering and leaving attention. The combined build keeps both kernels and reuses weights, candidate blocks and activations.

| Part of the forward pass | What changed | GPU work before → after |
|---|---|---:|
| Attention input | [Pack mHC weights](../reports/input-projection/decode-mhc-four-wave.md#packed-attention-mhc) and reuse the packed values during decode | 512.223 → 472.289 µs (−7.80%) |
| QKV projection | [Project one FP8 row](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/input-projection/wqkv-a-mi308x.md) with a dedicated `wqkv_a` kernel | 314.603 → 250.123 µs (−20.50%) |
| Query and KV window | [Prefetch `wq_b` tiles](../reports/input-projection/decode-wqb-rope-kv.md#qkv-prefetch) while the fused query kernel finishes normalization | 349.501 → 273.162 µs (−21.84%) |
| Sparse Indexer | [Reuse candidate blocks](../reports/indexer/decode-ballot.md#reuse-candidate-blocks) for the final K512 selection | 55.622 → 48.776 µs (−12.31%) |
| Attention output | [Reduce and quantize inside `wo_b`](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/output-projection/wo-ab-mi308x.md) so the projection no longer needs a separate combine launch | 641.048 → 481.120 µs (−24.95%) |
| Mixed experts | [Share the FP8 activation](../reports/fused-moe/mixed-a8w4-tp4.md#reuse-the-fp8-activation) between FFN mHC and GateUp | 34.202 → 33.001 µs (−3.51%) |

The two projection rows come from a [rank 0 profile](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/evidence/integrated-20261223/modules.csv) across 40 layers. The other four use [isolated replays](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/evidence/integrated-20261224/operators/screening.csv). Attention mHC and Q/KV cover 40 layers. The Indexer covers one layer 20 call. The expert row covers layer 20 from FFN mHC through Down and TP reduction. These scopes overlap, so use the serving measurements for the combined gain.

## Measured serving gains

| Comparison | Baseline → optimized | What it measures |
|---|---:|---|
| [Mixed experts and fused TP reduction](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/fused-moe/fused-a8w4-moe-tp4.md#end-to-end-serving) | 126.67 → **134.85 tok/s** (+6.46%) | S0 → S1 keeps routed weights in MXFP4 and combines the Down projection with TP reduction |
| [Three to five Q/KV operations](../reports/serving/integrated-20261218/README.md) | 158.77 → **163.56 tok/s** (+3.02%) | Fold Q/KV RMSNorm and FP8 query quantization into the kernel that projects Q, applies RoPE and writes KV |
| [Input and output projections](../reports/serving/integrated-20261223/README.md) | 187.91 → **197.66 tok/s** (+5.19%) | Dedicated `wqkv_a` and fused `wo_b` with the five-operation Q/KV kernel present in both builds |
| [Q/KV prefetch only](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/integrated-20261224.md#benchmarking-and-profiling) | 193.59 → **194.96 tok/s** (+0.71%) | Start the weight reads inside the existing fused kernel |
| [Prefetch, packed mHC, FP8 reuse and K512](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/integrated-20261224.md) | 193.59 → **200.55 tok/s** (+3.60%) | Reuse packed attention weights, the GateUp input and Indexer candidates alongside Q/KV prefetch |

Read each row against its own control. Other changes between builds include sparse attention, the Indexer, Engram and routing. The projection build is the control for the last two rows. It measured 197.66 tok/s on GPUs 0–3 and 193.59 tok/s on GPUs 2–5. The combined gain includes prefetch. The percentages do not add up to the full-stack gain.

<details>
<summary>Matched serving comparisons for the projections and the combined build</summary>

| Serving metric | [Projection pair](serving/integrated-20261223/README.md) | [Combined build](serving/integrated-20261224/README.md) |
|---|---:|---:|
| Output (tok/s) | 187.91 → **197.66** (+5.19%) | 193.59 → **200.55** (+3.60%) |
| TTFT P50 (ms) | 394.97 → **395.67** (+0.18%) | 399.39 → **398.80** (−0.15%) |
| TPOT P50 (ms) | 5.051 → **4.788** (−5.19%) | 4.899 → **4.726** (−3.54%) |
| QPS (req/s) | 0.125273 → **0.131771** (+5.19%) | 0.129061 → **0.133703** (+3.60%) |
| E2E P50 (s) | 7.966 → **7.575** (−4.91%) | 7.743 → **7.486** (−3.32%) |

Each column uses its own baseline. The projection comparison averaged two starts per build on GPUs 0–3. The combined comparison used the stable repeat on GPUs 2–5. Its first reference start exceeded the 5% TTFT variation limit. The projection build reached **197.66 tok/s**, up **56.04%** from S0 across the two stacks.

</details>

<a name="december-24--integrated-serving-on-mi308x"></a>

<details>
<summary>Combined build controls and operator replays</summary>

The combined comparison uses the stable repeat. The first combined start reached 202.58 tok/s, but its reference exceeded the TTFT variation limit. Each fresh server handled eight timed requests.

| Module | Optimization | Isolated GPU replay, µs |
|---|---|---:|
| Q/KV window | [Prefetch four `wq_b` weight tiles](input-projection/decode-wqb-rope-kv.md#qkv-prefetch) | 349.501 → 273.162 (−21.84%), 40 layers |
| Attention mHC | [Pack the two BF16 pieces of the projection weights](input-projection/decode-mhc-four-wave.md#packed-attention-mhc) | 512.223 → 472.289 (−7.80%), 40 layers |
| FFN mHC and MoE | [Share the quantized activation row with GateUp](fused-moe/mixed-a8w4-tp4.md#reuse-the-fp8-activation) | 34.202 → 33.001 (−3.51%), layer 20 through Down and TP reduction |
| Decode Indexer | [Reuse the selected candidate blocks for K512](indexer/decode-ballot.md#reuse-candidate-blocks) | 55.622 → 48.776 (−12.31%), one layer 20 score and selection call |

The reference uses ATOM `274a5ee` and AITER `49a234a`. The combined build uses ATOM `ca1512a` and AITER `620b037`. Both arms scored 1,220/1,319 under both GSM8K rules and matched every generation. The detailed report includes run-by-run data, reproduction patches and per-question evidence.

[Integrated report](serving/integrated-20261224/README.md) · [Validation](../deepseek-v4.1-flash-1017-evaluation-guide.md#validation) · [Detailed report](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/integrated-20261224.md)

</details>

<a name="december-23--integrated-serving-on-mi308x"></a>

<details>
<summary>Projection controls and Perfetto traces</summary>

**197.66 tokens/s** at TP4 and C1, up **5.19%** from 187.91 tokens/s on the matched reference. Both arms used 100,000 input tokens, 89,984 cache hits and 1,500 output tokens. The five-operation query kernel remained active. Both scored 1,220/1,319 for strict and flexible GSM8K, with identical generated text for every question.

[Projection report](serving/integrated-20261223/README.md) · [Excel](serving/integrated-20261223/integrated.xlsx) · [Per-start metrics](serving/integrated-20261223/timings.csv) · [Requests](serving/integrated-20261223/requests.csv) · [Validation](serving/integrated-20261223/README.md#validation) · [TP4 launcher](../server_tp4.sh)

The measured candidate is ATOM [`274a5ee`](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74) with AITER [`49a234a`](https://github.com/TianHao65/aiter/commit/49a234a9e08ca58f2ec0362d59ada9224bc13f5c). The paired reference uses ATOM [`9a33bc0`](https://github.com/TianHao65/ATOM/commit/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d) with the same provider. The table below gives rank 0 GPU time summed across 40 layers per decode step.

| Module | Change | Reference | Candidate | Latency change |
|---|---|---:|---:|---:|
| Input projection | [Ordered FP8 `wqkv_a`](serving/integrated-20261223/README.md#input-projection) | 314.603 µs | 250.123 µs | −20.50% |
| Output projection | [Fuse `wo_a` reduction, quantization and `wo_b`](serving/integrated-20261223/README.md#output-projection) | 641.048 µs | 481.120 µs | −24.95% |

[Report home](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/README.md) · [Decode execution order](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md) · [Module timings](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#module-timings) · [Implementation by module](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#implementation-by-module)

[Prefill control](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#prefill) · [Input Perfetto](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/input-projection/wqkv-a-mi308x.md#perfetto) · [Output Perfetto](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/output-projection/wo-ab-mi308x.md#perfetto) · [Per-layer CSV](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/evidence/integrated-20261223/layers.csv)

The [input report](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/input-projection/wqkv-a-mi308x.md) and [output report](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/output-projection/wo-ab-mi308x.md) separate individual calls, isolated numerical checks and 40-layer GPU time. The 5.19% serving gain covers the pair.

</details>

<a name="december-24--individual-prs-against-atom-main"></a>

<details>
<summary>Standalone ATOM PRs against main</summary>

Each PR ran alone with online PTPC FP8 experts on MI308X TP4, C1. The weekly build uses mixed A8W4 experts. These results have separate baselines.

| ATOM build | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) |
|---|---:|---:|---:|---:|
| Main [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522) | 138.70 | 581.52 | 6.817 | 10.802 |
| [#4384](https://github.com/ROCm/ATOM/pull/4384) · Prefill Indexer TP4 · [`3b48a999`](https://github.com/ROCm/ATOM/commit/3b48a999102788e833e2e8e28fcb46e4690ed554) | 139.51 (+0.58%) | **536.53 (−7.74%)** | 6.811 (−0.08%) | 10.746 (−0.52%) |
| [#4385](https://github.com/ROCm/ATOM/pull/4385) · Decode `wo_a` + FP8 · [`2f8f2280`](https://github.com/ROCm/ATOM/commit/2f8f2280896c20d3b7dac6dde328ac0ecc00eab2) | **142.91 (+3.03%)** | 581.39 (−0.02%) | 6.608 (−3.06%) | 10.489 (−2.90%) |
| [#4386](https://github.com/ROCm/ATOM/pull/4386) · Decode Q/KV fusion · [`8976ab95`](https://github.com/ROCm/ATOM/commit/8976ab954196d64463109ceda2878f614bf7fcc3) | 139.42 (+0.52%) | 582.13 (+0.11%) | 6.775 (−0.62%) | 10.739 (−0.58%) |

For each metric, compare one stable start per PR with the mean of two stable main starts. Each start contained eight timed requests. Four other PR starts missed the stability limits. Including those starts puts all three PRs below main in pooled throughput. GSM8K against main `918343dc` is pending.

[Full comparison](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/pr-main-20261224.md) · [Excel](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/evidence/pr-main-20261224/pr-comparison.xlsx) · [Summary JSON](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/evidence/pr-main-20261224/summary.json) · [All nine starts](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/evidence/pr-main-20261224/runs.csv) · [72 requests](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/evidence/pr-main-20261224/requests.csv) · [PTL samples](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/evidence/pr-main-20261224/ptl.csv)

The later full GSM8K switch A/B keeps each PR revision fixed. See the [score table](../deepseek-v4.1-flash-1017-evaluation-guide.md#individual-pr-validation) and [validation evidence](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/README.md). The four-start #4385 retest at `6d38a453` yielded one stable enabled start and zero stable disabled starts. [Serving results](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4385/serving/summary.json)

</details>

<a name="earlier-measurements"></a>

<details>
<summary>Three-operation and five-operation query builds</summary>

**Five-operation integrated build.** The five-operation build served **163.56 tokens/s** at **9.153 s E2E P50** over 16 requests. The report includes the separate matched PTL34 GSM8K evaluation. [Report](serving/integrated-20261218/README.md) · [Excel](serving/integrated-20261218/integrated.xlsx)

**#4386 on the official ATOM base.** Two rounds compare the unmodified, three-operation and five-operation builds with online PTPC FP8 experts. [Report](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/README.md) · [Excel](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/ATOM-4386-PTL34-20261216.xlsx) · [Matched GSM8K](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/gsm8k.json)

**Three-operation integrated build.** The build served **161.62 tokens/s** at **9.205 s E2E P50** over 16 requests. [Report](serving/integrated-20261214/README.md) · [Excel](serving/integrated-20261214/integrated.xlsx)

Each study has its own control. Only the combined repeat supplies the current dashboard value.

</details>

<a name="feature-history-for-the-integrated-launcher"></a>

## Code and evidence by module

Each row links to the feature commit and its own measurement. The controls, shapes and units vary. The [combined build patches](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/evidence/integrated-20261224/reproduce.md) apply on top of the projection build.

| Module | Feature report | ATOM | AITER | Measurement scope | Before → after | Change |
|---|---|---|---|---|---:|---:|
| MoE | [Mixed A8W4 and TP4 reduction](fused-moe/mixed-a8w4-tp4.md) | [`67280d0b`](https://github.com/TianHao65/ATOM/commit/67280d0b8dba4ffc90c352668c00f09484ae1441) | [`0077ce21`](https://github.com/TianHao65/aiter/commit/0077ce2197d28d671554e3a22891637644946f98) | S0 → S1 output tokens/s, eight 100K/1.5K requests | 126.67 → 134.85 | +6.46% |
| Indexer | [Prefill row sharding](indexer/prefill-tp4.md) | [`760c0fd9`](https://github.com/TianHao65/ATOM/commit/760c0fd96579b7d2cfb7e0e19ff0d478875766dd) | — | Rank 0 ms across two prefill chunks, #4384 | 60.84 → 16.70 | −72.55% |
| Indexer | [Decode Wave-Ballot top-512](indexer/decode-ballot.md) | [`c82b668e`](https://github.com/TianHao65/ATOM/commit/c82b668ea53b545b969bab9aac74c2e2ff6979d9) | [`e9f461c0`](https://github.com/TianHao65/aiter/commit/e9f461c012f971bb7bd4844f00cb9b49c564a601) | TPOT P50 in ms/token, original 100K/150 pair | 7.691 → 7.300 | −5.08% |
| Sparse attention | [HIP CSA and inverse RoPE](sparse-attention/hip-csa.md) | [`cc328cee`](https://github.com/TianHao65/ATOM/commit/cc328cee9beb44c2e308493967fc06499f535599) | [`b74467e1`](https://github.com/TianHao65/aiter/commit/b74467e100e2d0e77e16fcb277a23a0fef4de444) | Rank 0 µs per decode step, paired CSA PRs | 1,200.99 → 573.74 | −52.23% |
| Sparse attention | [Contiguous KV window](sparse-attention/prefill-window.md) | [`cc94d497`](https://github.com/TianHao65/ATOM/commit/cc94d497018d9bd60653cc286572bf56170ef2c4) | [`b74467e1`](https://github.com/TianHao65/aiter/commit/b74467e100e2d0e77e16fcb277a23a0fef4de444) | Weighted ms for 60 calls, first address sweep | 84.792 → 83.296 | −1.76% |
| Sparse attention | [Full 512-slot prefix](sparse-attention/prefill-full-prefix.md) | [`c2056083`](https://github.com/TianHao65/ATOM/commit/c205608314c13355dcdea633d9ca99dab6a1de94) | [`d88e0158`](https://github.com/TianHao65/aiter/commit/d88e0158894f31b05a2663a2b8e6c85a3ad2dad4) | Weighted ms for 60 prefill calls | 83.687 → 80.203 | −4.16% |
| Input projection | [Four-wave mHC and FP8](input-projection/decode-mhc-four-wave.md) | [`ea986e89`](https://github.com/TianHao65/ATOM/commit/ea986e89794cc89485c304c1854fdd07fb107602) | — | Isolated µs per layer through `wqkv_a`, S8 comparison | 26.910 → 26.302 | −2.26% |
| Input projection | [Decode Q/KV RMSNorm, FP8 Q, `wq_b`, RoPE and KV](serving/integrated-20261218/README.md) | [`d86f764c`](https://github.com/TianHao65/ATOM/commit/d86f764caa4a0ba458ec0f9a162d0a0688b20f89) | [`0077ce21`](https://github.com/TianHao65/aiter/commit/0077ce2197d28d671554e3a22891637644946f98) | Rank 0 µs per Decode step, integrated 100K profile | 490.323 → 353.680 | −27.87% |
| Output projection | [Decode `wo_a` and FP8](output-projection/decode-woa-fp8.md) | [`9c345112`](https://github.com/TianHao65/ATOM/commit/9c34511235b53b1d05f52a37516427934d906a0c) | — | Rank 0 µs per decode step, #4385 | 657.56 → 461.69 | −29.79% |
| Output projection | [Prefill BF16 `wo_a`](output-projection/prefill-woa.md) | [`b9dad8fb`](https://github.com/TianHao65/ATOM/commit/b9dad8fbe1953e07a4e3a23a95cbd604a0a2b480) | — | Isolated µs per 8,192-row call including quantization | 1,575.694 → 735.446 | −53.33% |
| Output projection | [Prefill `wo_b` RCCL](output-projection/prefill-wob-rccl.md) | [`ea272321`](https://github.com/TianHao65/ATOM/commit/ea2723213ed7e340afd87448574f56320bd1e5a4) | — | Isolated µs per 2,048-row reduction | 277.797 → 257.468 | −7.32% |

<a name="earlier-versions-and-experiments"></a>

## Alternative implementations

| Module | Feature report | ATOM | AITER | Measurement scope | Before → after | Change |
|---|---|---|---|---|---:|---:|
| Input projection | [Original Decode `wq_b`, RoPE and KV](input-projection/decode-wqb-rope-kv.md) | [`1650bcc8`](https://github.com/TianHao65/ATOM/commit/1650bcc85d2b54d912826ec6cc2e5a4308bec979) | — | Rank 0 µs per Decode step, original three-operation #4386 | 410.76 → 310.80 | −24.34% |
| Input projection | [Single-wave mHC](input-projection/decode-mhc.md) | [`feb39820`](https://github.com/TianHao65/ATOM/commit/feb39820d426987c1f9eb8d3b6468a38d658e09b) | — | Isolated µs per layer through `wqkv_a`, S7 | 29.035 → 26.894 | −7.38% |
| Indexer | [Tiled FP8 scoring](indexer/tiled-scoring.md) | [`d5a9586d`](https://github.com/TianHao65/ATOM/commit/d5a9586d06d9d9f9ab7b66e4d873b8f5e471159b) | — | Rank-local ms for 2,048 × 49,024 | 3.855 → 4.340 | +12.59% |
| Sparse attention | [Split-KV combine layouts](sparse-attention/decode-combine.md) | [`c2f0ef0c`](https://github.com/TianHao65/ATOM/commit/c2f0ef0cbd98a2c2dd2849b2d67e7be7a8619453) | — | Weighted time relative to the same-round pinned control, eight heads per group | 100% → 100.24–100.72% | +0.24% to +0.72% |

The four-wave reducer replaces single-wave mHC. Tiled scoring and the alternative split-KV combine layouts increased latency. Their reports document the measurements and numerical checks.

## Serving and validation

| Report | ATOM commit |
|---|---|
| [Compare TP4 serving configurations at 100K input tokens](serving/tp4-100k.md) | [`617b3fbc`](https://github.com/TianHao65/ATOM/commit/617b3fbc39bf9a605f05d54b6c1d63d980f50808) |
| [Compare S6 through S8 attention projections on TP4](serving/attention-projections-tp4-100k.md) | [`5b54c529`](https://github.com/TianHao65/ATOM/commit/5b54c5290261861de395954d4363cb8b2b971aff) |
| [Compare S8 and AFDEAPAC across prefill and decode](serving/tp4-serving-operator-comparison.md) | [`d4a278a1`](https://github.com/TianHao65/ATOM/commit/d4a278a1d3d97712b07a77766cbdb4c200b27756) |
| [GSM8K scores, per-question evidence and PTL readings for S0–S8](validation/README.md) | [`a6fa35eb`](https://github.com/TianHao65/ATOM/commit/a6fa35ebf88e7306b08ec9fccb15cf7e4001c5d2) |

[Live report home](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/README.md) · [S0–S8 snapshot](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md) · [MI325X porting assessment, untested](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/serving/attention-mi325x-304cu.md)
