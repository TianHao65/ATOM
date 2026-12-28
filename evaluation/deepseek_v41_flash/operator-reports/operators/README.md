# DeepSeek-V4.1-Flash-1017 execution on MI308X

**200.55 output tok/s** on four MI308X GPUs. The integrated build delivers **44.59% more throughput than official main** and **58.33% more than the original ATOM build (S0)**.

MI308X × 4 · TP4 · C1 · 100,000 input · 89,984 cached · 1,500 output · DSpark off · P50 latencies

| Metric | [S0](fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json) | [main](../serving/pr-main-20261224.md#stable-starts) | [Latest](../serving/integrated-20261224.md) |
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

S0 is the unoptimized build. Official main is ROCm/ATOM [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522). Latest is the tested integration of `ca1512a` (ATOM) and `620b037` (AITER). All builds used the same eight inputs. GPU sets, software versions, expert formats and warmups differed. S0 retains the slow first request (1.46 s TTFT). [Compare the three configurations](../serving/README.md#original-atom-and-latest-build)

[Report home](../README.md) · [Prefill](#prefill) · [Decode](#decode) · [Module timings](#module-timings) · [Layer 10](#layer-10) · [Evidence](#evidence) · [Implementation by module](#implementation-by-module) · [Validation](../serving/README.md#validation-across-builds) · [Evaluation guide](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/deepseek-v4.1-flash-1017-evaluation-guide.md)

## How the optimizations fit together

The [S0–S8 study](../README.md#attention-follow-up-100k-serving) started with online FP8 experts. Mixed experts and a fused TP reduction reduced expert computation and communication. Sharded Indexer scoring, sparse attention and grouped projections then reduced the cost of processing the prompt and generating each token. **S8 reached 153.56 tok/s.**

The integrated path takes those changes further. It combines five query and KV operations, specializes the two single-row projections, then reuses data inside attention, the Indexer and the experts. The tables below separate GPU measurements from end-to-end serving results.

**Prefill** processes the uncached prompt and determines most of the wait for the first token. **Decode** repeats the attention and expert paths for every generated token. The sections below follow one request through both phases. Some layers prepare compressed KV before `wqkv_a`, and only the Indexer layers run the selection step.

### Prefill

| Work | What limited it | Change and evidence |
|---|---|---|
| Indexer | Each rank scored the same query rows | [Partition eligible rows across TP4](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/indexer/prefill-tp4.md) and gather the selected IDs. Rank 0 scoring over two chunks fell from 60.84 to 16.70 ms in the standalone test. |
| Sparse attention | Window addressing and bounds checks repeated across prefill calls | Use [contiguous KV addresses](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/sparse-attention/prefill-window.md), then specialize the [full 512-slot prefix](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/sparse-attention/prefill-full-prefix.md). The prefix specialization lowered weighted time across 60 calls from 83.687 to 80.203 ms. |
| Attention output | Large prompt tiles and one-row decode have different shapes | Use [BF16 grouped BMM](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/output-projection/prefill-woa.md) for `wo_a` and [TP reduction](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/output-projection/prefill-wob-rccl.md) after `wo_b`. The grouped projection plus quantization fell from 1,575.694 to 735.446 µs per 8,192-row call in isolation. |

### Decode

1. **Prepare the attention input.** The mHC reduction produces an FP8 row for the QKV projection. Packing the mHC weights avoids splitting them at each step. The ordered `wqkv_a` kernel handles one row without a general-purpose GEMM.
2. **Prepare Q and KV.** The fused path normalizes Q and KV, quantizes Q, computes `wq_b`, rotates Q and writes KV into the sliding window. Issuing weight reads before the peak reduction overlaps memory access with the normalization work.
3. **Choose the sparse KV rows.** Wave-Ballot selects the top 512 entries. Layer 20 reuses the candidate blocks in the final selection. Sparse attention reads the selected rows, then combines its splits and applies inverse RoPE.
4. **Project the attention output.** Packed `wo_a` produces two FP32 partials. The `wo_b` kernel reduces them and quantizes the row as it projects it. That removes one launch per layer. The TP sum still follows the projection.
5. **Route and execute experts.** FFN mHC produces BF16 for routing and FP8 for GateUp. The router picks six of 384 experts. GateUp reuses the FP8 row, and Down combines the routed and shared outputs with the TP reduction. The LM head and sampling follow the model forward.

The two projection kernels reduce the cost of entering and leaving attention. The combined build keeps both kernels and reuses weights, candidate blocks and activations.

| Part of the forward pass | What changed | GPU work before → after |
|---|---|---:|
| Attention input | [Pack mHC weights](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/input-projection/decode-mhc-four-wave.md#packed-attention-mhc) and reuse the packed values during decode | 512.223 → 472.289 µs (−7.80%) |
| QKV projection | [Project one FP8 row](../operators/input-projection/wqkv-a-mi308x.md) with a dedicated `wqkv_a` kernel | 314.603 → 250.123 µs (−20.50%) |
| Query and KV window | [Prefetch `wq_b` tiles](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/input-projection/decode-wqb-rope-kv.md#qkv-prefetch) while the fused query kernel finishes normalization | 349.501 → 273.162 µs (−21.84%) |
| Sparse Indexer | [Reuse candidate blocks](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/indexer/decode-ballot.md#reuse-candidate-blocks) for the final K512 selection | 55.622 → 48.776 µs (−12.31%) |
| Attention output | [Reduce and quantize inside `wo_b`](../operators/output-projection/wo-ab-mi308x.md) so the projection no longer needs a separate combine launch | 641.048 → 481.120 µs (−24.95%) |
| Mixed experts | [Share the FP8 activation](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/fused-moe/mixed-a8w4-tp4.md#reuse-the-fp8-activation) between FFN mHC and GateUp | 34.202 → 33.001 µs (−3.51%) |

The two projection rows come from a [rank 0 profile](../evidence/integrated-20261223/modules.csv) across 40 layers. The other four use [isolated replays](../evidence/integrated-20261224/operators/screening.csv). Attention mHC and Q/KV cover 40 layers. The Indexer covers one layer 20 call. The expert row covers layer 20 from FFN mHC through Down and TP reduction. These scopes overlap, so use the serving measurements for the combined gain.

## From operator measurements to serving

| Comparison | Baseline → optimized | What it measures |
|---|---:|---|
| [Mixed experts and fused TP reduction](../operators/fused-moe/fused-a8w4-moe-tp4.md#end-to-end-serving) | 126.67 → **134.85 tok/s** (+6.46%) | S0 → S1 keeps routed weights in MXFP4 and combines the Down projection with TP reduction |
| [Three to five Q/KV operations](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261218/README.md) | 158.77 → **163.56 tok/s** (+3.02%) | Fold Q/KV RMSNorm and FP8 query quantization into the kernel that projects Q, applies RoPE and writes KV |
| [Input and output projections](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/README.md) | 187.91 → **197.66 tok/s** (+5.19%) | Dedicated `wqkv_a` and fused `wo_b` with the five-operation Q/KV kernel present in both builds |
| [Q/KV prefetch only](../serving/integrated-20261224.md#benchmarking-and-profiling) | 193.59 → **194.96 tok/s** (+0.71%) | Start the weight reads inside the existing fused kernel |
| [Prefetch, packed mHC, FP8 reuse and K512](../serving/integrated-20261224.md) | 193.59 → **200.55 tok/s** (+3.60%) | Reuse packed attention weights, the GateUp input and Indexer candidates alongside Q/KV prefetch |

Read each row against its own control. Other changes between builds include sparse attention, the Indexer, Engram and routing. The projection build is the control for the last two rows. It measured 197.66 tok/s on GPUs 0–3 and 193.59 tok/s on GPUs 2–5. The combined gain includes prefetch. The percentages do not add up to the full-stack gain.

Open the [three serving configurations](../serving/README.md#original-atom-and-latest-build) for software and GPU differences or the [standalone main comparisons](../serving/pr-main-20261224.md) to evaluate the upstream PRs independently. [All starts](../serving/pr-main-20261224.md#all-starts) · [PR validation](../serving/pr-main-20261224.md#pr-head-switch-validation)

<details>
<summary>Matched serving comparisons for the projections and the combined build</summary>

| Serving metric | [Projection pair](../serving/README.md#december-23--ordered-input-and-fused-output) | [Combined build](../serving/integrated-20261224.md) |
|---|---:|---:|
| Output (tok/s) | 187.91 → **197.66** (+5.19%) | 193.59 → **200.55** (+3.60%) |
| TTFT P50 (ms) | 394.97 → **395.67** (+0.18%) | 399.39 → **398.80** (−0.15%) |
| TPOT P50 (ms) | 5.051 → **4.788** (−5.19%) | 4.899 → **4.726** (−3.54%) |
| QPS (req/s) | 0.125273 → **0.131771** (+5.19%) | 0.129061 → **0.133703** (+3.60%) |
| E2E P50 (s) | 7.966 → **7.575** (−4.91%) | 7.743 → **7.486** (−3.32%) |

Each column uses its own baseline. The projection comparison averaged two starts per build on GPUs 0–3. The combined comparison used the stable repeat on GPUs 2–5. Its first reference start exceeded the 5% TTFT variation limit. The projection build reached **197.66 tok/s**, up **56.04%** from S0 across the two stacks.

</details>

<a name="reading-the-profile"></a>

## Module timings

### Combined build

The combined forward moved from **691 to 690 launches per decode step**. The gains come mainly from doing less work inside each launch. Each range spans the four rank medians over 23 decode steps in a separate 100K/24 trace. The unprofiled serving runs generated 1,500 tokens.

| Region | Projection build (µs) | Combined build (µs) |
|---|---:|---:|
| Attention mHC and FP8 output | 586.4–594.2 | **526.4–530.2** |
| Q/KV window | 352.6–358.2 | **276.8–278.8** |
| Indexer score and selection, layer 20 | 92.3–93.0 | **54.0–54.2** |
| FFN mHC through Down and TP sum | 1,655.4–1,669.6 | **1,613.2–1,625.0** |
| Forward span | 4,792.8–4,798.1 | **4,564.9–4,569.6** |

The FFN region starts after the attention all-reduce. Forward span includes the gaps between kernels. The regional medians cannot be added to recover the span. [Rank measurements](../evidence/integrated-20261224/profiles/modules.csv) · [Combined dispatch](../evidence/integrated-20261224/profiles/combined-dispatch.json) · [Control dispatch](../evidence/integrated-20261224/profiles/reference-dispatch.json)

### Projection changes

The dedicated input projection replaces one launch with one faster launch per layer. Fusing the output reduction into `wo_b` removes one launch per layer, reducing the model forward from **731 to 691 launches**. This comparison isolates the two projections and uses the projection build as its optimized arm.

[DeepSeek-V4.1-Flash-1017-FP4PTPC](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/tree/97cc9b32c970864edce0f3fc186d3042b04e3a36) · MI308X × 4 · PTL `Enabled / VECTOR,F8` · TP4 · C1 · BF16 KV · FP8 index cache · Mixed A8W4 experts · Speculative decoding off

ATOM [`9a33bc0`](https://github.com/TianHao65/ATOM/commit/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d) → [`274a5ee`](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74) with AITER [`49a234a`](https://github.com/TianHao65/aiter/commit/49a234a9e08ca58f2ec0362d59ada9224bc13f5c) on both sides. [Code changes](https://github.com/TianHao65/ATOM/compare/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d...274a5eeda8852b99bf8d7a258a99e1ae4461cc74) · [Launch settings](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/performance.json)

The 100K/24 trace captures 23 single-token decode steps per rank. For each step we follow the model forward's HIP graph launch to the GPU events and order them by timestamp. The layer numbers below are zero-based and inferred from the repeating mHC input sequence. The forward ends before the separate LM head and sampling work. [Prefill chunk sizes and control traces](../serving/README.md#prefill)

The last two columns give **rank 0 GPU time in µs per decode step**. We sum the kernels in each group within a step and then take the median across 23 steps. The same launch counts held in all 184 rank-steps. Only the two highlighted projections changed in this comparison. Small movements elsewhere include timing variation. Separate medians do not sum to the forward span.

| Module | Scope | Calls | Reference | Optimized |
|---|---|---:|---:|---:|
| [Input mHC](input-projection/qkv-input-tp4.md) | Main and RMSNorm reduction with FP8 output | 80 | 588.162 | 584.365 |
| [Input projection](input-projection/wqkv-a-mi308x.md) | Ordered FP8 single-row projection | 40 | 314.603 | **250.123** |
| [Query and KV](#query-and-kv-window) | Q/KV RMSNorm through KV write | 40 | 350.880 | 353.680 |
| Window metadata | One scan and one row builder in L0 | 2 | 9.558 | 9.558 |
| [Compression and Indexer](#indexer-and-sparse-attention) | Index maintenance, FP8 query, scoring and selection | 70 | 589.571 | 590.052 |
| [Sparse attention](sparse-attention/csa-hip-tp4.md) | Split attention and combine with inverse RoPE | 80 | 502.240 | 504.642 |
| [Output projections](output-projection/wo-ab-mi308x.md) | Packed wo_a through wo_b | 120 → 80 | 641.048 | **481.120** |
| [Attention TP sum](output-projection/wo-b-tp4.md) | One all-reduce per layer | 40 | 207.040 | 196.522 |
| MoE input mHC | Seam and gate normalization | 80 | 376.605 | 379.200 |
| [Routing](#routing-and-experts) | Router scores and Top-6 selection | 80 | 435.202 | 428.843 |
| [Mixed experts](fused-moe/fused-a8w4-moe-tp4.md) | GateUp with SwiGLU, then Down with TP reduction | 80 | 846.682 | 849.483 |
| Engram transitions | After L0 and L13 in trace order | 10 | 67.790 | 67.510 |
| Start and end | Seven leading and two trailing launches | 9 | 49.912 | 51.511 |

[All ranks by module](../evidence/integrated-20261223/modules.csv) · [All ranks by layer](../evidence/integrated-20261223/layers.csv) · [Full rank 0 sequence](../evidence/integrated-20261223/rank0-sequence.csv)

## Layer 10

This layer has no extra Indexer or Engram work. The median sum of its GPU durations fell from **106.304 to 100.066 µs**. The positions below count launches within the layer, starting at 1.

| Stage | Reference positions | Optimized positions | Implementation |
|---|---:|---:|---|
| Input mHC and FP8 | 1–2 | 1–2 | Main and reduce |
| [Input projection](input-projection/wqkv-a-mi308x.md#perfetto) | 3 | 3 | `kernel_gemm_0` → `wqkv_a_mi308x<1, 40>` |
| Query and KV window | 4 | 4 | `qknr_kernel_0` |
| Sparse attention | 5–6 | 5–6 | Split stage and combine |
| Packed projection | 7 | 7 | `_woa_m1_packed_gemv` |
| [Output reduction and projection](output-projection/wo-ab-mi308x.md#perfetto) | 8–9 | 8 | `_woa_m1_combine` + `kernel_gemm_0` → `wo_b_mi308x` |
| Attention TP sum | 10 | 9 | `lamportAllReduceWaveSplit` |
| MoE input | 11–12 | 10–11 | `mhc_seam_v4s` and `_gates_norm_kernel` |
| Router | 13–14 | 12–13 | Six-way scoring and Top-6 |
| Experts | 15–16 | 14–15 | GateUp and Down with TP sum |

## Layer differences

Thirty layers follow the sequence above. The other ten add 82 launches in total. We assign the Engram transitions to the preceding layer to match trace order.

| Layer IDs | Additional work | Calls per layer, reference → optimized |
|---|---|---:|
| 0 | Window metadata and Engram transition | 23 → 22 |
| 2 | Compression and Indexer setup | 28 → 27 |
| 8, 14 | Compression and Indexer | 27 → 26 |
| 13 | Engram transition | 21 → 20 |
| 20 | Compression, block maxima and two-stage selection | 31 → 30 |
| 24 | Candidate table, Indexer and ID conversion | 22 → 21 |
| 28, 32, 36 | Indexer and ID conversion | 21 → 20 |
| Other 30 | Repeated sequence only | 16 → 15 |

### Query and KV window

Both projection profiles run [`qknr_kernel_0`](https://github.com/TianHao65/ATOM/blob/274a5eeda8852b99bf8d7a258a99e1ae4461cc74/atom/model_ops/deepseek_v41/decode_query_window.py) once per layer. It performs Q/KV RMSNorm, FP8 Q quantization, `wq_b`, Q RoPE and the KV-window write. Layer 0 still runs `_indptr_scan_all` and `_window_rows` once each. The [earlier query report](input-projection/wqb-rope-tp4.md) and the [five-operation comparison](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261218/README.md) document different stages of this work.

### Indexer and sparse attention

Eight layers execute a [fused FP8 Indexer query](https://github.com/TianHao65/aiter/blob/49a234a9e08ca58f2ec0362d59ada9224bc13f5c/csrc/kernels/dsv41_indexer_query.cu) and Wave-Ballot selection. Layers 2, 8, 14 and 20 also prepare compressed KV before `wqkv_a`. The other four Indexer layers convert selected IDs with `_lift_indices`. The [sparse attention kernels](https://github.com/TianHao65/aiter/blob/49a234a9e08ca58f2ec0362d59ada9224bc13f5c/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu) use eight splits for the first two layers and twenty for the remaining 38.

[Earlier Indexer tests](indexer-topk/indexer-topk-tp4.md) · [Earlier sparse attention tests](sparse-attention/csa-hip-tp4.md)

### Routing and experts

After attention TP reduction, mHC produces the MoE input. The [six-way router](https://github.com/TianHao65/ATOM/blob/274a5eeda8852b99bf8d7a258a99e1ae4461cc74/atom/model_ops/deepseek_v41/router_mi308x.py) scores 384 routed experts. [Top-6](https://github.com/TianHao65/aiter/blob/49a234a9e08ca58f2ec0362d59ada9224bc13f5c/csrc/include/topk_gating_kernels.cuh) selects six, with one additional shared expert. The [mixed MoE](fused-moe/fused-a8w4-moe-tp4.md) keeps MXFP4 routed and FP8 shared weights. Each layer launches GateUp with SwiGLU and Down with TP reduction.

## Implementation by module

### Combined implementation

The [source patches and verified tree IDs](../evidence/integrated-20261224/reproduce.md) extend ATOM `274a5ee` and AITER `49a234a` to the measured trees for `ca1512a` and `620b037`.

| Change | Code | Activation |
|---|---|---|
| Q/KV prefetch | [ATOM attention patches](../evidence/integrated-20261224/patches/atom) | Part of the combined Q/KV implementation |
| Packed attention mHC | [ATOM patches](../evidence/integrated-20261224/patches/atom) | `ATOM_DSV41_MHC_PACKED=1` |
| FP8 reuse in GateUp | [ATOM](../evidence/integrated-20261224/patches/atom) and [AITER](../evidence/integrated-20261224/patches/aiter) | `ATOM_DSV41_M2_PREQUANT=1` |
| Candidate reuse | [ATOM](../evidence/integrated-20261224/patches/atom) and [AITER](../evidence/integrated-20261224/patches/aiter) | `ATOM_DSV41_REUSE_K512_BLOCKS=1` |

### Projection build and common components

This map includes earlier changes shared by both builds, including code outside the forward graph. Only ATOM `ef373a5`, `fad1d2f` and `274a5ee` differ between the two projection builds. The short-prefix optimization is outside the 100K workload.

| Module | Implementation | ATOM | AITER |
|---|---|---|---|
| Attention input | Project one FP8 row with ordered accumulation and retain the request axis | [`ef373a5`](https://github.com/TianHao65/ATOM/commit/ef373a55c4467c179142ba15ae84aea7830a8d2e) [`274a5ee`](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74) | — |
| Attention output | Keep packed weights and feed the two partials to the fused projection | [`382f903`](https://github.com/TianHao65/ATOM/commit/382f903221d464229ebe4c78322e39b20b5d81c3) [`dc0b6d2`](https://github.com/TianHao65/ATOM/commit/dc0b6d276d48764e77b6af584e2cadb7fe5c3999) [`fad1d2f`](https://github.com/TianHao65/ATOM/commit/fad1d2f932c655096d60f08144982a841e913e4f) | — |
| Query and KV | Normalize Q and KV, quantize Q, project, rotate and write the window | [`5f27ec0`](https://github.com/TianHao65/ATOM/commit/5f27ec03009012e1dfc25846ccdd5c3048c90f94) | — |
| mHC | Parallel gate and output reductions, Sinkhorn normalization and gates with RMSNorm | [`94613fb`](https://github.com/TianHao65/ATOM/commit/94613fbb7c71f04cabf14a555038d31d24d4d81f) [`780d0d1`](https://github.com/TianHao65/ATOM/commit/780d0d1b48617f7a3eb0a3f2af9de3cf9a2fa24f) | [`6229720`](https://github.com/TianHao65/aiter/commit/6229720a6cb292676523e1446e37d75a163b9dc5) [`52ef889`](https://github.com/TianHao65/aiter/commit/52ef8892916b2bfba9604d0f211d1d751e8a35dc) |
| Indexer | Fused FP8 query, ballot selection, ID conversion and short-prefix handling | [`0c4d60b`](https://github.com/TianHao65/ATOM/commit/0c4d60b4c6fa19f3859179dcb2c47768dc03b398) [`139abe2`](https://github.com/TianHao65/ATOM/commit/139abe27b82224012816c580fd372d7180c0e12e) [`1663cad`](https://github.com/TianHao65/ATOM/commit/1663cad7f6b41824b0e5408a48be51262348970d) | [`caa35c3`](https://github.com/TianHao65/aiter/commit/caa35c3c99e5b5ea4655764a1839b2b8834c09b0) [`b83e910`](https://github.com/TianHao65/aiter/commit/b83e9100892c17be63c89240b3e6633b90196ec7) [`f463300`](https://github.com/TianHao65/aiter/commit/f4633009e88d5602d6063752fb4127767fde4d0d) |
| Sparse attention | Twenty-way split combine and contiguous prefill windows | — | [`d91c99a`](https://github.com/TianHao65/aiter/commit/d91c99a7094f475c40b5bccd3115bc3346b29946) [`a2245cb`](https://github.com/TianHao65/aiter/commit/a2245cb8ad4881a41e9d9d22c36fddf418df4054) |
| Routing and experts | Six-way BF16 router, Top-6 selection and vectorized mixed Down | [`3c5936c`](https://github.com/TianHao65/ATOM/commit/3c5936c7dd83504f88854239ea7ba5d3bc0280c9) | [`75a2ac3`](https://github.com/TianHao65/aiter/commit/75a2ac39d82e82d0b05b760131a5daaa17478ab4) [`f582835`](https://github.com/TianHao65/aiter/commit/f5828352b6df5f82fc6f228383d7235b7d1af9ae) |
| Engram | Shard the WKV projection across TP ranks and retain the request axis | [`6592115`](https://github.com/TianHao65/ATOM/commit/6592115273f366c81074cf1deea4bacf68d78926) [`9a33bc0`](https://github.com/TianHao65/ATOM/commit/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d) | [`49a234a`](https://github.com/TianHao65/aiter/commit/49a234a9e08ca58f2ec0362d59ada9224bc13f5c) |
| Request state and logits | Reuse the identity mapping and project a single BF16 row | [`7e9bb47`](https://github.com/TianHao65/ATOM/commit/7e9bb475744744bfe9c10a23a305e81ad991866a) [`4a284f1`](https://github.com/TianHao65/ATOM/commit/4a284f1f286fe32be892ef6c54e065c3cb179783) | — |

## Evidence

[Raw reference trace](../perfetto/integrated-20261223/rank0-before.trace.json.gz) · [Raw optimized trace](../perfetto/integrated-20261223/rank0-after.trace.json.gz) · [Selection manifest](../perfetto/integrated-20261223/capture-manifest.json) · [Four-rank digests and step timings](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/kernels.json) · [GSM8K and PTL](../serving/README.md#validation)

The CSV files use `before` for `9a33bc0` and `after` for `274a5ee`. Sequence positions start at 1 within the forward. Each sequence row reports a median for that single position. The module and layer tables take medians after summing within each step. Perfetto reports `slice_spill_overlapping_complete_event` on import (26 and 27 respectively). The original traces retain these diagnostics. The selected GPU slices were checked against their timestamps and durations.
