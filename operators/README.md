# DeepSeek-V4.1-Flash-1017 execution on MI308X

**Original ATOM (S0)** · Dec 1 · **Official main and latest build** · Dec 24, 2026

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

**Official main** · ROCm/ATOM [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522), measured Dec 24. Both starts passed the stability checks. The latest integration saved **3.315 s** per request vs. main and **4.241 s** vs. S0 at the median.

All runs used the same eight inputs. GPU sets, software versions, expert precision and warmup differed. S0 includes the slow first request (1.46 s TTFT). [Compare the three configurations](../serving/README.md#original-atom-and-latest-build)

<details>
<summary>Same-day comparisons for the Dec 23 projections and Dec 24 integration</summary>

The Dec 23 build reached **197.66 tok/s (+56.04% vs. S0)**. The table below uses each day’s own control to isolate the additional changes.

| Serving metric | [Dec 23 · Projections](../serving/README.md#december-23--ordered-input-and-fused-output) | [Dec 24 · Latest](../serving/integrated-20261224.md) |
|---|---:|---:|
| Output (tok/s) | 187.91 → **197.66** (+5.19%) | 193.59 → **200.55** (+3.60%) |
| TTFT P50 (ms) | 394.97 → **395.67** (+0.18%) | 399.39 → **398.80** (−0.15%) |
| TPOT P50 (ms) | 5.051 → **4.788** (−5.19%) | 4.899 → **4.726** (−3.54%) |
| QPS (req/s) | 0.125273 → **0.131771** (+5.19%) | 0.129061 → **0.133703** (+3.60%) |
| E2E P50 (s) | 7.966 → **7.575** (−4.91%) | 7.743 → **7.486** (−3.32%) |

Each column shows the same-day baseline → optimized result. Dec 23 averages two starts per build on GPUs 0–3. Dec 24 uses the stable repeat on GPUs 2–5.

</details>

The Dec 23 build pairs a dedicated FP8 `wqkv_a` kernel with fused `wo_a` reduction, FP8 quantization and `wo_b`. The Dec 24 build adds Q/KV prefetch, packed attention mHC weights, FP8 reuse in GateUp and K512 candidate reuse.

[Report home](../README.md) · [December 24 serving and profiles](../serving/integrated-20261224.md) · [December 23 serving](../serving/README.md#december-23--ordered-input-and-fused-output) · [Input projection](input-projection/wqkv-a-mi308x.md) · [Output projection](output-projection/wo-ab-mi308x.md) · [Layer 10](#layer-10) · [Evidence](#evidence)

**December 24 · Combined profile.** The matched 100K profiles show 690 kernels per decode step, down from 691, and a forward span of 4,565–4,570 µs across rank medians, down from 4,793–4,798 µs. [Per-module times and dispatch](../serving/integrated-20261224.md)

**December 24 · Individual ATOM PRs.** The stable runs against main show 7.74% lower TTFT for #4384, 3.06% lower TPOT for #4385 and 0.52% higher throughput for #4386. [All starts](../serving/pr-main-20261224.md#all-starts) · [PR head GSM8K and dispatch](../serving/pr-main-20261224.md#pr-head-switch-validation)

**December 23, 2026 · TP4 · C1.** The input projection keeps one launch per layer and runs faster. The output projection removes one launch in each of 40 layers. Together the changes take the model forward from **731 to 691 kernels** per rank. The [100K/1.5K serving test](../serving/README.md#december-23--ordered-input-and-fused-output) measured **187.91 → 197.66 output tokens/s**.

![Decode graph on four MI308X GPUs. Ordered wqkv_a replaces one FP8 GEMM. The output chain keeps packed wo_a and combines two launches into wo_b.](../serving/decode-20261223.png)

## Reading the profile

[DeepSeek-V4.1-Flash-1017-FP4PTPC](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/tree/97cc9b32c970864edce0f3fc186d3042b04e3a36) · MI308X × 4 · PTL `Enabled / VECTOR,F8` · TP4 · C1 · BF16 KV · FP8 index cache · Mixed A8W4 experts · Speculative decoding off

ATOM [`9a33bc0`](https://github.com/TianHao65/ATOM/commit/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d) → [`274a5ee`](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74) with AITER [`49a234a`](https://github.com/TianHao65/aiter/commit/49a234a9e08ca58f2ec0362d59ada9224bc13f5c) on both sides. [Code changes](https://github.com/TianHao65/ATOM/compare/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d...274a5eeda8852b99bf8d7a258a99e1ae4461cc74) · [Launch settings](https://github.com/TianHao65/ATOM/blob/cd23673a3ac483457087f338177db800bfb231ee/evaluation/deepseek_v41_flash/reports/serving/integrated-20261223/performance.json)

The 100K/24 trace captures 23 single-token decode steps per rank. For each step we follow the model forward's HIP graph launch to the GPU events and order them by timestamp. The layer numbers below are zero-based and inferred from the repeating mHC input sequence. The forward ends before the separate LM head and sampling work. [Prefill chunk sizes and control traces](../serving/README.md#prefill)

## Module timings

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

Both arms run [`qknr_kernel_0`](https://github.com/TianHao65/ATOM/blob/274a5eeda8852b99bf8d7a258a99e1ae4461cc74/atom/model_ops/deepseek_v41/decode_query_window.py) once per layer. It performs Q/KV RMSNorm, FP8 Q quantization, `wq_b`, Q RoPE and the KV-window write. Layer 0 still runs `_indptr_scan_all` and `_window_rows` once each. The [earlier query report](input-projection/wqb-rope-tp4.md) and the [December 18 comparison](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/reports/serving/integrated-20261218/README.md) document different stages of this work.

### Indexer and sparse attention

Eight layers execute a [fused FP8 Indexer query](https://github.com/TianHao65/aiter/blob/49a234a9e08ca58f2ec0362d59ada9224bc13f5c/csrc/kernels/dsv41_indexer_query.cu) and Wave-Ballot selection. Layers 2, 8, 14 and 20 also prepare compressed KV before `wqkv_a`. The other four Indexer layers convert selected IDs with `_lift_indices`. The [sparse attention kernels](https://github.com/TianHao65/aiter/blob/49a234a9e08ca58f2ec0362d59ada9224bc13f5c/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu) use eight splits for the first two layers and twenty for the remaining 38.

[Earlier Indexer tests](indexer-topk/indexer-topk-tp4.md) · [Earlier sparse attention tests](sparse-attention/csa-hip-tp4.md)

### Routing and experts

After attention TP reduction, mHC produces the MoE input. The [six-way router](https://github.com/TianHao65/ATOM/blob/274a5eeda8852b99bf8d7a258a99e1ae4461cc74/atom/model_ops/deepseek_v41/router_mi308x.py) scores 384 routed experts. [Top-6](https://github.com/TianHao65/aiter/blob/49a234a9e08ca58f2ec0362d59ada9224bc13f5c/csrc/include/topk_gating_kernels.cuh) selects six, with one additional shared expert. The [mixed MoE](fused-moe/fused-a8w4-moe-tp4.md) keeps MXFP4 routed and FP8 shared weights. Each layer launches GateUp with SwiGLU and Down with TP reduction.

## Implementation by module

This map includes earlier changes shared by both builds, including code outside the forward graph. Only ATOM `ef373a5`, `fad1d2f` and `274a5ee` differ in the December 23 pair. The short-prefix optimization is outside the 100K workload.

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
