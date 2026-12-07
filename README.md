# DeepSeek-V4.1-Flash serving and operator performance

**All reported benchmarks used MI308X GPUs with PTL `Enabled / VECTOR,F8`.**

[Latest attention experiments](#attention-projection-and-collective-experiments) · [S8 attention follow-up](#s8-attention-follow-up) · [Cumulative serving results](#attention-follow-up-100k-serving) · [S6–S8 attention projections](serving/attention-projections-tp4-100k.md) · [Operator reports](#operator-reports) · [Prior serving comparisons](#combined-tp4-serving) · [Report standard](REPORT_STANDARD.md)

## Attention Projection and Collective Experiments

Each December 7 trial adds one variant to S8 with four-wave Decode mHC.
The pairs used node 52 GPUs 0–3, MI308X TP4 C1, DSpark off, BF16 KV,
FP8 index cache and eight matched 100K/1.5K requests. Each request had
89,984 cached input tokens. GSM8K used independent starts on node 34 with
the full 1,319-question split. PTL was `Enabled / VECTOR,F8` in both suites.

| Added operation | Operator report | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s | GSM8K strict / flex |
|---|---|---:|---:|---:|---:|---:|
| Decode · FP8 query projection with Q RoPE | [Query projection](operators/input-projection/wqb-rope-tp4.md#end-to-end-serving) | 439.08 → 433.85 | 6.373 → 6.336 | 9.997 → 9.940 | 150.11 → 150.85 | 92.87% / 92.80% → 92.87% / 92.80% |
| **Decode · FP8 query projection with Q RoPE and KV window write** | [Query projection and KV write](operators/input-projection/wqb-rope-tp4.md#end-to-end-serving) | **438.56 → 439.23** | **6.316 → 6.203** | **9.911 → 9.735** | **151.30 → 153.70** | 92.87% / 92.80% → 92.87% / 92.80% |
| Prefill · 20 MiB output projection RCCL reduction | [Output projection reduction](operators/output-projection/wo-b-tp4.md#end-to-end-serving) | 439.08 → 436.45 | 6.373 → 6.191 | 9.997 → 9.724 | 150.11 → 154.24 | 92.87% / 92.80% → 92.87% / 92.80% |

The combined Decode launch improved TPOT and ETE in all eight matched
requests and reproduced all eight output hashes. The Prefill RCCL trace
saved 0.241–0.462 ms/rank over the 20 target reductions. All eight long
output hashes changed in that comparison. GSM8K exercised the regular
Prefill path because the prompts were shorter than the target shape.
[Independent control restart](evidence/attention-next/control-repeat.json)

At operator level, [Decode CSA split-KV layouts](operators/sparse-attention/csa-hip-tp4.md#decode-split-kv-combine-layout)
regressed the 40-layer weighted workload. [Prefill tiled exact K512](operators/indexer-topk/indexer-topk-tp4.md#prefill-tiled-fp8-scoring-and-exact-k512)
reduced score scratch and increased latency. The output projection report
also covers the [Decode and 80 MiB Prefill alternatives](operators/output-projection/wo-b-tp4.md#benchmarking-and-profiling).

## S8 Attention Follow-up

On December 7, each operation was enabled independently on S8. The
100K/1.5K performance comparisons use eight matched TP4 C1 requests
on node 52 GPUs 4–7. Full GSM8K scores come from independent server starts
on node 34 GPUs 4–7. Both hosts had PTL `Enabled / VECTOR,F8`.

| Added operation | Operator report | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s | GSM8K strict / flex |
|---|---|---:|---:|---:|---:|---:|
| Prefill CSA · Full-prefix KV traversal | [Prefill CSA](operators/sparse-attention/csa-hip-tp4.md#prefill-full-prefix-kv-traversal) | 437.91 → 427.24 | 6.459 → 6.315 | 10.119 → 9.893 | 142.85 → 151.97 | 92.34% / 92.27% → 92.34% / 92.27% |
| Decode input projection · Four-wave mHC reduction | [Decode mHC](operators/input-projection/qkv-input-tp4.md#decode-four-wave-mhc-reduction) | 437.91 → 436.56 | 6.459 → 6.384 | 10.119 → 10.011 | 142.85 → 149.84 | 92.34% / 92.27% → 92.87% / 92.80% |

The S8 start had a 2.94 s streaming gap. Output throughput includes every
timed request. Each operator report links the matched
trace, GSM8K scores and validation receipts.

## Attention follow-up 100K serving

DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, TP4 C1, DSpark off, BF16 KV,
FP8 index cache. Each arm timed eight 100K input / 1.5K output requests with
89,984 cached input tokens per request. S0–S5 use the December 1–3
measurements from node 52, GPUs 0–3. S6–S8 use the December 4
matched comparison on node 34, GPUs 0–3. The profiler was inactive during
timed requests.

Each step keeps the earlier operators enabled. S2 and S4 were measured as
separate starts on the same GPU quartet and timed prompts.

| Stage | Module and added operation | Operator report | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s | GSM8K exact match (strict / flex) |
|---|---|---|---:|---:|---:|---:|---:|
| S0 | Original ATOM | — | 613.67 | 7.411 | 11.727 | 126.67 | 91.96% / 91.89% |
| S1 | MoE · Fused A8W4 routed expert compute and TP reduction | [Fused A8W4 MoE](operators/fused-moe/fused-a8w4-moe-tp4.md#end-to-end-serving) | 594.47 | 6.937 | 10.988 | 134.85 | 92.80% / 92.72% |
| S2 | Indexer · Decode Wave-Ballot Top-k | [Decode Top-k](operators/indexer-topk/indexer-topk-tp4.md#cumulative-tp4-serving-steps) | 588.77 | 6.838 | 10.836 | 137.20 | 92.80% / 92.72% |
| S3 | CSA · HIP sparse attention and inverse RoPE | [HIP CSA and inverse RoPE](operators/sparse-attention/csa-hip-tp4.md#rank-0-profile) | 502.92 | 6.557 | 10.363 | 143.56 | 92.72% / 92.65% |
| S4 | Indexer · Prefill TP4 query-row partitioning | [Prefill Indexer](operators/indexer-topk/indexer-topk-tp4.md#cumulative-tp4-serving-steps) | 464.07 | 6.737 | 10.589 | 141.71 | 92.72% / 92.65% |
| S5 | Attention output projection · Decode grouped GEMV with fused FP8 quantization | [Output projection and FP8 quantization](operators/output-projection/woa-m1-tp4.md#serving-profile) | 457.63 | 6.303 | 9.908 | 151.28 | 93.86% / 93.78% |
| S6 | CSA · Prefill contiguous sliding-window KV addressing | [Prefill CSA](operators/sparse-attention/csa-hip-tp4.md#prefill-csa-tp4-serving) | 458.98 | 6.553 | 10.284 | 139.48 | 92.34% / 92.27% |
| S7 | Attention input projection · Decode mHC/RMSNorm with fused FP8 quantization | [Decode Q/KV input projection](operators/input-projection/qkv-input-tp4.md#serving-impact) | 456.90 | 6.236 | 9.804 | 152.86 | 92.34% / 92.27% |
| S8 | Attention output projection · Prefill BF16 grouped BMM | [Prefill output projection](operators/output-projection/woa-m1-tp4.md#serving-impact) | 435.54 | 6.223 | 9.763 | 153.56 | 92.34% / 92.27% |

GSM8K uses all 1,319 test questions, 3-shot prompts, C1, and greedy decoding
with a 256-token generation cap. [GSM8K scores and run evidence](evidence/gsm8k/stage-accuracy.json)
The short GSM8K prompts kept the original Prefill Indexer and Prefill `wo_a` paths in S8.
S1 and S6 use their single-server repeats. The evidence includes the earlier short-output trials and the PTL rejection of the initial S3 trial.

S8 reduced P50 TTFT by **5.11%**, P50 TPOT by **5.04%** and P50 ETE
by **5.06%** versus the matched S6 start. S6 had a 2.24 s streaming gap.
Throughput includes every timed request.
[December 4 serving report and Perfetto](serving/attention-projections-tp4-100k.md)

The Dec 1 combined run used the same cards and inputs as the historical S1
reference. The Dec 2 and Dec 3 pairs include an additional target-shape
warmup on each start. Use each pair's control to compare its serving
metrics. The Dec 2 comparison timed the Prefill Indexer and Decode projection
changes together. All eight pairs improved TTFT, TPOT, and ETE, with two
identical SSE output hashes.
[Full serving report and Perfetto](serving/tp4-100k.md)

The Dec 3 CSA trial saved **0.90–1.18 ms** of Prefill GPU work per rank.
[CSA serving trial and run notes](operators/sparse-attention/csa-hip-tp4.md#prefill-csa-tp4-serving)

## Operator reports

### Attention

| Report | Verified operator result |
|---|---|
| [FP8 Indexer Scoring and Top-k Selection](operators/indexer-topk/indexer-topk-tp4.md) | In the 100K/24 profiles, eight Decode K512 selectors took 367.59 → 245.23 µs per replay, and six Prefill Indexer chains including candidate ID all-gather took 60.78 → 16.90 ms. These profiles came from separate comparisons. |
| [Compressed Sparse Attention (CSA)](operators/sparse-attention/csa-hip-tp4.md) | Direct addresses for contiguous sliding-window KV reduced the 60-call isolated Prefill benchmark by 1.69–1.77% across two seeds. |
| [Attention Output Projection and FP8 Quantization](operators/output-projection/woa-m1-tp4.md) | Rank-0 P50 `wo_a` and FP8 quantization GPU time across 40 layers went from 0.661 to 0.461 ms per M1 Decode replay. |
| [Decode Q/KV Input Projection and FP8 Quantization](operators/input-projection/qkv-input-tp4.md) | M1 isolated mHC through `wqkv_a` was 29.035 → 26.894 µs/layer with the single-wave reducer. |
| [Decode FP8 Query Projection with Q RoPE and KV Window Write](operators/input-projection/wqb-rope-tp4.md) | Combined `wq_b`, Q rotation and KV write took 8.781 → 5.956 µs/layer with the final ABI. |
| [TP4 Attention Output Projection All-Reduce](operators/output-projection/wo-b-tp4.md) | 20 MiB Prefill reduction took 277.797 → 257.468 µs at the target BF16 shape. |
| [Prefill BF16 Grouped Output Projection](operators/output-projection/woa-m1-tp4.md#prefill-bf16-grouped-output-projection) | Isolated `wo_a` and FP8 quantization were 1,575.694 → 735.446 µs/call at 8,192 rows and 400.081 → 197.635 µs/call at 2,048 rows. |

### Mixture of Experts

| Report | Verified operator result |
|---|---|
| [Fused MoE with A8W4 Routed Experts](operators/fused-moe/fused-a8w4-moe-tp4.md) | For TP4 H=5120, local I=576, E385 and K7, one Decode row took 32.99 → 24.94 µs from routed inputs through TP reduction in the checkpoint-layer probe. |

## Combined TP4 serving

The Dec 1 comparison covers the Original ATOM and fused MoE starts plus
two starts with Decode Top-k and HIP CSA enabled. The first combined start
had a 26.503 s output gap. The table above uses the independent repeat.
[Prior serving comparisons and run notes](serving/tp4-100k.md#combined-tp4-serving) · [First-start gap telemetry](evidence/combined-tp4/first-run-decode-gap.json)
