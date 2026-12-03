# DeepSeek-V4.1-Flash serving and operator performance

**All reported benchmarks used MI308X GPUs with PTL `Enabled / VECTOR,F8`.**

[Cumulative serving results](#attention-follow-up-100k-serving) · [Operator reports](#operator-reports) · [Prior serving comparisons](#combined-tp4-serving)

## Attention follow-up 100K serving

DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, TP4 C1, DSpark off, BF16 KV,
FP8 index cache. Each arm timed eight 100K input / 1.5K output requests with
89,984 cached input tokens per request. The December 1–3 reference runs used
node 52, GPUs 0–3, with the profiler off.

Each step keeps the earlier operators enabled. Repeated stage numbers show
independent control starts for the next comparison. S2 and S4 were measured
as separate starts on the same GPU quartet and timed prompts.

| Stage | Module and added operation | Operator report | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s | Measurement |
|---|---|---|---:|---:|---:|---:|---|
| S0 | Original ATOM | — | 613.67 | 7.411 | 11.727 | 126.67 | [Dec 1 control for S1](operators/fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json) |
| S1 | MoE · Fused A8W4 routed expert compute and TP reduction | [Fused A8W4 MoE](operators/fused-moe/fused-a8w4-moe-tp4.md#end-to-end-serving) | 594.47 | 6.937 | 10.988 | 134.85 | [Dec 1 matched S0/S1](operators/fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json) |
| S2 | Indexer · Decode Wave-Ballot Top-k | [Decode Top-k](operators/indexer-topk/indexer-topk-tp4.md#cumulative-tp4-serving-steps) | 588.77 | 6.838 | 10.836 | 137.20 | [Dec 3 isolated-stage run](evidence/operator-steps/decode-indexer-topk.json) |
| S3 | CSA · HIP sparse attention and inverse RoPE | [HIP CSA and inverse RoPE](operators/sparse-attention/csa-hip-tp4.md#rank-0-profile) | 502.92 | 6.557 | 10.363 | 143.56 | [Dec 1 combined repeat](evidence/combined-tp4/repeat.json) |
| S3 | Control for Prefill Indexer and Decode output projection | — | 501.03 | 6.521 | 10.279 | 145.90 | [Dec 2 control for S5](evidence/attention-followup/paired-serving.json) |
| S4 | Indexer · Prefill TP4 query-row partitioning | [Prefill Indexer](operators/indexer-topk/indexer-topk-tp4.md#cumulative-tp4-serving-steps) | 464.07 | 6.737 | 10.589 | 141.71 | [Dec 3 isolated-stage run](evidence/operator-steps/prefill-indexer-row-partition.json) |
| S5 | Attention output projection · Decode grouped GEMV with fused FP8 quantization | [Output projection and FP8 quantization](operators/output-projection/woa-m1-tp4.md#serving-profile) | 457.63 | 6.303 | 9.908 | 151.28 | [Dec 2 matched S3/S5](evidence/attention-followup/paired-serving.json) |
| S5 | Control for Prefill contiguous sliding-window KV addressing | — | 459.79 | 6.463 | 10.157 | 115.38 | [Dec 3 control for S6, with request stalls](operators/sparse-attention/evidence/prefill-csa-study/serving/stream-gaps.json) |
| S6 | CSA · Prefill contiguous sliding-window KV addressing | [Prefill CSA](operators/sparse-attention/csa-hip-tp4.md#prefill-csa-tp4-serving) | 458.31 | 6.423 | 10.086 | 148.44 | [Dec 3 matched S5/S6](operators/sparse-attention/evidence/prefill-csa-study/serving/paired-serving.json) |

The Dec 1 combined run used the same cards and inputs as the historical S1
reference. The Dec 2 and Dec 3 pairs include an additional target-shape
warmup on each start. Use each pair's control to compare its serving
metrics. The Dec 2 comparison timed the Prefill Indexer and Decode projection
changes together. All eight pairs improved TTFT, TPOT, and ETE, with two
identical SSE output hashes. Model-level accuracy remains unmeasured.
[Full serving report and Perfetto](serving/tp4-100k.md)

The Dec 3 CSA trial saved **0.90–1.18 ms** of Prefill GPU work per rank.
Its control had a **6.092 s** first-token gap and several **4.675–6.871 s**
output gaps, which affected its throughput. [CSA serving trial](operators/sparse-attention/csa-hip-tp4.md#prefill-csa-tp4-serving) · [Gap telemetry](operators/sparse-attention/evidence/prefill-csa-study/serving/stream-gaps.json)

## Operator reports

### Attention

| Report | Verified operator result |
|---|---|
| [FP8 Indexer Scoring and Top-k Selection](operators/indexer-topk/indexer-topk-tp4.md) | In the 100K/24 profiles, eight Decode K512 selectors took 367.59 → 245.23 µs per replay, and six Prefill Indexer chains including candidate ID all-gather took 60.78 → 16.90 ms. These profiles came from separate comparisons. |
| [Compressed Sparse Attention (CSA)](operators/sparse-attention/csa-hip-tp4.md) | Direct addresses for contiguous sliding-window KV reduced the 60-call isolated Prefill benchmark by 1.69–1.77% across two seeds. |
| [Attention Output Projection and FP8 Quantization](operators/output-projection/woa-m1-tp4.md) | Rank-0 P50 `wo_a` and FP8 quantization GPU time across 40 layers went from 0.661 to 0.461 ms per M1 Decode replay. |

### Mixture of Experts

| Report | Verified operator result |
|---|---|
| [Fused MoE with A8W4 Routed Experts](operators/fused-moe/fused-a8w4-moe-tp4.md) | For TP4 H=5120, local I=576, E385 and K7, one Decode row took 32.99 → 24.94 µs from routed inputs through TP reduction in the checkpoint-layer probe. |

## Combined TP4 serving

The Dec 1 comparison covers the Original ATOM and fused MoE starts plus
two starts with Decode Top-k and HIP CSA enabled. The first combined start
had a 26.503 s output gap. The table above uses the independent repeat.
[Prior serving comparisons and run notes](serving/tp4-100k.md#combined-tp4-serving) · [First-start gap telemetry](evidence/combined-tp4/first-run-decode-gap.json)
