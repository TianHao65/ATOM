# DeepSeek-V4.1-Flash serving and operator performance

**MI308X measurements on this page used PTL `Enabled / VECTOR,F8`.**

[S0–S8 serving results](#attention-follow-up-100k-serving) · [Operator reports](#operator-reports) · [Prior serving comparisons](#combined-tp4-serving) · [MI325X 304 CU porting assessment (untested)](serving/attention-mi325x-304cu.md) · [Report standard](REPORT_STANDARD.md)

## Attention follow-up 100K serving

**S8, the latest cumulative stage,** reached **435.54 ms P50 TTFT**, **6.223 ms/token P50 TPOT**, **9.763 s P50 ETE** and **153.56 output tok/s**. Against S6 in the December 4 comparison, the two projection changes reduced TTFT by 5.11%, TPOT by 5.04% and ETE by 5.06%. Throughput covers all eight requests. The S6 run had a 2.24 s streaming gap. [S6–S8 serving results and Perfetto](serving/attention-projections-tp4-100k.md)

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

## Combined TP4 serving

- **December 1 · S0, S1 and S3.** The combined Decode Top-k, HIP CSA and fused MoE run used the same GPUs and inputs as the S0 and S1 references. Its first start had a 26.503 s streaming gap. The S3 row uses the independent repeat. [Combined serving results](serving/tp4-100k.md#combined-tp4-serving) · [Gap telemetry](evidence/combined-tp4/first-run-decode-gap.json)
- **December 2 · S3 → S5.** The matched run added Prefill Indexer row partitioning and Decode output projection together. TTFT, TPOT and ETE improved in all eight pairs. Two pairs produced identical SSE output hashes. [Serving comparison and Perfetto](serving/tp4-100k.md#benchmarking-and-profiling)
- **December 3 · S5 → S6.** Contiguous sliding-window KV addressing saved 0.90–1.18 ms of Prefill GPU work per rank. Both this comparison and the December 2 pair included a target-shape warmup on each start. [Prefill CSA serving trial](operators/sparse-attention/csa-hip-tp4.md#prefill-csa-tp4-serving)
