# DeepSeek-V4.1-Flash performance reports

**All reported benchmarks used MI308X GPUs with PTL `Enabled / VECTOR,F8`.**

[Latest serving performance](#attention-follow-up-100k-serving) · [Operator reports](#operator-reports) · [Prior serving comparisons](#combined-tp4-serving)

## Attention follow-up 100K serving

Measured on **2026-12-02** with DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`
on node 52, GPU 0–3, TP4 C1, DSpark off, BF16 KV and FP8 index cache.
Each arm ran eight matched 100K input / 1.5K output requests with 89,984
cached input tokens per request.

| Configuration | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s |
|---|---:|---:|---:|---:|
| Ballot + HIP CSA + M2 MoE | 501.03 | 6.521 | 10.279 | 145.90 |
| Baseline + TP4 Prefill Indexer row partition + fused M1 output projection | 457.63 | 6.303 | 9.908 | 151.28 |
| Change | **−8.66%** | **−3.34%** | **−3.61%** | **+3.69%** |

All eight pairs improved TTFT, TPOT, and ETE. Two of eight pairs had identical
SSE output hashes. Model-level accuracy remains unmeasured.
[Full serving report and Perfetto](serving/tp4-100k.md) · [Paired benchmark data](evidence/attention-followup/paired-serving.json)

The 2026-12-03 Prefill CSA trial saved **0.90–1.18 ms** of Prefill GPU work
across the four ranks. Matched P50 TTFT moved from **459.79 to 458.31 ms**
and P50 ETE from **10.157 to 10.086 s**. The control had several streaming
or first-token gaps. [Prefill CSA serving trial](operators/sparse-attention/csa-hip-tp4.md#prefill-csa-tp4-serving)

## Operator reports

### Attention

| Report | Latest verified result |
|---|---|
| [FP8 Indexer Scoring and Top-k Selection](operators/indexer-topk/indexer-topk-tp4.md) | Six Prefill Indexer chains in the rank-0 profile, including candidate ID all-gather, took 60.78 → 16.90 ms. |
| [Compressed Sparse Attention (CSA)](operators/sparse-attention/csa-hip-tp4.md) | Direct addresses for contiguous sliding-window KV reduced the 60-call isolated Prefill benchmark by 1.69–1.77% across two seeds. |
| [Attention Output Projection and FP8 Quantization](operators/output-projection/woa-m1-tp4.md) | Rank-0 P50 `wo_a` and FP8 quantization GPU time across 40 layers went from 0.661 to 0.461 ms per M1 Decode replay. |

### Mixture of Experts

| Report | Latest verified result |
|---|---|
| [Fused MoE with A8W4 Routed Experts](operators/fused-moe/fused-a8w4-moe-tp4.md) | M2 reduced P50 ETE from 11.727 to 10.988 s in its matched 100K/1.5K comparison with TP4 E385/K7. |

## Combined TP4 serving

The earlier 100K/1.5K comparisons cover Original ATOM, M2-only and the first
two Ballot + HIP CSA + M2 runs. The latest matched comparison uses a fresh
combined baseline and a 100K/1.5K warmup in each arm.
[Prior serving comparisons and run notes](serving/tp4-100k.md#combined-tp4-serving)
