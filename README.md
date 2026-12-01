# MI308X operator reports

**The reported benchmarks used AMD GPUs with PTL `Enabled / VECTOR,F8`.**
Each report starts with the tested devices and their PTL readbacks.

| Report | Tested workloads |
|---|---|
| [Indexer top-k](operators/indexer-topk/indexer-topk-tp4.md) | DeepSeek-V4.1-Flash-1017 TP4 C1, stable K=512, 100K/150 serving and 100K/24 profiling |
| [CSA sparse attention and inverse RoPE](operators/sparse-attention/csa-hip-tp4.md) | DeepSeek-V4.1-Flash-1017 TP4 C1, 100K/150 serving, 100K/24 profiling and isolated Decode batches 1/4/8 |
| [Fused A8W4 MoE](operators/fused-moe/luocheng-a8w4-moe.md) | DeepSeek-V4.1-Flash-1017-FP4PTPC, TP4 E385/K7 at M=1/2/4/8/2048, matched 100K/1.5K C1 serving with M2 fused Decode |

## Combined TP4 serving

The combined configuration enables Ballot for the stable K512 Indexer
Top-k sites, HIP CSA with inverse RoPE, and M2 MoE. M2 uses ATOM TP
all-reduce during Prefill and fused TP reduction during Decode. The MoE
configuration is H5120, I576 per rank, E385 and K7.

All table entries use the same DeepSeek-V4.1-Flash-1017-FP4PTPC
checkpoint and node 52 GPU 0–3 with PTL `Enabled / VECTOR,F8`. The
workload is TP4 C1, DSpark off, BF16 KV, FP8 index cache, 100,000 input
tokens and 1,500 output tokens. Each start times eight requests with
89,984 cached tokens per request. Original ATOM and M2-only are
references from the previous session on the same GPUs.
[Reference requests and settings](operators/fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json)

| Configuration | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s |
|---|---:|---:|---:|---:|
| Original ATOM, prior reference | 613.67 | 7.411 | 11.727 | 126.67 |
| M2 only, prior reference | 594.47 | 6.937 | 10.988 | 134.85 |
| Ballot + HIP CSA + M2, first start | 505.57 | 6.762 | 10.648 | 106.48 |
| Ballot + HIP CSA + M2, independent repeat | 502.92 | 6.557 | 10.363 | 143.56 |

The repeat reduced P50 ETE by **11.63%** versus Original ATOM and
**5.68%** versus M2-only. Output throughput changed by **+13.33%** and
**+6.46%**, respectively. [Repeat timings and dispatch](evidence/combined-tp4/repeat.json)

The first start includes a 37.150 s request with a 26.503 s gap between
Decode output chunks. All eight requests contribute to the throughput
figure. All 14 samples during the gap reported qualifying PTL and zero
foreign GPU contexts, with zero GFX activity on all four GPUs in seven
samples. The gap occurred in a profiler-off timing request. The largest
output gap in the repeat was 89.374 ms.
[First start, timings and dispatch](evidence/combined-tp4/first-run.json) ·
[Decode gap telemetry](evidence/combined-tp4/first-run-decode-gap.json)

Separate 100K/24 profiles confirmed 24 M1 Decode replays per rank in each start.
Each replay executed eight K512 Ballot selectors, 40 HIP attention
split/combine pairs and 40 fused M2 Down calls. Layer 20 used the original
K2048 selector. Both starts passed the arithmetic smoke test and released
their containers and port. [First trace audit](evidence/combined-tp4/first-run.json) ·
[Repeat trace audit](evidence/combined-tp4/repeat.json)
