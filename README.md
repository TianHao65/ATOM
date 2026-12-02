# MI308X operator reports

**The reported benchmarks used AMD GPUs with PTL `Enabled / VECTOR,F8`.**
Each report starts with the tested devices and their PTL readbacks.

[Latest serving performance](#attention-follow-up-100k-serving) · [Operator reports](#operator-reports) · [Prior serving comparisons](#combined-tp4-serving)

## Attention follow-up 100K serving

**PTL was `Enabled / VECTOR,F8` on node 52 MI308X GPU 0–3 in both arms.**
Measured on 2026-12-02.

### What

The candidate adds TP4 query-row partitioning with a stable K512 ID
all-gather for Prefill layers 2, 8, and 14, plus a grouped Split-K
`wo_a` with fused per-token FP8 quantization for M1 Decode. Both arms
use Ballot, HIP CSA and M2 MoE. The split sweep favored the current HIP
schedules of 8 for SWA and 20 for CSA+SWA. [ATOM source delta](evidence/attention-followup/atom-attention.patch)

### Data

DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, MI308X gfx942, TP4 C1,
DSpark off, BF16 KV and FP8 index cache. The runtime used image `cfd987217fc4`,
ATOM `5f6bdb75` with overlays, AITER `ad0d5e20`, ROCm 7.2.4 and PyTorch 2.10.0.
Each independent start ran an arithmetic smoke check, a 90K prefix prime and
a 100K/1.5K warmup, followed by eight matched profiler-off requests. Every
timed request hit 89,984 cached tokens and generated 1,500 tokens.
[Paired requests and runtime receipts](evidence/attention-followup/paired-serving.json)

### Benchmarking and Profiling

| Concurrency | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) |
|---:|---|---|---|---|
| 1 | 145.90 → 151.28 (+3.69%) | 501.03 → 457.63 (−8.66%) | 6.521 → 6.303 (−3.34%) | 10.279 → 9.908 (−3.61%) |

The separate 100K/24 trace measured both Prefill chunks and 24 M1 Decode
graph replays. Rank 0 results below use GPU work from those traces.

| Target | Control → Candidate |
|---|---:|
| Six Prefill Indexer chains, including candidate ID all-gather | 60.78 → 16.90 ms |
| Decode `wo_a` and FP8 quantization, P50 sum over 40 layers | 0.661 → 0.461 ms per replay |
| Decode GPU graph span, P50 | 6.843 → 6.650 ms per replay |

The screenshots show the 8,192-token Prefill Indexer chain attributed to
layer 2 and the layer 0 output projection in Decode replay 13. The native
import diagnostics and SHA-256 digests appear in the capture manifest.
[Four-rank dispatch and kernel timings](evidence/attention-followup/attention-chains.json) · [Capture manifest](evidence/attention-followup/perfetto/capture-manifest.json)

#### Prefill

**Before**

![Prefill before](evidence/attention-followup/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-before.trace.json.gz&visStart=5321973600459566&visEnd=5321973618534312&table=slice&ts=5321973600959566&dur=12165887)

**After**

![Prefill after](evidence/attention-followup/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-after.trace.json.gz&visStart=5324468415395743&visEnd=5324468433470489&table=slice&ts=5324468415895743&dur=2981049)

#### Decode

**Before**

![Decode before](evidence/attention-followup/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-before.trace.json.gz&visStart=5321974110805217&visEnd=5321974110857736&table=slice&ts=5321974110820217&dur=12719)

**After**

![Decode after](evidence/attention-followup/perfetto/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-after.trace.json.gz&visStart=5324468879442761&visEnd=5324468879495280&table=slice&ts=5324468879457761&dur=6919)

### Validation

- All four ranks ran three score/select/gather chains in each measured
  Prefill chunk. The candidate ran 40 fused output projections per M1
  graph on each rank. The candidate uses the two tested Prefill shapes
  and the M1 Decode shape.
- The candidate improved TTFT, TPOT and ETE in each of the eight matched
  requests. Both arms passed the arithmetic smoke check. Two of eight
  paired random-input SSE output hashes matched exactly. Model-level
  accuracy remains unmeasured.
- All 132 PTL boundary and runtime snapshots qualified. The serving
  monitors sampled zero foreign GPU contexts on the selected GPUs. Both
  owned containers exited and port 28643 was released.

## Operator reports

| Report | Tested workloads |
|---|---|
| [Indexer top-k](operators/indexer-topk/indexer-topk-tp4.md) | DeepSeek-V4.1-Flash-1017 TP4 C1, stable K=512, 100K/150 Decode Ballot serving, FP8 Prefill TP4 row partition and 100K/24 profiles |
| [CSA sparse attention and inverse RoPE](operators/sparse-attention/csa-hip-tp4.md) | DeepSeek-V4.1-Flash-1017 TP4 C1, 100K/150 serving, 100K/24 profiling and isolated Decode batches 1/4/8 and M1 split sweep |
| [Fused A8W4 MoE](operators/fused-moe/luocheng-a8w4-moe.md) | DeepSeek-V4.1-Flash-1017-FP4PTPC, TP4 E385/K7 at M=1/2/4/8/2048, matched 100K/1.5K C1 serving with M2 fused Decode |
| [M1 output projection](operators/output-projection/woa-m1-tp4.md) | TP4 rank 0, grouped BF16 projection and fused per-token FP8 quantization on MI308X |

## Combined TP4 serving

These are prior 100K/1.5K comparisons. The matched attention follow-up above
uses a separate control with an additional target-shape warmup.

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
