# Attention Output Projection and FP8 Quantization

**PTL was `Enabled / VECTOR,F8` on node 52 MI308X GPU 5 for the isolated
operator and GPUs 0–3 for serving.** All 169 operator guard samples had
qualifying PTL and an empty foreign-process list. [Operator device audit](evidence/woa-m1-audit.json) · [Serving device audit](../../evidence/attention-followup/paired-serving.json)

The baseline projection comes from ROCm/ATOM. TianHao65/ATOM contributed
the tested grouped GEMV and fused FP8 quantization. [Original ATOM output projection](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/models/deepseek_v41/attention.py#L425-L453) · [Tested Triton grouped GEMV](evidence/dsv41_woa.py#L12) · [Tested Split-K combine and FP8 quantization](evidence/dsv41_woa.py#L27)

## What

The C1 Decode `wo_a` projection takes BF16 inputs and reads BF16 weights in
the gfx942 path. The grouped Triton GEMV computes four output columns per
tile with four waves, FP32 accumulation, and a full 4,096-element reduction.
A second candidate uses two 2,048-element tiles along K and combines the
FP32 partials before BF16 rounding and E4M3FNUZ quantization in an eight-wave
epilogue. It supplies one FP32 scale across the 2,048 outputs, as required
by the existing PTPC `wo_b` input. The serving candidate enables this fused
path for the measured TP4 M1 Decode geometry after HIP attention with fused
inverse RoPE. [ATOM serving adapter patch](../../evidence/attention-followup/atom-attention.patch) · [Serving adapter generator](evidence/stage_woa.py)

## Data

| Parameter | Setting |
|---|---|
| Checkpoint | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, TP4 rank 0 |
| Device and runtime | MI308X gfx942, 80 CUs, physical GPU 5, image `cfd987217fc4`, PyTorch 2.10.0, ROCm 7.2.4, Triton 3.8.0 |
| Per-rank `wo_a` | `G=2, M=1, N=1024, K=4096`, contiguous `[M,G,K]` input, `[G,N,K]` weights, and `[M,G,N]` output |
| Weights and activations | 40 rank-local checkpoint tensors dequantized from E4M3/E8M0 with the ATOM BF16 conversion, 640 MiB, one seeded synthetic BF16 activation per layer |
| Serving | TP4 C1, DSpark off, BF16 KV cache, FP8 index cache, one independent start per arm, eight matched 100K/1.5K requests per start with 89,984 cached input tokens |
| Serving profile | Separate 100K/24 request per arm, two Prefill chunks and 24 M1 Decode graph replays per rank |
| Isolated timing | Median of seven alternating GPU-event rounds, 64 graph replays of 40 calls per round, preallocated outputs |

## Benchmarking and Profiling

### Isolated operator

| Timed operation | Implementation | One repeated weight (µs) | Cycling 40 weights (µs) | Cycling latency change |
|---|---|---:|---:|---:|
| BF16 `wo_a` | `torch.bmm` | 10.711 | 11.771 | — |
| BF16 `wo_a` | AITER skinny GEMV, two group launches | 51.854 | 52.252 | +343.92% |
| BF16 `wo_a` | Triton grouped GEMV | 5.392 | **6.981** | **−40.69%** |
| `wo_a` and per-token FP8 quantization | `torch.bmm` and AITER quantization | 12.873 | 14.041 | — |
| `wo_a` and per-token FP8 quantization | Triton Split-K with fused quantization | 7.802 | **9.067** | **−35.42%** |

The cycling measurements read all 40 weight tensors in model order using a
single-GPU harness. Both fused kernels and the separate baseline quantizer are
included in their respective timings. [Per-round measurements and benchmark](evidence/woa-m1-audit.json) · [Benchmark source](evidence/bench_woa.py)

### Serving profile

Against Ballot + HIP CSA + M2 MoE, the candidate reduced rank-0 P50 GPU
time for `wo_a` and FP8 quantization across all 40 layers from **0.661 to
0.461 ms per M1 Decode replay**. The 100K/1.5K serving comparison includes
this projection and Prefill Indexer row partitioning. [Four-rank kernel audit](../../evidence/attention-followup/attention-chains.json) · [Combined serving results](../../README.md#attention-follow-up-100k-serving)

### Perfetto

These rank-0 captures use the complete 100K/24 serving traces. The Prefill
pair shows the projection at 8,192 query tokens and context 98,048. Both
arms use CK grouped BF16 BMM and separate quantization for this shape.
The Decode pair shows the projection at M1 on graph replay 13. The first
HIP attention call and projection order identify layer 0 in both phases.
Each selected chain includes `wo_b`. [Capture manifest and original trace hashes](evidence/perfetto/capture-manifest.json)

#### Prefill

**Before**

![Prefill before](evidence/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-before.trace.json.gz&visStart=5321973571012570&visEnd=5321973573263257&table=slice&ts=5321973571162570&dur=1558886)

**After**

![Prefill after](evidence/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-after.trace.json.gz&visStart=5324468385866480&visEnd=5324468388117167&table=slice&ts=5324468386016480&dur=1549484)

#### Decode

**Before**

![Decode before](../../evidence/attention-followup/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-before.trace.json.gz&visStart=5321974110805217&visEnd=5321974110857736&table=slice&ts=5321974110820217&dur=12719)

**After**

![Decode after](../../evidence/attention-followup/perfetto/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-after.trace.json.gz&visStart=5324468879442761&visEnd=5324468879495280&table=slice&ts=5324468879457761&dur=6919)

## Validation

- The selected BF16 GEMV agreed at the bit level on 12,285 of 12,288 output
  values across six sampled layers. The largest absolute error was
  `3.052e-5`, and the largest relative RMSE was `3.696e-7`.
- The Split-K candidate matched all 12,288 FP8 bytes and all six FP32 scales
  against the separate baseline projection and quantization. Serving
  traces confirmed 40 fused output projections in every M1 replay on all
  four ranks. The combined serving comparison had 2/8 matching SSE output
  hashes. Model-level accuracy remains unmeasured.
- PTL readbacks matched before and after testing. Cleanup confirmed the
  owned container and GPU processes had exited. [Numeric and cleanup audit](evidence/woa-m1-audit.json)
