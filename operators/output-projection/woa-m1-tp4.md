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

## Prefill BF16 Grouped Output Projection

**PTL was `Enabled / VECTOR,F8` on node 52 MI308X GPU 0.**
[Device and ownership audit](evidence/prefill/isolated-benchmark-audit.json)

ROCm/ATOM supplies the original BF16 `torch.bmm` path. ROCm/AITER supplies
the Triton grouped BMM. TianHao65/ATOM measured its tile configurations
with the TP4 Prefill geometry.
[Original ATOM projection](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/models/deepseek_v41/attention.py#L439-L468) ·
[Original AITER implementation](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gemm/batched/batched_gemm_bf16.py) ·
[Operator benchmark](evidence/prefill/bench_prefill_woa.py)

### What

The experimental Prefill dispatch writes the FP32 accumulation back to
the BF16 `[M,G,N]` backing tensor. The PTPC `wo_b` consumes that contiguous
tensor using its existing per-token FP8 quantization. A separate M1 Decode
dispatch handles the existing fused GEMV.

### Data

| Parameter | Setting |
|---|---|
| Checkpoint | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, TP4 rank 0 |
| Device and runtime | MI308X gfx942, 80 CUs, image `cfd987217fc4`, ROCm 7.2.4, PyTorch 2.10.0, AITER `ad0d5e20` |
| Main shapes | `G=2, N=1024, K=4096` per rank. `M=8192` and `M=2048` with 1,952 live rows |
| Bounded replay checks | `M=128` and the final `M=1` query |
| Operands | 40 real rank-local checkpoint weight slices dequantized to BF16 using the ATOM loader's conversion, plus seeded BF16 inputs |
| Layout | `X[M,G,K]`, `W[G,N,K]`, `Y[M,G,N]` with contiguous backing tensors and transposed views at the existing BMM call |
| Timing | Alternating GPU-event rounds, with 40 rotating weights per graph replay |

### Benchmarking and Profiling

| Rows (live) | Timed operation | S6 (µs/call) | Tuned Triton (µs/call) | Change |
|---|---|---:|---:|---:|
| 8,192 (8,192) | BF16 `wo_a` | 1,534.919 | **713.148** | **−53.54%** |
| 8,192 (8,192) | `wo_a` and per-token FP8 quantization | 1,575.694 | **735.446** | **−53.33%** |
| 2,048 (1,952) | BF16 `wo_a` | 391.984 | **190.466** | **−51.41%** |
| 2,048 (1,952) | `wo_a` and per-token FP8 quantization | 400.081 | **197.635** | **−50.60%** |

The final confirmation used five paired rounds of four graph replays. The
18 timing guard samples contained no foreign GPU contexts. Both sizes use
a 128×128×64 tile, four waves and two stages. The 8,192-row tuning uses an
eight-row tile group and a 32-wide MFMA instruction. The 2,048-row tuning
uses a four-row tile group and a 16-wide MFMA instruction. The standalone
gains across the historical 20 calls per chunk correspond to about 20.47 ms
of isolated BMM GPU work. [Round timings and exact configs](evidence/prefill/prefill-woa.json) ·
[Initial tile sweep](evidence/prefill/initial-sweep.json)

The original December 3 100K/24 S6 rank-0 profile recorded 20 large-chunk
CK BMM calls totaling approximately 30.82 ms. The 2,048-row chunk contributed
another 8.02 ms in its 20 CK BMM calls. [S6 serving profile](../sparse-attention/csa-hip-tp4.md#prefill-csa-tp4-serving)

### Validation

- On six checkpoint layers, the maximum relative RMSE was `3.77e-5`
  for BF16 outputs and `2.87e-4` after dequantizing the FP8 outputs.
  All padded output rows were zero, and the largest relative scale
  error was 0.461%.
- The staged adapter dispatches the new kernel at the two measured
  Prefill sizes. The initial sweep favored the existing path at the
  128-row replay and final one-query shapes.
- The validation uses isolated graph replay. [ATOM dispatch patch](evidence/prefill/atom-prefill-dispatch.patch) ·
  [Numerical checks](evidence/prefill/prefill-woa.json)

### Serving impact

The matched 100K/1.5K TP4 C1 run on node 34, GPUs 0–3, used PTL
`Enabled / VECTOR,F8` and kept the Decode Q/KV optimization in both arms.
Prefill `wo_a` reduced P50 TTFT from 456.90 to 435.54 ms (−4.67%) and
P50 ETE from 9.804 to 9.763 s (−0.41%). The 100K/24 traces show 20 tuned
BMM launches per chunk per rank. GPU work for `wo_a` and FP8 quantization
across the two chunks went from 40.08–40.13 to 19.57–19.70 ms per rank.
[Matched serving report and Perfetto](../../serving/attention-projections-tp4-100k.md)
