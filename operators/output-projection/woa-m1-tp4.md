# M1 attention output projection on MI308X

**PTL was `Enabled / VECTOR,F8` on node 52 GPU 5.** The selected device
had 0% sampled utilization before launch, 297,623,552 bytes of VRAM in use,
and an empty GPU process inventory. All 169 guard samples confirmed the
required PTL readback with an empty foreign-process list. [Run evidence](evidence/woa-m1-audit.json)

## What

The C1 Decode `wo_a` projection takes BF16 inputs and reads BF16 weights in
the gfx942 path. The grouped Triton GEMV computes four output columns per
tile with four waves, FP32 accumulation, and a full 4,096-element reduction.
A second candidate uses two 2,048-element tiles along K and combines the
FP32 partials before BF16 rounding and E4M3FNUZ quantization in an eight-wave
epilogue. It supplies one FP32 scale across the 2,048 outputs, as required
by the existing PTPC `wo_b` input. [Kernel](evidence/dsv41_woa.py) · [Serving adapter generator](evidence/stage_woa.py)

## Data

| Parameter | Setting |
|---|---|
| Checkpoint | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, TP4 rank 0 |
| Device and runtime | MI308X gfx942, 80 CUs, physical GPU 5, image `cfd987217fc4`, PyTorch 2.10.0, ROCm 7.2.4, Triton 3.8.0 |
| Per-rank `wo_a` | `G=2, M=1, N=1024, K=4096`, contiguous `[M,G,K]` input, `[G,N,K]` weights, and `[M,G,N]` output |
| Weights and activations | 40 rank-local checkpoint tensors dequantized from E4M3/E8M0 with the ATOM BF16 conversion, 640 MiB, one seeded synthetic BF16 activation per layer |
| Timing | Median of seven alternating GPU-event rounds, 64 graph replays of 40 calls per round, preallocated outputs |

## Benchmarking and Profiling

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

## Validation

- The selected BF16 GEMV agreed at the bit level on 12,285 of 12,288 output
  values across six sampled layers. The largest absolute error was
  `3.052e-5`, and the largest relative RMSE was `3.696e-7`.
- The Split-K candidate matched all 12,288 FP8 bytes and all six FP32 scales
  against the separate baseline projection and quantization.
- PTL readbacks matched before and after testing. Cleanup confirmed the
  owned container and GPU processes had exited. [Numeric and cleanup audit](evidence/woa-m1-audit.json)

[Attention follow-up 100K serving results](../../README.md#attention-follow-up-100k-serving)
