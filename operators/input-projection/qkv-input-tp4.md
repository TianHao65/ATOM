# Decode Q/KV Input Projection and FP8 Quantization

**PTL was `Enabled / VECTOR,F8` on node 52 MI308X GPU 1.** [Device and ownership audit](evidence/isolated-benchmark-audit.json)

The original mHC reducer and per-token quantizer come from ROCm/AITER. The
TianHao65/ATOM experiment adds per-token FP8 output to the Triton reducer.
[ATOM attention input seam](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/model_ops/deepseek_v41/mhc_pre_delayed.py) ·
[Original AITER reducer](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/_triton_kernels/fusions/mhc_fused_post_pre_delayed_rmsnorm.py) ·
[Original AITER quantizer](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/csrc/kernels/quant_kernels.cu#L1223) ·
[Experimental reducer](evidence/qkv_quant_reducer.py)

## What

The single-wave reducer keeps the BF16-rounded RMSNorm output for the
Indexer and compressor. It also finds the maximum absolute value of that
BF16 row and writes an E4M3FNUZ row and one FP32 scale for the existing
A8W8 `wqkv_a` projection. The mHC split-K producer and the matching
preshuffled AITER GEMM run in both arms.

## Data

| Parameter | Setting |
|---|---|
| Checkpoint | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, TP4 |
| Device and runtime | MI308X gfx942, 80 CUs, image `cfd987217fc4`, ROCm 7.2.4, PyTorch 2.10.0, AITER `ad0d5e20`, FlyDSL 0.5.3 |
| `wqkv_a` per rank | `M=1, N=1792, K=5120`, comprising 1,280 query and 512 KV output channels |
| mHC | 4 residual streams, 20 Sinkhorn iterations, RMSNorm epsilon `1e-20`, gate epsilon `1e-6`, 160 split-K partials, 1 wave in the S6 reducer |
| Inputs | 40 layers of actual mHC, RMSNorm and Q/KV checkpoint weights, seeded BF16 activations, post-mix path in 37 layers |
| Timing | GPU events around alternating M1 graph replays that cycle all 40 layers, 64 replays per arm per round |

## Benchmarking and Profiling

| Implementation | Paired graph rounds | S6 (µs/layer) | Candidate (µs/layer) | Change |
|---|---:|---:|---:|---:|
| Fused single-wave reducer | 9 | 29.035 | **26.894** | **−7.38%** |
| Fused four-wave reducer | 8 | 29.033 | 26.270 | −9.52% |

Timing uses the matched rounds that finished before the last empty GPU
ownership sample. A foreign process appeared during the later measurements.
The single-wave result saves approximately 85.6 µs across 40 isolated layer
calls. [Round timings and validation](evidence/decode-qkv.json) ·
[Initial tile sweep](evidence/initial-sweep.json)

In the December 3 S6 100K/24 traces, GPU work for the mHC-to-`wqkv_a`
chain across 40 layers was approximately 1.25–1.26 ms per Decode replay
on each rank. The separate FP8 input quantizer accounted for about
0.19 ms of that GPU work.
[S6 serving profile](../sparse-attention/csa-hip-tp4.md#prefill-csa-tp4-serving) ·
[Operator benchmark](evidence/bench_decode_qkv.py)

## Validation

- The single-wave candidate matched the residual, gates, BF16 output, all
  225,280 FP8 bytes, one FP32 scale per row, and `wqkv_a` output over 40
  checkpoint layers and four all-zero rows. The all-zero row uses the same
  `0xff` FP8 byte and zero FP32 scale as AITER.
- The four-wave variant had a maximum gate difference of `1.19e-7`.
  The serving overlay selects the single-wave reducer.
- Isolated graph replay matched eager output. The staged ATOM overlay
  targets M1 Decode with the same per-token FP8 projection.
  [ATOM dispatch patch](evidence/atom-decode-dispatch.patch) ·
  [Numerical results](evidence/decode-qkv.json)

### Serving impact

The matched 100K/1.5K TP4 C1 comparison on node 34, GPUs 0–3, used PTL
`Enabled / VECTOR,F8`. With the Decode projection enabled, P50 TPOT
went from 6.553 to 6.236 ms/token (−4.85%) and P50 ETE from 10.284 to
9.804 s (−4.67%). All eight paired output hashes matched. The standalone
FP8 quantizer's 40 launches per Decode replay were absent on all four
ranks, and GPU work for the input projection chain fell by 0.159–0.168 ms
per replay across the ranks.
[Matched serving report and Perfetto](../../serving/attention-projections-tp4-100k.md)
