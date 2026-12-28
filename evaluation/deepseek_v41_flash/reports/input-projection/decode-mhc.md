# Fuse decode mHC, RMSNorm and FP8 quantization

[Serving with both projection changes](../serving/integrated-20261223/README.md) · [Ordered input projection](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/input-projection/wqkv-a-mi308x.md)

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/qkv-input-tp4.md) · [S6 → S7 validation](../validation/README.md)

S7 fuses RMSNorm and per-token quantization in a single wave. The integrated path [uses four waves](decode-mhc-four-wave.md) to share the reduction work.

| Measurement | Before | After | Change |
|---|---:|---:|---:|
| Isolated µs per layer through `wqkv_a`, S7 | 29.035 | 26.894 | −7.38% |

Related build · [Three-operation query fusion](../serving/integrated-20261214/README.md). GSM8K validation for that specific build is pending.

**PTL was `Enabled / VECTOR,F8` on node 52 MI308X GPU 1.** [Device and ownership audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/isolated-benchmark-audit.json)

The original mHC reducer and per-token quantizer come from ROCm/AITER. The
TianHao65/ATOM experiment adds per-token FP8 output to the Triton reducer.
[ATOM attention input seam](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/model_ops/deepseek_v41/mhc_pre_delayed.py) ·
[Original AITER reducer](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/_triton_kernels/fusions/mhc_fused_post_pre_delayed_rmsnorm.py) ·
[Original AITER quantizer](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/csrc/kernels/quant_kernels.cu#L1223) ·
[Experimental reducer](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/qkv_quant_reducer.py) · [Report overview](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md)

## What

S6 runs the mHC/RMSNorm reducer and then a separate FP8 quantizer before
the A8W8 `wqkv_a` projection. S7 folds quantization into the single-wave
reducer. It keeps the BF16-rounded row for the Indexer and compressor,
uses the row's maximum absolute value to quantize it, and writes an
E4M3FNUZ row and one FP32 scale for `wqkv_a`. Both arms use the same
mHC split-K producer and preshuffled AITER GEMM.

The initial operator sweep also tested four waves. Its serving comparison
uses S8 as the baseline and appears under [Decode Four-Wave mHC Reduction](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/qkv-input-tp4.md#decode-four-wave-mhc-reduction).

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

The single-wave change saved approximately 85.6 µs across 40 isolated
layer calls. The table includes only matched rounds that finished before
the last sample with no foreign GPU context. Later samples recorded
another process. [Round timings and validation](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/decode-qkv.json) ·
[Initial tile sweep](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/initial-sweep.json)

In the S6 100K/24 traces, GPU work for the mHC-to-`wqkv_a`
chain across 40 layers was approximately 1.25–1.26 ms per Decode replay
on each rank. The separate FP8 input quantizer accounted for about
0.19 ms of that GPU work.
[S6 serving profile](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/csa-hip-tp4.md#prefill-csa-tp4-serving) ·
[Operator benchmark](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/bench_decode_qkv.py)

## Validation

- The single-wave candidate matched the residual, gates, BF16 output, all
  225,280 FP8 bytes, one FP32 scale per row, and `wqkv_a` output over 40
  checkpoint layers and four all-zero rows. The all-zero row uses the same
  `0xff` FP8 byte and zero FP32 scale as AITER.
- The four-wave variant had a maximum gate difference of `1.19e-7`.
  S7 uses the single-wave reducer.
- Isolated graph replay matched eager output. The staged ATOM overlay
  targets M1 Decode with the same per-token FP8 projection.
  [ATOM dispatch patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/atom-decode-dispatch.patch) ·
  [Numerical results](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/decode-qkv.json)
- In the full 3-shot GSM8K evaluation (C1, temperature 0, 256-token cap),
  S6 and S7 each scored 1,218/1,319 strict (92.34%) and 1,217/1,319
  flexible (92.27%). The evaluation log records the M1 Decode graph
  bucket. The 100K serving traces below identify the fused projection path.
  [GSM8K protocol, scores and checksummed question and PTL evidence](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/gsm8k/stage-accuracy.json)

### Serving impact

The matched 100K/1.5K TP4 C1 comparison on node 34, GPUs 0–3, used PTL
`Enabled / VECTOR,F8`. From S6 to S7, P50 TPOT
went from 6.553 to 6.236 ms/token (−4.85%) and P50 ETE from 10.284 to
9.804 s (−4.67%). All eight paired output hashes matched. The standalone
FP8 quantizer's 40 launches per Decode replay were absent on all four
ranks, and GPU work for the input projection chain fell by 0.159–0.168 ms
per replay across the ranks.
[Matched serving report and Perfetto](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/serving/attention-projections-tp4-100k.md)
