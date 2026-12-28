# Decode Q/KV Input Projection and FP8 Quantization

**Fuse quantization into the mHC reducer.** S7 writes the FP8 row for `wqkv_a` alongside the BF16 row needed by the Indexer. This removes 40 quantizer launches per Decode step. [TPOT fell from 6.553 to 6.236 ms/token](#serving-impact) in the S6 → S7 serving test.

> **Next operation · input projection.** The ordered `wqkv_a` kernel consumes the FP8 row and took 250.123 µs across 40 layers on rank 0 in the projection comparison. [Current projection](wqkv-a-mi308x.md) · [Serving results](../../serving/README.md)

**PTL was `Enabled / VECTOR,F8` on node 52 MI308X GPU 1.** [Device and ownership audit](evidence/isolated-benchmark-audit.json)

The original mHC reducer and per-token quantizer come from ROCm/AITER. The
TianHao65/ATOM experiment adds per-token FP8 output to the Triton reducer.
[ATOM attention input seam](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/model_ops/deepseek_v41/mhc_pre_delayed.py) ·
[Original AITER reducer](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/_triton_kernels/fusions/mhc_fused_post_pre_delayed_rmsnorm.py) ·
[Original AITER quantizer](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/csrc/kernels/quant_kernels.cu#L1223) ·
[Experimental reducer](evidence/qkv_quant_reducer.py) · [Report overview](../../README.md)

## What

S6 runs the mHC/RMSNorm reducer and then a separate FP8 quantizer before
the A8W8 `wqkv_a` projection. S7 folds quantization into the single-wave
reducer. It keeps the BF16-rounded row for the Indexer and compressor,
uses the row's maximum absolute value to quantize it, and writes an
E4M3FNUZ row and one FP32 scale for `wqkv_a`. Both arms use the same
mHC split-K producer and preshuffled AITER GEMM.

The four-wave variant changes how the reducer divides the work. Its
serving comparison uses S8 as the control. See [Decode Four-Wave mHC Reduction](#decode-four-wave-mhc-reduction).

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
another process. [Round timings and validation](evidence/decode-qkv.json) ·
[Initial tile sweep](evidence/initial-sweep.json)

In the S6 100K/24 traces, GPU work for the mHC-to-`wqkv_a`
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
  S7 uses the single-wave reducer.
- Isolated graph replay matched eager output. The staged ATOM overlay
  targets M1 Decode with the same per-token FP8 projection.
  [ATOM dispatch patch](evidence/atom-decode-dispatch.patch) ·
  [Numerical results](evidence/decode-qkv.json)
- In the full 3-shot GSM8K evaluation (C1, temperature 0, 256-token cap),
  S6 and S7 each scored 1,218/1,319 strict (92.34%) and 1,217/1,319
  flexible (92.27%). The evaluation log records the M1 Decode graph
  bucket. The 100K serving traces below identify the fused projection path.
  [GSM8K protocol, scores and checksummed question and PTL evidence](../../evidence/gsm8k/stage-accuracy.json)

### Serving impact

The matched 100K/1.5K TP4 C1 comparison on node 34, GPUs 0–3, used PTL
`Enabled / VECTOR,F8`. From S6 to S7, P50 TPOT
went from 6.553 to 6.236 ms/token (−4.85%) and P50 ETE from 10.284 to
9.804 s (−4.67%). All eight paired output hashes matched. The standalone
FP8 quantizer's 40 launches per Decode replay were absent on all four
ranks, and GPU work for the input projection chain fell by 0.159–0.168 ms
per replay across the ranks.
[Matched serving report and Perfetto](../../serving/attention-projections-tp4-100k.md)

## Decode Four-Wave mHC Reduction

**PTL was `Enabled / VECTOR,F8` for all included measurements.**
TianHao65/ATOM adapted the single-token Triton reducer from AITER.
[Original reducer](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/_triton_kernels/fusions/mhc_fused_post_pre_delayed_rmsnorm.py) ·
[S8 fused reducer](evidence/qkv_quant_reducer.py) ·
[Four-wave dispatch patch](evidence/four-wave-s8/four-wave-reducer.patch)

### What

This follow-up starts from S8, which already uses the S7 single-wave
reducer. The candidate uses four waves per Decode token. Both arms use
the same producer, 160 split-K partials and 20 Sinkhorn iterations. The
reducer writes BF16 for the Indexer and compressor and E4M3FNUZ with one
FP32 scale for `wqkv_a`.

### Data

DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` ran on node 52 GPUs 4–7,
MI308X gfx942, TP4 C1, DSpark off, BF16 KV and FP8 index cache.
Both starts used ATOM `5f6bdb75` with S8 overlays, ROCm 7.2.4 and
AITER `ad0d5e20`. The single-token attention input has four residual
streams at H=5,120 and a per-rank projection with M=1, N=1,792
(1,280 Q and 512 KV), and K=5,120.

Each arm timed eight matched 100K input / 1.5K output requests with
89,984 cached input tokens per request after the target-shape warmup.
The separate 100K/24 captures covered 24 Decode graph replays per rank.
The operator sweep used the 40 checkpoint layers on node 52 GPU 5.
[Sweep and PTL audit](evidence/four-wave-s8/sweep-audit.json)

### Benchmarking and Profiling

| Workload | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s |
|---|---:|---:|---:|---:|
| 100K/1.5K, S8 → Four-wave mHC | 437.91 → 436.56 (−0.31%) | 6.459 → 6.384 (−1.15%) | 10.119 → 10.011 (−1.06%) | 142.85 → 149.84 (+4.90%) |

The throughput column includes a 2.94 s streaming gap in the baseline.
Across the other seven paired request windows, summed throughput was
148.07 → 149.82 tok/s. All eight pairs completed with full streams on
node 52, and three pairs had identical output hashes. The earlier node 34
attempt had GPU overlap and very short visible responses in five candidate
requests.
[Matched-run audit](../../evidence/attention-s8-followup/decode-mhc-serving-audit.json) ·
[Earlier attempt](../../evidence/attention-s8-followup/PTL34ATTNMHC-rejected-evidence.json)

| Operator workload | S8 → Four-wave mHC |
|---|---:|
| Isolated mHC and FP8 quantization | 16.461 → 15.820 µs/layer (−3.90%) |
| Isolated mHC through `wqkv_a` | 26.910 → 26.302 µs/layer (−2.26%) |
| Serving GPU work through `wqkv_a`, 40 layers per replay | 1.078–1.085 → 1.034–1.045 ms/rank |

The full operator chain improved in all nine isolated matched rounds.
The serving trace and compiled launch metadata show the intended M1
path at 64 threads per wave.
[Per-layer checks and timings](evidence/four-wave-s8/decode-qkv.json)

#### Perfetto

Rank 0, inferred layer 2 of Decode M1 replay 13.
[Capture manifest](https://raw.githubusercontent.com/TianHao65/ATOM/e1f9aa598d1bdb4d8751d4e083892533c1af2370/perfetto/attention-s8-followup-ptl52/decode-capture-manifest.json) ·
[Trace checksums](https://raw.githubusercontent.com/TianHao65/ATOM/e1f9aa598d1bdb4d8751d4e083892533c1af2370/perfetto/attention-s8-followup-ptl52/SHA256SUMS)

**Before · S8**

![Decode before](https://raw.githubusercontent.com/TianHao65/ATOM/e1f9aa598d1bdb4d8751d4e083892533c1af2370/perfetto/attention-s8-followup-ptl52/decode-before.png)

[Open Decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1f9aa598d1bdb4d8751d4e083892533c1af2370%2Fperfetto%2Fattention-s8-followup-ptl52%2Fs8.rank0.trace.json.gz&visStart=5750749139430463&visEnd=5750749139520463&table=slice&ts=5750749139470083&dur=10759)

**After · Four-wave mHC**

![Decode after](https://raw.githubusercontent.com/TianHao65/ATOM/e1f9aa598d1bdb4d8751d4e083892533c1af2370/perfetto/attention-s8-followup-ptl52/decode-after.png)

[Open Decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1f9aa598d1bdb4d8751d4e083892533c1af2370%2Fperfetto%2Fattention-s8-followup-ptl52%2Fdecode-mhc.rank0.trace.json.gz&visStart=5755995941134627&visEnd=5755995941224627&table=slice&ts=5755995941174847&dur=9559)

### Validation

Across 40 checkpoint layers and four all-zero rows, the residual,
BF16 activations, FP8 bytes, FP32 scales and `wqkv_a` outputs matched
S8 bitwise. The maximum absolute FP32 gate difference was `1.19e-7`.

#### GSM8K

Independent S8 and candidate server starts on node 34 GPUs 4–7 both
scored all 1,319 questions with the same 3-shot prompts, C1, temperature
0 and a 256-token cap. The C1 Decode requests exercised the M1 path.
PTL readbacks qualified throughout scoring.

| Arm | Strict match | Flexible extract |
|---|---:|---:|
| S8 | 1,218/1,319 (92.34%) | 1,217/1,319 (92.27%) |
| S8 + four-wave mHC | 1,225/1,319 (92.87%) | 1,224/1,319 (92.80%) |

Seven more answers scored correct under each filter. For each filter,
27 previously wrong answers scored correct and 20 moved the other way.
The earlier combined performance and scoring attempts returned malformed
text. The quality audit preserves their scores and response-length checks.
[Scoring and dispatch audit](../../evidence/attention-s8-followup/decode-mhc-gsm8k-audit.json) ·
[S8 question scores and PTL](../../evidence/attention-s8-followup/gsm8k/s8) ·
[Candidate question scores and PTL](../../evidence/attention-s8-followup/gsm8k/decode-mhc)
