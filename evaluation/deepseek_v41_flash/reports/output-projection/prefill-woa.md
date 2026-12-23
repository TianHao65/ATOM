# Tune the BF16 grouped prefill `wo_a` projection

[December 23 serving results](../serving/integrated-20261223/README.md) · [Prefill shapes and control](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#prefill)

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/woa-m1-tp4.md) · [S7 → S8 validation](../validation/README.md)

The integrated launcher sets `ATOM_DSV41_PREFILL_WOA_BMM=1`. Both tuned shapes retain a strided output view. GSM8K used the short-input fallback.

| Historical comparison | Before | After | Change |
|---|---:|---:|---:|
| Isolated µs per 8,192-row call including quantization | 1,575.694 | 735.446 | −53.33% |

The measurements below apply to the original experiments. See the [December 14 integrated serving results](../serving/integrated-20261214/README.md). Integrated GSM8K validation is pending.

**PTL was `Enabled / VECTOR,F8` on node 52 MI308X GPU 0.**
[Device and ownership audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/prefill/isolated-benchmark-audit.json)

ROCm/ATOM supplies the original BF16 `torch.bmm` path. ROCm/AITER supplies
the Triton grouped BMM. TianHao65/ATOM measured its tile configurations
with the TP4 Prefill geometry.
[Original ATOM projection](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/models/deepseek_v41/attention.py#L439-L468) ·
[Original AITER implementation](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gemm/batched/batched_gemm_bf16.py) ·
[Operator benchmark](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/prefill/bench_prefill_woa.py)

## What

S8 replaces the S7 `torch.bmm` path with a tuned Triton grouped BMM for
8,192-row and 2,048-row Prefill chunks. It accumulates in FP32 and writes
to a contiguous BF16 `[M,G,N]` tensor. The existing per-token FP8 quantizer
feeds PTPC `wo_b`. M1 Decode uses the fused GEMV described above.

## Data

| Parameter | Setting |
|---|---|
| Checkpoint | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, TP4 rank 0 |
| Device and runtime | MI308X gfx942, 80 CUs, image `cfd987217fc4`, ROCm 7.2.4, PyTorch 2.10.0, AITER `ad0d5e20` |
| Main shapes | `G=2, N=1024, K=4096` per rank. `M=8192` and `M=2048` with 1,952 live rows |
| Bounded replay checks | `M=128` and the final `M=1` query |
| Operands | 40 real rank-local checkpoint weight slices dequantized to BF16 using the ATOM loader's conversion, plus seeded BF16 inputs |
| Layout | `X[M,G,K]`, `W[G,N,K]`, `Y[M,G,N]` with contiguous backing tensors and transposed views at the existing BMM call |
| Timing | Alternating GPU-event rounds, with 40 rotating weights per graph replay |

## Benchmarking and Profiling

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
of isolated BMM GPU work. [Round timings and exact configs](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/prefill/prefill-woa.json) ·
[Initial tile sweep](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/prefill/initial-sweep.json)

The original December 3 100K/24 S6 rank-0 profile recorded 20 large-chunk
CK BMM calls totaling approximately 30.82 ms. The 2,048-row chunk contributed
another 8.02 ms in its 20 CK BMM calls. [S6 serving profile](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/csa-hip-tp4.md#prefill-csa-tp4-serving)

## Validation

- On six checkpoint layers, the maximum relative RMSE was `3.77e-5`
  for BF16 outputs and `2.87e-4` after dequantizing the FP8 outputs.
  All padded output rows were zero, and the largest relative scale
  error was 0.461%.
- The staged adapter dispatches the new kernel at the two measured
  Prefill sizes. The initial sweep favored the existing path at the
  128-row replay and final one-query shapes.
- S7 and S8 each scored 1,218/1,319 strict (92.34%) and 1,217/1,319
  flexible (92.27%) on the full 3-shot, greedy C1 GSM8K evaluation with
  a 256-token cap. The longest prompt was 922 tokens, so the scored
  requests used the existing Prefill path. Isolated graph replay checked
  both optimized shapes, and the long-context traces below verify their
  serving dispatch. [GSM8K protocol, scores and coverage](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/gsm8k/stage-accuracy.json) · [ATOM dispatch patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/prefill/atom-prefill-dispatch.patch) ·
  [Target-shape numerical checks](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/prefill/prefill-woa.json)

## Serving impact

The matched 100K/1.5K TP4 C1 run on node 34, GPUs 0–3, used PTL
`Enabled / VECTOR,F8` and kept the Decode Q/KV optimization in both arms.
Prefill `wo_a` reduced P50 TTFT from 456.90 to 435.54 ms (−4.67%) and
P50 ETE from 9.804 to 9.763 s (−0.41%). The 100K/24 traces show 20 tuned
BMM launches per chunk per rank. GPU work for `wo_a` and FP8 quantization
across the two chunks went from 40.08–40.13 to 19.57–19.70 ms per rank.
[Matched serving report and Perfetto](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/serving/attention-projections-tp4-100k.md)
