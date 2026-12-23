# Specialize fully populated 512-slot CSA prefixes

[December 23 serving results](../serving/integrated-20261223/README.md) · [Prefill shapes and control](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#prefill)

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/csa-hip-tp4.md) · [AITER `d88e0158`](https://github.com/TianHao65/aiter/commit/d88e0158894f31b05a2663a2b8e6c85a3ad2dad4)

The integrated launcher sets `ATOM_DSV41_HIP_CSA=1`. The provider keeps the masked path for invalid entries. S8 supplied the historical control.

| Historical comparison | Before | After | Change |
|---|---:|---:|---:|
| Weighted ms for 60 prefill calls | 83.687 | 80.203 | −4.16% |

The measurements below apply to the original experiments. See the [December 14 integrated serving results](../serving/integrated-20261214/README.md). Integrated GSM8K validation is pending.

**PTL was `Enabled / VECTOR,F8` for all included measurements.**
TianHao65/ATOM adapted Tianxing Wu's AITER HIP sparse attention kernel.
[Original HIP kernel](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L237) ·
[S8 kernel](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu) ·
[Candidate source](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/full-prefix-s8/prefill_csa_full_prefix.cu)

## What

An eligible 512-slot prefix uses one validity check across four waves and
then processes 32 unmasked tiles of 16 keys each. Other
prefix lengths or negative slots use the same CSR traversal as S8. The
candidate keeps BF16 MFMA and the same KV and softmax order. The code
object uses 156 VGPRs, 68 SGPRs, and adds 16 bytes of LDS with zero spills.
[Code object metadata](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/full-prefix-s8/code-object-resources.json)

## Data

The December 7 serving pair used node 52 GPUs 4–7, MI308X gfx942, TP4 C1,
DSpark off, BF16 KV, and FP8 index cache. Both starts ran checkpoint
`97cc9b32`, ATOM `5f6bdb75` with the S8 overlays, ROCm 7.2.4, and AITER
`ad0d5e20`. Each arm timed eight matched 100K input / 1.5K output
requests with 89,984 cached tokens per request after the target-shape
warmup. The candidate swapped the Prefill CSA library.

This shape uses 16 local heads, head dimension 512, inverse RoPE dimension
64, K512, and a 128-token SWA. A 128-token KV page contains 320 BF16 rows
across the four KV owners, with 64 rows per ratio-2 owner and 128 for the
ratio-1 owner. Each BF16 KV row is 512 elements. The synthetic single-GPU
test uses that physical layout and permuted pages. It alternates 12 rounds
per seed on node 52 GPU 0.
[Serving PAGE layout](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/model_ops/attentions/pool_layout/v41_pool_geometry.py#L276-L309) ·
[Operator benchmark](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/full-prefix-s8/bench_prefill_csa.py)

## Benchmarking and Profiling

| Workload | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s |
|---|---:|---:|---:|---:|
| 100K/1.5K, S8 → Full-prefix CSA | 437.91 → 427.24 (−2.44%) | 6.459 → 6.315 (−2.22%) | 10.119 → 9.893 (−2.23%) | 142.85 → 151.97 (+6.39%) |

All eight pairs improved TTFT and had identical output hashes. The S8
start had a 2.94 s streaming gap on seed 1002. Throughput includes the
full timed window of each arm. For the seven other paired request windows,
summed throughput was 148.07 → 151.83 tok/s. The separate 100K/24 captures
showed similar Decode graph spans of 6.44 ms.
[Matched-run audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-s8-followup/prefill-csa-serving-audit.json)

| Operator workload | S8 → Full-prefix CSA |
|---|---:|
| 8,192 rows, CSA+SWA | 3,559.54 → 3,404.13 µs (−4.37%) |
| 1,952 live of 2,048 rows, CSA+SWA | 875.75 → 843.12 µs (−3.73%) |
| 128-row bounded replay, CSA+SWA | 96.55 → 91.48 µs (−5.25%) |
| Weighted 60-call operator time | 83.687 → 80.203 ms (−4.16%) |

The independent seed measured a 4.17% weighted reduction. In the 100K/24
serving profiles, each rank saved 4.29–4.77 ms of Prefill CSA GPU work
across both chunks and bounded replay.
[First operator run](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/full-prefix-s8/page128/full-prefix-page128.json) ·
[Operator repeat](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/full-prefix-s8/page128-repeat/full-prefix-page128.json)

#### Perfetto

Rank 0, inferred layer 2, at 8,192 Prefill rows and context 98,048.
[Capture manifest](https://raw.githubusercontent.com/TianHao65/ATOM/af808580fdae1701990c51e0e1d5488dbe82d258/perfetto/attention-s8-followup-ptl52/capture-manifest.json) ·
[Trace checksums](https://raw.githubusercontent.com/TianHao65/ATOM/af808580fdae1701990c51e0e1d5488dbe82d258/perfetto/attention-s8-followup-ptl52/SHA256SUMS)

**Before · S8**

![Prefill before](https://raw.githubusercontent.com/TianHao65/ATOM/af808580fdae1701990c51e0e1d5488dbe82d258/perfetto/attention-s8-followup-ptl52/prefill-before.png)

[Open Prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Faf808580fdae1701990c51e0e1d5488dbe82d258%2Fperfetto%2Fattention-s8-followup-ptl52%2Fs8.rank0.trace.json.gz&visStart=5750748702548981&visEnd=5750748708548981&table=slice&ts=5750748703788234&dur=3521494)

**After · Full-prefix CSA**

![Prefill after](https://raw.githubusercontent.com/TianHao65/ATOM/af808580fdae1701990c51e0e1d5488dbe82d258/perfetto/attention-s8-followup-ptl52/prefill-after.png)

[Open Prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Faf808580fdae1701990c51e0e1d5488dbe82d258%2Fperfetto%2Fattention-s8-followup-ptl52%2Fprefill-csa.rank0.trace.json.gz&visStart=5753405565855659&visEnd=5753405571855659&table=slice&ts=5753405567191032&dur=3329253)

## Validation

The candidate reproduced every BF16 bit pattern on all nine tested shapes
and edge cases, including padded rows, negative sentinels, and duplicate
slot IDs.
[Bit-pattern audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/full-prefix-s8/page128-bitwise/full-prefix-page128-bitwise.json)

#### GSM8K

Independent server starts on node 34 GPUs 4–7 scored 1,319 matched
3-shot prompts, C1, temperature 0 and a 256-token generation cap.
PTL readbacks qualified throughout scoring.

| Arm | Strict match | Flexible extract |
|---|---:|---:|
| S8 | 1,218/1,319 (92.34%) | 1,217/1,319 (92.27%) |
| S8 + full-prefix CSA | 1,218/1,319 (92.34%) | 1,217/1,319 (92.27%) |

All 1,319 response texts matched exactly. The scheduling logs and CSR
rules give an upper bound of 461 prefix slots for the ratio-2 encoder,
which uses the general path. In ratio-1 Decode bounded replay, 810
prompts contained rows eligible for the 512-slot path in layers 20–38.
That coverage is inferred from scheduling and CSR construction. The
operator checks above cover the larger long-context shapes.

Early combined performance and scoring attempts returned many short
responses. Independent scoring produced the table above, and a separate
candidate start on node 52 returned the same 1,319 response texts.
[Scoring and dispatch audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-s8-followup/prefill-csa-gsm8k-audit.json) ·
[S8 question scores and PTL](https://github.com/TianHao65/ATOM/tree/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-s8-followup/gsm8k/s8) ·
[Candidate question scores and PTL](https://github.com/TianHao65/ATOM/tree/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-s8-followup/gsm8k/prefill-csa) ·
[Scoring retries](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-s8-followup/prefill-csa-gsm8k-retries.json)
