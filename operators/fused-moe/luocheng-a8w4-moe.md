# Fused A8W4 MoE on DeepSeek-V4.1-Flash-1017-FP4PTPC

**PTL was `Enabled / VECTOR,F8` on the selected MI308X GPUs.** The
checkpoint-layer probe and the paired serving test used node 52 GPUs 0–3.
The initial full-fusion serving trials used GPUs 4–7.
[Operator PTL records](evidence/mega-tp-m2/tp4-checkpoint.json) ·
[Paired serving PTL records](evidence/mega-tp-m2/ptl52-m2-ete-paired.json)

## What

Evaluate FlyDSL Mega MoE TP Roofline M2 on the model's MoE shape.
For single-token Decode, M2 keeps routed weights in MXFP4, loads the FP8
shared expert in the same path, and performs the TP4 output reduction in
the Down kernel. The serving adapter keeps the existing router and uses
M2 rank-local expert compute with ATOM TP all-reduce during Prefill. In
Decode, the adapter uses the M2 fused TP output directly.
[Original ATOM](https://github.com/ROCm/ATOM/commit/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4) ·
[M2 source](https://github.com/luocheng25/aiter/commit/cdf48a3bd9546780f3b8fac62d0a42ec8a4ad5fb) ·
[M2 design](https://github.com/luocheng25/aiter/blob/cdf48a3bd9546780f3b8fac62d0a42ec8a4ad5fb/aiter/ops/flydsl/kernels/mega_moe_tp_gfx942/README.md) ·
[ATOM adapter patch](evidence/mega-tp-m2/atom-adapter.patch)

## Data

| Parameter | Setting |
|---|---|
| Checkpoint | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, 40 backbone layers |
| Model shape | H=5,120, global I=2,304, local I=576, E=385, K=7 |
| Experts and routing | TP4 with replicated expert IDs and sharded intermediate dimension. Six routed experts plus shared expert ID 384, routed scaling 1.5, SwiGLU clamp 10 |
| Precision | BF16 operator input and output. Original loads all 385 experts as FP8 PTPC. M2 loads 384 routed experts as E2M1 MXFP4 with E8M0 scale per 32 elements and one FP8 PTPC shared expert |
| Runtime | MI308X gfx942, 80 CUs per GPU, one-hop XGMI, image `cfd987217fc4`, ROCm 7.2.4, PyTorch 2.10.0, AITER core `ad0d5e20` |
| Operator test | Actual checkpoint layer 20, four TP4 slices, identical seeded BF16 inputs and model router weights. Four seeds, seven alternating timing windows per seed, 300 graph replays per window |
| ATOM adapter | `ATOM_DSV41_LUOCHENG_MOE=mega_tp_m2` reuses the mixed-format checkpoint loader from `d4cb9b4`. The serving candidate sets `ATOM_DSV41_M2_PREFILL_RANK_LOCAL=1` to select the TP reduction by phase |
| Serving workload | TP4 C1, DSpark off, BF16 KV and FP8 index cache, 100,000 input / 1,500 output, 90K prefix prime, eight requests per arm, M1 Decode graph, Prefill graph buckets 256/512/1024/2048/3072, profiler off during timing |

[Checkpoint configuration](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/blob/97cc9b32c970864edce0f3fc186d3042b04e3a36/config.json)

## Benchmarking and Profiling

### Checkpoint-layer TP4 operator

Each timing covers the MoE from the routed inputs through TP4 reduction. The
table uses the median of the worst rank in each GPU-event window. Decode
pairs used the same process and FlyDSL 0.5.3. The original Prefill required
its image-native FlyDSL 0.5.0 because its scale-fragment layout failed
code generation on 0.5.3. The M2048 comparison uses sequential starts on
the same GPUs with FlyDSL 0.5.0 and 0.5.3 respectively.

| Input rows | Original ATOM + TP4 AR | M2 with TP4 AR | Latency change | M2 dispatch |
|---|---:|---:|---:|---|
| 1 | 32.99 µs | 24.94 µs | −24.41% | Mixed shared Down + TP |
| 2 | 47.42 µs | 37.52 µs | −20.89% | Mixed shared Down + TP |
| 4 | 83.48 µs | 57.26 µs | −31.42% | Paired routed slots and shared wave + TP |
| 8 | 177.67 µs | 131.36 µs | −26.06% | Shared FP8 GEMMs on a side stream, followed by fused route sum + TP |
| 2,048 | 2,164.88 µs | 1,578.12 µs | −27.10% | TP-aware Prefill Down followed by TP gather |

At M1 the original uses the FP8 PTPC FlyDSL two-stage path and a separate
Lamport all-reduce. The rank-0 capture shows these three kernels and M2's
two GPU kernels, `a8w4_gateup_decode_swiglu` and
`a8w4_down_decode_mixed_tp`. At M8 and in Prefill, the shared expert still
contributes the seventh route to the same TP output and has its own internal
FP8 GEMMs. The original selected `impl__flydsl_gfx942__16_16_16_False:default:0`
for M1–8 and `impl__flydsl_gfx942__64_128_128_True:default:0` for M2048.
[Operator timings, output checks and dispatch](evidence/mega-tp-m2/tp4-checkpoint.json) ·
[Checkpoint probe](evidence/mega-tp-m2/bench_tp4_checkpoint.py)

### End-to-end serving

Original ATOM and the phase-adapted M2 each completed eight matched
requests on GPUs 0–3 with 89,984 cached tokens per request. The starts
used the same graph sizes and matched prompt hashes. Original ATOM ran
on FlyDSL 0.5.0 and M2 on 0.5.3.

| TP4 C1, 100K/1.5K | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 E2E (s) |
|---|---:|---:|---:|---:|
| Original ATOM → M2 with ATOM TP reduction in Prefill | 126.67 → 134.85 (+6.46%) | 613.67 → 594.47 (−3.13%) | 7.411 → 6.937 (−6.40%) | 11.727 → 10.988 (−6.30%) |

Peak GPU memory during weight loading and post-processing was
134.26 → 80.20 GB per rank (−40.27%) as logged by the servers.
[Matched request timings and PTL](evidence/mega-tp-m2/ptl52-m2-ete-paired.json) ·
[Middle-tier adapter patch](evidence/mega-tp-m2/m2-mid-rank-local.patch) ·
[Prefill phase adapter patch](evidence/mega-tp-m2/m2-prefill-rank-local.patch)

Separate 100K/24 traces confirmed 8,192 eager Prefill rows followed by
1,952 rows padded to the 2,048-token replay bucket in both arms. In every
M1 Decode replay, each M2 rank executed 40
`a8w4_down_decode_mixed_tp` calls. The images below use the checkpoint-layer
probe. [Serving dispatch and trace hashes](evidence/mega-tp-m2/ptl52-m2-ete-profiles.json)

### Perfetto

The views show rank 0, layer 20, replay 2 of the checkpoint-layer probe.
The M2048 original view comes from a profiling repeat. Its buffer and
launch sequence illustrate dispatch. The latency table uses the original
standalone run with fully matched routing and no sampled foreign process.
[Original trace hashes and selections](evidence/mega-tp-m2/perfetto/capture-manifest.json)

#### Prefill-sized M2048

**Before**

![Prefill-sized M2048 before](evidence/mega-tp-m2/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F72b2a3f1ccc62705eb54e16908f50cd84c4ca7f6%2Foperators%2Ffused-moe%2Fevidence%2Fmega-tp-m2%2Fperfetto%2Fm2048-original_fp8_ptpc-rank0.trace.json.gz&visStart=5235687073388852&visEnd=5235687076588852&table=slice&ts=5235687073930252&dur=898082)

**After**

![Prefill-sized M2048 after](evidence/mega-tp-m2/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F72b2a3f1ccc62705eb54e16908f50cd84c4ca7f6%2Foperators%2Ffused-moe%2Fevidence%2Fmega-tp-m2%2Fperfetto%2Fm2048-mega_moe_roofline_m2-rank0.trace.json.gz&visStart=5235635035818469&visEnd=5235635039018469&table=slice&ts=5235635036435710&dur=619241)

#### Decode-sized M1

**Before**

![Decode-sized M1 before](evidence/mega-tp-m2/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F72b2a3f1ccc62705eb54e16908f50cd84c4ca7f6%2Foperators%2Ffused-moe%2Fevidence%2Fmega-tp-m2%2Fperfetto%2Fm1-original_fp8_ptpc-rank0.trace.json.gz&visStart=5235570159875993&visEnd=5235570159975993&table=slice&ts=5235570159895993&dur=15279)

**After**

![Decode-sized M1 after](evidence/mega-tp-m2/perfetto/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F72b2a3f1ccc62705eb54e16908f50cd84c4ca7f6%2Foperators%2Ffused-moe%2Fevidence%2Fmega-tp-m2%2Fperfetto%2Fm1-mega_moe_roofline_m2-rank0.trace.json.gz&visStart=5235570268760428&visEnd=5235570268860428&table=slice&ts=5235570268780428&dur=13119)

### Previous PTL-enabled result

The earlier mixed-format implementation performed rank-local Gate/Up and
Down. Its M1 probe was 28.70 → 31.16 µs (+8.57%). In the earlier TP4 C1
100K/150 run, TTFT was 612.40 → 625.84 ms and TPOT was 7.439 → 7.430 ms/token
(P50). The M2 operator table includes TP4 communication and uses a new
paired Original ATOM measurement. [Previous test and original trace evidence](https://github.com/TianHao65/ATOM/blob/bf92d369f4f24143701413f41fd0467f6d6cce66/operators/fused-moe/luocheng-a8w4-moe.md)

## Validation

- Both paired starts passed the arithmetic smoke test and completed eight
  timing requests. The GPU ownership guard sampled zero external contexts
  on the allocation. Both test containers released their GPU contexts and
  port. Two of eight output hashes matched.
  [Per-request and runtime evidence](evidence/mega-tp-m2/ptl52-m2-ete-paired.json)
- All four TP outputs were bit-identical to each other for the tested
  inputs. M2's graph replay matched its eager output exactly.
- M2 was compared against a TP4 FP32 reference using the same FP8 activation
  rounding. Maximum relative L2 error was 0.17% for M1–4, 0.85% for M8, and
  0.80% for M2048. Against the FP32 reference with unquantized activations,
  maximum relative L2 error for M1–4 was 1.59% for Original ATOM and 4.50%
  for M2. Original Decode eager and graph results differed bitwise.
  [Per-seed numerical results](evidence/mega-tp-m2/tp4-checkpoint.json)
- The first full-model integration loaded all 40 layers on each rank and
  recorded the Decode graph. The arithmetic smoke request produced repeated
  text. On shutdown, ranks 0 and 3 reported layer 20 watchdog flags for
  `decode_tp` and `sum_tp` (mask 6). The first timed request had yet to
  start. [Smoke outcome and cleanup](evidence/mega-tp-m2/candidate-serving-smoke.json)
- The retry prepared the M1 and 128-row kernels before capture and checked
  watchdogs across ranks after each startup stage. The first nonzero
  flags appeared in the 1,024-token Prefill token-graph recording phase.
  Ranks 1 and 3 reported layer 20 `sum_tp` (mask 4). The eager pass for
  that bucket, the M1 Decode graph and the 3,072- and 2,048-token Prefill
  buckets all had clear flags. The cause of the peer wait remains open.
  [Retry checkpoints and cleanup](evidence/mega-tp-m2/candidate-serving-retry.json) ·
  [Startup instrumentation patch](evidence/mega-tp-m2/startup-retry.patch)
- Omitting the 1,024-token bucket exposed a layer 20 `sum_tp` timeout during
  256-token recording. A middle-tier-only adapter cleared the 1,024-token
  stage and encountered a layer 39 `decode_tp` timeout during 256-token
  recording. The ownership guard sampled foreign GPU contexts during the
  startup of both diagnostic runs.
  [Bucket omission attempt](evidence/mega-tp-m2/candidate-prefill-m256-failed.json) ·
  [Middle-tier attempt](evidence/mega-tp-m2/candidate-mid-rank-local-prefill-m256-failed.json)
