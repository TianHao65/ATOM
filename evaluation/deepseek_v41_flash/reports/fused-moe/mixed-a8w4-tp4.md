# Fuse mixed A8W4 MoE and TP4 decode reduction

The fused expert path combines Down with TP reduction. Sharing the FP8 row with GateUp cut the layer 20 replay from FFN mHC through the TP sum from **34.202 to 33.001 µs (−3.51%)**.

**Whole-model results** · These measurements include all optimizations active in each build.

MI308X × 4 · TP4 · C1 · 100,000 input · 89,984 cached · 1,500 output · DSpark off · P50 latencies

| Metric | [S0](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json) | [main](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/pr-main-20261224.md#stable-starts) | [Latest](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/integrated-20261224.md) |
|---|---:|---:|---:|
| Output<br>tok/s | 126.67 | 138.70 | **200.55** |
| TTFT ms | 613.67 | 581.52 | **398.80** |
| TPOT ms | 7.411 | 6.817 | **4.726** |
| QPS | 0.08445 | 0.09247 | **0.13370** |
| E2E (s) | 11.727 | 10.802 | **7.486** |

| Change | Latest vs. S0 | Latest vs. main |
|---|---:|---:|
| tok/s & QPS | **+58.33%** | **+44.59%** |
| TTFT | −35.01% | −31.42% |
| TPOT | −36.24% | −30.68% |
| E2E | −36.16% | −30.69% |

S0 is the unoptimized build. Official main is ROCm/ATOM [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522). Latest is the tested integration of `ca1512a` (ATOM) and `620b037` (AITER). All builds used the same eight inputs. GPU sets, software versions, expert formats and warmups differed. S0 retains the slow first request (1.46 s TTFT). [Compare the three configurations](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#original-atom-and-latest-build)

[Operator walkthrough](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md) · [Matched serving results](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#matched-serving-results) · [Reproduction](../../deepseek-v4.1-flash-1017-evaluation-guide.md#tracked-repositories)

<details>
<summary>Matched serving comparisons for the projections and the combined build</summary>

| Serving metric | [Projection pair](../serving/integrated-20261223/README.md) | [Combined build](../serving/integrated-20261224/README.md) |
|---|---:|---:|
| Output (tok/s) | 187.91 → **197.66** (+5.19%) | 193.59 → **200.55** (+3.60%) |
| TTFT P50 (ms) | 394.97 → **395.67** (+0.18%) | 399.39 → **398.80** (−0.15%) |
| TPOT P50 (ms) | 5.051 → **4.788** (−5.19%) | 4.899 → **4.726** (−3.54%) |
| QPS (req/s) | 0.125273 → **0.131771** (+5.19%) | 0.129061 → **0.133703** (+3.60%) |
| E2E P50 (s) | 7.966 → **7.575** (−4.91%) | 7.743 → **7.486** (−3.32%) |

Each column uses its own baseline. The projection comparison averaged two starts per build on GPUs 0–3. The combined comparison used the stable repeat on GPUs 2–5. Its first reference start exceeded the 5% TTFT variation limit. The projection build reached **197.66 tok/s**, up **56.04%** from S0 across the two stacks.

</details>

**Mixed precision and activation reuse.** M2 keeps the routed experts in MXFP4 and the shared expert in FP8, then folds the TP sum into Decode Down. Feeding GateUp the FP8 row produced by FFN mHC removes a second activation quantization.

[Serving with both projection changes](../serving/integrated-20261223/README.md) · [Routing and mixed experts](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#routing-and-experts)

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/fused-a8w4-moe-tp4.md) · [AITER `0077ce21`](https://github.com/TianHao65/aiter/commit/0077ce2197d28d671554e3a22891637644946f98) · [S0 → S1 validation](../validation/README.md)

<a id="december-24--reuse-the-fp8-activation"></a>

## Reuse the FP8 activation

The combined build writes a BF16 input for the router and a prequantized FP8 activation for mixed GateUp from the same FFN mHC operation. The layer 20 replay through Down and TP reduction fell from 34.202 to 33.001 µs (−3.51%). The four-rank numerical check covered 144 rows. [Integrated report](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/serving/integrated-20261224.md) · [Replay evidence](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/operators/moe05.json)

<a id="earlier-mixed-a8w4-implementation"></a>

## Mixed A8W4 compute and TP reduction

The integrated launcher sets `ATOM_DSV41_LUOCHENG_MOE=mega_tp_m2`. The mixed MoE keeps routed MXFP4 and shared FP8 weights. Prefill uses rank-local computation and ATOM reduction.

| Measurement | Before | After | Change |
|---|---:|---:|---:|
| S0 → S1 output tokens/s, eight 100K/1.5K requests | 126.67 | 134.85 | +6.46% |

Related build · [Three-operation query fusion](../serving/integrated-20261214/README.md). GSM8K validation for that specific build is pending.

**PTL was `Enabled / VECTOR,F8` on node 52 MI308X GPUs 0–3** for the
checkpoint-layer probe and paired serving test. The initial full-fusion
serving trials used PTL-enabled GPUs 4–7.
[Operator PTL records](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/tp4-checkpoint.json) ·
[Paired serving PTL records](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json)

Luo Cheng (`@luocheng25`) developed the gfx942 A8W4 kernels. His M29
report covers the two-stage design and its roofline measurements.
[Luo Cheng's original M29 technical report](https://github.com/luocheng25/aiter/blob/moe-a8w4-roofline-M29/aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/README.md)

The S1 measurements use his FlyDSL Mega MoE TP Roofline M2 implementation
at `cdf48a3b` with TianHao65/ATOM's serving adapter. [Original M2 technical report](https://github.com/luocheng25/aiter/blob/mega-tp-a8w4-roofline-M2/aiter/ops/flydsl/kernels/mega_moe_tp_gfx942/README.md) · [M2 report at the tested revision](https://github.com/luocheng25/aiter/blob/cdf48a3bd9546780f3b8fac62d0a42ec8a4ad5fb/aiter/ops/flydsl/kernels/mega_moe_tp_gfx942/README.md) · [ATOM adapter patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/atom-adapter.patch) · [Report overview](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md)

## What

Both S0 (Original ATOM) and S1 (M2) use ATOM's router to select six
routed experts and include the shared expert as the seventh contribution.
S0 loads all 385 experts as FP8 PTPC. S1 keeps the 384 routed experts'
weights in MXFP4 and the shared expert's weights in FP8.

- **M1 Decode.** Gate/Up and SwiGLU run first. Down incorporates the FP8 shared expert and performs the TP4 output reduction. [A8W4 Gate/Up and SwiGLU](https://github.com/luocheng25/aiter/blob/cdf48a3bd9546780f3b8fac62d0a42ec8a4ad5fb/aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L1208) · [Down with shared expert and TP reduction](https://github.com/luocheng25/aiter/blob/cdf48a3bd9546780f3b8fac62d0a42ec8a4ad5fb/aiter/ops/flydsl/kernels/mega_moe_tp_gfx942/decode_tp.py#L665)
- **Prefill.** The serving adapter runs M2 expert compute on each rank and then calls ATOM's TP all-reduce.

The measured S1 configuration sets `ATOM_DSV41_LUOCHENG_MOE=mega_tp_m2` and
`ATOM_DSV41_M2_PREFILL_RANK_LOCAL=1`. The adapter reuses the mixed-format
checkpoint loader from `d4cb9b4`. [Original ATOM baseline](https://github.com/ROCm/ATOM/commit/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4) · [Kernel implementation notes](https://github.com/luocheng25/aiter/blob/cdf48a3bd9546780f3b8fac62d0a42ec8a4ad5fb/aiter/ops/flydsl/kernels/mega_moe_tp_gfx942/kernels.md)

## Data

| Parameter | Setting |
|---|---|
| Checkpoint | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, 40 backbone layers |
| Model shape | H=5,120, global I=2,304, local I=576, E=385, K=7 |
| Experts and routing | TP4 with replicated expert IDs and sharded intermediate dimension. Six routed experts plus shared expert ID 384, routed scaling 1.5, SwiGLU clamp 10 |
| Precision | BF16 operator input and output. Original loads all 385 experts as FP8 PTPC. M2 loads 384 routed experts as E2M1 MXFP4 with E8M0 scale per 32 elements and one FP8 PTPC shared expert |
| Runtime | MI308X gfx942, 80 CUs per GPU, one-hop XGMI, image `cfd987217fc4`, ROCm 7.2.4, PyTorch 2.10.0, AITER core `ad0d5e20` |
| Standalone operator | Checkpoint layer 20, four TP4 slices, M=1/2/4/8/2048. Identical seeded BF16 inputs and model router weights per pair. Four seeds, seven alternating timing windows per seed, 300 graph replays per window |
| Serving workload | TP4 C1, DSpark off, BF16 KV and FP8 index cache, 100,000 input / 1,500 output, 90K prefix prime, 89,984 cached tokens per request, eight matched requests per arm across independent starts, profiler off during timing |
| Graph capture and profiling | M1 Decode graph, Prefill buckets 256/512/1024/2048/3072, separate 100,000 input / 24 output serving profile per arm |

[Checkpoint configuration](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/blob/97cc9b32c970864edce0f3fc186d3042b04e3a36/config.json)

## Benchmarking and Profiling

### End-to-end serving

The S0 → S1 comparison used eight matched 100K/1.5K requests per arm.
S0 ran Original ATOM on FlyDSL 0.5.0. S1 ran M2 on FlyDSL 0.5.3 with
the phase-specific reductions described above.

| Concurrency | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) |
|---:|---:|---:|---:|---:|
| 1 | 126.67 → 134.85 (+6.46%) | 613.67 → 594.47 (−3.13%) | 7.411 → 6.937 (−6.40%) | 11.727 → 10.988 (−6.30%) |

Peak GPU memory during weight loading and post-processing was
134.26 → 80.20 GB per rank (−40.27%) as logged by the servers.
[Matched request timings and PTL](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json) ·
[Middle-tier adapter patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/m2-mid-rank-local.patch) ·
[Prefill phase adapter patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/m2-prefill-rank-local.patch)

The S3 → S5 comparison kept M2, Decode Ballot and HIP CSA
enabled in both arms. Its candidate added Prefill Indexer row partitioning
and fused M1 output projection. [S3 → S5 serving report](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/serving/tp4-100k.md) · [Cumulative serving results](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md#attention-follow-up-100k-serving)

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
[Operator timings, output checks and dispatch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/tp4-checkpoint.json) ·
[Checkpoint probe](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/bench_tp4_checkpoint.py)

### Serving dispatch

Separate 100K/24 traces confirmed 8,192 eager Prefill rows followed by
1,952 rows padded to the 2,048-token replay bucket in both arms. Each
rank executed 40 `a8w4_down_decode_mixed_tp` calls per M1 Decode replay
in the candidate. [Serving dispatch and trace hashes](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-profiles.json)

### Standalone operator Perfetto

The views show rank 0, layer 20, replay 2 of the standalone operator
probe. The M2048 candidate image shows TP-aware Down and gather in the
probe. The serving adapter uses rank-local Down and ATOM TP all-reduce
for Prefill. The M2048 control image comes from a profiling repeat and
illustrates dispatch. The latency table uses the standalone timing run
with matched routing and no sampled foreign process.
[Original trace hashes and selections](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/perfetto/capture-manifest.json)

#### Prefill-sized M2048

**Before**

![Prefill-sized M2048 before](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F72b2a3f1ccc62705eb54e16908f50cd84c4ca7f6%2Foperators%2Ffused-moe%2Fevidence%2Fmega-tp-m2%2Fperfetto%2Fm2048-original_fp8_ptpc-rank0.trace.json.gz&visStart=5235687073388852&visEnd=5235687076588852&table=slice&ts=5235687073930252&dur=898082)

**After**

![Prefill-sized M2048 after](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F72b2a3f1ccc62705eb54e16908f50cd84c4ca7f6%2Foperators%2Ffused-moe%2Fevidence%2Fmega-tp-m2%2Fperfetto%2Fm2048-mega_moe_roofline_m2-rank0.trace.json.gz&visStart=5235635035818469&visEnd=5235635039018469&table=slice&ts=5235635036435710&dur=619241)

#### Decode-sized M1

**Before**

![Decode-sized M1 before](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F72b2a3f1ccc62705eb54e16908f50cd84c4ca7f6%2Foperators%2Ffused-moe%2Fevidence%2Fmega-tp-m2%2Fperfetto%2Fm1-original_fp8_ptpc-rank0.trace.json.gz&visStart=5235570159875993&visEnd=5235570159975993&table=slice&ts=5235570159895993&dur=15279)

**After**

![Decode-sized M1 after](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/perfetto/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F72b2a3f1ccc62705eb54e16908f50cd84c4ca7f6%2Foperators%2Ffused-moe%2Fevidence%2Fmega-tp-m2%2Fperfetto%2Fm1-mega_moe_roofline_m2-rank0.trace.json.gz&visStart=5235570268760428&visEnd=5235570268860428&table=slice&ts=5235570268780428&dur=13119)

<a id="previous-ptl-enabled-result"></a>

### Rank-local GateUp and Down

This variant used rank-local Gate/Up and Down. Its M1 probe
went from 28.70 to 31.16 µs (+8.57%). The table compares Original ATOM
and this mixed fused A8W4 path at TP4, 100K input / 150 output. The S1
serving result above uses M2 and 1,500 output tokens.

| Concurrency | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (ms) |
|---:|---:|---:|---:|---:|
| 1 | 82.13 → 80.22 (−2.32%) | 612.40 → 625.84 (+2.19%) | 7.439 → 7.430 (−0.12%) | 1,721.17 → 1,756.68 (+2.06%) |

[Rank-local test and original trace evidence](https://github.com/TianHao65/ATOM/blob/bf92d369f4f24143701413f41fd0467f6d6cce66/operators/fused-moe/luocheng-a8w4-moe.md)

## Validation

- **GSM8K, S0 → S1.** On the same node 34 quartet, strict match went from
  1,213/1,319 (91.96%) to 1,224/1,319 (92.80%). Flexible extract went from
  1,212/1,319 (91.89%) to 1,223/1,319 (92.72%). Both arms used 3-shot
  prompts, C1, temperature 0 and a 256-token cap. S1 uses the single-server
  repeat. The audit includes the earlier short-output attempts.
  [Protocol, scores, per-question checksums and PTL](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/gsm8k/stage-accuracy.json)
- **100K/1.5K serving.** Both paired starts passed the arithmetic smoke test and completed all
  eight requests. PTL qualified in all 135 readbacks. The ownership guard
  sampled zero external GPU contexts. Both containers released their GPU
  contexts and port. Two of eight paired SSE output hashes matched.
  [Per-request and runtime evidence](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json)
- All four TP outputs were bit-identical to each other for the tested
  inputs. M2's graph replay matched its eager output exactly.
- M2 was compared against a TP4 FP32 reference using the same FP8 activation
  rounding. Maximum relative L2 error was 0.17% for M1–4, 0.85% for M8, and
  0.80% for M2048. Against the FP32 reference with unquantized activations,
  maximum relative L2 error for M1–4 was 1.59% for Original ATOM and 4.50%
  for M2. Original Decode eager and graph results differed bitwise.
  [Per-seed numerical results](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/tp4-checkpoint.json)
- **Full-fusion trials.** The first full-model integration loaded all 40 layers on each rank and
  recorded the Decode graph. The arithmetic smoke request produced repeated
  text. On shutdown, ranks 0 and 3 reported layer 20 watchdog flags for
  `decode_tp` and `sum_tp` (mask 6). The first timed request had yet to
  start. [Smoke outcome and cleanup](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/candidate-serving-smoke.json)
- The retry prepared the M1 and 128-row kernels before capture and checked
  watchdogs across ranks after each startup stage. The first nonzero
  flags appeared in the 1,024-token Prefill token-graph recording phase.
  Ranks 1 and 3 reported layer 20 `sum_tp` (mask 4). The eager pass for
  that bucket, the M1 Decode graph and the 3,072- and 2,048-token Prefill
  buckets all had clear flags. The cause of the peer wait remains open.
  [Retry checkpoints and cleanup](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/candidate-serving-retry.json) ·
  [Startup instrumentation patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/startup-retry.patch)
- Omitting the 1,024-token bucket exposed a layer 20 `sum_tp` timeout during
  256-token recording. A middle-tier-only adapter cleared the 1,024-token
  stage and encountered a layer 39 `decode_tp` timeout during 256-token
  recording. The ownership guard sampled foreign GPU contexts during the
  startup of both diagnostic runs.
  [Bucket omission attempt](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/candidate-prefill-m256-failed.json) ·
  [Middle-tier attempt](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/candidate-mid-rank-local-prefill-m256-failed.json)
