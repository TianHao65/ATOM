# Fused A8W4 MoE on DeepSeek-V4.1-Flash-1017-FP4PTPC

**PTL was `Enabled / VECTOR,F8` on all four serving GPUs (node 52, GPU 0–3)
and on GPU 3 for the isolated probe.** The selected readbacks agreed across
54 serving snapshots and the isolated run's before, timed and after snapshots.
[Serving PTL records](evidence/ptl-enabled/serving.json) ·
[Operator PTL records](evidence/ptl-enabled/fused-operator-ptl.json)

## What

Compare the original fused FP8 PTPC path and Luocheng's mixed-format fused
A8W4 path at M=1. Both run through `aiter.fused_moe` with 385 expert slots and
seven routes. The candidate loads routed MXFP4 weights and the FP8 PTPC shared
expert in the same Gate/Up and Down kernels. The Down kernel reduces all
seven routes to the rank-local output.
[Original ATOM](https://github.com/ROCm/ATOM/commit/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4) ·
[ATOM mixed-mode adapter](https://github.com/TianHao65/ATOM/commit/a8fdb897ad4c3996c385be135e946fb14d77fed2) ·
[AITER overlay](https://github.com/TianHao65/ATOM/blob/d4cb9b4f1b407f9a70742f02626d5b5f941c5bc2/tools/dsv41_luocheng_a8w4/aiter-fused-shared.patch) ·
[PyHIP mixed kernels](https://github.com/TianHao65/ATOM/blob/d4cb9b4f1b407f9a70742f02626d5b5f941c5bc2/tools/dsv41_luocheng_a8w4/pyhip-fused-shared.patch)

## Data

| Parameter | Setting |
|---|---|
| Checkpoint | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, 40 backbone layers |
| Matched fused Decode shape | M=1, H=5,120, global I=2,304, TP4 rank-local I=576, E=385, K=7 |
| Operator activation | BF16 input and output, each `[1, 5120]` per rank |
| Router | Six routed experts and shared expert ID 384, routing scale 1.5, SwiGLU clamp 10 |
| Original ATOM | Routed and shared FP8 PTPC weights, per-channel scales, `ptpc_fp8` at load |
| Mixed fused A8W4 | Routed E2M1 with E8M0 scales per 32 K, shared FP8 PTPC with per-channel scales, `ATOM_DSV41_LUOCHENG_MOE=a8w4_fused` |
| Runtime | MI308X gfx942, image `cfd987217fc4`, ROCm 7.2.4, PyTorch 2.10.0, AITER `ad0d5e20`, ATOM port `d4cb9b4`, patched PyHIP `e20e109` |
| Serving workload | TP4 C1, DSpark off, BF16 KV and FP8 index cache, 100,000 input / 150 output, 90K prefix prime, eight matched requests per start, graph capture size 1, profiler off |
| Profiling | Separate 100,000 input / 24 output capture per arm |

The fused operator and trace comparisons cover single-token Decode. The
serving candidate uses its existing shared-expert fallback for multi-row
Prefill.
[Checkpoint configuration](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/blob/97cc9b32c970864edce0f3fc186d3042b04e3a36/config.json)

## Benchmarking and Profiling

### End-to-end serving

The paired starts used identical prompts. All eight measured requests per
arm hit 89,984 cached tokens. The GPU ownership guard observed no external
process on the allocation. TTFT includes the multi-row Prefill path.

| Comparison, TP4 C1 | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 E2E (ms) |
|---|---:|---:|---:|---:|
| Original ATOM → Mixed fused A8W4 | 82.13 → 80.22 (−2.32%) | 612.40 → 625.84 (+2.19%) | 7.439 → 7.430 (−0.12%) | 1721.17 → 1756.68 (+2.06%) |

Mean TPOT across all eight requests was 7.447 → 7.577 (+1.75%)
ms/token. Peak memory during weight loading and post-processing fell
from **134.26 to 76.07 GB per rank**
(**−43.34%**, units as logged by the server).
[Matched timings, memory and runtime settings](evidence/ptl-enabled/serving.json)

### Isolated fused M1 operator

The probe ran on node 52 GPU 3 using the checkpoint's layer-20 TP4 rank-0
expert weights. Each pair shares the same BF16 input, seven expert IDs and
routing weights. Timing covers the rank-local `aiter.fused_moe` call after
routing. It takes the median of 28 GPU-event windows per arm across four
seeds, seven alternating windows per seed and 1,000 graph replays per window.

| Shape | Original ATOM fused FP8 | Mixed fused A8W4 | Latency change |
|---|---:|---:|---:|
| M1 / H5120 / I576 / E385 / K7 | 28.70 µs | 31.16 µs | +8.57% |

The original used the gfx942 FlyDSL default
`impl__flydsl_gfx942__16_16_16_False:default:0` for the matched E385/K7 shape.
The candidate dispatched `a8w4_gateup_decode_mixed` and
`a8w4_down_decode_mixed`. Read-only PTL snapshots agree before, during and
after the probe. The sampled foreign context arrived after all four timed
seed windows.
[Per-seed timings and routing](evidence/ptl-enabled/fused-operator.json) ·
[Operator PTL records](evidence/ptl-enabled/fused-operator-ptl.json)

### M1 Decode profile

The matched 100K/24 capture recorded 24 Decode graph replays per rank.
Each replay executed 40 fused Gate/Up and 40 fused Down calls in each arm.
The standalone FP8 shared Down call count was zero in all M1 replays.
The rank-0 kernel rows sum the relevant GPU durations per replay and report
their P50. The native Decode span includes the rest of the forward.

| Rank-0 P50 per Decode replay (ms) | Original ATOM → Mixed fused A8W4 |
|---|---:|
| Gate/Up GPU work | 0.741 → 0.622 (−16.06%) |
| Down GPU work | 0.414 → 0.499 (+20.46%) |
| Gate/Up and Down GPU work | 1.155 → 1.120 (−3.02%) |
| Native Decode span | 8.030 → 7.986 (−0.55%) |

The Gate/Up reduction offset the higher Down time across these replays.
The isolated probe times the full rank-local fused call on seeded layer-20
inputs. The profile table measures the two GPU stages across all 40 layers
with model-generated routing. [All-rank profile audit](evidence/ptl-enabled/fused-decode-profile.json)

The rank-0 views select Gate/Up and Down in Decode replay 13. Layer 20 is
inferred from the order of the MoE pairs in the original traces.
[Original trace hashes and slice positions](evidence/ptl-enabled/perfetto/capture-manifest.json)

#### Gate/Up

**Before**

![Decode Gate/Up before](evidence/ptl-enabled/perfetto/decode-gateup-before.png)

[Open Gate/Up before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F0901a7f4c2e781204083d943c1abbd8709f80a55%2Foperators%2Ffused-moe%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-before.trace.json.gz&visStart=5094095902082813&visEnd=5094095902202813&table=slice&ts=5094095902112813&dur=18439)

**After**

![Decode Gate/Up after](evidence/ptl-enabled/perfetto/decode-gateup-after.png)

[Open Gate/Up after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F0901a7f4c2e781204083d943c1abbd8709f80a55%2Foperators%2Ffused-moe%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-after.trace.json.gz&visStart=5094567641519531&visEnd=5094567641639531&table=slice&ts=5094567641549531&dur=15679)

#### Down

**Before**

![Decode Down before](evidence/ptl-enabled/perfetto/decode-down-before.png)

[Open Down before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F0901a7f4c2e781204083d943c1abbd8709f80a55%2Foperators%2Ffused-moe%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-before.trace.json.gz&visStart=5094095902101253&visEnd=5094095902221253&table=slice&ts=5094095902131253&dur=10159)

**After**

![Decode Down after](evidence/ptl-enabled/perfetto/decode-down-after.png)

[Open Down after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F0901a7f4c2e781204083d943c1abbd8709f80a55%2Foperators%2Ffused-moe%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-after.trace.json.gz&visStart=5094567641535211&visEnd=5094567641655211&table=slice&ts=5094567641565211&dur=12439)

## Validation

- All four operator inputs passed the mixed output checks. Graph replay
  reproduced eager output exactly and the masked rows returned zero.
  Relative L2 error against the FP32 reference ranged from 1.45% to 1.67%
  for the original path and 4.36% to 4.72% for the mixed path.
  [Operator validation](evidence/ptl-enabled/fused-operator.json)
- Both serving starts completed all eight timed requests. All prompt hashes
  and cache hits matched. SSE output hashes matched on 0 of 8 pairs.
  Model-level accuracy remains unmeasured. [Matched requests](evidence/ptl-enabled/serving.json)
- All eight original rank trace hashes were verified. Each M1 Decode
  replay used the expected fused Gate/Up and Down pair per layer. PTL
  readbacks matched across both profile windows. The owned containers
  and port were released. [All-rank profile audit](evidence/ptl-enabled/fused-decode-profile.json)
