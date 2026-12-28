# Decode FP8 Query Projection with Q RoPE and KV Window Write

**From Q projection to KV update.** The operator study moves Q RoPE into `wq_b`, then adds the KV write. The fused path took 5.956 µs per layer against 8.781 µs for separate launches in the final ABI test. The integrated path also folds in Q/KV normalization and query quantization. [Weight prefetch](../../serving/integrated-20261224.md#operator-checks) reduced the isolated 40-layer replay from 349.501 to 273.162 µs.

> **[#4386 vs. ATOM main](../../serving/pr-main-20261224.md)** · Stable starts. TPOT fell by 0.62%. The throughput gain was 0.33% to 0.71% across the two main comparisons. [All starts](../../serving/pr-main-20261224.md#all-starts)

> **#4386 `8976ab95` validation.** A separate GSM8K trace ran the fused path in all 40 layers for each of 58 Decode steps. The integrated build also prefetches four `wq_b` weight tiles. [GSM8K scores and coverage](../../serving/pr-main-20261224.md#pr-head-switch-validation) · [Integrated retest](../../serving/integrated-20261224.md)

> **Projection comparison.** Both builds run the five-operation query and KV-window kernel 40 times per step. The scan and window-row kernels still run once each in layer 0. [Query and KV window](../README.md#query-and-kv-window) · [Serving results](../../serving/README.md)

**PTL was `Enabled / VECTOR,F8` for all included measurements.**
TianHao65/ATOM adapted AITER's preshuffled GEMM and ATOM's sliding-window
writer for the gfx942 single-token TP4 path.
[Original AITER GEMM](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/flydsl/kernels/preshuffle_gemm.py) · [Original ATOM RoPE and window writer](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/model_ops/deepseek_v41/rope_window.py) · [Report overview](../../README.md)

## What

This post-S8 comparison starts from four-wave Decode mHC. The control
runs the FP8 query projection (`wq_b`) followed by a kernel that applies
Q RoPE and updates the KV window. Both candidates fuse Q RoPE into
`wq_b`, rounding to BF16 before rotating the last 64 channels of each Q head.

- **Q RoPE epilogue** keeps a separate kernel for the KV window update.
- **Q RoPE + KV window write** adds one workgroup to the projection launch.
  It rotates and quantizes the KV row, then writes the dequantized BF16
  data to the sliding-window ring. The dispatch uses int32 slot metadata
  and marks the KV pool as mutable for graph capture.

[Q RoPE patch](evidence/wqb-rope/operator/q-rope-epilogue.patch) · [Q + KV dispatch patch](evidence/wqb-rope/q-kv/q-kv-served.patch) · [Q + KV kernel](evidence/wqb-rope/q-kv/preshuffle_gemm_q_kv.py)

## Data

| Parameter | Setting |
|---|---|
| Checkpoint | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` |
| Runtime | ATOM `5f6bdb75`, AITER `ad0d5e20`, FlyDSL 0.5.3, ROCm 7.2.4, image `cfd987217fc4` |
| Serving control | S8 with four-wave Decode mHC, TP4 C1, DSpark off, BF16 KV, FP8 index cache |
| `wq_b` per rank | M=1, N=8,192, K=1,280, E4M3FNUZ input and weights, BF16 output |
| Projection geometry | 16 local heads × 512 channels, RoPE width 64, 16×64×256 GEMM tile, four waves per execution unit |
| Window geometry | One BF16 latent KV head, 128 rows per SWA ring |
| Operator protocol | Node 34 GPU 1 and GPU 5, 40 rank-0 checkpoint layers, 11 alternating rounds, 64 HIP Graph replays per round |
| Serving protocol | Node 52 GPUs 0–3, eight matched 100K input / 1.5K output requests, 89,984 cached input tokens per request |

## Benchmarking and Profiling

| Operator trial | Timed chain | P50 baseline (µs/layer) | P50 candidate (µs/layer) | Change |
|---|---|---:|---:|---:|
| Q RoPE epilogue | Projection, Q RoPE and KV window write | 8.812 | 8.571 | −2.74% |
| Q RoPE epilogue | Projection and Q RoPE | 7.657 | 5.855 | −23.53% |
| Q RoPE + KV window write | Projection, Q RoPE and KV window write | 8.805 | 5.945 | −32.48% |
| Q RoPE + KV window write, final ABI | Projection, Q RoPE and KV window write | 8.781 | 5.956 | −32.17% |

The production-wrapper retest measured 8.496 µs/layer for the Q RoPE
epilogue in the same rounds as the Q RoPE + KV variant. The combined
launch saved 2.860 µs/layer in the median paired comparison, about
0.114 ms across the model's 40 layers.
[Q RoPE samples](evidence/wqb-rope/operator/decode-wq-b.json) · [Q + KV production-wrapper samples](evidence/wqb-rope/q-kv/decode-wq-b-kv-production.json)

### End-to-End Serving

Each row compares eight complete requests per arm, with matching prompts
and cache hits. The Q RoPE epilogue uses the first four-wave mHC control
start. The Q + KV variant uses a restart of the same control recipe.

| Trial, control → candidate | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s |
|---|---:|---:|---:|---:|
| Q RoPE epilogue | 439.08 → 433.85 | 6.373 → 6.336 | 9.997 → 9.940 | 150.11 → 150.85 |
| **Q RoPE + KV window write** | **438.56 → 439.23** | **6.316 → 6.203 (−1.79%)** | **9.911 → 9.735 (−1.77%)** | **151.30 → 153.70 (+1.59%)** |

**Q RoPE epilogue.** All eight output hashes matched. Comparing the two
arm medians gives a 56 ms lower ETE. Pairing requests by prompt gives a
17 ms higher median ETE difference. The control restarts differed by
86 ms. In the 100K/24 traces, the longer GEMM outweighed the shorter
KV-only launch, adding 6.52–10.92 µs of projection and window-write
GPU work per token across the four ranks.
[Q RoPE matched requests](evidence/wqb-rope/q-rope-serving-pair.json) · [Control repeat](../../evidence/attention-next/control-repeat.json)

**Q RoPE + KV window write.** All eight pairs improved TPOT and ETE and
matched the SSE text hashes. The median per-request ETE reduction was
150 ms. P50 TTFT increased by 0.67 ms.
[Q + KV matched requests](evidence/wqb-rope/q-kv-serving-pair.json)

The separate 100K/24 profiles show 40 → 0 standalone window kernels per
Decode graph replay on every rank. The projection, Q RoPE and window
write chain moved from 412.66–419.40 to 241.70–245.60 µs/token across
the four ranks. Decode graph spans moved from 6.562–6.567 to
6.394–6.399 ms.
[Q RoPE trace audit](evidence/wqb-rope/decode-wq-b-four-rank-audit.json) · [Q + KV control trace audit](evidence/wqb-rope/q-kv-control-four-rank-audit.json) · [Q + KV candidate trace audit](evidence/wqb-rope/decode-wq-b-kv-four-rank-audit.json)

### Decode Serving Perfetto

These rank-0 100K/24 Decode views show the Q projection and window
kernel in M1 replay 13. The order of the CSA split stages identifies
the sample as layer 2. The candidate applies Q RoPE in `wq_b` and
uses the window kernel for BF16 KV updates.
[Capture manifest](https://raw.githubusercontent.com/TianHao65/ATOM/2a770f311cb4b1433236aee973d806efa76bf630/perfetto/attention-next/q-rope-serving/capture-manifest.json) · [SHA-256 checksums](https://raw.githubusercontent.com/TianHao65/ATOM/2a770f311cb4b1433236aee973d806efa76bf630/perfetto/attention-next/q-rope-serving/SHA256SUMS)

**Before · Q projection and shared Q/KV window kernel**

![Decode before · Q projection and shared Q/KV window kernel](https://raw.githubusercontent.com/TianHao65/ATOM/2a770f311cb4b1433236aee973d806efa76bf630/perfetto/attention-next/q-rope-serving/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F2a770f311cb4b1433236aee973d806efa76bf630%2Fperfetto%2Fattention-next%2Fq-rope-serving%2Ftraces%2Fbefore.rank0.trace.json.gz&visStart=5759947642511832&visEnd=5759947642601832&table=slice&ts=5759947642551832&dur=5799)

**After · Fused Q RoPE projection and KV-only window kernel**

![Decode after · Fused Q RoPE projection and KV-only window kernel](https://raw.githubusercontent.com/TianHao65/ATOM/2a770f311cb4b1433236aee973d806efa76bf630/perfetto/attention-next/q-rope-serving/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F2a770f311cb4b1433236aee973d806efa76bf630%2Fperfetto%2Fattention-next%2Fq-rope-serving%2Ftraces%2Fafter.rank0.trace.json.gz&visStart=5760320493880957&visEnd=5760320493970957&table=slice&ts=5760320493920957&dur=6119)

### Decode Q and KV Fusion Serving Perfetto

The rank-0 100K/24 traces show `wq_b` in M1 replay 13.
The order of the Decode CSA split stages identifies layer 2. The
control runs the projection and window kernel separately. The
candidate applies Q RoPE and writes the BF16 KV ring in the
projection launch.
[Capture manifest](https://raw.githubusercontent.com/TianHao65/ATOM/dd0a8458410a744682598400fadca9b828eac658/perfetto/attention-next/q-kv-serving/capture-manifest.json) · [SHA-256 checksums](https://raw.githubusercontent.com/TianHao65/ATOM/dd0a8458410a744682598400fadca9b828eac658/perfetto/attention-next/q-kv-serving/SHA256SUMS)

**Before · Q projection and window kernel**

![Decode before · Q projection and window kernel](https://raw.githubusercontent.com/TianHao65/ATOM/dd0a8458410a744682598400fadca9b828eac658/perfetto/attention-next/q-kv-serving/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fdd0a8458410a744682598400fadca9b828eac658%2Fperfetto%2Fattention-next%2Fq-kv-serving%2Ftraces%2Fbefore.rank0.trace.json.gz&visStart=5761274145479394&visEnd=5761274145569394&table=slice&ts=5761274145519394&dur=5599)

**After · Q projection with Q RoPE and KV window write**

![Decode after · Q projection with Q RoPE and KV window write](https://raw.githubusercontent.com/TianHao65/ATOM/dd0a8458410a744682598400fadca9b828eac658/perfetto/attention-next/q-kv-serving/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fdd0a8458410a744682598400fadca9b828eac658%2Fperfetto%2Fattention-next%2Fq-kv-serving%2Ftraces%2Fafter.rank0.trace.json.gz&visStart=5761645286688605&visEnd=5761645286778605&table=slice&ts=5761645286728605&dur=6279)

## Validation

Both operator variants reproduced the exact BF16 Q and KV pool bits for
40 layers at positions 0, 127, 128, 99,999 and 100,000. The combined
launch also checked the no-write property for dummy rows. The int32-slot
prototype used the production custom operator and verified its FakeTensor
output shape. All runtime samples qualified for PTL, with zero foreign GPU
contexts and owned containers released.
[Q RoPE PTL, dispatch and cleanup](evidence/wqb-rope/operator/) · [Q + KV PTL, dispatch and cleanup](evidence/wqb-rope/q-kv/)

The first serving start exposed a FlyDSL ABI overflow during graph capture.
The large BF16 pool's flattened extent exceeded signed 32-bit range. The
final wrapper passes a one-element view with the same base address into
FlyDSL and declares the full pool mutable at the PyTorch boundary. The
kernel rebases the addressed KV row with 64-bit arithmetic. The final ABI
test reproduced the initial encoder error on CPU, then verified four
correct GPU graph writes beyond the signed 32-bit element limit and passed
all 200 ordinary query and ring comparisons again.
[Rejected start](evidence/wqb-rope/q-kv/rejected-serving-start.json) · [ABI encoding check](evidence/wqb-rope/q-kv/large-pool/large-pool-abi.json) · [Large-offset GPU replay and PTL](evidence/wqb-rope/q-kv/large-pool/)

### GSM8K

Independent node 34 starts scored all 1,319 questions with 3-shot prompts,
C1, temperature 0 and a 256-token cap. The control and the combined
Q + KV candidate used GPUs 4–7. The Q RoPE epilogue used GPUs 0–3.
PTL was `Enabled / VECTOR,F8` throughout scoring.

| Arm | Strict match | Flexible extract |
|---|---:|---:|
| Four-wave mHC control | 1,225/1,319 (92.87%) | 1,224/1,319 (92.80%) |
| Q RoPE epilogue | 1,225/1,319 (92.87%) | 1,224/1,319 (92.80%) |
| Q RoPE + KV window write | 1,225/1,319 (92.87%) | 1,224/1,319 (92.80%) |

Both variants reproduced all 1,319 response texts. Each scoring server
recorded its fused operation on every rank during M1 Decode graph
capture. The scored C1 requests replay that single-token graph.
[Evaluation protocol](../../evidence/attention-next/gsm8k/control/EVAL_PROTOCOL.json) · [Control scores, questions and PTL](../../evidence/attention-next/gsm8k/control/) · [Q RoPE scores, questions and PTL](../../evidence/attention-next/gsm8k/decode-q-rope/) · [Q + KV scores, questions and PTL](../../evidence/attention-next/gsm8k/decode-q-kv/)
