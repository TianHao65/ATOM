# Use four waves for the decode mHC reduction

Four waves share the mHC reduction. Packing the weights also removes repeated conversion work. The 40-layer replay fell from **512.223 to 472.289 µs (−7.80%)**.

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

**From reduction to weight packing.** The [single-wave reducer](decode-mhc.md) already produces the FP8 row for `wqkv_a`. Four waves share the reduction work. Packing the mHC weights separately removes the repeated FP32-to-BF16 split during Decode.

[Serving with both projection changes](../serving/integrated-20261223/README.md) · [Ordered input projection](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/input-projection/wqkv-a-mi308x.md)

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/qkv-input-tp4.md)

<a id="december-24--packed-attention-mhc"></a>

## Packed attention mHC

The combined build packs the FP32 mHC projection weights into two BF16 pieces and reuses them during decode. The isolated graph replay across 40 layers fell from 512.223 to 472.289 µs (−7.80%), with all seven outputs matching across five sets of 40 layers. [Integrated report](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/serving/integrated-20261224.md) · [Replay evidence](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/operators/mhcp01_1.json)

<a id="earlier-four-wave-reducer"></a>

## Four-wave reduction

The integrated launcher sets `ATOM_DSV41_DECODE_MHC_FP8=1`. S8 provides the single-wave control.

| Measurement | Before | After | Change |
|---|---:|---:|---:|
| Isolated µs per layer through `wqkv_a`, S8 comparison | 26.910 | 26.302 | −2.26% |

Related build · [Three-operation query fusion](../serving/integrated-20261214/README.md). GSM8K validation for that specific build is pending.

**PTL was `Enabled / VECTOR,F8` for all included measurements.**
TianHao65/ATOM adapted the single-token Triton reducer from AITER.
[Original reducer](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/_triton_kernels/fusions/mhc_fused_post_pre_delayed_rmsnorm.py) ·
[S8 fused reducer](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/qkv_quant_reducer.py) ·
[Four-wave dispatch patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/four-wave-s8/four-wave-reducer.patch)

## What

This follow-up starts from S8, which already uses the S7 single-wave
reducer. The candidate uses four waves per Decode token. Both arms use
the same producer, 160 split-K partials and 20 Sinkhorn iterations. The
reducer writes BF16 for the Indexer and compressor and E4M3FNUZ with one
FP32 scale for `wqkv_a`.

## Data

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
[Sweep and PTL audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/four-wave-s8/sweep-audit.json)

## Benchmarking and Profiling

| Workload | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s |
|---|---:|---:|---:|---:|
| 100K/1.5K, S8 → Four-wave mHC | 437.91 → 436.56 (−0.31%) | 6.459 → 6.384 (−1.15%) | 10.119 → 10.011 (−1.06%) | 142.85 → 149.84 (+4.90%) |

The throughput column includes a 2.94 s streaming gap in the baseline.
Across the other seven paired request windows, summed throughput was
148.07 → 149.82 tok/s. All eight pairs completed with full streams on
node 52, and three pairs had identical output hashes. The earlier node 34
attempt had GPU overlap and very short visible responses in five candidate
requests.
[Matched-run audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-s8-followup/decode-mhc-serving-audit.json) ·
[Earlier attempt](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-s8-followup/PTL34ATTNMHC-rejected-evidence.json)

| Operator workload | S8 → Four-wave mHC |
|---|---:|
| Isolated mHC and FP8 quantization | 16.461 → 15.820 µs/layer (−3.90%) |
| Isolated mHC through `wqkv_a` | 26.910 → 26.302 µs/layer (−2.26%) |
| Serving GPU work through `wqkv_a`, 40 layers per replay | 1.078–1.085 → 1.034–1.045 ms/rank |

The full operator chain improved in all nine isolated matched rounds.
The serving trace and compiled launch metadata show the intended M1
path at 64 threads per wave.
[Per-layer checks and timings](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/four-wave-s8/decode-qkv.json)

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

## Validation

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
[Scoring and dispatch audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-s8-followup/decode-mhc-gsm8k-audit.json) ·
[S8 question scores and PTL](https://github.com/TianHao65/ATOM/tree/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-s8-followup/gsm8k/s8) ·
[Candidate question scores and PTL](https://github.com/TianHao65/ATOM/tree/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-s8-followup/gsm8k/decode-mhc)
