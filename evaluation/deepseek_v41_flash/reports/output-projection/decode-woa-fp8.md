# Fuse decode `wo_a` and FP8 quantization

**Two output paths.** In #4385 the grouped GEMV writes partial sums and the combine kernel produces FP8 activations and a shared scale. The integrated path moves reduction and quantization into `wo_b` so the second projection consumes those partials directly.

[Serving with both projection changes](../serving/integrated-20261223/README.md) · [Fused output projection](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/output-projection/wo-ab-mi308x.md)

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/woa-m1-tp4.md) · [ROCm/ATOM #4385](https://github.com/ROCm/ATOM/pull/4385) · [S4 → S5 validation](../validation/README.md)

<a id="december-24--4385-against-main"></a>

## [#4385](https://github.com/ROCm/ATOM/pull/4385) against main

TPOT fell by 3.06%. All eight requests finished sooner than on either main start. The comparison uses online PTPC FP8 experts, TP4 and C1, with 100K input and 1,500 output tokens.

| Build | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) |
|---|---:|---:|---:|---:|
| Main [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522) | 138.70 | 581.52 | 6.817 | 10.802 |
| [`2f8f2280`](https://github.com/ROCm/ATOM/commit/2f8f2280896c20d3b7dac6dde328ac0ecc00eab2) | 142.91 (+3.03%) | 581.39 (−0.02%) | 6.608 (−3.06%) | 10.489 (−2.90%) |

One PR start and two main starts passed the timing checks. [All starts, including the excluded runs](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/serving/pr-main-20261224.md#all-starts) · [Excel](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/evidence/pr-main-20261224/pr-comparison.xlsx) · [GSM8K status for this main comparison](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/serving/pr-main-20261224.md#validation)

The switch comparison at `6d38a453` ran off/on/on/off. One of two enabled starts passed the stability limits at 141.50 tokens/s, 581.17 ms TTFT, 6.670 ms TPOT and 10.579 s E2E. Both disabled starts and the other enabled start had multi-second stream gaps. Neither pair in this run qualified for a throughput comparison. [Four-start results](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4385/serving/summary.json) · [Per-request data](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4385/serving/requests.csv) · [Serving PTL](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4385/serving/ptl.jsonl.gz)

Switching on the fusion changed GSM8K strict match from 1,215/1,319 to 1,222/1,319 and flexible extract from 1,214/1,319 to 1,221/1,319. A separate replay verified dispatch on all 40 layers. [Protocol](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4385/gsm8k/protocol.json) · [Scores](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4385/gsm8k/scores.json) · [Per-question evidence](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4385/gsm8k/per-question.csv.gz) · [PTL](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4385/gsm8k/ptl.jsonl.gz) · [Dispatch](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4385/gsm8k/dispatch.json)

<a id="earlier-measurements"></a>

## Projection and FP8 quantization

The #4385 test isolates the single-row `wo_a` path. The [integrated build](../serving/integrated-20261223/README.md#output-projection) uses the packed projection and fused `wo_b` path.

| Measurement | Before | After | Change |
|---|---:|---:|---:|
| Rank 0 µs per decode step, #4385 | 657.56 | 461.69 | −29.79% |

Related build · [Three-operation query fusion](../serving/integrated-20261214/README.md). The [projection validation](../serving/integrated-20261223/README.md#validation) covers the two integrated projection builds.

## What

**MI308X · PTL `Enabled / VECTOR,F8` · TP4 C1.**

Enable `ATOM_DSV41_DECODE_WOA_FP8=1` to fuse the single-token BF16 grouped attention output projection and the per-token FP8 quantization consumed by `wo_b`. The switch defaults to 0. The two groups split the reduction along K and share one FP32 activation scale per token. The kernel takes the output of ATOM's existing inverse RoPE and can run independently of changes to sparse attention. [Original grouped projection by TianHao65](https://github.com/TianHao65/ATOM/blob/e73f961949a04e7ffe3a69fefa37b3bec6ecee3d/operators/output-projection/woa-m1-tp4.md#isolated-operator)

## Data

The target is DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` on 80-CU gfx942, TP4 C1, BF16 KV, FP8 Indexer cache and DSpark off. Each rank computes `G=2, M=1, N=1024, K=4096` with BF16 weights and activations. The output is E4M3FNUZ with one FP32 scale across 2,048 channels.

The control is official ATOM `9a59c3c0`. The candidate adds just this PR and enables `ATOM_DSV41_DECODE_WOA_FP8=1`. Both serve DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` with BF16 KV, FP8 Indexer cache, DSpark off and online routed-expert conversion. The runtime is ROCm 7.2.4, PyTorch 2.10.0, AITER `e62e1a7e` and FlyDSL 0.5.5. Node 34 GPUs 4–7 served the timing and profile requests. GPUs 0–3 ran GSM8K. [PR commit](https://github.com/TianHao65/ATOM/commit/fdec29b7bf9d18ccd25611edac1ab40e73d20cc6) · [Serving protocol](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/protocol/serving.json) · [Matched requests and settings](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/serving/ete.json)

## Benchmarking and Profiling

Each arm ran a 90K prefix prime and a target-shape warmup, then eight paired 100K input / 1,500 output requests with profiling off. Each timed request reused 89,984 tokens. Latencies are request medians. Throughput covers all 12,000 output tokens over the full timed window.

| C | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) |
|---:|---:|---:|---:|---:|
| 1 · parent → PR | 128.81 → 133.94 (+3.98%) | 584.79 → 585.47 (+0.12%) | 7.360 → 7.053 (-4.17%) | 11.619 → 11.156 (-3.98%) |

GPU measurements used `fdec29b7`. Review follow-up `5ce88269` adds dispatch tests and a copyright comment. The executable Python AST of the production implementation is identical. [Code comparison](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/validation/production-identity.json) · [Review-head CPU tests](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/validation/review-head-cpu.json)

TTFT improved in 3/8 pairs, TPOT in 8/8 and ETE in 8/8. 3/8 response text hashes matched. [Per-request timings](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/serving/ete.json) · [Serving PTL and ownership samples](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/serving/ete-ptl.jsonl.gz)

A separate parent restart measured 584.13 ms TTFT, 7.041 ms/token TPOT, 11.139 s ETE and 134.62 output tok/s. [Both parent starts](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/control/repeat.json)

Independent restart pair on the same four cards, eight more requests per arm.

| C | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) |
|---:|---:|---:|---:|---:|
| 1 · repeat parent → repeat PR | 134.62 → 136.48 (+1.38%) | 584.13 → 583.81 (-0.05%) | 7.041 → 6.962 (-1.12%) | 11.139 → 11.018 (-1.09%) |

[Repeat request timings](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/repeat/ete.json) · [Repeat PTL receipts](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/repeat/ete-ptl.jsonl.gz)

Both serving pairs reduced TPOT and ETE. The repeat saved 0.079 ms/token and 0.121 s ETE. Prefill TTFT was within 1 ms in both pairs. The profile below measures the changed Decode operator directly.

Across 23 M1 graph replays of the matched 100K/24 request, all 40 layers on each rank used the new GEMV and FP8 combine. Rank 0 projection plus activation quantization fell from 657.56 to 461.69 µs/step (−29.79%), saving 190.44–198.48 µs/step across ranks. The 60 Prefill calls retained their original grouped BMM and quantizer, including the bounded single-row projection and rank 0 measured 39.645 and 39.647 ms across the two chunks. The two profiled response content hashes matched.

[Four-rank operator timing](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/perfetto/operator-comparison.json) · [Capture receipts](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/perfetto/profile-receipts.json) · [Complete traces, images and hashes](https://github.com/TianHao65/ATOM/tree/3c426818990597ce820bb47aa67d288688878e59/woa/perfetto)

### Perfetto · Prefill and Decode

The 100K/24 profile used the same prefix and prompt on both versions. Each link opens the original rank-0 GPU event.
Rank 0, first attention layer by model order. Prefill shows the grouped BF16 projection and standalone FP8 quantization for the first 8,192 rows at context 98,048. Decode shows M1 graph replay 13, from the grouped projection through the last write of quantized activations and scale; the surrounding inverse RoPE, wo_b and TP reduction stay outside the blue area.

**Prefill · before**

![Prefill · before](https://raw.githubusercontent.com/TianHao65/ATOM/2422960ebfd2ea2ce4b01aeb33aa53958bf40fa5/woa/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F2422960ebfd2ea2ce4b01aeb33aa53958bf40fa5%2Fwoa%2Fperfetto%2Fbefore.rank0.trace.json.gz&visStart=6018450477419690&visEnd=6018450479919690&table=slice&ts=6018450477890066&dur=1541128)

**Prefill · after**

![Prefill · after](https://raw.githubusercontent.com/TianHao65/ATOM/2422960ebfd2ea2ce4b01aeb33aa53958bf40fa5/woa/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F2422960ebfd2ea2ce4b01aeb33aa53958bf40fa5%2Fwoa%2Fperfetto%2Fafter.rank0.trace.json.gz&visStart=6020235855748752&visEnd=6020235858248752&table=slice&ts=6020235856219727&dur=1540208)

**Decode · before**

![Decode · before](https://raw.githubusercontent.com/TianHao65/ATOM/2422960ebfd2ea2ce4b01aeb33aa53958bf40fa5/woa/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F2422960ebfd2ea2ce4b01aeb33aa53958bf40fa5%2Fwoa%2Fperfetto%2Fbefore.rank0.trace.json.gz&visStart=6018451113548818&visEnd=6018451113628818&table=slice&ts=6018451113580538&dur=11999)

**Decode · after**

![Decode · after](https://raw.githubusercontent.com/TianHao65/ATOM/2422960ebfd2ea2ce4b01aeb33aa53958bf40fa5/woa/perfetto/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F2422960ebfd2ea2ce4b01aeb33aa53958bf40fa5%2Fwoa%2Fperfetto%2Fafter.rank0.trace.json.gz&visStart=6020236490008394&visEnd=6020236490088394&table=slice&ts=6020236490042614&dur=7239)

## Validation

On 40 real TP4 rank-0 checkpoint weights at M=1, the official BF16 grouped BMM plus per-token FP8 quantization took 14.041 µs/layer and the fused path took 9.334 µs/layer (−33.53%). Seven alternating rounds each replayed a 40-layer graph 64 times. All 40 FP32 scales matched exactly. One of 81,920 FP8 bytes differed, in layer 19. the largest layerwise relative L2 error after dequantization was 6.46e-4. A separate HIP graph test exercised a zero row and a new input on replay.

On a separate capture of GSM8K question 0, all four ranks executed 40 optimized projections in each of 58 single-token Decode graph replays. The one Prefill forward used the original projection. [Checkpoint outputs and timings](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/validation/checkpoint-op.json) · [GPU graph test](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/validation/graph-test.log) [Operator PTL receipts](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/validation/checkpoint-ptl.jsonl.gz)
ATOM’s full CPU unit-test script on the GPU-tested code recorded 22,068 passed, 2,390 skipped and three expected failures. [CPU-only precheck](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/validation/cpu-precheck.json)

GSM8K used all 1,319 test questions with 3-shot prompts, greedy decoding, C1 and a 256-token generation cap. The tokenizer, evaluator, seeds, stop rules and prompt hashes matched.

| Version | Strict exact match | Flexible exact match |
|---|---:|---:|
| Official parent | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |
| PR enabled | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |

408/1,319 generated responses matched exactly. [Evaluation protocol](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/serving/gsm8k-protocol.json) · [Aggregate scores](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/serving/gsm.json) · [Per-question scores and hashes](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/serving/gsm8k-per-question.csv.gz) · [PTL receipts](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/serving/gsm-ptl.jsonl.gz)

On a separately captured GSM8K question, all four ranks used both the grouped GEMV and fused quantization in all 40 layers of each M1 Decode replay. [GSM8K dispatch receipt](https://github.com/TianHao65/ATOM/blob/3c426818990597ce820bb47aa67d288688878e59/woa/validation/gsm8k-dispatch.json)

<details>
<summary>Operator tuning, controls and trace evidence</summary>

**PTL was `Enabled / VECTOR,F8` on node 52 MI308X GPU 5 for the isolated
operator and GPUs 0–3 for serving.** All 169 operator guard samples had
qualifying PTL and an empty foreign-process list. [Operator device audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/woa-m1-audit.json) · [Serving device audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-followup/paired-serving.json)

The baseline projection comes from ROCm/ATOM. TianHao65/ATOM contributed
the tested grouped GEMV and fused FP8 quantization. [Original ATOM output projection](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/models/deepseek_v41/attention.py#L425-L453) · [Tested Triton grouped GEMV](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/dsv41_woa.py#L12) · [Tested Split-K combine and FP8 quantization](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/dsv41_woa.py#L27) · [Report overview](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md)

## What

S5 changes the single-token Decode `wo_a` between HIP attention with
fused inverse RoPE and the PTPC `wo_b` projection. The original gfx942
path applies `torch.bmm` to BF16 inputs and weights, then quantizes the
result. The operator sweep compared two Triton implementations.

- **Grouped GEMV** computes four output columns per tile with four waves
  and accumulates the full 4,096-element reduction in FP32.
- **Split-K GEMV with fused quantization**, used in S5 serving, splits K
  into two 2,048-element tiles. Its eight-wave epilogue combines the FP32
  partials, rounds to BF16, and produces E4M3FNUZ with one FP32 scale
  across all 2,048 outputs for `wo_b`. [ATOM serving adapter patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-followup/atom-attention.patch) · [Serving adapter generator](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/stage_woa.py)

S8 tunes the same projection for two multi-token shapes. [Prefill BF16 grouped output projection](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/woa-m1-tp4.md#prefill-bf16-grouped-output-projection)

## Data

| Parameter | Setting |
|---|---|
| Checkpoint | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, TP4 rank 0 |
| Device and runtime | MI308X gfx942, 80 CUs, physical GPU 5, image `cfd987217fc4`, PyTorch 2.10.0, ROCm 7.2.4, Triton 3.8.0 |
| Per-rank `wo_a` | `G=2, M=1, N=1024, K=4096`, contiguous `[M,G,K]` input, `[G,N,K]` weights, and `[M,G,N]` output |
| Weights and activations | 40 rank-local checkpoint tensors dequantized from E4M3/E8M0 with the ATOM BF16 conversion, 640 MiB, one seeded synthetic BF16 activation per layer |
| Serving | TP4 C1, DSpark off, BF16 KV cache, FP8 index cache, one independent start per arm, eight matched 100K/1.5K requests per start with 89,984 cached input tokens |
| Serving profile | Separate 100K/24 request per arm, two Prefill chunks and 24 M1 Decode graph replays per rank |
| Isolated timing | Median of seven alternating GPU-event rounds, 64 graph replays of 40 calls per round, preallocated outputs |

## Benchmarking and Profiling

### Isolated operator

| Timed operation | Implementation | One repeated weight (µs) | Cycling 40 weights (µs) | Cycling latency change |
|---|---|---:|---:|---:|
| BF16 `wo_a` | `torch.bmm` | 10.711 | 11.771 | — |
| BF16 `wo_a` | AITER skinny GEMV, two group launches | 51.854 | 52.252 | +343.92% |
| BF16 `wo_a` | Triton grouped GEMV | 5.392 | **6.981** | **−40.69%** |
| `wo_a` and per-token FP8 quantization | `torch.bmm` and AITER quantization | 12.873 | 14.041 | — |
| `wo_a` and per-token FP8 quantization | Triton Split-K with fused quantization | 7.802 | **9.067** | **−35.42%** |

The cycling measurements read all 40 weight tensors in model order using a
single-GPU harness. Both fused kernels and the separate baseline quantizer are
included in their respective timings. [Per-round measurements and benchmark](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/woa-m1-audit.json) · [Benchmark source](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/bench_woa.py)

### Serving profile

In the S3 → S5 trace comparison, rank-0 P50 GPU time for `wo_a` and FP8
quantization across 40 layers fell from **0.661 to 0.461 ms per M1 Decode
replay**. The S3 stack already included fused MoE, Decode Ballot Top-k and
HIP CSA. The 100K/1.5K ETE comparison measured the combined effect of S4
Prefill Indexer row partitioning and S5 Decode projection. [Four-rank kernel audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-followup/attention-chains.json) · [Combined serving results](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md#attention-follow-up-100k-serving)

### Perfetto

These rank-0 captures use the complete 100K/24 serving traces. The Prefill
pair shows the projection at 8,192 query tokens and context 98,048. Both
arms use CK grouped BF16 BMM and separate quantization for this shape.
The Decode pair shows the projection at M1 on graph replay 13. The first
HIP attention call and projection order identify layer 0 in both phases.
Each selected chain includes `wo_b`. [Capture manifest and original trace hashes](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/perfetto/capture-manifest.json)

#### Prefill

**Before**

![Prefill before](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-before.trace.json.gz&visStart=5321973571012570&visEnd=5321973573263257&table=slice&ts=5321973571162570&dur=1558886)

**After**

![Prefill after](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-after.trace.json.gz&visStart=5324468385866480&visEnd=5324468388117167&table=slice&ts=5324468386016480&dur=1549484)

#### Decode

**Before**

![Decode before](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-followup/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-before.trace.json.gz&visStart=5321974110805217&visEnd=5321974110857736&table=slice&ts=5321974110820217&dur=12719)

**After**

![Decode after](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-followup/perfetto/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-after.trace.json.gz&visStart=5324468879442761&visEnd=5324468879495280&table=slice&ts=5324468879457761&dur=6919)

## Validation

- The selected BF16 GEMV agreed at the bit level on 12,285 of 12,288 output
  values across six sampled layers. The largest absolute error was
  `3.052e-5`, and the largest relative RMSE was `3.696e-7`.
- The Split-K candidate matched all 12,288 FP8 bytes and all six FP32 scales
  against the separate baseline projection and quantization. Serving
  traces confirmed 40 fused output projections in every M1 replay on all
  four ranks. Two of eight SSE output hashes matched in the combined
  S3 → S5 serving comparison.
- The separate S4 → S5 GSM8K evaluation used all 1,319 questions, 3-shot,
  C1, temperature 0 and a 256-token cap. S4 scored 1,223/1,319 strict
  (92.72%) and 1,222/1,319 flexible (92.65%). S5 scored 1,238/1,319
  strict (93.86%) and 1,237/1,319 flexible (93.78%). The scoring logs
  record the M1 Decode graph bucket. [GSM8K protocol, scores and checksummed question and PTL evidence](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/gsm8k/stage-accuracy.json)
- PTL readbacks matched before and after testing. Cleanup confirmed the
  owned container and GPU processes had exited. [Numeric and cleanup audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/woa-m1-audit.json)

</details>
