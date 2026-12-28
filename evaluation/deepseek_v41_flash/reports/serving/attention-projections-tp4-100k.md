# Compare S6 through S8 attention projections on TP4

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/serving/attention-projections-tp4-100k.md) · [Stage validation](../validation/README.md)

**S6 → S8** reduced median TPOT from 6.553 to 6.223 ms with the Decode and Prefill projection changes. The S6 run included a 2.24 s streaming gap.

Separate study · [Ordered input and fused output projections](integrated-20261223/README.md) · 197.66 output tokens/s at TP4 C1 on 100K/1.5K. [Decode structure and per-layer timings](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md)

**PTL was `Enabled / VECTOR,F8` on MI308X node 34, GPUs 0–3.**
TianHao65/ATOM adapted the ROCm/AITER mHC
reducer and grouped BMM for these projection shapes.
[Original mHC reducer](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/_triton_kernels/fusions/mhc_fused_post_pre_delayed_rmsnorm.py) ·
[Original ATOM `wo_a`](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/models/deepseek_v41/attention.py#L439-L468) ·
[AITER grouped BMM](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gemm/batched/batched_gemm_bf16.py) ·
[Report overview](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md)

## What

- **S6** is the baseline with all cumulative operators through contiguous sliding-window KV addressing in Prefill CSA. The two matched steps below isolate the Decode change first, then the Prefill change. [Cumulative stage definitions](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md#attention-follow-up-100k-serving)
- **S7** adds E4M3FNUZ output and an FP32 per-token scale to the single-wave
  Decode mHC/RMSNorm reducer feeding `wqkv_a`. The Indexer and compressor still
  receive BF16.
  [Decode Q/KV operator report](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/qkv-input-tp4.md) ·
  [Dispatch patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/atom-decode-dispatch.patch)
- **S8** retains S7 and dispatches the tuned Triton BF16 grouped BMM for the
  two large Prefill `wo_a` shapes. The existing per-token FP8 quantizer feeds
  `wo_b`.
  [Prefill output projection operator report](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/woa-m1-tp4.md#prefill-bf16-grouped-output-projection) ·
  [Dispatch patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/prefill/atom-prefill-dispatch.patch)

## Data

| Parameter | Setting |
|---|---|
| Checkpoint | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` |
| Platform | MI308X gfx942, node 34 GPUs 0–3 on one NUMA node, TP4 C1, DSpark off |
| Runtime | Image `cfd987217fc4`, ROCm 7.2.4, PyTorch 2.10.0, ATOM `5f6bdb75` with overlays, AITER `ad0d5e20`, FlyDSL 0.5.3 |
| Input and output | 100,000 input tokens, 1,500 generated tokens, 89,984 cached input tokens per request |
| Timing protocol | One independent server start per stage. Arithmetic smoke check, 90K prefix prime, 100K/1.5K warmup, then eight matched profiler-off requests |
| Serving parameters | BF16 KV, FP8 index cache, 8,192-token Prefill chunks, effective 128-token KV pages, M1 Decode graph |
| Decode `wqkv_a` per rank | `M=1, N=1792, K=5120`, with 1,280 Q and 512 KV output channels |
| Prefill `wo_a` per rank | `G=2, N=1024, K=4096`, `M=8192` and `M=2048` with 1,952 live rows in the latter |
| Prefill Triton tiles | 128×128×64, four waves, two stages. The 8,192-row tile uses group M 8 and MFMA width 32. The 2,048-row tile uses group M 4 and MFMA width 16 |

[Matched requests, runtime receipts and PTL samples](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-projections/ptl34-paired-serving.json)

## Benchmarking and Profiling

**100K/1.5K serving.** S7 reduced P50 TPOT by 4.85% against S6. Adding the Prefill projection at S8 reduced P50 TTFT by 4.67% against S7.

| Stages | C | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s |
|---|---:|---:|---:|---:|---:|
| S6 → S7 · Decode Q/KV | 1 | 458.98 → 456.90 (−0.45%) | 6.553 → 6.236 (−4.85%) | 10.284 → 9.804 (−4.67%) | 139.48 → 152.86 (+9.59%) |
| S7 → S8 · Prefill output projection | 1 | 456.90 → 435.54 (−4.67%) | 6.236 → 6.223 (−0.20%) | 9.804 → 9.763 (−0.41%) | 152.86 → 153.56 (+0.46%) |
| **S6 → S8 · Both projections** | 1 | 458.98 → 435.54 (−5.11%) | 6.553 → 6.223 (−5.04%) | 10.284 → 9.763 (−5.06%) | 139.48 → 153.56 (+10.09%) |

Throughput counts every output token from the first request start through the final stream completion. This window includes a 2.24 s streaming gap in S6. The longest gaps in S7 and S8 were 21.32 and 12.76 ms, respectively.

**100K/24 profiling.** A separate request captured two large Prefill chunks and 24 M1 Decode replays per rank. The table sums the selected kernel durations on rank 0 and reports the median replay for Decode.

| Rank-0 kernel work | Stages | GPU work (ms) |
|---|---|---:|
| Decode mHC/RMSNorm through `wqkv_a`, 40 layers per replay | S6 → S7 | 1.247 → 1.088 (−12.72%) |
| Prefill `wo_a` and FP8 quantization, 8,192 rows | S7 → S8 | 31.248 → 14.941 (−52.18%) |
| Prefill `wo_a` and FP8 quantization, 2,048 rows with 1,952 live | S7 → S8 | 8.871 → 4.672 (−47.33%) |

S7 removed 40 standalone FP8 quantizer launches per Decode replay on all
four ranks. S8 used the tuned BMM for 20 layers in each Prefill chunk on
every rank. For the two chunks together, Prefill projection and quantization
GPU work went from 40.08–40.13 to 19.57–19.70 ms per rank.

### Perfetto

The screenshots use the complete rank-0 S6 and S8 traces. Prefill shows the
first output projection in the 8,192-row chunk. Decode shows the first
Q/KV input projection in replay 13. The capture manifest records the
original trace digests and Perfetto import diagnostics.
[Capture manifest](https://raw.githubusercontent.com/TianHao65/ATOM/5cce05e72f54d6630b32447ca277949c8ac58aeb/perfetto/attention-projections-ptl34/capture-manifest.json) · [SHA-256 manifest](https://raw.githubusercontent.com/TianHao65/ATOM/5cce05e72f54d6630b32447ca277949c8ac58aeb/perfetto/attention-projections-ptl34/SHA256SUMS)

#### Prefill

**Before · S6**

![Prefill before](https://raw.githubusercontent.com/TianHao65/ATOM/5cce05e72f54d6630b32447ca277949c8ac58aeb/perfetto/attention-projections-ptl34/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F5cce05e72f54d6630b32447ca277949c8ac58aeb%2Fperfetto%2Fattention-projections-ptl34%2Frank0-before.trace.json.gz&visStart=5512193271862486&visEnd=5512193274062486&table=slice&ts=5512193272172442&dur=1553568)

**After · S8**

![Prefill after](https://raw.githubusercontent.com/TianHao65/ATOM/5cce05e72f54d6630b32447ca277949c8ac58aeb/perfetto/attention-projections-ptl34/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F5cce05e72f54d6630b32447ca277949c8ac58aeb%2Fperfetto%2Fattention-projections-ptl34%2Frank0-after.trace.json.gz&visStart=5512977572953637&visEnd=5512977575153637&table=slice&ts=5512977573675615&dur=732843)

#### Decode

**Before · S6**

![Decode before](https://raw.githubusercontent.com/TianHao65/ATOM/5cce05e72f54d6630b32447ca277949c8ac58aeb/perfetto/attention-projections-ptl34/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F5cce05e72f54d6630b32447ca277949c8ac58aeb%2Fperfetto%2Fattention-projections-ptl34%2Frank0-before.trace.json.gz&visStart=5512193762874228&visEnd=5512193762964228&table=slice&ts=5512193762903648&dur=6839)

**After · S8**

![Decode after](https://raw.githubusercontent.com/TianHao65/ATOM/5cce05e72f54d6630b32447ca277949c8ac58aeb/perfetto/attention-projections-ptl34/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F5cce05e72f54d6630b32447ca277949c8ac58aeb%2Fperfetto%2Fattention-projections-ptl34%2Frank0-after.trace.json.gz&visStart=5512978041892481&visEnd=5512978041982481&table=slice&ts=5512978041924001&dur=6319)

## Validation

- **Timed requests.** ETE improved in all eight pairs at each step. S7 matched all eight S6 output hashes. S8 matched two of eight S7 hashes. Every stage passed the arithmetic smoke check.
- **GSM8K, separate stage evaluation.** S6 and S7 on node 52 and S8 on node 34 each scored 1,218/1,319 strict (92.34%) and 1,217/1,319 flexible (92.27%). All 1,319 visible completions matched across the three stages under 3-shot, C1, temperature 0 and a 256-token cap. The prompts used the original Prefill Indexer and `wo_a` paths. The 100K profiles above cover the large Prefill dispatch, and the operator tests check its numerical output. [GSM8K protocol, scores and PTL audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/gsm8k/stage-accuracy.json) · [Prefill Indexer parity](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/indexer-topk-tp4.md#validation) · [Prefill projection parity](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/woa-m1-tp4.md#validation-1)
- All 200 PTL snapshots covered the required enabled state and formats
  on the selected BDFs. The GPU ownership monitor recorded zero foreign
  contexts on those devices. Each stage released its container, port and
  GPU contexts.
- The S7 console detached after requests, profiling and cleanup had
  completed. The saved receipts passed validation. S8 used a separate
  invocation with the same devices, checkpoint, request hashes and runtime.
