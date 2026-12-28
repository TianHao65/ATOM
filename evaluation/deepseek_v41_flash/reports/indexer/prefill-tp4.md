# Shard prefill Indexer rows across TP4

**Avoid replicated scoring.** Each TP4 rank scores one quarter of the Prefill query rows. An all-gather restores the K512 indices in query order. The split applies only to the two supported row and score-plane shapes.

[Serving with both projection changes](../serving/integrated-20261223/README.md) · [Prefill shapes and control](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#prefill)

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/indexer-topk-tp4.md) · [ROCm/ATOM #4384](https://github.com/ROCm/ATOM/pull/4384) · [S3 → S4 validation](../validation/README.md)

<a id="december-24--4384-against-main"></a>

## [#4384](https://github.com/ROCm/ATOM/pull/4384) against main

TTFT fell by 44.99 ms (7.74%). All eight prompts reached the first token sooner than on either main start. The comparison uses online PTPC FP8 experts, TP4 and C1, with 100K input and 1,500 output tokens.

| Build | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) |
|---|---:|---:|---:|---:|
| Main [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522) | 138.70 | 581.52 | 6.817 | 10.802 |
| [`3b48a999`](https://github.com/ROCm/ATOM/commit/3b48a999102788e833e2e8e28fcb46e4690ed554) | 139.51 (+0.58%) | 536.53 (−7.74%) | 6.811 (−0.08%) | 10.746 (−0.52%) |

One PR start and two main starts passed the timing checks. [All starts, including the excluded runs](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/serving/pr-main-20261224.md#all-starts) · [Excel](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/evidence/pr-main-20261224/pr-comparison.xlsx) · [GSM8K status for this main comparison](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/serving/pr-main-20261224.md#validation)

A switch comparison at `3b48a999` measured 1,220/1,319 off and 1,218/1,319 on for GSM8K strict match, and 1,220/1,319 off and 1,217/1,319 on for flexible extract. Both arms used replicated scoring on these prompts. Separate MI308X checks matched all 10,485,760 K512 IDs per rank across the two split shapes, including padding. [Protocol](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4384/gsm8k/protocol.json) · [Scores](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4384/gsm8k/scores.json) · [Per-question evidence](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4384/gsm8k/per-question.csv.gz) · [PTL](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4384/gsm8k/ptl.jsonl.gz) · [Dispatch](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4384/gsm8k/dispatch.json) · [Target-shape checks](https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4384/indexer-checks.json)

<a id="earlier-measurements"></a>

## TP4 row partition

The integrated launcher sets `ATOM_DSV41_PREFILL_INDEXER_TP=1`. The paged scorer uses a second tile of 50,048 columns. The prototype study also reports a 50,000-column case.

| Measurement | Before | After | Change |
|---|---:|---:|---:|
| Rank 0 ms across two prefill chunks, #4384 | 60.84 | 16.70 | −72.55% |

Related build · [Three-operation query fusion](../serving/integrated-20261214/README.md). The [projection validation](../serving/integrated-20261223/README.md#validation) covers the two integrated projection builds.

## What

**MI308X · PTL `Enabled / VECTOR,F8` · TP4 C1.**

DeepSeek-V4.1's paged FP8 Indexer scores every Prefill query on every TP rank. Enable `ATOM_DSV41_PREFILL_INDEXER_TP=1` to score one contiguous quarter of the rows per rank and gather the stable K512 int32 indices in query order. The switch defaults to 0 and must be identical on all four TP ranks because the enabled path enters an all-gather. The model uses the existing Indexer eligibility check to exclude KV-consumer deployments. This uses ATOM's existing TP row split and gather. [Original TP4 study by TianHao65](https://github.com/TianHao65/ATOM/blob/e73f961949a04e7ffe3a69fefa37b3bec6ecee3d/operators/indexer-topk/indexer-topk-tp4.md#prefill-fp8-indexer) · [Earlier ATOM row-partition work](https://github.com/ROCm/ATOM/pull/2722)

## Data

The opt-in path targets 80-CU gfx942, plain TP4, one Prefill request, 32 Indexer heads of width 128, ratio 2 and stable K512. The measured query-row and physical score-plane dimensions are 8,192 × 49,024 and 2,048 × 50,048. The widths come from 128-token pages and 64 compressed rows per page at contexts 98,048 and 100,000. The second bucket contains 1,952 live query rows. Other geometries use the standard scorer.

The control is official ATOM `9a59c3c0`. The candidate adds just this PR and enables `ATOM_DSV41_PREFILL_INDEXER_TP=1`. Both serve DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` with BF16 KV, FP8 Indexer cache, DSpark off and online routed-expert conversion. The runtime is ROCm 7.2.4, PyTorch 2.10.0, AITER `e62e1a7e` and FlyDSL 0.5.5. Node 34 GPUs 4–7 served the timing and profile requests. GPUs 0–3 ran GSM8K. [PR commit](https://github.com/TianHao65/ATOM/commit/5650ff551a1a908820fb9f002b0f3f72cae996d8) · [Serving protocol](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/protocol/serving.json) · [Matched requests and settings](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/ete.json)

## Benchmarking and Profiling

Each arm ran a 90K prefix prime and a target-shape warmup, then eight paired 100K input / 1,500 output requests with profiling off. Each timed request reused 89,984 tokens. Latencies are request medians. Throughput covers all 12,000 output tokens over the full timed window.

| C | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) |
|---:|---:|---:|---:|---:|
| 1 · parent → PR | 128.81 → 135.32 (+5.05%) | 584.79 → 540.28 (-7.61%) | 7.360 → 7.032 (-4.46%) | 11.619 → 11.081 (-4.63%) |

TTFT improved in 8/8 pairs, TPOT in 8/8 and ETE in 8/8. 3/8 response text hashes matched. [Per-request timings](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/ete.json) · [Serving PTL and ownership samples](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/ete-ptl.jsonl.gz)

A separate parent restart measured 584.13 ms TTFT, 7.041 ms/token TPOT, 11.139 s ETE and 134.62 output tok/s. [Both parent starts](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/control/repeat.json)

Independent restart pair on the same four cards, eight more requests per arm.

| C | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) |
|---:|---:|---:|---:|---:|
| 1 · repeat parent → repeat PR | 134.62 → 132.21 (-1.79%) | 584.13 → 541.62 (-7.28%) | 7.041 → 7.218 (+2.52%) | 11.139 → 11.359 (+1.98%) |

[Repeat request timings](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/repeat/ete.json) · [Repeat PTL receipts](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/repeat/ete-ptl.jsonl.gz)

Both independent starts reduced TTFT (-7.61% and -7.28%), with a faster first token in all 16 matched pairs. Full request ETE moved -4.63% in the first pair and +1.98% in the repeat. The changed GPU work is in Prefill.

The six Prefill scoring and K512 chains took **60.84 → 16.70 ms** on rank 0, including all six candidate ID gathers. Each rank saved 43.53–44.14 ms. The TTFT change was -44.51 ms. The eight Decode K512 selectors kept the same launches, so the TPOT difference is not attributable to row partitioning.

[Four-rank operator timing](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/perfetto/operator-comparison.json) · [Capture receipts](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/perfetto/profile-receipts.json) · [Complete traces, images and hashes](https://github.com/TianHao65/ATOM/tree/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/perfetto)

### Perfetto · Prefill and Decode

The 100K/24 profile used the same prefix and prompt on both versions. Each link opens the original rank-0 GPU event.
The selections show the first indexed layer (layer 2 by model order) in the 8,192-row Prefill chunk and in M1 Decode replay 13.

**Prefill · before**

![Prefill · before](https://raw.githubusercontent.com/TianHao65/ATOM/3c426818990597ce820bb47aa67d288688878e59/s4/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F3c426818990597ce820bb47aa67d288688878e59%2Fs4%2Fperfetto%2Fbefore.rank0.trace.json.gz&visStart=6018450505881450&visEnd=6018450526881450&table=slice&ts=6018450507865360&dur=12152270)

**Prefill · after**

![Prefill · after](https://raw.githubusercontent.com/TianHao65/ATOM/3c426818990597ce820bb47aa67d288688878e59/s4/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F3c426818990597ce820bb47aa67d288688878e59%2Fs4%2Fperfetto%2Fafter.rank0.trace.json.gz&visStart=6023435285082573&visEnd=6023435306082573&table=slice&ts=6023435293304460&dur=3021297)

**Decode · before**

![Decode · before](https://raw.githubusercontent.com/TianHao65/ATOM/3c426818990597ce820bb47aa67d288688878e59/s4/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F3c426818990597ce820bb47aa67d288688878e59%2Fs4%2Fperfetto%2Fbefore.rank0.trace.json.gz&visStart=6018451114017800&visEnd=6018451114107800&table=slice&ts=6018451114026020&dur=6319)

**Decode · after**

![Decode · after](https://raw.githubusercontent.com/TianHao65/ATOM/3c426818990597ce820bb47aa67d288688878e59/s4/perfetto/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F3c426818990597ce820bb47aa67d288688878e59%2Fs4%2Fperfetto%2Fafter.rank0.trace.json.gz&visStart=6023435854918721&visEnd=6023435855008721&table=slice&ts=6023435854927121&dur=5799)

## Validation

On each rank the production scorer matched all **4,194,304 + 1,048,576** stable K512 IDs, including the tie-dense row and 96 padded rows in the final chunk. No ordering, range or padding errors were found. The eligibility tests include standalone and multi-connector KV consumers, producers, offload-only transfers and the rank-uniform TP4 setting. [Long-shape numerical check](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/long-indexer.json) · [Test source](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/check_indexer.py) · [PTL](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/long-shape-ptl.jsonl.gz)
Bare CPU CI on `5650ff55` ran ATOM’s unit-test script with CPU-only PyTorch and no AITER. 22086 passed, 2389 skipped, 3 xfailed, 9 warnings in 700.19s (0:11:40). [CPU precheck](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/cpu-precheck.json)

GSM8K used all 1,319 test questions with 3-shot prompts, greedy decoding, C1 and a 256-token generation cap. The tokenizer, evaluator, seeds, stop rules and prompt hashes matched.

| Version | Strict exact match | Flexible exact match |
|---|---:|---:|
| Official parent | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |
| PR enabled | 1,224/1,319 (92.80%) | 1,225/1,319 (92.87%) |

396/1,319 generated responses matched exactly. [Evaluation protocol](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm8k-protocol.json) · [Aggregate scores](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm.json) · [Per-question scores and hashes](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm8k-per-question.csv.gz) · [PTL receipts](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm-ptl.jsonl.gz)

GSM8K prompts used the ordinary Prefill scorer. A separately captured benchmark question also showed no K512 ID gather on any rank. The long-shape check above exercises the optimized branch. [GSM8K dispatch receipt](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/gsm8k-dispatch.json) · [All scored prompt lengths and per-layer paths](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/gsm8k-target-layers.json)

<details>
<summary>Operator tuning, controls and trace evidence</summary>

**PTL was `Enabled / VECTOR,F8` on node 52 MI308X GPUs 0–3 for serving,
GPU 4 for the Prefill scorer sweep, and GPUs 4–7 for the isolated TP4
Prefill run.** [Serving device audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/ptl-enabled/audit.json) · [Prefill operator device audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/prefill-row-partition/results.json)

Tianxing Wu (`@Chi-Chu319`) wrote the original AITER Decode Ballot Top-k kernel.
TianHao65/ATOM added the Prefill TP4 row partition using AITER's FP8 scorer.
[Original HIP Ballot Top-k kernel](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L893) · [AITER paged FP8 MQA logits kernel](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gluon/pa_mqa_logits.py#L572) · [ATOM row-partition adapter](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-followup/atom-attention.patch#L156) · [Report overview](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md)

## What

- **S4 · Prefill TP4 query-row partition.** Each rank scores a contiguous slice of
  query rows against its full local FP8 key cache. An in-place RCCL
  all-gather assembles stable K512 int32 IDs in the original query order.
  The serving adapter uses the existing AITER kernels at the two measured
  C1 ratio-2 shapes in layers 2, 8, and 14. [Stable radix Top-k kernel](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/csrc/kernels/topk_per_row_kernels.cu#L4443)

## Data

The table gives the workloads for the original Decode Ballot comparison
and the Prefill row-partition tests. Both used MI308X gfx942, image
`cfd987217fc4`, ROCm 7.2.4, PyTorch 2.10.0 and AITER `ad0d5e20`.

| Parameter | Decode Ballot | Prefill TP4 row partition |
|---|---|---|
| Checkpoint | DeepSeek-V4.1-Flash-1017 `08c8657`, online FP8 PTPC for FFN experts | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` |
| ATOM | Tested overlay `b2b8a1b` | `5f6bdb75` with attention overlays |
| Model serving | TP4 Base, C1, DSpark off, BF16 KV and FP8 paged index cache | TP4 C1, DSpark off, BF16 KV and FP8 paged index cache |
| Serving timing | 100K input / 150 output, eight matched requests per independent start, M1 Decode graph, profiler off | 100K input / 1.5K output, eight matched requests per independent start for the combined candidate, profiler off |
| Cache and profile | 90K prefix prime, 89,984 cached tokens per timed request, separate 100K/24 profiles per arm with two Prefill chunks and 24 Decode replays | Same prefix and profile geometry, plus one 100K/1.5K warmup per start |
| Indexer geometry | `next_n=1`, stable K512, FP32 logits and int32 output `[1,512]` | 32 heads × 128 dimensions, FP8 E4M3FNUZ Q/K, FP32 logits, stable K512 int32 IDs, eight compressed keys per preshuffled 16-token cache page |
| Prefill shapes | — | 8,192 rows at context 98,048, width 49,024. 1,952 live rows padded to 2,048 at context 100,000, width 50,000. |
| Isolated timing | — | Eight alternating rounds × 12 eager calls after parity warmup, with seeded synthetic FP8 input, causal bounds, and permuted physical pages |

[Ballot run audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/ptl-enabled/audit.json) · [100K/150 serving and quantization settings](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/ptl-enabled/benchmark-setup.json) · [Prefill benchmark source](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/prefill-row-partition/bench_prefill_indexer.py) · [Combined serving configuration](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-followup/paired-serving.json)

## Benchmarking and Profiling

### Cumulative TP4 serving steps

S2 and S4 are separate 100K/1.5K starts from the cumulative series.
S4 includes both HIP CSA and Prefill row partitioning on top of S2.
Both used DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` on node 52 GPUs
0–3 with TP4 C1, DSpark off, BF16 KV and FP8 index cache. Each start
timed eight requests with 89,984 cached input tokens after a 90K prefix
prime. S4 also ran a 100K/1.5K warmup before timing.

| Stage | Enabled functionality | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s |
|---|---|---:|---:|---:|---:|
| S2 | Fused MoE and Decode Wave-Ballot Top-k, with ATOM Triton attention | 588.77 | 6.838 | 10.836 | 137.20 |
| S4 | Fused MoE, Decode Wave-Ballot Top-k, HIP CSA and Prefill TP4 query-row partitioning | 464.07 | 6.737 | 10.589 | 141.71 |

Each S2 rank executed eight Ballot selectors per M1 replay. Each S4
rank also executed three partitioned score, selection, and ID gather
chains per Prefill chunk. Both steps used the original output projection.
[S2 timings and dispatch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/operator-steps/decode-indexer-topk.json) · [S4 timings and dispatch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/operator-steps/prefill-indexer-row-partition.json) · [All cumulative steps](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md#attention-follow-up-100k-serving)

### Prefill FP8 Indexer

Isolated latency is the median of each round's slowest rank. The candidate
scores 2,048 or 512 rows per rank and includes all-gather into the 16 MiB
or 4 MiB final ID tensor, respectively.

| Prefill shape | Replicated score + K512 | TP4 row partition + all-gather | Change |
|---|---:|---:|---:|
| 8,192 live rows, 49,024 columns | 15.393 ms | 4.041 ms | −73.74% |
| 1,952/2,048 rows, 50,000 columns | 3.712 ms | 1.064 ms | −71.35% |

On one GPU, `ChunkK=512` saved 1.81% and 1.84% on the two shapes. `ChunkK=128`
and `SplitKV=1/4/8` increased latency on both. The TP4 run used the default
scorer configuration. [Isolated benchmark evidence](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/prefill-row-partition/results.json)

In the 100K/24 combined serving profile, the six rank-0 Prefill Indexer
chains took **60.78 → 16.90 ms** across the two chunks, including candidate
ID all-gather. The paired 100K/1.5K serving results cover both Prefill row
partitioning and Decode output projection fusion. [Four-rank kernel audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-followup/attention-chains.json) · [Combined serving results](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md#attention-follow-up-100k-serving)

#### Prefill

**Before**

![Prefill before](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-followup/perfetto/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-before.trace.json.gz&visStart=5321973600459566&visEnd=5321973618534312&table=slice&ts=5321973600959566&dur=12165887)

**After**

![Prefill after](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-followup/perfetto/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fe1ad4008ee0c3c299987e1b6288420f2504b583b%2Fevidence%2Fattention-followup%2Fperfetto%2Frank0-after.trace.json.gz&visStart=5324468415395743&visEnd=5324468433470489&table=slice&ts=5324468415895743&dur=2981049)

## Validation

- **GSM8K on the FP4PTPC checkpoint.** S1 and S2 each scored 1,224/1,319
  (92.80%) strict and 1,223/1,319 (92.72%) flexible. S3 and S4 each scored
  1,223/1,319 (92.72%) strict and 1,222/1,319 (92.65%) flexible. Each
  stage pair produced 1,319 identical completion texts with 3-shot prompts,
  C1, temperature 0 and a 256-token cap. S2 loaded the Ballot library on
  all four ranks. S4's short prompts took the original Prefill path. The
  isolated K512 parity check below covers the long-context S4 shapes.
  [Stage protocol, scores, per-question checksums, dispatch and PTL](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/gsm8k/stage-accuracy.json)
- **Prefill.** Every tested isolated configuration produced identical stable
  K512 IDs. All 266 monitoring samples qualified for PTL. Two VRAM-only
  records with unresolved ownership and empty compute queues occurred 2.04 s
  and 2.82 s after the results were written. The combined model candidate
  confirmed three scoring, selection, and ID gather chains per Prefill chunk
  on every rank. [Prefill operator audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/prefill-row-partition/results.json) · [Serving trace audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-followup/attention-chains.json)

</details>
