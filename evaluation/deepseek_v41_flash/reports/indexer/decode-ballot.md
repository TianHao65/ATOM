# Select stable decode top-512 with Wave-Ballot

Wave-Ballot selects the top 512 entries. Reusing candidate blocks cut one layer 20 scoring and selection call from **55.622 to 48.776 µs (−12.31%)**.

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

**Two parts of K512 selection.** Wave-Ballot selects stable IDs from the score row. In layer 20 the integrated selector can also reuse candidate blocks, reducing the amount of data it reads for the final selection.

[Serving with both projection changes](../serving/integrated-20261223/README.md) · [Indexer dispatch by layer](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#indexer-and-sparse-attention)

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/indexer-topk-tp4.md) · [AITER `e9f461c0`](https://github.com/TianHao65/aiter/commit/e9f461c012f971bb7bd4844f00cb9b49c564a601) · [S1 → S2 validation](../validation/README.md)

<a id="december-24--reuse-candidate-blocks"></a>

## Reuse candidate blocks

The combined build reuses layer 20 candidate blocks to select stable K512 IDs from up to 16,384 scores in a 102,400-wide plane. One paged scoring and selection call fell from 55.622 to 48.776 µs (−12.31%) in a graph replay. The check includes 819,200 ID comparisons. [Integrated report](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/serving/integrated-20261224.md) · [100K target-shape check](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/operators/index04_1.json)

<a id="earlier-wave-ballot-selector"></a>

## Wave-Ballot selection

The integrated launcher sets `ATOM_DSV41_BALLOT_TOPK=1`. The integrated selector uses AITER JIT. The shared-library prototype and its contended profiling run are documented below.

| Measurement | Before | After | Change |
|---|---:|---:|---:|
| TPOT P50 in ms/token, original 100K/150 pair | 7.691 | 7.300 | −5.08% |

Related build · [Three-operation query fusion](../serving/integrated-20261214/README.md). GSM8K validation for that specific build is pending.

**PTL was `Enabled / VECTOR,F8` on node 52 MI308X GPUs 0–3 for serving,
GPU 4 for the Prefill scorer sweep, and GPUs 4–7 for the isolated TP4
Prefill run.** [Serving device audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/ptl-enabled/audit.json) · [Prefill operator device audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/prefill-row-partition/results.json)

Tianxing Wu (`@Chi-Chu319`) wrote the original AITER Decode Ballot Top-k kernel.
TianHao65/ATOM added the Prefill TP4 row partition using AITER's FP8 scorer.
[Original HIP Ballot Top-k kernel](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L893) · [AITER paged FP8 MQA logits kernel](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gluon/pa_mqa_logits.py#L572) · [ATOM row-partition adapter](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-followup/atom-attention.patch#L156) · [Report overview](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md)

## What

- **S2 · Decode Wave-Ballot Top-k.** `ATOM_DSV41_BALLOT_TOPK_LIB` dispatches stable K512
  selection on the FP8 paged index cache to AITER's wave-ballot radix
  kernel for non-tentative, single-token Decode. The baseline uses AITER
  FlyDSL at 16,384 columns and HIP radix at longer widths. Both arms use
  ATOM Triton sparse attention. [ATOM Ballot launcher](https://github.com/TianHao65/ATOM/blob/e26da2ae6e2b7a85bd8cde2a9f67f8238a3f276f/atom/model_ops/deepseek_v41/ballot_topk.py#L35) · [Split Ballot kernel for long rows](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L916)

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

### Decode Ballot

This 100K/150 comparison on checkpoint `08c8657` changed only the Decode
selector. Each arm used a fresh start and timed all eight requests.
GPU guards sampled no foreign process during timing.

| Concurrency | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (ms) |
|---:|---|---|---|---|
| 1 | 79.82 → 82.98 (+3.96%) | 616.38 → 617.53 (+0.19%) | 7.691 → 7.300 (−5.08%) | 1,770.17 → 1,705.46 (−3.66%) |

The independent ATOM control recorded 1,765.00 ms P50 ETE, within 0.29%
of the first control. [Matched serving requests and controls](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/ptl-enabled/audit.json)

The rank-0 100K/24 profile includes eight stable K512 selectors per Decode
replay. Ballot uses seven unsplit calls and one split call. Workload order
and index geometry identify each inferred physical width.

| Physical columns | Calls per replay | ATOM P50 (µs/call) | AITER Ballot P50 (µs/call) |
|---:|---:|---:|---:|
| 16,384 | 4 | 24.419 | 20.379 |
| 51,200 | 3 | 59.879 | 38.399 |
| 102,400 | 1 | 93.920 | 59.639 |

Rank-0 P50 summed K512 kernel time went from 367.59 to 245.23 µs per replay.
The full GPU graph span went from 7.862 to 7.744 ms. In the whole-model
baseline profile, Indexer scoring and selection accounted for 75.12 ms
of summed GPU work (9.65% of 778.07 ms, including stream overlap).
One foreign compute queue on GPU 2 overlapped the Ballot profile.
[Selector statistics, full baseline breakdown, and profile guard](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/ptl-enabled/audit.json)

#### Decode

**Before**

![Decode before](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/ptl-enabled/perfetto/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F7493e71bc5f1d6de74c330e2219ba24d5b2770d6%2Foperators%2Fsparse-attention%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-before.trace.json.gz&visStart=4893160652791652&visEnd=4893160653031652&table=slice&ts=4893160652836652&dur=62279)

**After**

![Decode after](https://raw.githubusercontent.com/TianHao65/ATOM/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/ptl-enabled/perfetto/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F2e428f1df085b8cb79401ad19157645d3e9e2a74%2Foperators%2Findexer-topk%2Fevidence%2Fptl-enabled%2Fperfetto%2Frank0-after.trace.json.gz&visStart=4893932145648394&visEnd=4893932145888394&table=slice&ts=4893932145693394&dur=34079)

## Validation

- **GSM8K on the FP4PTPC checkpoint.** S1 and S2 each scored 1,224/1,319
  (92.80%) strict and 1,223/1,319 (92.72%) flexible. S3 and S4 each scored
  1,223/1,319 (92.72%) strict and 1,222/1,319 (92.65%) flexible. Each
  stage pair produced 1,319 identical completion texts with 3-shot prompts,
  C1, temperature 0 and a 256-token cap. S2 loaded the Ballot library on
  all four ranks. S4's short prompts took the original Prefill path. The
  isolated K512 parity check below covers the long-context S4 shapes.
  [Stage protocol, scores, per-question checksums, dispatch and PTL](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/gsm8k/stage-accuracy.json)

- **Decode Ballot.** The eight serving pairs matched prompt hashes, cache
  hits, and output lengths. Greedy SSE hashes matched in 1/8 pairs. Verified
  four-rank traces recorded the eight scoring calls, one K2048 block-ranking
  call, four candidate lifts, and 40 MoE routing top-k calls per Decode
  replay. The earlier `08c8657` serving pair has no model-level accuracy
  score. [Paired request and trace audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/ptl-enabled/audit.json)
- Cleanup records show that the owned containers, test processes, and serving
  ports were released. [Ballot audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/ptl-enabled/audit.json) · [Combined serving audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-followup/paired-serving.json)
