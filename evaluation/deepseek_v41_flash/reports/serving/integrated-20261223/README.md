# DeepSeek-V4.1-Flash-1017 on MI308X · 100K input and 1.5K output

**200.55 output tok/s** on four MI308X GPUs. The integrated build delivers **44.59% more throughput than official main** and **58.33% more than the original ATOM build (S0)**.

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

<a name="december-23-2026--projection-changes"></a>

## Projection changes

[Evaluation guide](../../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [All reports](../../README.md) · [Excel](integrated.xlsx) · [Measurements](performance.json) · [Dashboard](../../../dashboard.json) · [Validation](#validation)

The ordered input projection and fused output projection raised mean output throughput from **187.91 to 197.66 tokens/s** across two fresh starts per arm. Median request latency averaged **391 ms lower**. The first token arrived within 1 ms of the reference average. All 16 timed generations matched the corresponding reference text and reasoning hashes.

<details>
<summary>Matched serving comparisons for the projections and the combined build</summary>

| Serving metric | [Projection pair](performance.json) | [Combined build](../integrated-20261224/README.md) |
|---|---:|---:|
| Output (tok/s) | 187.91 → **197.66** (+5.19%) | 193.59 → **200.55** (+3.60%) |
| TTFT P50 (ms) | 394.97 → **395.67** (+0.18%) | 399.39 → **398.80** (−0.15%) |
| TPOT P50 (ms) | 5.051 → **4.788** (−5.19%) | 4.899 → **4.726** (−3.54%) |
| QPS (req/s) | 0.125273 → **0.131771** (+5.19%) | 0.129061 → **0.133703** (+3.60%) |
| E2E P50 (s) | 7.966 → **7.575** (−4.91%) | 7.743 → **7.486** (−3.32%) |

Each column uses its own baseline. The projection comparison averaged two starts per build on GPUs 0–3. The combined comparison used the stable repeat on GPUs 2–5. Its first reference start exceeded the 5% TTFT variation limit. The projection build reached **197.66 tok/s**, up **56.04%** from S0 across the two stacks.

</details>

## Revisions and workload

| Repository | Tracking branch | Reference | Projection build |
|---|---|---|---|
| [TianHao65/ATOM](https://github.com/TianHao65/ATOM/tree/dsv41-flash-mi308x-opt) | `dsv41-flash-mi308x-opt` | [`9a33bc0`](https://github.com/TianHao65/ATOM/commit/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d) | [`274a5ee`](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74) |
| [TianHao65/aiter](https://github.com/TianHao65/aiter/tree/dsv41-flash-mi308x-opt) | `dsv41-flash-mi308x-opt` | [`49a234a`](https://github.com/TianHao65/aiter/commit/49a234a9e08ca58f2ec0362d59ada9224bc13f5c) | [`49a234a`](https://github.com/TianHao65/aiter/commit/49a234a9e08ca58f2ec0362d59ada9224bc13f5c) |

[Compare the two ATOM revisions](https://github.com/TianHao65/ATOM/compare/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d...274a5eeda8852b99bf8d7a258a99e1ae4461cc74) · [Pinned revisions and checkout commands](../../../deepseek-v4.1-flash-1017-evaluation-guide.md#tracked-repositories)

Both builds include the five-operation query and KV-window kernel. They share ROCm 7.2.4, FlyDSL 0.5.5, BF16 KV, FP8 index cache, 199,067 pool blocks and graph size 1.

The [client](../../../client_con1.py) uses seeded synthetic token IDs, greedy decoding and one request at a time. Each timed request has 100,000 input tokens, 89,984 reported cache hits and 1,500 generated tokens. The checkpoint is [DeepSeek-V4.1-Flash-1017-FP4PTPC](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/tree/97cc9b32c970864edce0f3fc186d3042b04e3a36).

The [TP4 launcher](../../../server_tp4.sh) enables the two projection paths on eligible inputs.

```bash
export ATOM_DSV41_WQKV_MI308X=1
export ATOM_DSV41_WOB_MI308X=1
```

### Input projection

[Operator report and numerical checks](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/input-projection/wqkv-a-mi308x.md) · [Before and after in Perfetto](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/input-projection/wqkv-a-mi308x.md#perfetto)

The [single-row path](../../../../../atom/model_ops/deepseek_v41/qkv_mi308x.py) ([`ef373a5`](https://github.com/TianHao65/ATOM/commit/ef373a55c4467c179142ba15ae84aea7830a8d2e) and [`274a5ee`](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74)) projects a single FP8 row with 5,120 inputs and 1,792 outputs. The [HIP kernel](../../../../../atom/model_ops/deepseek_v41/qkv_mi308x.hip) follows the original accumulation order. The serving path preserves the leading batch dimension. Rank 0 spent **314.603 → 250.123 µs** per decode step across 40 layers, a **20.50% reduction**. [Graph replay test](../../../../../tests/models/deepseek_v41/test_qkv_mi308x.py)

### Output projection

[Operator report and numerical checks](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/output-projection/wo-ab-mi308x.md) · [Before and after in Perfetto](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/output-projection/wo-ab-mi308x.md#perfetto)

The [output projection](../../../../../atom/model_ops/deepseek_v41/wo_b_mi308x.py) ([`fad1d2f`](https://github.com/TianHao65/ATOM/commit/fad1d2f932c655096d60f08144982a841e913e4f)) feeds the two `wo_a` partials directly to the [`wo_b` kernel](../../../../../atom/model_ops/deepseek_v41/wo_b_mi308x.hip). It reduces the partials, rounds to BF16 and computes one FP8 scale per token. The TP4 sum stays unchanged. Rank 0 spent **641.048 → 481.120 µs** per step on both projections, a **24.95% reduction**. This removes one launch per layer. [Graph replay test](../../../../../tests/models/deepseek_v41/test_wo_b_mi308x.py)

## Serving results

Each fresh start ran a smoke check, a prefix prime, a full-length warmup and eight timed requests. Timed starts used GPUs 0–3. Output throughput uses the full eight-request window, including TTFT. Latencies are medians within each start. The top table averages the two measurements for each arm. Both pairs improved, with the order reversed for the second pair.

| In run order | Output tokens/s | TTFT, ms | TPOT, ms | E2E, s | E2E CV |
|---|---:|---:|---:|---:|---:|
| [Reference 1](timings.csv) | 185.83 | 395.63 | 5.117 | 8.065 | 0.69% |
| [Ordered 1](timings.csv) | 197.39 | 396.00 | 4.789 | 7.573 | 0.73% |
| [Ordered 2](timings.csv) | 197.92 | 395.33 | 4.788 | 7.576 | 0.13% |
| [Reference 2](timings.csv) | 189.99 | 394.31 | 4.985 | 7.867 | 0.51% |

An earlier reference start included a 12.89 s request and failed the 5% latency CV criterion. The whole start was repeated. An early candidate accepted only two-dimensional input and fell back to the original projection. See [both excluded starts](excluded.json). No individual requests were removed. The other quartet on the same host was active during testing. The selected GPUs had no external contexts during the matched runs.

[Per-start data](timings.csv) · [All 32 timed requests](requests.csv) · [Performance PTL receipts](ptl.jsonl.gz) · [Aggregation and runtime settings](performance.json)

## Kernel coverage

[Report home](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/README.md) · [Decode structure](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md) · [Module timings](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#module-timings) · [Implementation by module](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#implementation-by-module)

[Prefill control](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#prefill) · [Input Perfetto](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/input-projection/wqkv-a-mi308x.md#perfetto) · [Output Perfetto](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/output-projection/wo-ab-mi308x.md#perfetto) · [All layers](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/evidence/integrated-20261223/layers.csv)

The input projection keeps one kernel per layer. The output chain drops from three to two. Thirty layers follow the [16 → 15 sequence](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#layer-10). The other ten add 82 kernels in total for window metadata, compression, Indexer work and Engram transitions. Including seven leading and two trailing kernels, the optimized forward has 40 × 15 + 82 + 9 = 691 launches. The LM head and sampling run outside this forward.

The separate profiling run used a 100K prompt and a 24-token generation cap. Each rank captured 23 decode steps. Both new kernels ran in all 40 layers per step. The five-operation query/window kernel remained active in all 40. The ranges show the smallest and largest of the four rank medians. Times are sums across layers, except for the forward span.

| Per decode step | [Reference trace index](kernels.json) | [Ordered trace index](kernels.json) |
|---|---:|---:|
| Forward kernels | 731 | 691 |
| Input projection, µs | 312–315 | 250–255 |
| Output projections, µs | 641–646 | 479–488 |
| Forward span, µs | 4,990–4,996 | 4,760–4,765 |

The [kernel index](kernels.json) includes source trace filenames, SHA-256 digests and per-step values for all ranks. Profiling followed scoring in separate runs on GPUs 4–7. The serving table uses unprofiled 1,500-token requests.

## Validation

GSM8K used all 1,319 questions, three shots, temperature 0, greedy decoding, concurrency 1 and a 256-token cap. Both arms used the same prompts, evaluator, stopping rules and dataset revision. PTL was verified read-only as `Enabled / VECTOR,F8` throughout both evaluations. A separate replay of the first GSM8K prompt captured 58 single-token decode steps on every rank, with 40 calls to each optimized projection per step in the candidate.

| Arm | Strict match | Flexible extract | Identical generations vs reference |
|---|---:|---:|---:|
| Reference | 1,220 / 1,319 (92.49%) | 1,220 / 1,319 (92.49%) | 1,319 / 1,319 |
| Ordered projections | 1,220 / 1,319 (92.49%) | 1,220 / 1,319 (92.49%) | 1,319 / 1,319 |

[Protocol](gsm8k-protocol.json) · [Scores](gsm8k.json) · [Per-question evidence](gsm8k-per-question.csv.gz) · [PTL readings](gsm8k-ptl.jsonl.gz)

## Alternative reduction order

Switching only `ATOM_DSV41_WQKV_MI308X` to `split8` shortened the input projection further on the GPU. The 100K rank-zero trace measured 197 µs per step for the 40 projections, compared with 250 µs for ordered accumulation. The full service delivered **195.69 tokens/s** over two starts ([194.89](split8/timings.csv) and [196.48](split8/timings.csv)), with a mean TPOT of 4.841 ms and E2E of 7.654 s. Only two of eight synthetic generations matched the reference in either start. Changed generations also change the subsequent decode work. This is a separate comparison, with the reference measured earlier.

| Arm | Strict match | Flexible extract | Identical generations vs reference |
|---|---:|---:|---:|
| Reference | 1,220 / 1,319 (92.49%) | 1,220 / 1,319 (92.49%) | 1,319 / 1,319 |
| Split8 and fused output projection | 1,226 / 1,319 (92.95%) | 1,225 / 1,319 (92.87%) | 401 / 1,319 |

Under strict matching, 24 previously incorrect answers became correct and 18 previously correct answers became incorrect. The higher aggregate score does not establish a quality improvement. Both projection paths ran on the long-prompt and GSM8K replays. Prefer ordered accumulation for this workload.

[Launch settings and results](split8/performance.json) · [Requests](split8/requests.csv) · [Serving PTL](split8/ptl.jsonl.gz) · [Trace index](split8/kernels.json) · [Protocol](split8/gsm8k-protocol.json) · [Scores](split8/gsm8k.json) · [Per-question evidence](split8/gsm8k-per-question.csv.gz) · [PTL readings](split8/gsm8k-ptl.jsonl.gz)
