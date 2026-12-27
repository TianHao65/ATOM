# DeepSeek V4.1 Flash PR validation · December 24–27, 2026

[December 27 · #4385 after merging main](4385/review-e00fbfd3/README.md) covers the new 100K runs, Split-K rounding, dispatch tests and full GSM8K scores on `e00fbfd3`.

The ATOM CPU suites below were rerun on the three PR heads. The linked MI308X operator receipts are from the earlier December 24 checks on the same revisions. The A/B serving measurements in the PRs are scoped to the revisions named in those reports.

| PR and head | CPU rerun | MI308X operator evidence |
|---|---|---|
| [#4384](https://github.com/ROCm/ATOM/pull/4384) `3b48a999` | [658 checks](4384/cpu.log) and [four-rank Gloo](4384/gloo.log) passed | [Both target shapes](4384/indexer-checks.json) matched all 10,485,760 K512 IDs per rank, including padding. The [startup vote](4384/bind-0.json) and [later gathers](4384/rank0.json) include memory readings. [Run](4384/operator.json) · [PTL](4384/ptl.jsonl) |
| [#4385](https://github.com/ROCm/ATOM/pull/4385) `6d38a453` | [428 checks](4385/cpu.log) passed | [Three graph tests](4385/graph.log) passed, including two tiny BF16 rows. On ordinary inputs, the [40-layer pair](4385/ordinary-row-pair.json) matched FP8 bytes and scales. The test applied exactly the committed diff to `2f8f2280`. [Run](4385/operator.json) · [PTL](4385/ptl.jsonl) |
| [#4386](https://github.com/ROCm/ATOM/pull/4386) `8976ab95` | [505 checks](4386/cpu.log) passed | The [graph test](4386/graph.log) passed all six replay cases. The test compares the latent, scale, projected query and the KV ring byte for byte. [Run](4386/operator.json) · [PTL](4386/ptl.jsonl) |

## Full-model validation

| PR and head | Strict match, off → on | Flexible extract, off → on | Scope |
|---|---:|---:|---|
| #4385 `6d38a453` | 1,215/1,319 → 1,222/1,319 | 1,214/1,319 → 1,221/1,319 | 361 exact completions. [Protocol](4385/gsm8k/protocol.json) · [Scores](4385/gsm8k/scores.json) · [Per-question results](4385/gsm8k/per-question.csv.gz) · [PTL](4385/gsm8k/ptl.jsonl.gz) · [Dispatch](4385/gsm8k/dispatch.json) · [Profile PTL](4385/gsm8k/profile-ptl.jsonl.gz) |
| #4384 `3b48a999` | 1,220/1,319 → 1,218/1,319 | 1,220/1,319 → 1,217/1,319 | 388 exact completions. Both arms used the replicated scorer. [Protocol](4384/gsm8k/protocol.json) · [Scores](4384/gsm8k/scores.json) · [Per-question results](4384/gsm8k/per-question.csv.gz) · [PTL](4384/gsm8k/ptl.jsonl.gz) · [Dispatch](4384/gsm8k/dispatch.json) |
| #4386 `8976ab95` | 1,226/1,319 → 1,219/1,319 | 1,226/1,319 → 1,218/1,319 | 410 exact completions. The separate trace shows all 40 layers using the fused path in each of 58 Decode steps. [Protocol](4386/gsm8k/protocol.json) · [Scores](4386/gsm8k/scores.json) · [Per-question results](4386/gsm8k/per-question.csv.gz) · [PTL](4386/gsm8k/ptl.jsonl.gz) · [Dispatch](4386/gsm8k/dispatch.json) · [Profile PTL](4386/gsm8k/profile-ptl.jsonl.gz) |

**#4385 follow-up.** The [December 25 retest](4385/serving-20261225/) on `6d38a453` had one stable pair at 137.69 → 142.63 tok/s (+3.59%). All four starts are included. [December 26 compile-cache checks](4385/checks-e00fbfd3/) cover the subsequent merge.

The earlier #4385 100K serving comparison used four starts on the same commit in off/on/on/off order. Zero of two disabled starts and one of two enabled starts qualified. The eligible enabled start measured 141.50 output tok/s, TTFT 581.17 ms, TPOT 6.670 ms and E2E 10.579 s. Both modes showed multi-second streaming gaps in other starts. [All four starts](4385/serving/summary.json) · [Per-request results](4385/serving/requests.csv) · [Serving PTL](4385/serving/ptl.jsonl.gz)

The first #4385 model load failed with HIP OOM after another workload appeared. Its containers and port were released before the matched runs. [Startup and cleanup receipt](4385/startup-attempt.json)

The matched evaluation protocol uses all 1,319 GSM8K test questions, 3-shot prompts, greedy decoding at temperature 0, C1 and a 256-token cap. The baseline and candidate use the same checkpoint, evaluator, dataset, prompts, stopping rules, serving configuration and PTL format, with the relevant operator switch as the comparison variable. Historical scores and coverage are linked in each PR. The target-shape Indexer comparison above covers the split scoring route, which historical GSM8K prompts leave on the replicated path.
