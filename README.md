# DeepSeek V4.1 Flash PR validation · December 24, 2026

The ATOM CPU suites below were rerun on the three PR heads. The linked MI308X operator receipts are from the earlier December 24 checks on the same revisions. The A/B serving measurements in the PRs are scoped to the revisions named in those reports.

| PR and head | CPU rerun | MI308X operator evidence |
|---|---|---|
| [#4384](https://github.com/ROCm/ATOM/pull/4384) `3b48a999` | [658 checks](4384/cpu.log) and [four-rank Gloo](4384/gloo.log) passed | [Both target shapes](4384/indexer-checks.json) matched all 10,485,760 K512 IDs per rank, including padding. The [startup vote](4384/bind-0.json) and [later gathers](4384/rank0.json) include memory readings. [Run](4384/operator.json) · [PTL](4384/ptl.jsonl) |
| [#4385](https://github.com/ROCm/ATOM/pull/4385) `6d38a453` | [428 checks](4385/cpu.log) passed | [Three graph tests](4385/graph.log) passed, including two tiny BF16 rows. On ordinary inputs, the [40-layer pair](4385/ordinary-row-pair.json) matched FP8 bytes and scales. The test applied exactly the committed diff to `2f8f2280`. [Run](4385/operator.json) · [PTL](4385/ptl.jsonl) |
| [#4386](https://github.com/ROCm/ATOM/pull/4386) `8976ab95` | [505 checks](4386/cpu.log) passed | The [graph test](4386/graph.log) passed all six replay cases. The test compares the latent, scale, projected query and the KV ring byte for byte. [Run](4386/operator.json) · [PTL](4386/ptl.jsonl) |

## Full-model validation

Matched full GSM8K on these revisions is **pending**. The first #4385 attempt passed TP4 admission on four idle MI308X GPUs with verified PTL `Enabled / VECTOR,F8`. Another workload appeared on the same GPUs during loading. The server hit HIP OOM before serving or scoring, and the test containers and port were released. The #4385 serving repeat on `6d38a453` is also pending. [Startup and cleanup receipt](4385/startup-attempt.json) See the [existing 100K serving results](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/serving/pr-main-20261224.md) for the measured revisions and all completed starts.

The matched evaluation protocol uses all 1,319 GSM8K test questions, 3-shot prompts, greedy decoding at temperature 0, C1 and a 256-token cap. The baseline and candidate use the same checkpoint, evaluator, dataset, prompts, stopping rules, serving configuration and PTL format, with the relevant operator switch as the comparison variable. Historical scores and coverage are linked in each PR. The target-shape Indexer comparison above covers the split scoring route, which historical GSM8K prompts leave on the replicated path.
