# ATOM #4385 · Decode projection review

December 27, 2026 · [PR #4385](https://github.com/ROCm/ATOM/pull/4385) · ATOM [`e00fbfd3`](https://github.com/ROCm/ATOM/commit/e00fbfd331c65dfd977481c72f95a46fee1c1fcb) · [AITER `130008b1`](https://github.com/ROCm/aiter/commit/130008b1c226477b97acdcf0a54c7e162444ceb5)

## What

After merging main into the PR branch, I ran the same build with `ATOM_DSV41_DECODE_WOA_FP8` off and on. The switch stays off by default. The [projection checks](operator/README.md) trace the nine differing FP8 bytes out of 1,310,720 to rounding in the projection. The fused quantizer matched AITER on identical BF16 inputs.

## Data

I used DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, four 80-CU MI308X GPUs, TP4, C1, BF16 KV, FP8 Indexer cache, online PTPC FP8 experts and DSpark off. Each start used a fresh server, a smoke request, a shared-prefix prime and a full-length warmup. The same eight timed requests followed with 100,000 input tokens, 89,984 cache hits and 1,500 output tokens each. The server scripts differ only by the optimization switch.

[Server off](server-off.sh) · [Server on](server-on.sh) · [Client](client_con1.py) · [All requests](requests.csv) · [Summary](summary.json)

## Benchmarking and profiling

Both pairs passed the stability checks. Each row averages two independent starts. Throughput rose by 3.23% in the first pair and 3.35% in the reverse pair.

| Switch | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) |
|---|---:|---:|---:|---:|
| Off | 138.24 | 584.79 | 6.839 | 10.835 |
| On | 142.79 | 583.75 | 6.609 | 10.495 |
| Change | +3.29% | −0.18% | −3.37% | −3.13% |

### All four starts

| Order | Switch | Output tok/s | TTFT (ms) | TPOT (ms) | E2E (s) | Max CV | Max gap (ms) | Stability |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | Off | 138.13 | 584.06 | 6.843 | 10.842 | 3.12% | 51.23 | Pass |
| 2 | On | 142.59 | 584.23 | 6.623 | 10.513 | 0.42% | 45.53 | Pass |
| 3 | On | 142.99 | 583.28 | 6.595 | 10.477 | 2.86% | 48.57 | Pass |
| 4 | Off | 138.35 | 585.52 | 6.835 | 10.828 | 0.61% | 66.27 | Pass |

Each rate uses the full eight-request window. Latencies are per-start medians. A start qualifies if the population CV of each latency is at most 5% and every gap between consecutive nonempty streamed chunks is at most 100 ms. I also checked GPU ownership, PTL, request lengths, cache hits and cleanup. Output hashes matched for 4/8 and 1/8 prompts across the two off/on pairs. Across restarts with the same setting, 2/8 matched with the switch off and 3/8 with it on.

### Streaming gaps

None of the 32 timed requests had a gap over 100 ms. The largest gap was 66.27 ms. On December 24–25, the previous build `6d38a453` had seven gaps over 100 ms in six of 32 requests with the switch off and four gaps in three of 32 with it on. All eleven overlapped gaps of at least two seconds in [the server's 100-tick scheduler log](https://github.com/ROCm/ATOM/blob/6d38a453eb26e7447a8c91da333d253299e6495c/atom/model_engine/scheduler.py#L3681-L3709). The timestamps have one-second resolution. The cause of those pauses remains open.

[Gap timestamps](stalls.json) · [December 24 requests](../serving/requests.csv) · [December 25 requests](../serving-20261225/requests.csv)

An independent [observer](monitor.py) sampled the engine and TP workers every 200 ms during the retest. Each task records its state, CPU runtime and run-queue delay in ns, timeslice count and wait channel when readable. GPU busy percentages follow physical GPU order 2–5. These samples describe host scheduling and GPU activity at the time of each read. They cannot attribute a single token to a kernel.

[Start 1](p4385off-ret1-observer.jsonl.gz) · [Start 2](p4385on-ret1-observer.jsonl.gz) · [Start 3](p4385on-gsm2-observer.jsonl.gz) · [Start 4](p4385off-gsm2-observer.jsonl.gz)

## Validation

Both full GSM8K runs used 1,319 questions, identical 3-shot prompts, greedy decoding at temperature 0, C1 and a 256-token cap. The [evaluator](gsm8k/eval_gsm8k.py), dataset, tokenizer, prompts, stop rules, serving options and checkpoint matched. The scored runs used no profiler.

| Switch | Strict match | Flexible extract |
|---|---:|---:|
| Off | 1,222/1,319 | 1,221/1,319 |
| On | 1,230/1,319 | 1,229/1,319 |

375/1,319 completions matched byte for byte. Strict match gave 17 correct only with the switch off and 25 only with it on. Flexible extraction gave 17 and 25 respectively. With only 42 discordant pairs, the two-sided exact McNemar test gives p = 0.280 for each metric. This run does not establish an accuracy gain.

In a separate replay of GSM8K question 0, each of the four ranks ran 40 grouped GEMVs and 40 FP8 combines per Decode step across 58 steps, matching all 40 layers. Prefill issued neither fused kernel.

[Protocol](gsm8k/protocol.json) · [Scores](gsm8k/scores.json) · [Per-question results](gsm8k/per-question.csv.gz) · [PTL receipts](gsm8k/ptl.jsonl.gz) · [Dispatch](gsm8k/dispatch.json) · [Replay PTL](gsm8k/profile-ptl.jsonl.gz)

Read-only samples verified PTL `Enabled / VECTOR,F8` on all selected GPUs. There were 153 samples during the four timing windows and 830 during scoring, with no external GPU contexts detected on the selected cards. The same samples showed three contexts on other GPUs in every timed window. Each server released its port and GPU processes.

Serving PTL receipts · [Start 1](p4385off-ret1-ptl.jsonl.gz) · [Start 2](p4385on-ret1-ptl.jsonl.gz) · [Start 3](p4385on-gsm2-ptl.jsonl.gz) · [Start 4](p4385off-gsm2-ptl.jsonl.gz)

[CPU dispatch and MI308X numerical checks](operator/README.md) · [Checksums](SHA256SUMS)
