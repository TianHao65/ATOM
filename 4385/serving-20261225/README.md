# ATOM #4385 · 100K serving retest

December 25, 2026 · [PR #4385](https://github.com/ROCm/ATOM/pull/4385) · [ATOM `6d38a453`](https://github.com/ROCm/ATOM/commit/6d38a453eb26e7447a8c91da333d253299e6495c) · [AITER `130008b1`](https://github.com/ROCm/aiter/commit/130008b1c226477b97acdcf0a54c7e162444ceb5)

## What

The second pair went from **137.69 to 142.63 output tokens/s (+3.59%)** with the grouped projection and FP8 quantization enabled. It was the only pair with two stable starts. The first disabled start had a 2.61 s streaming gap. These measurements precede the December 26 merge with main.

## Data

I ran native ATOM on four MI308X GPUs, TP4, C1, with BF16 KV, an FP8 Indexer cache, online PTPC FP8 experts and DSpark off. All four starts used DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` and 40,551 pool blocks. The only launcher change was setting `ATOM_DSV41_DECODE_WOA_FP8=1` on the enabled starts.

Each fresh server ran a smoke check, a shared-prefix prime, a full-length warmup and eight timed requests with the same input IDs. Each request had 100,000 input tokens, 89,984 cached tokens and 1,500 generated tokens.

## Benchmarking and profiling

| Start | Switch | Output tok/s | TTFT ms | TPOT ms | E2E s | Longest gap ms | Stability | Evidence |
|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | Off | 132.64 | 585.31 | 6.925 | 10.963 | 2,611.90 | Miss | [PTL](p4385off-ret1-ptl.jsonl.gz) |
| 2 | On | 140.59 | 583.53 | 6.724 | 10.663 | 64.99 | Pass | [PTL](p4385on-ret1-ptl.jsonl.gz) |
| 3 | On | 142.63 | 583.34 | 6.633 | 10.528 | 65.01 | Pass | [PTL](p4385on-ret2-ptl.jsonl.gz) |
| 4 | Off | 137.69 | 583.67 | 6.876 | 10.889 | 67.69 | Pass | [PTL](p4385off-ret2-ptl.jsonl.gz) |

Throughput uses the entire eight-request window. Latencies are request medians. Starts 1 and 2 form the first pair, and starts 3 and 4 the second. The second pair reduced TPOT by 3.54% and median E2E by 3.32%. Pooling the two full windows for each setting gives 135.12 tok/s off and 141.60 tok/s on, including the stall.

The limits were 5% population CV for each latency and 100 ms between adjacent nonempty stream chunks. In start 1, request 7 had a 2.61 s gap. TPOT and E2E CVs were 8.13% and 7.74%. The cause of the stall remains open. No requests were removed.

All 527 PTL samples showed `Enabled / VECTOR,F8`. The 153 samples in the timed windows showed no other GPU contexts on the selected cards. Other cards on the host were active. [Settings and measurements](summary.json) · [All 32 requests](requests.csv) · [Checksums](SHA256SUMS)

## Validation

On the second pair, 2 of 8 generated outputs matched exactly. Across restarts with the same setting, 4 of 8 matched with the switch off and 2 of 8 with it on. This variability limits the performance comparison.

The matched full GSM8K runs on `6d38a453` used the same checkpoint and prompts, three shots, greedy decoding at temperature 0, C1 and a 256-token generation limit. PTL was `Enabled / VECTOR,F8` throughout both scored runs.

| Switch | Strict match | Flexible extract |
|---|---:|---:|
| Off | 1,215/1,319 | 1,214/1,319 |
| On | 1,222/1,319 | 1,221/1,319 |

361 of 1,319 completions matched exactly. A separate replay of question 0 ran both projection kernels in all 40 layers for 58 decode steps on each rank.

[Protocol](../gsm8k/protocol.json) · [Scores](../gsm8k/scores.json) · [Per-question results](../gsm8k/per-question.csv.gz) · [PTL](../gsm8k/ptl.jsonl.gz) · [Dispatch](../gsm8k/dispatch.json) · [Replay PTL](../gsm8k/profile-ptl.jsonl.gz)
