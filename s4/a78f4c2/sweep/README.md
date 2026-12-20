# TP4 Prefill Indexer on MI308X

[ROCm/ATOM #4384](https://github.com/ROCm/ATOM/pull/4384) · [CSV with QPS and QPS/GPU](results.csv) · [Full results](results.json) · [Protocol and launch settings](protocol.json) · [PTL and ownership samples](ptl.jsonl.gz)

Native ATOM [`a78f4c2`](https://github.com/ROCm/ATOM/commit/a78f4c24f9e5ec49177b4a83fdbb92e049af1fe0), DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, four MI308X GPUs with PTL `Enabled / VECTOR,F8`, TP4, BF16 KV, FP8 Indexer cache, online PTPC FP8 experts and DSpark off. ROCm 7.2.4, PyTorch 2.10.0, Triton 3.9.0, [AITER `130008b1`](https://github.com/ROCm/aiter/commit/130008b1c226477b97acdcf0a54c7e162444ceb5) and FlyDSL 0.6.0. I started a fresh server for each setting on GPUs 0–3 and changed only `ATOM_DSV41_PREFILL_INDEXER_TP` (**off → on**).

## Input length and concurrency

I varied input length at C1 and client concurrency at 1K input. K = 1,024 tokens. Each request generated 128 tokens with zero prefix hits. One warmup wave and three timed waves per shape gave 264 warmup and 792 timed requests per arm. All 1,056 input hashes per arm matched [#4386](https://github.com/ROCm/ATOM/pull/4386). Latencies are request medians. Throughput uses the total output tokens divided by the sum of the three timed wave durations. All requests in each timed wave overlapped during generation.

The scheduler logs show that none of the 1,056 uncached requests per arm reached either supported score width. For example, the long requests pass through 98,304 tokens, giving a width of 49,152. These rows measure the fallback path. At 2K, TTFT varied from 117.85 to 182.36 ms with the switch on. C1 TTFT changes ranged from -1.73% to +10.24%. Wave throughput CV exceeded 5% at 1K/C2 (on, 5.48%). All waves are included.

[Off schedule](off-prefill.json) · [On schedule](on-prefill.json)

At 2K the three TTFTs with the switch on were 130.36, 117.85, 182.36 ms. The scorer was replicated in all three. [Individual C1 requests](c1-samples.csv) include the longest observed gap between consecutive nonempty stream deltas. Client-side gaps can span multiple tokens.

| Input | C | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) | Max CV |
|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1 | 133.38 → 133.99 (+0.46%) | 99.40 → 97.68 (-1.73%) | 6.561 → 6.634 (+1.11%) | 0.932 → 0.942 (+1.06%) | 4.37% |
| 2K | 1 | 132.52 → 130.26 (-1.71%) | 118.25 → 130.36 (+10.24%) | 6.517 → 6.568 (+0.79%) | 0.946 → 0.989 (+4.55%) | 2.88% |
| 4K | 1 | 118.52 → 120.21 (+1.42%) | 203.26 → 204.13 (+0.43%) | 6.994 → 6.578 (-5.96%) | 1.092 → 1.040 (-4.69%) | 3.25% |
| 8K | 1 | 103.16 → 101.88 (-1.24%) | 368.11 → 373.30 (+1.41%) | 6.700 → 7.120 (+6.26%) | 1.219 → 1.277 (+4.80%) | 2.75% |
| 16K | 1 | 79.33 → 78.17 (-1.46%) | 731.68 → 732.62 (+0.13%) | 6.710 → 7.113 (+6.00%) | 1.583 → 1.636 (+3.33%) | 2.93% |
| 32K | 1 | 54.91 → 53.95 (-1.74%) | 1,481.24 → 1,491.10 (+0.67%) | 6.677 → 6.747 (+1.04%) | 2.329 → 2.359 (+1.27%) | 1.68% |
| 64K | 1 | 32.29 → 32.61 (+0.99%) | 3,051.25 → 3,051.73 (+0.02%) | 6.737 → 6.760 (+0.34%) | 3.961 → 3.909 (-1.31%) | 1.29% |
| 128K | 1 | 17.60 → 17.57 (-0.20%) | 6,406.88 → 6,397.64 (-0.14%) | 6.784 → 6.776 (-0.11%) | 7.268 → 7.276 (+0.11%) | 0.40% |
| 256K | 1 | 8.66 → 8.64 (-0.27%) | 13,903.27 → 13,867.13 (-0.26%) | 6.854 → 7.374 (+7.59%) | 14.774 → 14.801 (+0.19%) | 0.20% |
| 512K | 1 | 3.88 → 3.89 (+0.06%) | 32,019.03 → 32,012.65 (-0.02%) | 6.915 → 7.335 (+6.08%) | 32.897 → 32.944 (+0.14%) | 0.26% |
| 1K | 2 | 228.98 → 232.52 (+1.55%) | 124.05 → 124.38 (+0.26%) | 7.750 → 7.367 (-4.94%) | 1.118 → 1.059 (-5.22%) | 5.48% |
| 1K | 4 | 359.24 → 365.61 (+1.77%) | 246.63 → 245.65 (-0.40%) | 9.383 → 9.176 (-2.21%) | 1.439 → 1.392 (-3.24%) | 2.67% |
| 1K | 8 | 550.00 → 553.18 (+0.58%) | 411.61 → 406.81 (-1.17%) | 11.205 → 11.368 (+1.46%) | 1.866 → 1.846 (-1.09%) | 1.51% |
| 1K | 16 | 810.36 → 806.68 (-0.46%) | 508.37 → 534.86 (+5.21%) | 15.882 → 15.841 (-0.26%) | 2.519 → 2.535 (+0.61%) | 0.36% |
| 1K | 32 | 1,041.80 → 1,038.58 (-0.31%) | 840.47 → 840.69 (+0.03%) | 24.263 → 24.312 (+0.20%) | 3.911 → 3.943 (+0.83%) | 0.55% |
| 1K | 64 | 1,252.26 → 1,271.86 (+1.57%) | 1,750.20 → 1,580.61 (-9.69%) | 37.694 → 37.669 (-0.07%) | 6.507 → 6.448 (-0.91%) | 1.05% |
| 1K | 128 | 1,468.36 → 1,467.50 (-0.06%) | 3,345.34 → 3,339.96 (-0.16%) | 61.976 → 61.718 (-0.42%) | 11.132 → 11.111 (-0.19%) | 0.62% |

## Cached target

I also primed a 90,000-token prefix and timed three 100,000-input, 128-output requests at C1 after warmup. Each reported 89,984 cached tokens. The cached requests reached both supported contexts, 98,048 and 100,000 tokens. Median TTFT fell by **8.53%**.

| Input | C | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) | Max CV |
|---:|---:|---:|---:|---:|---:|---:|
| 100,000 (cached) | 1 | 88.46 → 90.08 (+1.84%) | 586.44 → 536.44 (-8.53%) | 6.750 → 6.799 (+0.73%) | 1.444 → 1.400 (-3.03%) | 2.42% |

The first 100,000-token warmup generated 1,500 tokens. One additional 128-token warmup preceded the three timed requests. The server kept its sweep settings throughout. It used a 524,544-token limit, 128 slots, 8,192-token Prefill chunks and graph sizes 1, 2, 4, 8, 16, 32, 64 and 128.

## Benchmarking and profiling

On rank 0 the six Prefill scoring and K512 calls took **61.16 → 16.82 ms (-72.49%)** in total, including all six gathers with the split enabled. The eight Decode K512 selectors took 260.87 → 259.03 µs per step. These are summed GPU durations. Decode reports the median over 23 graph replays.

I profiled a separate request with 100,000 input tokens, 89,984 cached tokens and 24 output tokens. The screenshots show rank 0 in the first 8,192-row Prefill chunk and Decode replay 13. The blue selection covers the first indexed layer (index 2). Prefill includes the K512 selector and, with the switch on, the ID gather. Decode uses the original score and selection path. The selected Prefill kernels took 17.070 → 4.563 ms.

[Four-rank GPU timings](operator-comparison.json) · [Selected GPU calls before](before.operator-work.json.gz) · [Selected GPU calls after](after.operator-work.json.gz) · [Screenshots and complete rank-0 traces](perfetto/) · [Other ranks](ranks/) · [Selection metadata](perfetto/capture-manifest.json) · [Checksums](SHA256SUMS)

## Validation

Both arms used the same input IDs. 83/792 timed sweep requests produced identical output text hashes. These synthetic prompts measure serving performance. The timing comparison uses the same PR commit with its feature switch off and on.

The PR's paired GSM8K evaluation used all 1,319 questions, 3-shot prompts, temperature 0, C1 and a 256-token limit. Both runs used MI308X with PTL `Enabled / VECTOR,F8`. All 1,319 GSM8K prompts used replicated scoring. The separate target-shape test matched all 141,557,760 K512 IDs per rank, including both supported Prefill chunks.

| ATOM revision | Strict-match EM | Flexible-extract EM |
|---|---:|---:|
| `09f0f52` | 1,214/1,319 (92.04%) | 1,213/1,319 (91.96%) |
| `a78f4c2` | 1,220/1,319 (92.49%) | 1,219/1,319 (92.42%) |

[Protocol](https://github.com/TianHao65/ATOM/blob/194648f45be67bdc88d027716fee0ae72671c517/s4/a78f4c2/protocol.json) · [Aggregate scores](https://github.com/TianHao65/ATOM/blob/194648f45be67bdc88d027716fee0ae72671c517/s4/a78f4c2/scores.json) · [Per-question scores](https://github.com/TianHao65/ATOM/blob/194648f45be67bdc88d027716fee0ae72671c517/s4/a78f4c2/per-question.csv.gz) · [PTL receipts](https://github.com/TianHao65/ATOM/blob/194648f45be67bdc88d027716fee0ae72671c517/s4/a78f4c2/gsm8k-ptl.jsonl.gz) · [Coverage](https://github.com/TianHao65/ATOM/blob/194648f45be67bdc88d027716fee0ae72671c517/s4/a78f4c2/coverage.json) · [Target-shape check](https://github.com/TianHao65/ATOM/blob/194648f45be67bdc88d027716fee0ae72671c517/s4/a78f4c2/target-shapes.json)

The two PRs ran on separate TP4 groups on the same host. The baseline monitor had a 15.4 s gap during startup. Sampling resumed before the first warmup. The per-arm protocol lists the longest sampling interval during the requests. No external GPU context was observed on the selected devices. The profiler started only after the last timed request. A single pair of starts cannot isolate small differences from run-to-run variation. CV is the population standard deviation of the three wave rates divided by their mean.

[Off requests](off-requests.jsonl.gz) · [On requests](on-requests.jsonl.gz) · [Off waves](off-waves.json) · [On waves](on-waves.json) · [Reference inputs](https://github.com/TianHao65/ATOM/blob/71efcd72cad034c69422b26cde993eba97d5670d/sweep/parent-requests.jsonl.gz)
