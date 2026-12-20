# Single-row Decode projection on MI308X

[ROCm/ATOM #4385](https://github.com/ROCm/ATOM/pull/4385) · [CSV with QPS and QPS/GPU](results.csv) · [Full results](results.json) · [Protocol and launch settings](protocol.json) · [PTL and ownership samples](ptl.jsonl.gz)

Native ATOM [`2495674`](https://github.com/ROCm/ATOM/commit/249567402b933f8ac55a162fbe5d02930da8d997), DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, four MI308X GPUs with PTL `Enabled / VECTOR,F8`, TP4, BF16 KV, FP8 Indexer cache, online PTPC FP8 experts and DSpark off. ROCm 7.2.4, PyTorch 2.10.0, Triton 3.9.0, [AITER `130008b1`](https://github.com/ROCm/aiter/commit/130008b1c226477b97acdcf0a54c7e162444ceb5) and FlyDSL 0.6.0. I started a fresh server for each setting on GPUs 4–7 and changed only `ATOM_DSV41_DECODE_WOA_FP8` (**off → on**).

## Input length and concurrency

I varied input length at C1 and client concurrency at 1K input. K = 1,024 tokens. Each request generated 128 tokens with zero prefix hits. One warmup wave and three timed waves per shape gave 264 warmup and 792 timed requests per arm. All 1,056 input hashes per arm matched [#4386](https://github.com/ROCm/ATOM/pull/4386). Latencies are request medians. Throughput uses the total output tokens divided by the sum of the three timed wave durations. All requests in each timed wave overlapped during generation.

C1 TPOT fell at 8 of 10 input lengths. It rose at 16K (+2.28%) and 256K (+2.32%). At C2–128, output throughput changes ranged from -2.85% to +0.80%. Only single-row Decode steps can use the new projection. A wave can end with a smaller batch. The 2K and 32K baseline TPOTs varied across waves, so I would treat the large gains there cautiously. Wave throughput CV exceeded 5% at 1K/C1 (on, 5.40%). All waves are included.

At 32K the three TPOTs with the switch off were 7.688, 6.650, 7.540 ms/token. The spread in this small sample makes the size of the improvement uncertain. [Individual C1 requests](c1-samples.csv) include the longest observed gap between consecutive nonempty stream deltas. Client-side gaps can span multiple tokens.

| Input | C | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) | Max CV |
|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1 | 136.31 → 137.82 (+1.11%) | 96.84 → 97.80 (+0.99%) | 6.480 → 6.257 (-3.44%) | 0.920 → 0.893 (-2.95%) | 5.40% |
| 2K | 1 | 130.47 → 140.24 (+7.49%) | 117.31 → 118.01 (+0.60%) | 6.906 → 6.256 (-9.41%) | 0.994 → 0.913 (-8.18%) | 2.44% |
| 4K | 1 | 121.26 → 121.38 (+0.10%) | 202.65 → 203.37 (+0.36%) | 6.571 → 6.346 (-3.42%) | 1.037 → 1.027 (-1.02%) | 4.79% |
| 8K | 1 | 102.98 → 106.79 (+3.70%) | 366.95 → 367.29 (+0.09%) | 6.560 → 6.397 (-2.48%) | 1.208 → 1.180 (-2.31%) | 4.35% |
| 16K | 1 | 81.42 → 80.87 (-0.67%) | 732.51 → 730.99 (-0.21%) | 6.619 → 6.770 (+2.28%) | 1.572 → 1.591 (+1.22%) | 1.92% |
| 32K | 1 | 53.10 → 54.00 (+1.69%) | 1,484.34 → 1,488.96 (+0.31%) | 7.540 → 6.798 (-9.84%) | 2.442 → 2.347 (-3.87%) | 2.39% |
| 64K | 1 | 32.77 → 32.68 (-0.26%) | 3,050.54 → 3,061.90 (+0.37%) | 6.735 → 6.540 (-2.88%) | 3.905 → 3.890 (-0.36%) | 1.09% |
| 128K | 1 | 17.56 → 17.65 (+0.52%) | 6,416.67 → 6,418.46 (+0.03%) | 6.817 → 6.551 (-3.92%) | 7.295 → 7.262 (-0.46%) | 0.19% |
| 256K | 1 | 8.66 → 8.64 (-0.27%) | 13,913.11 → 13,949.90 (+0.26%) | 6.821 → 6.979 (+2.32%) | 14.791 → 14.860 (+0.46%) | 0.36% |
| 512K | 1 | 3.89 → 3.89 (+0.08%) | 32,074.97 → 32,030.13 (-0.14%) | 6.886 → 6.659 (-3.29%) | 32.949 → 32.876 (-0.22%) | 0.30% |
| 1K | 2 | 228.73 → 230.01 (+0.56%) | 187.87 → 123.82 (-34.09%) | 7.310 → 7.746 (+5.96%) | 1.135 → 1.109 (-2.26%) | 4.85% |
| 1K | 4 | 367.33 → 356.86 (-2.85%) | 255.91 → 254.10 (-0.71%) | 8.952 → 9.362 (+4.57%) | 1.391 → 1.430 (+2.84%) | 2.07% |
| 1K | 8 | 563.83 → 567.98 (+0.74%) | 411.46 → 409.39 (-0.50%) | 11.031 → 10.835 (-1.77%) | 1.815 → 1.782 (-1.83%) | 2.18% |
| 1K | 16 | 803.85 → 809.19 (+0.66%) | 503.58 → 496.44 (-1.42%) | 15.886 → 15.641 (-1.54%) | 2.552 → 2.543 (-0.36%) | 1.98% |
| 1K | 32 | 1,054.91 → 1,046.93 (-0.76%) | 846.73 → 904.06 (+6.77%) | 23.667 → 23.341 (-1.38%) | 3.882 → 3.954 (+1.85%) | 2.02% |
| 1K | 64 | 1,269.19 → 1,279.34 (+0.80%) | 1,565.89 → 1,599.71 (+2.16%) | 38.205 → 37.557 (-1.70%) | 6.426 → 6.380 (-0.71%) | 0.32% |
| 1K | 128 | 1,471.96 → 1,477.46 (+0.37%) | 3,346.21 → 3,337.14 (-0.27%) | 61.195 → 61.292 (+0.16%) | 11.114 → 11.038 (-0.69%) | 0.48% |

## Cached target

I also primed a 90,000-token prefix and timed three 100,000-input, 128-output requests at C1 after warmup. Each reported 89,984 cached tokens. Median TPOT fell by **9.87%** at the cached target. All three baseline requests had a gap of at least 31 ms between streamed chunks. In the earlier 1,500-token runs on `179a164`, TPOT fell by 2.28% and 3.33%.

| Input | C | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) | Max CV |
|---:|---:|---:|---:|---:|---:|---:|
| 100,000 (cached) | 1 | 84.95 → 89.17 (+4.97%) | 583.83 → 582.19 (-0.28%) | 7.211 → 6.499 (-9.87%) | 1.506 → 1.409 (-6.44%) | 2.72% |

The first 100,000-token warmup generated 1,500 tokens. One additional 128-token warmup preceded the three timed requests. The server kept its sweep settings throughout. It used a 524,544-token limit, 128 slots, 8,192-token Prefill chunks and graph sizes 1, 2, 4, 8, 16, 32, 64 and 128.

## Benchmarking and profiling

All 40 layers on each rank ran the grouped GEMV and FP8 combine on each of the 23 single-row Decode steps. Rank 0 spent **652.32 → 464.04 µs (-28.86%)** per step on projection and quantization. Prefill kept the original path (39.71 → 39.69 ms across both chunks). These are summed GPU durations. Decode reports the median over 23 graph replays.

I profiled a separate request with 100,000 input tokens, 89,984 cached tokens and 24 output tokens. The screenshots show rank 0 in the first 8,192-row Prefill chunk and Decode replay 13. The blue selection covers the projection and FP8 quantization in layer 0. Inverse RoPE and the following `wo_b` GEMM are outside the selection. The selected Decode pair took 16.558 → 11.798 µs.

[Four-rank GPU timings](operator-comparison.json) · [Selected GPU calls before](before.operator-work.json.gz) · [Selected GPU calls after](after.operator-work.json.gz) · [Screenshots and complete rank-0 traces](perfetto/) · [Other ranks](ranks/) · [Selection metadata](perfetto/capture-manifest.json) · [Checksums](SHA256SUMS)

## Validation

Both arms used the same input IDs. 88/792 timed sweep requests produced identical output text hashes. These synthetic prompts measure serving performance. The timing comparison uses the same PR commit with its feature switch off and on.

The PR's paired GSM8K evaluation used all 1,319 questions, 3-shot prompts, temperature 0, C1 and a 256-token limit. Both runs used MI308X with PTL `Enabled / VECTOR,F8`. In a separate replay of question 0, the candidate ran both optimized kernels in all 40 layers on all four ranks for 58 Decode steps. The full paired evaluation used `179a164`. The [changes through `2495674`](https://github.com/ROCm/ATOM/compare/179a164a7803c535cf74f12d9f38e1946421f7b3...249567402b933f8ac55a162fbe5d02930da8d997) touch tests and how the compile key reads the model type. The kernel and attention forward are unchanged. The scores below belong to the earlier revision.

| ATOM revision | Strict-match EM | Flexible-extract EM |
|---|---:|---:|
| `09f0f52` | 1,214/1,319 (92.04%) | 1,213/1,319 (91.96%) |
| `179a164` | 1,221/1,319 (92.57%) | 1,221/1,319 (92.57%) |

[Protocol](https://github.com/TianHao65/ATOM/blob/3b549119c5ede0abcc53b6353724b0d6a733926e/woa/179a164/protocol.json) · [Aggregate scores](https://github.com/TianHao65/ATOM/blob/3b549119c5ede0abcc53b6353724b0d6a733926e/woa/179a164/scores.json) · [Per-question scores](https://github.com/TianHao65/ATOM/blob/3b549119c5ede0abcc53b6353724b0d6a733926e/woa/179a164/per-question.csv.gz) · [PTL receipts](https://github.com/TianHao65/ATOM/blob/3b549119c5ede0abcc53b6353724b0d6a733926e/woa/179a164/gsm8k-ptl.jsonl.gz) · [Coverage](https://github.com/TianHao65/ATOM/blob/3b549119c5ede0abcc53b6353724b0d6a733926e/woa/179a164/coverage.json) · [Replay PTL](https://github.com/TianHao65/ATOM/blob/3b549119c5ede0abcc53b6353724b0d6a733926e/woa/179a164/profile-ptl.jsonl.gz)

The two PRs ran on separate TP4 groups on the same host. The baseline monitor had a 15.4 s gap during startup. Sampling resumed before the first warmup. The per-arm protocol lists the longest sampling interval during the requests. No external GPU context was observed on the selected devices. The profiler started only after the last timed request. A single pair of starts cannot isolate small differences from run-to-run variation. CV is the population standard deviation of the three wave rates divided by their mean.

[Off requests](off-requests.jsonl.gz) · [On requests](on-requests.jsonl.gz) · [Off waves](off-waves.json) · [On waves](on-waves.json) · [Reference inputs](https://github.com/TianHao65/ATOM/blob/71efcd72cad034c69422b26cde993eba97d5670d/sweep/parent-requests.jsonl.gz)
