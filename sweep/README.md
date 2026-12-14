# End-to-end serving sweep

Each row uses a fresh set of random token IDs shared across arms. Each server warms the requested shape once and then runs three timed waves at temperature zero. All responses contain exactly 128 generated tokens and have zero cache hits. Latencies are request medians. Throughput is all generated tokens divided by the sum of the three wave durations. The two servers ran independently on the same four MI308X cards with profiling off. K = 1,024 tokens.

Concurrency is the number of streaming requests submitted per wave. It can differ from the scheduler's instantaneous batch. The operator matrix tests each batch size directly. Multi-request waves can end with smaller batches. Treat rows with throughput CV above 5% as noisy. All measured waves are included. Only C1 Decode directly targets the new kernel.

[Full CSV with QPS and QPS/GPU](results.csv) · [Protocol](protocol.json) · [Parent](parent-waves.json) · [Candidate](candidate-waves.json) · [PTL](ptl.jsonl.gz)

| Input | C | TTFT (ms) | TPOT (ms/token) | E2E (s) | Output tok/s | Max CV |
|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1 | 101.51 → 100.71 (-0.79%) | 6.866 → 6.547 (-4.64%) | 0.973 → 0.932 (-4.16%) | 131.22 → 137.31 (+4.65%) | 0.62% |
| 2K | 1 | 120.24 → 118.64 (-1.33%) | 6.833 → 6.551 (-4.12%) | 0.988 → 0.951 (-3.76%) | 129.23 → 134.62 (+4.17%) | 1.48% |
| 4K | 1 | 204.92 → 203.82 (-0.53%) | 6.805 → 6.577 (-3.35%) | 1.070 → 1.040 (-2.85%) | 120.22 → 123.12 (+2.41%) | 0.72% |
| 8K | 1 | 370.12 → 369.71 (-0.11%) | 6.879 → 6.621 (-3.74%) | 1.244 → 1.211 (-2.65%) | 102.73 → 105.73 (+2.92%) | 0.94% |
| 16K | 1 | 734.47 → 733.88 (-0.08%) | 6.951 → 6.692 (-3.72%) | 1.618 → 1.584 (-2.11%) | 79.24 → 80.82 (+1.99%) | 0.89% |
| 32K | 1 | 1487.85 → 1485.67 (-0.15%) | 7.094 → 6.721 (-5.26%) | 2.389 → 2.340 (-2.05%) | 53.47 → 54.70 (+2.30%) | 0.80% |
| 64K | 1 | 3061.70 → 3060.57 (-0.04%) | 6.997 → 6.761 (-3.38%) | 3.950 → 3.919 (-0.79%) | 32.34 → 32.66 (+1.01%) | 0.53% |
| 128K | 1 | 6407.10 → 6403.28 (-0.06%) | 7.087 → 6.820 (-3.77%) | 7.320 → 7.270 (-0.68%) | 17.48 → 17.60 (+0.69%) | 0.30% |
| 256K | 1 | 13925.87 → 13876.26 (-0.36%) | 7.209 → 6.891 (-4.42%) | 14.838 → 14.751 (-0.59%) | 8.63 → 8.68 (+0.50%) | 0.17% |
| 512K | 1 | 31978.08 → 31974.86 (-0.01%) | 7.065 → 6.963 (-1.45%) | 32.877 → 32.858 (-0.06%) | 3.89 → 3.90 (+0.16%) | 0.14% |
| 1K | 2 | 124.87 → 124.08 (-0.63%) | 7.463 → 7.467 (+0.06%) | 1.072 → 1.072 (-0.04%) | 238.36 → 238.76 (+0.17%) | 0.21% |
| 1K | 4 | 249.25 → 242.27 (-2.80%) | 9.056 → 9.061 (+0.06%) | 1.396 → 1.392 (-0.26%) | 365.98 → 366.21 (+0.06%) | 0.55% |
| 1K | 8 | 415.91 → 402.64 (-3.19%) | 11.049 → 11.105 (+0.51%) | 1.819 → 1.812 (-0.37%) | 566.64 → 566.36 (-0.05%) | 1.27% |
| 1K | 16 | 505.23 → 505.03 (-0.04%) | 16.255 → 16.014 (-1.48%) | 2.558 → 2.569 (+0.44%) | 797.77 → 797.61 (-0.02%) | 1.35% |
| 1K | 32 | 851.65 → 841.67 (-1.17%) | 23.349 → 23.117 (-0.99%) | 3.837 → 3.914 (+2.01%) | 1056.96 → 1054.65 (-0.22%) | 1.61% |
| 1K | 64 | 1571.06 → 1628.40 (+3.65%) | 37.847 → 37.709 (-0.37%) | 6.484 → 6.550 (+1.02%) | 1263.09 → 1259.74 (-0.27%) | 1.44% |
| 1K | 128 | 3249.11 → 3215.52 (-1.03%) | 62.433 → 63.493 (+1.70%) | 11.171 → 11.219 (+0.43%) | 1461.63 → 1454.12 (-0.51%) | 0.57% |

[Parent requests](parent-requests.jsonl.gz) · [Candidate requests](candidate-requests.jsonl.gz)
