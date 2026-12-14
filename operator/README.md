# TP4 rank 0 operator measurements

DeepSeek-V4.1-Flash-1017-FP4PTPC on one MI308X, TP4 rank 0 weights. Fixed seed, BF16 ring and FP8 FNUZ projection. Times cover layer 10 (zero-based 9), including Q/KV RMSNorm, Q quantization, projection, rotary embeddings and the KV ring update. Prefill sums the actual 8,192-token chunks at their absolute positions. The normal delayed ring store follows preparation here because attention is outside this microbenchmark. Decode context is the number of tokens before the new row. K = 1,024 tokens.

The Decode context sweep varies the absolute position of a single row. It excludes attention over the history. The 1K Prefill, batch 17 and 256K Decode timing rows exceeded the 5% CV threshold.

The candidate takes the same path as the parent for Prefill and batches above one. Small timing differences on those rows measure noise. Each arm uses the same inputs and ten alternating GPU-event rounds after graph warmup. CV is the larger population standard deviation divided by the corresponding mean. Treat rows above 5% as noisy. No timed samples were dropped.

[All 148 rows as CSV](matrix.csv) · [All measurements and input protocol](matrix.json) · [Three-way comparison](chain.json) · [Graph tests](gpu-test.txt) · [PTL receipts](ptl.jsonl.gz) · [Test identities](runs.json)

## Prefill length

| Context | Batch | Chunks | Path | Parent (µs) | Enabled (µs) | Δ time | Max CV | Bitwise match |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 1K | 1 | 1 | fallback | 88.008 | 88.383 | +0.43% | 9.08% | Pass |
| 2K | 1 | 1 | fallback | 138.143 | 137.396 | -0.54% | 0.84% | Pass |
| 4K | 1 | 1 | fallback | 258.421 | 258.741 | +0.12% | 1.28% | Pass |
| 8K | 1 | 1 | fallback | 479.260 | 479.885 | +0.13% | 0.41% | Pass |
| 16K | 1 | 2 | fallback | 968.714 | 958.739 | -1.03% | 0.56% | Pass |
| 32K | 1 | 4 | fallback | 1927.868 | 1929.879 | +0.10% | 0.47% | Pass |
| 64K | 1 | 8 | fallback | 3874.238 | 3859.897 | -0.37% | 0.90% | Pass |
| 128K | 1 | 16 | fallback | 7764.256 | 7779.856 | +0.20% | 0.50% | Pass |
| 256K | 1 | 32 | fallback | 15504.432 | 15491.894 | -0.08% | 0.37% | Pass |
| 512K | 1 | 64 | fallback | 30989.623 | 30994.463 | +0.02% | 0.29% | Pass |

## Decode context at batch 1

| Context | Batch | Chunks | Path | Parent (µs) | Enabled (µs) | Δ time | Max CV | Bitwise match |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 1K | 1 | 1 | fused | 9.143 | 5.375 | -41.21% | 0.10% | Pass |
| 2K | 1 | 1 | fused | 9.279 | 5.412 | -41.67% | 0.16% | Pass |
| 4K | 1 | 1 | fused | 9.150 | 5.415 | -40.81% | 0.09% | Pass |
| 8K | 1 | 1 | fused | 9.308 | 5.360 | -42.41% | 0.25% | Pass |
| 16K | 1 | 1 | fused | 9.142 | 5.410 | -40.83% | 0.13% | Pass |
| 32K | 1 | 1 | fused | 9.308 | 5.414 | -41.84% | 0.43% | Pass |
| 64K | 1 | 1 | fused | 9.322 | 5.366 | -42.44% | 0.34% | Pass |
| 128K | 1 | 1 | fused | 9.343 | 5.382 | -42.39% | 0.25% | Pass |
| 256K | 1 | 1 | fused | 9.333 | 5.414 | -41.99% | 26.23% | Pass |
| 512K | 1 | 1 | fused | 9.349 | 5.365 | -42.61% | 0.36% | Pass |

## Decode batch at 100,000 tokens

| Context | Batch | Chunks | Path | Parent (µs) | Enabled (µs) | Δ time | Max CV | Bitwise match |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 100,000 | 1 | 1 | fused | 9.179 | 5.410 | -41.05% | 0.37% | Pass |
| 100,000 | 2 | 1 | fallback | 9.311 | 9.465 | +1.65% | 0.34% | Pass |
| 100,000 | 3 | 1 | fallback | 9.701 | 9.567 | -1.38% | 0.28% | Pass |
| 100,000 | 4 | 1 | fallback | 9.709 | 9.887 | +1.83% | 0.31% | Pass |
| 100,000 | 5 | 1 | fallback | 9.845 | 10.156 | +3.16% | 0.53% | Pass |
| 100,000 | 6 | 1 | fallback | 10.046 | 10.006 | -0.40% | 0.12% | Pass |
| 100,000 | 7 | 1 | fallback | 10.077 | 10.105 | +0.28% | 0.52% | Pass |
| 100,000 | 8 | 1 | fallback | 9.996 | 9.939 | -0.57% | 0.65% | Pass |
| 100,000 | 9 | 1 | fallback | 10.070 | 10.115 | +0.45% | 0.77% | Pass |
| 100,000 | 10 | 1 | fallback | 10.159 | 10.167 | +0.08% | 0.65% | Pass |
| 100,000 | 11 | 1 | fallback | 10.188 | 10.139 | -0.49% | 0.51% | Pass |
| 100,000 | 12 | 1 | fallback | 10.151 | 10.176 | +0.24% | 0.58% | Pass |
| 100,000 | 13 | 1 | fallback | 10.232 | 10.297 | +0.64% | 0.81% | Pass |
| 100,000 | 14 | 1 | fallback | 10.218 | 10.137 | -0.80% | 0.47% | Pass |
| 100,000 | 15 | 1 | fallback | 10.131 | 10.030 | -0.99% | 0.33% | Pass |
| 100,000 | 16 | 1 | fallback | 10.084 | 10.128 | +0.43% | 0.42% | Pass |
| 100,000 | 17 | 1 | fallback | 10.661 | 10.667 | +0.06% | 5.44% | Pass |
| 100,000 | 18 | 1 | fallback | 10.705 | 10.659 | -0.43% | 0.12% | Pass |
| 100,000 | 19 | 1 | fallback | 10.694 | 10.700 | +0.06% | 0.13% | Pass |
| 100,000 | 20 | 1 | fallback | 10.708 | 10.743 | +0.33% | 0.10% | Pass |
| 100,000 | 21 | 1 | fallback | 10.750 | 10.757 | +0.06% | 0.10% | Pass |
| 100,000 | 22 | 1 | fallback | 10.750 | 10.742 | -0.07% | 0.10% | Pass |
| 100,000 | 23 | 1 | fallback | 10.784 | 10.743 | -0.38% | 0.14% | Pass |
| 100,000 | 24 | 1 | fallback | 10.758 | 10.782 | +0.23% | 0.07% | Pass |
| 100,000 | 25 | 1 | fallback | 10.741 | 10.782 | +0.38% | 0.10% | Pass |
| 100,000 | 26 | 1 | fallback | 10.794 | 10.774 | -0.18% | 0.08% | Pass |
| 100,000 | 27 | 1 | fallback | 10.780 | 10.715 | -0.60% | 0.08% | Pass |
| 100,000 | 28 | 1 | fallback | 10.854 | 10.781 | -0.67% | 0.06% | Pass |
| 100,000 | 29 | 1 | fallback | 10.931 | 10.846 | -0.78% | 0.09% | Pass |
| 100,000 | 30 | 1 | fallback | 10.816 | 10.818 | +0.02% | 0.12% | Pass |
| 100,000 | 31 | 1 | fallback | 10.847 | 10.906 | +0.55% | 0.08% | Pass |
| 100,000 | 32 | 1 | fallback | 10.930 | 10.852 | -0.72% | 0.08% | Pass |
| 100,000 | 33 | 1 | fallback | 12.012 | 12.023 | +0.09% | 0.08% | Pass |
| 100,000 | 34 | 1 | fallback | 12.039 | 11.991 | -0.39% | 0.09% | Pass |
| 100,000 | 35 | 1 | fallback | 12.049 | 12.037 | -0.10% | 0.09% | Pass |
| 100,000 | 36 | 1 | fallback | 12.072 | 12.063 | -0.08% | 1.86% | Pass |
| 100,000 | 37 | 1 | fallback | 12.093 | 12.099 | +0.06% | 0.06% | Pass |
| 100,000 | 38 | 1 | fallback | 12.062 | 12.062 | +0.00% | 0.07% | Pass |
| 100,000 | 39 | 1 | fallback | 12.081 | 12.086 | +0.04% | 0.07% | Pass |
| 100,000 | 40 | 1 | fallback | 12.154 | 12.101 | -0.43% | 0.05% | Pass |
| 100,000 | 41 | 1 | fallback | 12.101 | 12.205 | +0.86% | 0.06% | Pass |
| 100,000 | 42 | 1 | fallback | 12.184 | 12.152 | -0.26% | 0.07% | Pass |
| 100,000 | 43 | 1 | fallback | 12.213 | 12.129 | -0.69% | 0.06% | Pass |
| 100,000 | 44 | 1 | fallback | 12.233 | 12.247 | +0.12% | 0.09% | Pass |
| 100,000 | 45 | 1 | fallback | 12.333 | 12.266 | -0.54% | 0.08% | Pass |
| 100,000 | 46 | 1 | fallback | 12.317 | 12.329 | +0.10% | 0.04% | Pass |
| 100,000 | 47 | 1 | fallback | 12.273 | 12.335 | +0.50% | 0.05% | Pass |
| 100,000 | 48 | 1 | fallback | 12.251 | 12.301 | +0.41% | 0.05% | Pass |
| 100,000 | 49 | 1 | fallback | 13.259 | 13.276 | +0.13% | 0.04% | Pass |
| 100,000 | 50 | 1 | fallback | 13.322 | 13.318 | -0.03% | 0.05% | Pass |
| 100,000 | 51 | 1 | fallback | 13.319 | 13.348 | +0.22% | 0.05% | Pass |
| 100,000 | 52 | 1 | fallback | 13.378 | 13.432 | +0.40% | 0.03% | Pass |
| 100,000 | 53 | 1 | fallback | 13.460 | 13.543 | +0.62% | 0.04% | Pass |
| 100,000 | 54 | 1 | fallback | 13.518 | 13.426 | -0.68% | 0.06% | Pass |
| 100,000 | 55 | 1 | fallback | 13.460 | 13.422 | -0.28% | 0.07% | Pass |
| 100,000 | 56 | 1 | fallback | 13.516 | 13.469 | -0.35% | 0.08% | Pass |
| 100,000 | 57 | 1 | fallback | 13.514 | 13.562 | +0.36% | 0.07% | Pass |
| 100,000 | 58 | 1 | fallback | 13.550 | 13.567 | +0.13% | 0.05% | Pass |
| 100,000 | 59 | 1 | fallback | 13.605 | 13.564 | -0.30% | 0.39% | Pass |
| 100,000 | 60 | 1 | fallback | 13.675 | 13.587 | -0.64% | 0.06% | Pass |
| 100,000 | 61 | 1 | fallback | 13.619 | 13.647 | +0.21% | 0.08% | Pass |
| 100,000 | 62 | 1 | fallback | 13.609 | 13.662 | +0.39% | 0.05% | Pass |
| 100,000 | 63 | 1 | fallback | 13.780 | 13.668 | -0.82% | 0.04% | Pass |
| 100,000 | 64 | 1 | fallback | 13.753 | 13.734 | -0.14% | 0.09% | Pass |
| 100,000 | 65 | 1 | fallback | 18.200 | 18.200 | -0.00% | 0.04% | Pass |
| 100,000 | 66 | 1 | fallback | 18.191 | 18.150 | -0.22% | 0.05% | Pass |
| 100,000 | 67 | 1 | fallback | 18.244 | 18.288 | +0.24% | 0.04% | Pass |
| 100,000 | 68 | 1 | fallback | 18.202 | 18.300 | +0.54% | 0.04% | Pass |
| 100,000 | 69 | 1 | fallback | 18.330 | 18.390 | +0.33% | 0.14% | Pass |
| 100,000 | 70 | 1 | fallback | 18.361 | 18.387 | +0.14% | 0.05% | Pass |
| 100,000 | 71 | 1 | fallback | 18.411 | 18.358 | -0.29% | 0.06% | Pass |
| 100,000 | 72 | 1 | fallback | 18.387 | 18.282 | -0.57% | 0.06% | Pass |
| 100,000 | 73 | 1 | fallback | 18.342 | 18.311 | -0.17% | 0.05% | Pass |
| 100,000 | 74 | 1 | fallback | 18.377 | 18.394 | +0.09% | 0.05% | Pass |
| 100,000 | 75 | 1 | fallback | 18.326 | 18.359 | +0.18% | 0.05% | Pass |
| 100,000 | 76 | 1 | fallback | 18.312 | 18.363 | +0.28% | 0.04% | Pass |
| 100,000 | 77 | 1 | fallback | 18.390 | 18.345 | -0.24% | 0.06% | Pass |
| 100,000 | 78 | 1 | fallback | 18.381 | 18.410 | +0.16% | 0.05% | Pass |
| 100,000 | 79 | 1 | fallback | 18.355 | 18.438 | +0.45% | 0.05% | Pass |
| 100,000 | 80 | 1 | fallback | 18.386 | 18.332 | -0.29% | 0.05% | Pass |
| 100,000 | 81 | 1 | fallback | 16.215 | 16.221 | +0.03% | 0.06% | Pass |
| 100,000 | 82 | 1 | fallback | 16.223 | 16.310 | +0.54% | 0.04% | Pass |
| 100,000 | 83 | 1 | fallback | 16.286 | 16.339 | +0.33% | 0.05% | Pass |
| 100,000 | 84 | 1 | fallback | 16.273 | 16.238 | -0.21% | 0.04% | Pass |
| 100,000 | 85 | 1 | fallback | 16.301 | 16.326 | +0.15% | 0.05% | Pass |
| 100,000 | 86 | 1 | fallback | 16.362 | 16.286 | -0.47% | 0.06% | Pass |
| 100,000 | 87 | 1 | fallback | 16.242 | 16.277 | +0.22% | 0.04% | Pass |
| 100,000 | 88 | 1 | fallback | 16.219 | 16.246 | +0.17% | 0.05% | Pass |
| 100,000 | 89 | 1 | fallback | 16.368 | 16.315 | -0.33% | 0.06% | Pass |
| 100,000 | 90 | 1 | fallback | 16.295 | 16.264 | -0.19% | 0.08% | Pass |
| 100,000 | 91 | 1 | fallback | 16.270 | 16.356 | +0.53% | 0.05% | Pass |
| 100,000 | 92 | 1 | fallback | 16.239 | 16.331 | +0.57% | 0.06% | Pass |
| 100,000 | 93 | 1 | fallback | 16.338 | 16.368 | +0.18% | 0.04% | Pass |
| 100,000 | 94 | 1 | fallback | 16.389 | 16.365 | -0.15% | 0.07% | Pass |
| 100,000 | 95 | 1 | fallback | 16.271 | 16.355 | +0.52% | 0.04% | Pass |
| 100,000 | 96 | 1 | fallback | 16.317 | 16.364 | +0.29% | 0.05% | Pass |
| 100,000 | 97 | 1 | fallback | 18.559 | 18.543 | -0.08% | 0.05% | Pass |
| 100,000 | 98 | 1 | fallback | 18.536 | 18.528 | -0.04% | 0.16% | Pass |
| 100,000 | 99 | 1 | fallback | 18.513 | 18.559 | +0.25% | 0.03% | Pass |
| 100,000 | 100 | 1 | fallback | 18.522 | 18.555 | +0.18% | 0.06% | Pass |
| 100,000 | 101 | 1 | fallback | 18.531 | 18.600 | +0.37% | 0.06% | Pass |
| 100,000 | 102 | 1 | fallback | 18.589 | 18.614 | +0.13% | 0.07% | Pass |
| 100,000 | 103 | 1 | fallback | 18.563 | 18.599 | +0.19% | 0.06% | Pass |
| 100,000 | 104 | 1 | fallback | 18.593 | 18.597 | +0.02% | 0.05% | Pass |
| 100,000 | 105 | 1 | fallback | 18.592 | 18.577 | -0.08% | 0.05% | Pass |
| 100,000 | 106 | 1 | fallback | 18.555 | 18.653 | +0.53% | 0.06% | Pass |
| 100,000 | 107 | 1 | fallback | 18.600 | 18.630 | +0.16% | 0.06% | Pass |
| 100,000 | 108 | 1 | fallback | 18.561 | 18.553 | -0.05% | 0.06% | Pass |
| 100,000 | 109 | 1 | fallback | 18.539 | 18.621 | +0.44% | 0.06% | Pass |
| 100,000 | 110 | 1 | fallback | 18.573 | 18.694 | +0.65% | 0.04% | Pass |
| 100,000 | 111 | 1 | fallback | 18.602 | 18.658 | +0.30% | 0.06% | Pass |
| 100,000 | 112 | 1 | fallback | 18.612 | 18.538 | -0.40% | 0.09% | Pass |
| 100,000 | 113 | 1 | fallback | 18.609 | 18.609 | +0.00% | 0.15% | Pass |
| 100,000 | 114 | 1 | fallback | 18.601 | 18.709 | +0.58% | 0.06% | Pass |
| 100,000 | 115 | 1 | fallback | 18.589 | 18.565 | -0.13% | 0.04% | Pass |
| 100,000 | 116 | 1 | fallback | 18.600 | 18.636 | +0.19% | 0.04% | Pass |
| 100,000 | 117 | 1 | fallback | 18.568 | 18.549 | -0.10% | 0.06% | Pass |
| 100,000 | 118 | 1 | fallback | 18.578 | 18.667 | +0.48% | 0.06% | Pass |
| 100,000 | 119 | 1 | fallback | 18.629 | 18.691 | +0.33% | 0.07% | Pass |
| 100,000 | 120 | 1 | fallback | 18.638 | 18.603 | -0.19% | 0.06% | Pass |
| 100,000 | 121 | 1 | fallback | 18.699 | 18.670 | -0.16% | 0.08% | Pass |
| 100,000 | 122 | 1 | fallback | 18.656 | 18.649 | -0.04% | 0.05% | Pass |
| 100,000 | 123 | 1 | fallback | 18.619 | 18.593 | -0.14% | 0.07% | Pass |
| 100,000 | 124 | 1 | fallback | 18.646 | 18.670 | +0.13% | 0.05% | Pass |
| 100,000 | 125 | 1 | fallback | 18.728 | 18.717 | -0.06% | 0.04% | Pass |
| 100,000 | 126 | 1 | fallback | 18.777 | 18.746 | -0.17% | 0.05% | Pass |
| 100,000 | 127 | 1 | fallback | 18.701 | 18.706 | +0.02% | 0.06% | Pass |
| 100,000 | 128 | 1 | fallback | 18.783 | 18.781 | -0.01% | 0.05% | Pass |

## Reproduction

Use [ATOM 4b7ec190](https://github.com/TianHao65/ATOM/commit/4b7ec1904244a773fc7bbd53d888754bc568c4ce) with AITER e62e1a7e and FlyDSL 0.5.5 in the [tested image](runs.json) on an idle MI308X with read-only PTL checks before and throughout. Make the candidate ATOM checkout importable. Mount the checkpoint at `/models/DeepSeek-V4.1-Flash-1017-FP4PTPC` and provide an empty writable `/results` directory. Run from this directory with the assigned device visible.

```bash
python3 scripts/matrix.py
python3 scripts/chain.py
```

The three-way benchmark measures the same operations from BF16 Q and KV inputs through the rotated Q and ring write. Main uses three launches. The [original PR](scripts/original.py) still runs dual RMSNorm and quantization separately. The new kernel performs all five operations in one launch, also returning the FP8 Q latent and scale for the Indexer. Each series uses all six arm orderings twice. The single-layer graph uses the tenth layer (zero-based index 9) in isolation. The 40-layer series streams different checkpoint weights. The matrix amortizes graph overhead across eight Decode steps. The three-way test captures one step per graph. The 4 GiB boundary and padded-row checks are in chain.json. The original file is unchanged from ba4ac34f. The two Python wrappers share an operator name, so chain.py calls each unwrapped launcher directly.
