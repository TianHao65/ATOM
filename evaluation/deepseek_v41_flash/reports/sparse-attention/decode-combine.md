# Evaluate split-KV combine layouts

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/csa-hip-tp4.md)

This trial is archived. The integrated launcher keeps the faster control path. The eight-head variant was slower than the pinned baseline on both seeds. Full model validation is pending.

| Historical comparison | Before | After | Change |
|---|---:|---:|---:|
| Weighted time relative to the same-round pinned control, eight heads per group | 100% | 100.24–100.72% | +0.24% to +0.72% |

The measurements below apply to the original experiments. See the [December 14 integrated serving results](../serving/integrated-20261214/README.md). Integrated GSM8K validation is pending.

**PTL was `Enabled / VECTOR,F8` throughout both runs.** TianHao65/ATOM
tested alternative combine mappings on top of Tianxing Wu's AITER HIP CSA
implementation at `3dcbc414`. [Original split and combine kernels](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L282-L404)

## What

The original 32 workgroups reduce split-KV partials over 16 output dimensions
each. The paired-tile candidate processes two adjacent dimension tiles per
wave using the same per-head softmax weights. Four alternatives use 8 output
dimensions per workgroup, specialize the original 32-workgroup mapping for
M1, load four splits at a time, or assign eight heads per workgroup. Each
variant preserves the split stage, FP32 accumulation, sink handling and BF16
rounding before fused inverse RoPE. [Paired-tile and 8-dimension patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-combine/round-1.patch) · [M1 and head-mapping patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-combine/round-2.patch)

## Data

| Parameter | Setting |
|---|---|
| Device and runtime | Node 34 GPU 0, MI308X gfx942 with 80 CUs, ROCm 7.2.4, image `cfd987217fc4`, PyTorch 2.10.0 |
| Model geometry | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, TP4 C1, M1 per rank, 16 local Q heads, head dim 512, RoPE width 64 |
| KV and selection | BF16 Q/KV/O, 100K context, 128-row wrapped SWA ring, 512 selected compressed KV rows for ratio 1 or 2 |
| Physical layout | Permuted 128-token pages, interleaving three 64-row ratio-2 owners and one 128-row ratio-1 owner in a 320-row BF16 stride |
| Dispatch | 8 splits for SWA and 20 for CSA+SWA. The device library retains the original dispatch for other shapes |
| Timing protocol | Pinned serving library and same-toolchain rebuild. Two input seeds per shape, 16 alternating rounds of 256 HIP Graph replays, 8 calls per graph |

The independent operator timing uses synthetic BF16 Q/KV and physical slot
addresses for the serving geometry. Both split and combine kernels are timed.
The weighted totals use 2 SWA, 18 ratio-2 and 20 ratio-1 calls per token.
[Benchmark source](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-combine/bench.py) · [Compiler](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-combine/compiler.txt) · [Round 1 digests](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-combine/SHA256SUMS) · [Round 2 digests](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-combine/round2-SHA256SUMS)

## Benchmarking and Profiling

| Variant | SWA 8-split (µs/call) | Ratio-2 CSA 20-split (µs/call) | Ratio-1 CSA 20-split (µs/call) | Weighted change vs pinned |
|---|---:|---:|---:|---:|
| Pinned HIP CSA | 8.983–9.024 | 11.588–11.766 | 11.641–11.766 | — |
| Same-toolchain rebuild | 8.953–8.986 | 11.633–11.701 | 11.614–11.718 | −1.02% to +0.75% |
| Paired output tiles | 9.750–9.780 | 23.736–23.767 | 23.743–23.806 | +98.31% to +98.79% |
| 8 dimensions per workgroup | **8.661–8.684** | 13.147–13.211 | 12.882–13.228 | +10.13% to +11.82% |
| M1-specialized 32 workgroups | 9.004–9.037 | 11.709–11.833 | 11.728–11.770 | +0.66% to +1.51% |
| Four-split load groups | 9.466–9.498 | 12.423–12.464 | 12.464–12.481 | +7.01% to +7.11% |
| Eight heads per workgroup | 9.006–9.010 | 11.662–11.716 | 11.674–11.694 | +0.24% to +0.72% |

Weighted changes use the pinned control from the same round and seed. The
paired output mapping used 128 VGPRs and a 344-byte private segment per
lane at 20 splits. The original used 118 VGPRs and no scratch. The
8-dimension workgroups saved 0.323–0.340 µs on each of the two SWA-only
layers and added 1.12–1.48 µs per call at 20 splits. The eight-head variant
was close to the rebuilt control and both seeds were slower than the pinned
baseline. [Round 1 timing](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-combine/bench-round-1.json) · [Round 2 timing](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-combine/bench-round-2.json) · [Code object metadata](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-combine/code-object-resources.json)

## Validation

All tested variants matched the pinned BF16 bits for both seeds across
SWA-only and both compressed layouts. They also matched with in-place graph
replay on shortened CSR, negative sentinels, duplicate slots and empty
sources. The second run checked in-place complete inputs. The pinned library
differed from the FP32 reference by at most 0.0009765625. All 91 runtime
samples qualified for PTL and recorded zero foreign selected-card contexts.
Both owned containers and their GPU processes were released. [Per-case numerical checks](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-combine/bench-round-2.json) · [PTL and cleanup receipts](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/decode-combine/ptl-ownership.json)

The variants regressed the weighted 40-layer Decode workload, so the
experiment ended at operator A/B. Matched 100K/1.5K serving and baseline and
candidate GSM8K strict/flex comparisons remain pending.
