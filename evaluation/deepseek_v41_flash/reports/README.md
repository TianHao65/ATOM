# DeepSeek-V4.1-Flash-1017 operator reports

[Evaluation guide](../deepseek-v4.1-flash-1017-evaluation-guide.md) · [S0–S8 GSM8K evidence](validation/README.md) · [Dashboard JSON](../dashboard.json) · [PR comparisons](../pr-comparisons.csv)

The [TP4 launcher](../server_tp4.sh) pairs ATOM [`ab924e22`](https://github.com/TianHao65/ATOM/commit/ab924e224e88e72de45c2634551e44223db4bd47) with AITER [`0077ce21`](https://github.com/TianHao65/aiter/commit/0077ce2197d28d671554e3a22891637644946f98). Each feature has a separate ATOM commit. The AITER column links the provider revision for that feature. For Wave-Ballot, see the [initial implementation](https://github.com/TianHao65/aiter/commit/7617a970c4d1d46695a469cdd92237dfe2e952bf) and the symbol export fix in the table.

**December 14 · Integrated serving** — [16 timed requests](serving/integrated-20261214/README.md) · **161.62 tokens/s** · **9.205 s E2E** · [Excel](serving/integrated-20261214/integrated.xlsx). Matched GSM8K for the integrated build is pending.

**December 16 · [#4386 three-version results](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/README.md)** — [Two rounds of serving measurements](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/ATOM-4386-PTL34-20261216.xlsx) and [matched GSM8K](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/gsm8k.json). The integrated build still uses the three-operation query kernel.

The feature tables below preserve the historical comparison used for each implementation. Only the integrated serving measurement feeds the current week.

## Enabled in the integrated launcher

| Module | Feature report | ATOM | AITER | Historical metric | Before → after | Change |
|---|---|---|---|---|---:|---:|
| MoE | [Mixed A8W4 and TP4 reduction](fused-moe/mixed-a8w4-tp4.md) | [`14ec8aec`](https://github.com/TianHao65/ATOM/commit/14ec8aec09c38321ddd2c5551610706ad6cb1422) | [`0077ce21`](https://github.com/TianHao65/aiter/commit/0077ce2197d28d671554e3a22891637644946f98) | S0 → S1 output tokens/s, eight 100K/1.5K requests | 126.67 → 134.85 | +6.46% |
| Indexer | [Prefill row sharding](indexer/prefill-tp4.md) | [`ad2f265c`](https://github.com/TianHao65/ATOM/commit/ad2f265c36147cbe23f233f5d84252ee42e7fad9) | — | Rank 0 ms across two prefill chunks, #4384 | 60.84 → 16.70 | −72.55% |
| Indexer | [Decode Wave-Ballot top-512](indexer/decode-ballot.md) | [`03839a48`](https://github.com/TianHao65/ATOM/commit/03839a488f5f9e02461e416c2e47daa2f4460c72) | [`e9f461c0`](https://github.com/TianHao65/aiter/commit/e9f461c012f971bb7bd4844f00cb9b49c564a601) | TPOT P50 in ms/token, original 100K/150 pair | 7.691 → 7.300 | −5.08% |
| Sparse attention | [HIP CSA and inverse RoPE](sparse-attention/hip-csa.md) | [`05366403`](https://github.com/TianHao65/ATOM/commit/053664037005111025ec9c2ff4aaf7fba8d4e1cd) | [`b74467e1`](https://github.com/TianHao65/aiter/commit/b74467e100e2d0e77e16fcb277a23a0fef4de444) | Rank 0 µs per decode step, paired CSA PRs | 1,200.99 → 573.74 | −52.23% |
| Sparse attention | [Contiguous KV window](sparse-attention/prefill-window.md) | [`185e0485`](https://github.com/TianHao65/ATOM/commit/185e048558d369bd8bd6a85569fbea56b85bd7a3) | [`b74467e1`](https://github.com/TianHao65/aiter/commit/b74467e100e2d0e77e16fcb277a23a0fef4de444) | Weighted ms for 60 calls, first address sweep | 84.792 → 83.296 | −1.76% |
| Sparse attention | [Full 512-slot prefix](sparse-attention/prefill-full-prefix.md) | [`47796cce`](https://github.com/TianHao65/ATOM/commit/47796ccefbbb07be9f4ac3dcb45dc318ddd1892b) | [`d88e0158`](https://github.com/TianHao65/aiter/commit/d88e0158894f31b05a2663a2b8e6c85a3ad2dad4) | Weighted ms for 60 prefill calls | 83.687 → 80.203 | −4.16% |
| Input projection | [Four-wave mHC and FP8](input-projection/decode-mhc-four-wave.md) | [`2526071f`](https://github.com/TianHao65/ATOM/commit/2526071fea9e18a10c40770bfcf57dd7a11d5896) | — | Isolated µs per layer through `wqkv_a`, S8 comparison | 26.910 → 26.302 | −2.26% |
| Input projection | [Decode `wq_b`, RoPE and KV](input-projection/decode-wqb-rope-kv.md) | [`9f52e055`](https://github.com/TianHao65/ATOM/commit/9f52e055266279ac6d0d9de1d40ded03d6e60133) | — | Rank 0 µs per Decode step, original three-operation #4386 | 410.76 → 310.80 | −24.34% |
| Output projection | [Decode `wo_a` and FP8](output-projection/decode-woa-fp8.md) | [`0b9bc28d`](https://github.com/TianHao65/ATOM/commit/0b9bc28d3e863334aa2d1822831a2a03c5eda920) | — | Rank 0 µs per decode step, #4385 | 657.56 → 461.69 | −29.79% |
| Output projection | [Prefill BF16 `wo_a`](output-projection/prefill-woa.md) | [`1fd077ac`](https://github.com/TianHao65/ATOM/commit/1fd077ac4cedbccf13966b44d4127eb13f432368) | — | Isolated µs per 8,192-row call including quantization | 1,575.694 → 735.446 | −53.33% |
| Output projection | [Prefill `wo_b` RCCL](output-projection/prefill-wob-rccl.md) | [`465f9455`](https://github.com/TianHao65/ATOM/commit/465f945594481b3e492fbe520c67c38f9f9c2759) | — | Isolated µs per 2,048-row reduction | 277.797 → 257.468 | −7.32% |

## Earlier versions and experiments

| Module | Feature report | ATOM | AITER | Historical metric | Before → after | Change |
|---|---|---|---|---|---:|---:|
| Input projection | [Single-wave mHC](input-projection/decode-mhc.md) | [`5f583d84`](https://github.com/TianHao65/ATOM/commit/5f583d844f446b102dccc0363117e44ae56a136e) | — | Isolated µs per layer through `wqkv_a`, S7 | 29.035 → 26.894 | −7.38% |
| Indexer | [Tiled FP8 scoring](indexer/tiled-scoring.md) | [`7c16d0e0`](https://github.com/TianHao65/ATOM/commit/7c16d0e0495828173887349fdfcf1611ad7d5e36) | — | Rank-local ms for 2,048 × 49,024 | 3.855 → 4.340 | +12.59% |
| Sparse attention | [Split-KV combine layouts](sparse-attention/decode-combine.md) | [`f8c5780e`](https://github.com/TianHao65/ATOM/commit/f8c5780efb187d26e71566ae939f00022cd697c0) | — | Weighted time relative to the same-round pinned control, eight heads per group | 100% → 100.24–100.72% | +0.24% to +0.72% |

The four-wave reducer replaces single-wave mHC. Tiled scoring and the alternative split-KV combine layouts increased latency. Their reports document the measurements and numerical checks.

## Serving and validation

| Historical report | ATOM commit |
|---|---|
| [Compare TP4 serving configurations at 100K input tokens](serving/tp4-100k.md) | [`ac18f542`](https://github.com/TianHao65/ATOM/commit/ac18f54291f62e720097b54c1afa0bfd05dc9e7b) |
| [Compare S6 through S8 attention projections on TP4](serving/attention-projections-tp4-100k.md) | [`a97edfdb`](https://github.com/TianHao65/ATOM/commit/a97edfdb2fc1c39ca0785d1b3780325c3ef9dfc9) |
| [Compare S8 and AFDEAPAC across prefill and decode](serving/tp4-serving-operator-comparison.md) | [`7290a701`](https://github.com/TianHao65/ATOM/commit/7290a70112665dccbd8dc6a8d7f21111c3b00902) |
| [GSM8K scores, per-question evidence and PTL readings for S0–S8](validation/README.md) | [`4a71c122`](https://github.com/TianHao65/ATOM/commit/4a71c12280f02f778bb535d9a7c1a00ac188a980) |

[Original S0–S8 reports](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md) · [MI325X porting assessment, untested](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/serving/attention-mi325x-304cu.md)
