<a name="deepseek-v41-flash-1017--historical-gsm8k-validation"></a>

# DeepSeek-V4.1-Flash-1017 · GSM8K validation by optimization stage

[Ordered input and fused output projections](../serving/integrated-20261223/README.md) · [Matched validation and PTL receipts](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#validation)

The [S0–S8 study][history] evaluated nine cumulative configurations on four MI308X GPUs. S8 answered **1,218/1,319** questions correctly under strict-match and **1,217/1,319** under flexible-extract. These scores apply to the nine configurations below.

[Protocol, aggregate scores and coverage][audit] · [Per-question scores](gsm8k-per-question.csv.gz) · [PTL readings](gsm8k-ptl.csv.gz)

## Protocol

All stages used the [FP4PTPC checkpoint][model] at `97cc9b32`, TP4, BF16 KV, FP8 Indexer, DSpark off and one request at a time. The base versions were ATOM `5f6bdb75` and AITER `ad0d5e20`. S0 converted routed experts to FP8 online. S1–S8 used the [M2 provider][m2] with FlyDSL 0.5.3 and rank-local prefill followed by ATOM TP reduction.

`lm-eval` 0.4.13 ran the full [GSM8K test split][data] with the same 1,319 three-shot prompts, greedy decoding at temperature 0 and a 256-token cap. The [audit][audit] records the seeds, stop strings, test data and prompt hashes. Both filters scored each response. Recomputing the scores from individual responses reproduced all 18 totals.

## Validation

Each row compares consecutive stages. The two score columns show correct answers before → after. The linked operator checks use separate inputs.

| Stages | Added change | strict-match | flexible-extract |
|---|---|---:|---:|
| S0 → S1 | [A8W4 MoE and fused decode TP reduction][s1] | 1213/1319 → 1224/1319 | 1212/1319 → 1223/1319 |
| S1 → S2 | [Decode Indexer wave-ballot top-512][s2] | 1224/1319 → 1224/1319 | 1223/1319 → 1223/1319 |
| S2 → S3 | [HIP compressed sparse attention and inverse RoPE][s3] | 1224/1319 → 1223/1319 | 1223/1319 → 1222/1319 |
| S3 → S4 | [Prefill Indexer row partitioning across TP4][s4] | 1223/1319 → 1223/1319 | 1222/1319 → 1222/1319 |
| S4 → S5 | [Decode `wo_a` grouped GEMV and FP8 quantization][s5] | 1223/1319 → 1238/1319 | 1222/1319 → 1237/1319 |
| S5 → S6 | [Contiguous sliding-window KV addressing in prefill][s6] | 1238/1319 → 1218/1319 | 1237/1319 → 1217/1319 |
| S6 → S7 | [Decode mHC, RMSNorm and FP8 quantization][s7] | 1218/1319 → 1218/1319 | 1217/1319 → 1217/1319 |
| S7 → S8 | [Prefill `wo_a` BF16 grouped BMM][s8] | 1218/1319 → 1218/1319 | 1217/1319 → 1217/1319 |

The table follows the original study’s run selection. S1 and S6 use single-server repeats. In the runs with short outputs, S1 scored 162/1319 on both filters, then 217/1319 on both. S6 scored 147/1319 strict and 148/1319 flexible. The [audit][audit] retains these runs separately. The first S3 attempt failed PTL qualification during loading and was excluded. Some adjacent stages ran on different GPU groups. The 20-answer decline from S5 to S6 warrants a matched repeat before attributing it to the kernel.

## Kernel coverage

All 1,319 prefill requests were logged at each stage. The largest prompt contained 922 tokens, with at most 1,024 rows after graph padding. Two long-context optimizations therefore used their fallback paths on every GSM8K question.

| Fallback | Numerical check at the target shapes |
|---|---|
| S4–S8 prefill Indexer | [TP4 parity][s4] found zero mismatched top-512 indices at 8,192 × 49,024 and 2,048 × 50,000. The second case had 1,952 live rows. |
| S8 prefill `wo_a` | [Six checkpoint layers][s8] at 8,192 and 2,048 rows had maximum relative RMSE of `3.77e-5` for BF16 and `2.87e-4` after FP8 dequantization. All padded rows were zero. |

The recorded single-token decode graph covers the target batch size. Startup logs show the ballot library on four ranks from S2, HIP attention dispatch in both phases from S3 and the specialized prefill library from S6. Kernel-by-kernel execution on each scored question remains unverified. Separate checks cover the [S2 stable top-512 results][s2] at 16,384, 51,200 and 102,400 columns and [S6 sliding-window outputs][s6] at 8,192, 2,048 and 128 rows. The latter matched the baseline bit for bit.

## Evidence files

- [Per-question scores](gsm8k-per-question.csv.gz) has one row per zero-based test index. Summing a stage’s binary column gives its correct count for that filter.
- [PTL readings](gsm8k-ptl.csv.gz) covers 2,268 snapshots of all four GPUs, including 1,639 snapshots within the scoring windows. Every reading showed `Enabled / VECTOR,F8`. Each snapshot has four rows, using local slots 0–3 and time relative to scoring start. Cleanup records have no timestamp or workload sample.
- The monitor observed another workload once in S4 at +940.55 seconds and once in S6 at +374.21 seconds. Both samples are marked in the PTL file. The scores retain all questions. Exclude those intervals from timing comparisons.

[model]: https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/tree/97cc9b32c970864edce0f3fc186d3042b04e3a36
[data]: https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main
[m2]: https://github.com/luocheng25/aiter/commit/cdf48a3bd9546780f3b8fac62d0a42ec8a4ad5fb
[history]: https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md
[audit]: https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/gsm8k/stage-accuracy.json
[s1]: https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/tp4-checkpoint.json
[s2]: https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/indexer-topk-tp4.json
[s3]: https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/adapter-validation.json
[s4]: https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/evidence/prefill-row-partition/results.json
[s5]: https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/woa-m1-audit.json
[s6]: https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/run-dca3a6f0f27e.json
[s7]: https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/decode-qkv.json
[s8]: https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/prefill/prefill-woa.json
