# DeepSeek-V4.1-Flash BF16 compressed sparse attention

**MI308X · PTL `Enabled / VECTOR,F8` · TP4 C1**. The integration makes HIP two-source attention and fused inverse RoPE opt-in via `ATOM_DSV41_HIP_CSA=1`. Both PRs document the exact test stack and results. [ATOM integration](https://github.com/AFDEAPAC/ATOM/pull/1) · [AITER operator](https://github.com/AFDEAPAC/aiter/pull/2)

The opt-in increased output throughput from **131.94 to 145.02 tok/s** and reduced P50 ETE from **11.363 to 10.334 s**. On the matched full GSM8K pass, the strict count moved from 1,223 to 1,217 and the flexible count from 1,222 to 1,217.

| Measurement | Evidence |
|---|---|
| 100K input / 1.5K output, eight matched requests with profiling off | [TTFT, TPOT, ETE, throughput and per-request hashes](serving/ete.json) · [PTL](serving/ete-ptl.jsonl.gz) |
| 100K / 24-token profile, four ranks per arm | [CSA GPU time by rank](perfetto/operator-comparison.json) · [Full traces and native Perfetto selections](perfetto/) · [PTL and pairing](validation/profile-receipts.json) |
| Single-rank target shapes | [Per-round timings, numerical checks and PTL](operator/) |
| GSM8K, 1,319 questions | [Protocol](serving/gsm8k-protocol.json) · [Scores](serving/gsm.json) · [Per-question scores](serving/gsm8k-per-question.csv.gz) · [PTL](serving/gsm-ptl.jsonl.gz) |
| GSM8K kernel coverage | [Exact three-shot question, four original traces and scored output verification](coverage/) |
| Integration | [ATOM regression results, base compatibility and AITER backport](validation/) |

The long-request serving measurement and the 24-token GPU profile ran separately. Each comparison changes only the CSA switch on its matched quartet.
