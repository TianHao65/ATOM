# DeepSeek-V4.1 operator report standard

- **What** describes the change and the baseline. Name the operator by module
  and function, and put attribution and original source links near the top.
- **Data** records checkpoint and code revisions, GPU and PTL, TP, concurrency,
  DSpark, cache configuration, operator shapes, and benchmark protocol.
- **Benchmarking and Profiling** shows the paired TTFT, TPOT, ETE, and output
  throughput and links the operator timing and Perfetto evidence. Associate
  each result with the workload that produced it.
- **Validation** records numerical checks, actual kernel dispatch, and the
  matched GSM8K comparison below.

## GSM8K validation

Run the full `openai/gsm8k` test split against the baseline and candidate.
Use 1,319 questions, 3-shot prompts, C1, greedy decoding at temperature 0,
and a 256-token generation cap. Match the checkpoint, tokenizer, dataset and
evaluator revisions, prompt hashes, seeds, stop strings, and serving settings
apart from the change under test. Verify that PTL is `Enabled / VECTOR,F8`
on the selected MI308X GPUs with read-only receipts covering each scored run.

Show strict-match and flexible-extract exact match for each arm as a
percentage and a correct count out of 1,319. Verify that each filter scores
each question once. Link the run protocol, aggregate and per-question score
artifacts or their checksummed audit, with the PTL and dispatch evidence.
Record incomplete or unverified arms as pending and keep their attempt
records for review. [S0–S8 GSM8K protocol and audit](evidence/gsm8k/stage-accuracy.json)

Check whether GSM8K exercises the optimized path. If a shape guard sends
these prompts to the fallback, write that next to the scores and link
numerical validation on the real target shape. For example, the S8 GSM8K
prompts exercised the original Prefill Indexer and `wo_a` paths while
the 100K profile exercised the optimized Prefill kernels.
[S8 serving and dispatch evidence](serving/attention-projections-tp4-100k.md)
