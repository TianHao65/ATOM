# DeepSeek-V4.1-Flash-1017 integrated five-operation query fusion

[Ordered input and fused output projections](../../serving/integrated-20261223/README.md) · [Query and KV window in the current stack](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#query-and-kv-window)

On PTL52, extending the query kernel from three operations to five reduced median end-to-end latency by **2.75%** and increased output throughput by **3.02%**. Five operations finished faster in both comparison rounds and in 15 of 16 matched requests. [Performance JSON](performance.json) · [Excel](integrated.xlsx) · [Requests](requests.csv)

## Data

Four 80-CU MI308X GPUs ran at TP4 and C1 with 100,000 input tokens, 89,984 prefix-cache hits and 1,500 generated tokens per request. Both builds used DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, AITER `0077ce21`, ROCm 7.2.4 and FlyDSL 0.5.5. The serving settings used BF16 KV, FP8 index cache, MXFP4 routed experts and one shared FP8 expert, with DSpark disabled. [Runtime and feature flags](performance.json) · [AITER revision](https://github.com/TianHao65/aiter/commit/0077ce2197d28d671554e3a22891637644946f98)

| Measured arm | ATOM revision | Single-row Decode query path |
|---|---|---|
| Three operations | [`93687554`](https://github.com/TianHao65/ATOM/commit/93687554acd89688e7a642e4a041b88e83bb12da) | Separate Q/KV RMSNorm and FP8 Q quantization, then fused `wq_b`, Q RoPE and BF16 KV window write |
| Five operations | [`d86f764c`](https://github.com/TianHao65/ATOM/commit/d86f764caa4a0ba458ec0f9a162d0a0688b20f89) | One kernel performs all five operations and returns the FP8 latent and scale used by the Indexer |

Both arms enabled `ATOM_DSV41_DECODE_WQ_B_Q_KV=1`. The current branch source implements the five-operation path on eligible Decode steps. [Current kernel source](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/atom/model_ops/deepseek_v41/decode_query_window.py)

## PTL52 serving results

Each fresh server primed the shared prefix, warmed up at full shape and served eight timed requests. Launch order was three → five → five → three. All 16 matched request pairs had identical input and output hashes. The table pools 16 individual requests per arm for latency P50. Throughput divides 24,000 generated tokens by 151.164 s and 146.736 s of complete timed windows, respectively. [Per-start data](timings.csv) · [Per-request data](requests.csv)

| Metric | Unit | Three operations | Five operations | Change |
|---|---|---:|---:|---:|
| TTFT P50 | ms | 398.25 | **398.04** | −0.05% |
| TPOT P50 | ms/token | 6.014 | **5.841** | −2.89% |
| E2E P50 | s | 9.412 | **9.153** | −2.75% |
| Total QPS | req/s | 0.105845 | **0.109039** | +3.02% |
| QPS per GPU | req/s/GPU | 0.026461 | **0.027260** | +3.02% |
| Output throughput | tokens/s | 158.77 | **163.56** | +3.02% |

| Start order | Round | Operations | TTFT P50 (ms) | TPOT P50 (ms/token) | E2E P50 (s) | Output (tok/s) | E2E CV |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 1 | Three | 398.13 | 5.982 | 9.364 | 160.18 | 0.15% |
| 2 | 1 | Five | 398.46 | 5.909 | 9.258 | 161.67 | 0.52% |
| 3 | 2 | Five | 398.04 | 5.776 | 9.059 | 165.49 | 0.10% |
| 4 | 2 | Three | 398.25 | 6.093 | 9.536 | 157.38 | 0.37% |

E2E P50 fell by **1.14%** in round 1 and **5.01%** in round 2. All four starts passed the timing and cleanup checks. The largest within-start latency CV was 0.86%, and the largest change in any metric across independent starts of the same arm was 2.36%. All 522 PTL observations, including 132 in timed windows, reported `Enabled / VECTOR,F8` on the selected GPUs. No external GPU contexts were observed on either quartet. [PTL receipts](ptl.jsonl.gz)

| Client stream observation | Three operations | Five operations |
|---|---:|---:|
| Content intervals | 20,234 | 20,234 |
| P50 interval (ms) | 5.874 | 5.787 |
| Intervals over 20 ms | 141 | 61 |
| Time in intervals over 20 ms (s) | 4.484 | 2.044 |
| Longest interval (ms) | 73.11 | 70.82 |

Intervals join consecutive nonempty content or reasoning chunks at the client. A chunk can hold multiple tokens. The table describes stream timing and all intervals contribute to the serving results. [Stream summary](streaming.json) · [Per-request stream data](streaming.csv) · [Chunk timestamps](stream-offsets.jsonl.gz)

## PTL34 comparison and profiling

The same ATOM pair showed a regression on PTL34. Median E2E rose from **9.190 to 9.376 s (+2.02%)** and output throughput fell from 163.14 to 160.51 tokens/s. Client intervals over 20 ms increased from 3 to 123. The two host comparisons record observed timing and leave the cause of the difference unresolved. [PTL34 performance](ptl34-performance.json) · [PTL34 stream summary](ptl34-streaming.json)

A separate 100K warm-prefix profile with 24 generated tokens confirmed that the 40-layer query chain ran on all 23 single-row Decode replays per rank. On rank 0 it took **490.323 → 353.680 µs per step**, a 27.87% reduction. Prefill used the ordinary path. The linked profiles include the original traces and PTL readbacks. [Profiles and Perfetto views](https://github.com/TianHao65/ATOM/blob/fd95ce7faae4f44c621072c907a8c16ccd63c0c4/integrated-20261218/README.md#long-context)

## Validation

PTL34 ran both measured ATOM revisions through all 1,319 GSM8K test questions. Both arms used the same checkpoint, evaluator and dataset revisions, 3-shot prompts, greedy decoding at temperature 0, C1, the same stop rules and a 256-token generation cap. PTL remained `Enabled / VECTOR,F8` across all 353 observations per arm, including 263 and 259 in the scoring windows. [Protocol](gsm8k-protocol.json) · [Aggregate scores](gsm8k.json) · [Per-question scores](gsm8k-per-question.csv.gz) · [Scoring PTL receipts](gsm8k-ptl.jsonl.gz)

| Measured arm | Strict-match exact match | Flexible-extract exact match |
|---|---:|---:|
| Three operations | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |
| Five operations | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |

The generated answers matched on all 1,319 questions. In a separate capture of question 0, five operations ran in all 40 layers on every rank across 58 single-row Decode replays. Query-chain launches fell from 80 to 40 per step per rank. Prefill used the ordinary path. This dispatch check covers one question. [GSM8K trace and dispatch](https://github.com/TianHao65/ATOM/blob/fd95ce7faae4f44c621072c907a8c16ccd63c0c4/integrated-20261218/README.md#gsm8k-dispatch)
