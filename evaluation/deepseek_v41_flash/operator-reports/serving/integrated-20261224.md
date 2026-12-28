<a name="deepseek-v41-flash-1017-on-mi308x--december-24-integration"></a>

# DeepSeek-V4.1-Flash-1017 on MI308X · Q/KV prefetch, packed mHC, FP8 reuse and K512 selection

[Report home](../README.md) · [Ordered input and fused output projections](README.md#december-23--ordered-input-and-fused-output) · [Individual ATOM PRs against main](pr-main-20261224.md) · [Reproduce](../evidence/integrated-20261224/reproduce.md)

## What

At 100K input and 1,500 output tokens, the combined ATOM and AITER build served **200.55 tok/s** in the matched repeat, up **3.60%** from 193.59 tok/s. Median end-to-end latency fell from 7.743 to 7.486 s. Both combined starts met the timing checks. The complete 1,319-question GSM8K run produced the same completions as the reference.

The reference already uses the five-operation Q/KV window. The isolated trial starts four `wq_b` K64 weight reads before the Q peak reduction. The combined build adds prepacked attention mHC weights, an FP8 row from FFN mHC to mixed-expert GateUp, and direct K512 selection from the Indexer's selected blocks.

## Data

[FP4PTPC checkpoint `97cc9b3`](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/tree/97cc9b32c970864edce0f3fc186d3042b04e3a36) · MI308X × 4 · TP4 · C1 · DSpark off · BF16 KV · FP8 Indexer · MXFP4 routed experts and FP8 shared expert.

All starts used GPUs 2–5 with one-hop XGMI links across two NUMA nodes. Read-only samples verified PTL `Enabled / VECTOR,F8` at admission and throughout timed windows. The server used a single-row decode graph, 8,192-token prefill chunks, a 102,400-token maximum context and a GPU memory utilization setting of 0.85. Prepacking added 75 MiB per GPU and reduced the available KV pool from 199,067 to 198,831 blocks. The measured cache hits were unchanged.

| Build | Measured ATOM | AITER |
|---|---|---|
| Integrated reference | [`274a5ee`](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74) | [`49a234a`](https://github.com/TianHao65/aiter/commit/49a234a9e08ca58f2ec0362d59ada9224bc13f5c) |
| Q/KV prefetch | `c9a883c` | `49a234a` |
| Combined | `ca1512a` | `620b037` |

Reapplying the compact ATOM and AITER series produces the measured source trees. The [manifest](../evidence/integrated-20261224/manifest.json) records the full revisions, serving flags, container image and file digests. [Source patches and commands](../evidence/integrated-20261224/reproduce.md) · [Artifact SHA-256 manifest](../evidence/integrated-20261224/SHA256SUMS)

## Benchmarking and Profiling

| Matched repeat | Output tok/s | TTFT P50 (ms) | TPOT P50 (ms/token) | E2E P50 (s) |
|---|---:|---:|---:|---:|
| Integrated reference | 193.59 | 399.39 | 4.899 | 7.743 |
| Q/KV prefetch | 194.96 | 395.65 | 4.868 | 7.692 |
| Combined | **200.55** | 398.80 | **4.726** | **7.486** |
| Combined change | **+3.60%** | −0.15% | −3.54% | −3.32% |

Each fresh server ran an arithmetic check, shared-prefix prime, full-shape warmup and eight timed requests. Every timed request had 100,000 input tokens, 89,984 cache hits and 1,500 output tokens. Throughput uses all generated tokens over the full eight-request window including TTFT. Latencies are medians within a start. Profiling was inactive during timing. Each start matched all eight reference completion hashes.

| Timed start order | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) | Stability |
|---|---:|---:|---:|---:|---|
| Reference 1 | 192.85 | 396.69 | 4.900 | 7.745 | TTFT CV 7.96% |
| Q/KV prefetch 1 | 199.96 | 394.79 | 4.727 | 7.484 | Pass |
| Q/KV prefetch 2 | 194.96 | 395.65 | 4.868 | 7.692 | Pass |
| Reference 2 | 193.59 | 399.39 | 4.899 | 7.743 | Pass |
| Combined 1 | 202.58 | 395.44 | 4.669 | 7.393 | Pass |
| Combined 2 | 200.55 | 398.80 | 4.726 | 7.486 | Pass |

The first reference start exceeded the 5% TTFT variation limit after one 495.50 ms request. Its timings remain in the evidence. The matched repeat uses the second start of each build. Mean throughput across the two combined starts was 201.56 tok/s. The 197.66 tok/s projection result used a different quartet and a separate reference.

[Excel](../evidence/integrated-20261224/integrated.xlsx) · [Performance JSON](../evidence/integrated-20261224/performance.json) · [Six starts](../evidence/integrated-20261224/runs.csv) · [48 requests and hashes](../evidence/integrated-20261224/requests.csv) · [Serving PTL receipts](../evidence/integrated-20261224/serving-ptl.jsonl.gz)

### Decode

After timing, separate captures generated 24 tokens from a 100K prompt. The table gives the range of four rank medians across 23 decode steps. Durations were summed within each step before taking medians.

| Region | Reference (µs) | Combined (µs) |
|---|---:|---:|
| Attention mHC and FP8 output, 40 layers | 586–594 | 526–530 |
| Q/KV window, 40 layers | 353–358 | 277–279 |
| FFN mHC, routing and mixed experts through TP reduction | 1,655–1,670 | 1,613–1,625 |
| Layer 20 FP8 scoring, candidate selection and K512 | 92–93 | 54 |
| Forward span | 4,793–4,798 | 4,565–4,570 |

The combined forward used 690 kernels per rank per step, down from 691. The FFN region starts after the attention all-reduce. Operator intervals can overlap.

[Per-rank GPU timings](../evidence/integrated-20261224/profiles/modules.csv) · [Capture metadata and source trace digests](../evidence/integrated-20261224/profiles/captures.json) · [Profile PTL receipts](../evidence/integrated-20261224/profile-ptl.jsonl.gz)

### Operator checks

| Replay region | Reference (µs) | Trial (µs) | Change | Numerical coverage |
|---|---:|---:|---:|---|
| [Q/KV window, 40 layers](../evidence/integrated-20261224/operators/query02.json) | 349.501 | 273.162 | −21.84% | Nine input cases, byte checks on outputs and KV pool |
| [Attention mHC, 40 layers](../evidence/integrated-20261224/operators/mhcp01_1.json) | 512.223 | 472.289 | −7.80% | Five sets of 40 layers, seven outputs compared |
| [FFN mHC through Down and TP reduction, layer 20](../evidence/integrated-20261224/operators/moe05.json) | 34.202 | 33.001 | −3.51% | 144 rows across four ranks, expert IDs, weights and outputs |
| [Paged FP8 Indexer score, candidate selection and K512, layer 20](../evidence/integrated-20261224/operators/index04_1.json) | 55.622 | 48.776 | −12.31% | 66 boundary rows and 819,200 ID comparisons |

The Indexer replay uses a 102,400-wide score plane and selects at most 16,384 scores from the chosen blocks. The oracle preserves AITER's stable FP32 order including signed zero. The [screening results](../evidence/integrated-20261224/operators/screening.csv) retain the other trials and their own baselines. [PTL and ownership audit](../evidence/integrated-20261224/operators/ptl-audit.json)

## Validation

Every arm used all 1,319 GSM8K test questions, the same 3-shot prompts and stop conditions, greedy decoding at temperature 0, C1 and a 256-token generation cap. Tokenizer, checkpoint, dataset and evaluator revisions are recorded in the evidence. Read-only telemetry verified PTL `Enabled / VECTOR,F8` on all four selected GPUs throughout the scored runs.

| GSM8K arm | Strict match | Flexible extract | Exact completions matching reference |
|---|---:|---:|---:|
| Integrated reference | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) | Reference |
| Q/KV prefetch | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) | 1,319/1,319 |
| Combined | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) | 1,319/1,319 |

- Combined vs reference · [Protocol](../evidence/integrated-20261224/gsm8k/combined/protocol.json) · [Scores](../evidence/integrated-20261224/gsm8k/combined/scores.json) · [Per-question scores and hashes](../evidence/integrated-20261224/gsm8k/combined/per-question.csv.gz) · [Scored-window PTL](../evidence/integrated-20261224/gsm8k/combined/ptl.jsonl.gz)
- Q/KV prefetch vs reference · [Protocol](../evidence/integrated-20261224/gsm8k/prefetch/protocol.json) · [Scores](../evidence/integrated-20261224/gsm8k/prefetch/scores.json) · [Per-question scores and hashes](../evidence/integrated-20261224/gsm8k/prefetch/per-question.csv.gz) · [Scored-window PTL](../evidence/integrated-20261224/gsm8k/prefetch/ptl.jsonl.gz)

A separate replay of GSM8K question 0 captured 58 decode steps per rank. For both the GSM8K replay and the 100K replay, the combined build ran Q/KV, packed attention mHC, FFN dual output and FP8 GateUp in every layer of every captured step. The candidate K512 kernel dispatched once per step. The reference and isolated prefetch archives show 40 Q/KV calls per step. The [full-width numerical Indexer replay](../evidence/integrated-20261224/operators/index04_1.json) checks the 100K target shape directly.

[Reference dispatch](../evidence/integrated-20261224/profiles/reference-dispatch.json) · [Prefetch dispatch](../evidence/integrated-20261224/profiles/prefetch-dispatch.json) · [Combined dispatch](../evidence/integrated-20261224/profiles/combined-dispatch.json)

## Reproduce the source trees

The [reproduction instructions](../evidence/integrated-20261224/reproduce.md) pin the reference, reapply the candidate patches, verify the source tree digests and launch the three builds with the recorded settings.
