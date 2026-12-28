# Use RCCL for the 20 MiB prefill `wo_b` reduction

[Serving with both projection changes](../serving/integrated-20261223/README.md) · [Prefill shapes and control](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#prefill)

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/wo-b-tp4.md)

The integrated launcher sets `ATOM_DSV41_PREFILL_WOB_RCCL=1` to select RCCL for the 2,048-row Prefill reduction. The other shapes keep their existing collectives. The serving arms generated different output sequences. Short GSM8K prompts missed the target shape.

| Measurement | Before | After | Change |
|---|---:|---:|---:|
| Isolated µs per 2,048-row reduction | 277.797 | 257.468 | −7.32% |

Related build · [Three-operation query fusion](../serving/integrated-20261214/README.md). GSM8K validation for that specific build is pending.

**PTL was `Enabled / VECTOR,F8` for all operator measurements.**
TianHao65/ATOM evaluated AITER's FlyDSL and custom collectives and added a shape-specific RCCL dispatch for Prefill `wo_b`. [Original ATOM output projection](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/models/deepseek_v41/attention.py#L425-L468) · [AITER collective dispatch](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/dist/device_communicators/communicator_cuda.py#L253-L300) · [AITER FlyDSL one-shot](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/flydsl/allreduce_policy.py#L309) · [Scoped ATOM patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/wo-b-tp4/prefill-wo-b.patch) · [Report overview](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md)

## What

Each rank's `wo_b` projection quantizes the activations, runs an A8W8
GEMM, and supplies its BF16 output to a TP4 all-reduce. The operator
sweep tested the choice of collective at three serving shapes on gfx942.

Only the 2,048-row Prefill chunk advanced to serving. It produces
20 MiB per rank, and the candidate selects the existing RCCL communicator
in place of AITER's custom two-stage all-reduce. The serving control is
S8 with four-wave Decode mHC. At 8,192 Prefill rows the sweep tested
custom two-stage against RCCL. At one Decode row it tested the FlyDSL
exact one-shot against the HIP Lamport one-shot.

## Data

DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`, node 52 GPUs 0–3, MI308X gfx942, TP4 xGMI, ROCm 7.2.4, PyTorch 2.10.0 and AITER `ad0d5e20`. In both phases the local projection has K=2,048 and N=5,120, with BF16 outputs entering TP reduction.

| Workload | Payload per rank | Timed path |
|---|---:|---|
| Decode M=1 | 10 KiB | A8W8 GEMV and TP4 all-reduce on all 40 checkpoint layers. E4M3FNUZ activations and rank-local weights, FP32 per-token and per-channel scales. |
| Prefill M=8,192 | 80 MiB | TP4 all-reduce on rank-distinct synthetic BF16 outputs at the serving shape. |
| Prefill M=2,048 | 20 MiB | TP4 all-reduce on rank-distinct synthetic BF16 outputs at the padded serving shape, with 1,952 live request rows in that chunk. |

The Decode graph used real checkpoint weights and seeded synthetic input rows. Each arm ran ten alternating rounds of 100 HIP graph replays. The table reports the median across rounds of the slowest rank in each round. [Benchmark and dispatch audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/wo-b-tp4/operator-audit.json) · [Benchmark source](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/wo-b-tp4/bench.py)

## Benchmarking and Profiling

| Workload | Current ATOM collective | Alternative | Current (µs) | Alternative (µs) | Latency change |
|---|---|---|---:|---:|---:|
| Decode M=1, GEMV plus reduction per layer | HIP Lamport one-shot | FlyDSL exact one-shot | 11.369 | 11.834 | +4.09% |
| Prefill M=8,192, reduction only | RCCL | AITER custom two-stage | 934.465 | 1,062.174 | +13.67% |
| Prefill M=2,048, reduction only | AITER custom two-stage | RCCL | 277.797 | 257.468 | −7.32% |

In the original S8 serving trace, each rank launches
`cross_device_reduce_2stage` after each of the 20 M=2,048 `wo_b` GEMMs,
for 5.754–5.913 ms of summed GPU time per rank. The M=8,192 chunk already
uses RCCL. [Original S8 capture](https://github.com/TianHao65/ATOM/blob/e1f9aa598d1bdb4d8751d4e083892533c1af2370/perfetto/attention-s8-followup-ptl52/s8.rank0.trace.json.gz)

The isolated Decode traces identify 40 GEMVs and 40 matching collective
launches per arm on each of the four ranks. The Prefill traces identify
each alternate collective on all four ranks. [Decode samples](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/wo-b-tp4/decode/benchmark.json) · [Prefill samples](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/wo-b-tp4/prefill/benchmark.json)

### `wo_b` Operator Perfetto

Rank 0 isolated TP4 captures. Prefill shows one 20 MiB BF16 all-reduce.
Decode shows the 20th pair of FP8 GEMV and 10 KiB BF16 all-reduce,
identified by launch order in the graph replay over 40 checkpoint layers.
[Capture manifest](https://raw.githubusercontent.com/TianHao65/ATOM/c068bd8459cb833b8c53652768d23c3054856f72/perfetto/attention-next/wo-b-operator/capture-manifest.json) · [SHA-256 checksums](https://raw.githubusercontent.com/TianHao65/ATOM/c068bd8459cb833b8c53652768d23c3054856f72/perfetto/attention-next/wo-b-operator/SHA256SUMS)

#### Prefill · 2,048 rows and 20 MiB per rank

**Before · AITER BF16 custom all-reduce**

![Prefill before · AITER BF16 custom all-reduce](https://raw.githubusercontent.com/TianHao65/ATOM/c068bd8459cb833b8c53652768d23c3054856f72/perfetto/attention-next/wo-b-operator/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fc068bd8459cb833b8c53652768d23c3054856f72%2Fperfetto%2Fattention-next%2Fwo-b-operator%2Ftraces%2Fprefill-m2048.custom_bf16.rank0.trace.json.gz&visStart=5759550258025082&visEnd=5759550258405082&table=slice&ts=5759550258095082&dur=301000)

**After · RCCL all-reduce**

![Prefill after · RCCL all-reduce](https://raw.githubusercontent.com/TianHao65/ATOM/c068bd8459cb833b8c53652768d23c3054856f72/perfetto/attention-next/wo-b-operator/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fc068bd8459cb833b8c53652768d23c3054856f72%2Fperfetto%2Fattention-next%2Fwo-b-operator%2Ftraces%2Fprefill-m2048.rccl.rank0.trace.json.gz&visStart=5759550149323858&visEnd=5759550149703858&table=slice&ts=5759550149393858&dur=281840)

#### Decode · One row and 10 KiB per rank

**Before · FP8 GEMV and Lamport all-reduce**

![Decode before · FP8 GEMV and Lamport all-reduce](https://raw.githubusercontent.com/TianHao65/ATOM/c068bd8459cb833b8c53652768d23c3054856f72/perfetto/attention-next/wo-b-operator/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fc068bd8459cb833b8c53652768d23c3054856f72%2Fperfetto%2Fattention-next%2Fwo-b-operator%2Ftraces%2Fdecode.lamport.rank0.trace.json.gz&visStart=5759497269233771&visEnd=5759497269293771&table=slice&ts=5759497269257691&dur=4959)

**After · FP8 GEMV and FlyDSL one-shot all-reduce**

![Decode after · FP8 GEMV and FlyDSL one-shot all-reduce](https://raw.githubusercontent.com/TianHao65/ATOM/c068bd8459cb833b8c53652768d23c3054856f72/perfetto/attention-next/wo-b-operator/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fc068bd8459cb833b8c53652768d23c3054856f72%2Fperfetto%2Fattention-next%2Fwo-b-operator%2Ftraces%2Fdecode.flydsl_oneshot.rank0.trace.json.gz&visStart=5759497381143647&visEnd=5759497381203647&table=slice&ts=5759497381168647&dur=5319)

### End-to-End Serving

The four-wave mHC control and the scoped RCCL variant ran eight matched
TP4 C1 requests on node 52 GPUs 0–3. Each used 100K input tokens, 1.5K
output tokens and 89,984 cached input tokens. DSpark was off, the KV cache
was BF16 and the index cache was FP8. Timed requests ran with profiling
inactive.

| C | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s |
|---:|---:|---:|---:|---:|
| 1 | 439.08 → 436.45 | 6.373 → 6.191 | 9.997 → 9.724 | 150.11 → 154.24 |

All eight 100K/1.5K output hashes changed, so the ETE comparison includes
Decode on different generated token sequences. The separate 100K/24
traces isolate the Prefill change. All 20 target reductions per rank
moved from AITER two-stage to RCCL. Summed GPU work fell from
5.760–5.876 to 5.298–5.607 ms per rank, a saving of 0.241–0.462 ms
when matched by rank.
[Matched serving data](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/wo-b-tp4/prefill-serving-pair.json) · [Four-rank attribution](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/wo-b-tp4/prefill-serving-attribution.json)

An independent control restart produced 438.56 ms P50 TTFT,
6.316 ms/token P50 TPOT, 9.911 s P50 ETE and 151.30 tok/s. All eight
control output hashes matched the first start. The 86 ms difference in
control ETE helps interpret the small trace-level Prefill result.
[Control repeat](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-next/control-repeat.json)

### Prefill Serving Perfetto

These rank-0 views select the first of 20 target `wo_b` chains in the
100K/24 Prefill tail. The graph has 2,048 rows with 1,952 live tokens
and a 20 MiB BF16 output per rank. Launch order identifies the
projection and its TP4 all-reduce.
[Capture manifest](https://raw.githubusercontent.com/TianHao65/ATOM/2a770f311cb4b1433236aee973d806efa76bf630/perfetto/attention-next/prefill-wo-b-serving/capture-manifest.json) · [SHA-256 checksums](https://raw.githubusercontent.com/TianHao65/ATOM/2a770f311cb4b1433236aee973d806efa76bf630/perfetto/attention-next/prefill-wo-b-serving/SHA256SUMS)

**Before · AITER BF16 custom all-reduce**

![Prefill before · AITER BF16 custom all-reduce](https://raw.githubusercontent.com/TianHao65/ATOM/2a770f311cb4b1433236aee973d806efa76bf630/perfetto/attention-next/prefill-wo-b-serving/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F2a770f311cb4b1433236aee973d806efa76bf630%2Fperfetto%2Fattention-next%2Fprefill-wo-b-serving%2Ftraces%2Fbefore.rank0.trace.json.gz&visStart=5759947464387540&visEnd=5759947465887540&table=slice&ts=5759947464785820&dur=273920)

**After · RCCL all-reduce**

![Prefill after · RCCL all-reduce](https://raw.githubusercontent.com/TianHao65/ATOM/2a770f311cb4b1433236aee973d806efa76bf630/perfetto/attention-next/prefill-wo-b-serving/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F2a770f311cb4b1433236aee973d806efa76bf630%2Fperfetto%2Fattention-next%2Fprefill-wo-b-serving%2Ftraces%2Fafter.rank0.trace.json.gz&visStart=5760908304110641&visEnd=5760908305610641&table=slice&ts=5760908304509401&dur=254080)

## Validation

- Decode outputs were bit-identical across all 2,457,600 comparisons, covering four ranks, three seeded activation sets and 40 checkpoint layers.
- For Prefill, RCCL and AITER produced different BF16 values in 13,795,261 of 41,943,040 elements at M=8,192 and 3,447,830 of 10,485,760 at M=2,048, per rank. The maximum absolute difference was 0.0625 at either shape. Against a separate FP32 rank sum cast to BF16, AITER differed in one element per rank at either shape. These checks use synthetic BF16 outputs at the target communication shapes. [Numerical evidence](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/wo-b-tp4/prefill/benchmark.json)
- All 36 in-run guard samples qualified for PTL and recorded no foreign GPU process on the selected devices. Both owned containers were released. [PTL and cleanup audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/wo-b-tp4/operator-audit.json)

### GSM8K

Independent starts on node 34 used PTL-qualified MI308X cards. The
control used GPUs 4–7 and the RCCL candidate used GPUs 0–3. Both scored
all 1,319 test questions with 3-shot prompts, C1, temperature 0 and a
256-token generation cap.

| Arm | Strict match | Flexible extract |
|---|---:|---:|
| Four-wave mHC control | 1,225/1,319 (92.87%) | 1,224/1,319 (92.80%) |
| Prefill `wo_b` RCCL | 1,225/1,319 (92.87%) | 1,224/1,319 (92.80%) |

All 1,319 generated responses matched exactly. The longest scoring
prompt was 922 tokens. The 2,048-row override fired during startup but
the scored requests ran the existing Prefill path. The operator checks
above give the numerical differences on the actual 20 MiB target shape.
The 100K trace shows the long-context dispatch.
[Evaluation protocol](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-next/gsm8k/control/EVAL_PROTOCOL.json) · [Control scores, questions and PTL](https://github.com/TianHao65/ATOM/tree/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-next/gsm8k/control/) · [Candidate scores, questions and PTL](https://github.com/TianHao65/ATOM/tree/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-next/gsm8k/prefill-wo-b/) · [Prompt lengths](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-next/gsm8k/prompt-lengths.json)
