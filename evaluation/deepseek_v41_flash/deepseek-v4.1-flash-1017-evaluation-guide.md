# DeepSeek-V4.1-Flash-1017 ATOM Evaluation Guide

Run [DeepSeek-V4.1-Flash-1017-FP4PTPC][model] on four AMD Instinct MI308X GPUs with TP4 and one request at a time.
Each request has 100,000 input tokens, 89,984 cached tokens and 1,500 output tokens.

## Results

### Weekly performance

**Weekly measurement · December 14–20, 2026**

On December 18, four MI308X GPUs on PTL52 ran the integrated three- and five-operation builds. Each build served 16 timed requests across two fresh starts.

| Metric | Unit | **Weekly · five operations** | Three operations | Change |
|---|---|---:|---:|---:|
| TTFT P50 | ms | **398.04** | 398.25 | −0.05% |
| TPOT P50 | ms/token | **5.841** | 6.014 | −2.89% |
| E2E P50 | s | **9.153** | 9.412 | −2.75% |
| Total QPS | req/s | **0.109039** | 0.105845 | +3.02% |
| QPS per GPU | req/s | **0.027260** | 0.026461 | +3.02% |
| Output | tokens/s | **163.56** | 158.77 | +3.02% |

The **Weekly** column is the five-operation result. Latencies use the median across individual requests. Throughput uses 24,000 output tokens over 146.736 timed seconds. All four starts passed the PTL and stability checks, and all 16 paired outputs matched.

[Integrated report](reports/serving/integrated-20261218/README.md) · [Excel](reports/serving/integrated-20261218/integrated.xlsx) · [Requests](reports/serving/integrated-20261218/requests.csv) · [PTL](reports/serving/integrated-20261218/ptl.jsonl.gz) · [Dashboard JSON](dashboard.json) · [CSV](pr-comparisons.csv)

The [December 14 run](reports/serving/integrated-20261214/README.md) recorded 161.62 tokens/s and 9.205 s E2E P50 on the earlier three-operation build. The December 17 PTL34 comparison appears separately in the report. [Dated comparisons](reports/serving/integrated-20261218/README.md#ptl34-comparison-and-profiling)

### Operator PRs

**December 16 update · #4386 on the official ATOM base**

The [#4386](https://github.com/ROCm/ATOM/pull/4386) study compares the original projection, RoPE and KV write fusion with a kernel that also handles Q/KV RMSNorm and FP8 Q quantization. Both PR builds use the same ATOM base, AITER `e62e1a7e` and online PTPC FP8 experts. The December 18 integrated measurements above use AITER `0077ce21`, MXFP4 routed experts and the other integrated optimizations.

| Warm prefix · E2E P50 | No PR | Three operations | Five operations | Five vs no PR | Five vs three |
|---|---:|---:|---:|---:|---:|
| Round 1 · Dec 14–15 | 11.080 s | 11.292 s | **10.909 s** | −1.54% | −3.39% |
| Round 2 · Dec 15–16 | 11.344 s | 11.057 s | **10.940 s** | −3.56% | −1.06% |

The 1K–512K input sweep at C1 and the C1–128 concurrency sweep at 1K input each generated 128 tokens per request. At 512K the E2E gain over main was below 0.1% in both rounds. Higher concurrency showed no consistent benefit. The two TP4 groups shared one host. Some timed requests coincided with server startup on the other group, including the second-round five-operation warm requests and C2–128 waves.

[Report](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/README.md) · [Excel](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/ATOM-4386-PTL34-20261216.xlsx) · [Round 1 CSV](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/results.csv) · [Round 2 CSV](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/round2-results.csv) · [Timing windows](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/windows.json)

[Matched GSM8K scores](#validation) · [All reports by module](reports/README.md) · [Dashboard fields](#dashboard) · [Setup](#tracked-repositories)

<a name="reproduce"></a>

## 1. Prepare the DeepSeek-V4.1-Flash-1017 image for MI308X (gfx942)

### Tracked repositories

Use the same long-lived branch in both repositories for new operator PRs. The pinned commits below identify the December 18 weekly measurement.

| Repository | Integrated branch | Runtime commit |
|---|---|---|
| [TianHao65/ATOM](https://github.com/TianHao65/ATOM) | [dsv41-flash-mi308x-opt](https://github.com/TianHao65/ATOM/tree/dsv41-flash-mi308x-opt) | [`d86f764c`](https://github.com/TianHao65/ATOM/commit/d86f764caa4a0ba458ec0f9a162d0a0688b20f89) |
| [TianHao65/aiter](https://github.com/TianHao65/aiter) | [dsv41-flash-mi308x-opt](https://github.com/TianHao65/aiter/tree/dsv41-flash-mi308x-opt) | [`0077ce21`](https://github.com/TianHao65/aiter/commit/0077ce2197d28d671554e3a22891637644946f98) |

The measured five-operation build is archived at its exact runtime revision. The [paired three-operation baseline](https://github.com/TianHao65/ATOM/commit/93687554acd89688e7a642e4a041b88e83bb12da) used the same provider and launch configuration. [Integrated comparison](reports/serving/integrated-20261218/README.md)

| Module | Optimizations enabled by [server_tp4.sh](server_tp4.sh) on eligible shapes |
|---|---|
| MoE | [Mixed A8W4 and TP4 reduction](reports/fused-moe/mixed-a8w4-tp4.md) |
| Indexer | [Prefill row sharding](reports/indexer/prefill-tp4.md) · [Decode Wave-Ballot top-512](reports/indexer/decode-ballot.md) |
| Sparse attention | [HIP CSA and inverse RoPE](reports/sparse-attention/hip-csa.md) · [Contiguous KV window](reports/sparse-attention/prefill-window.md) · [Full 512-slot prefix](reports/sparse-attention/prefill-full-prefix.md) |
| Input projection | [Four-wave mHC and FP8](reports/input-projection/decode-mhc-four-wave.md) · [Five-operation Decode query fusion](reports/serving/integrated-20261218/README.md) |
| Output projection | [Decode `wo_a` and FP8](reports/output-projection/decode-woa-fp8.md) · [Prefill BF16 `wo_a`](reports/output-projection/prefill-woa.md) · [Prefill `wo_b` RCCL](reports/output-projection/prefill-wob-rccl.md) |

[Feature commits and historical comparisons](reports/README.md) · [S0–S8 validation](reports/validation/README.md) · [Integration tests](https://github.com/TianHao65/ATOM/commit/86f519d932a2a63048d8b3f52d8a2be5c4cc1b98)

### Pull the ROCm 7.2.4 image

Pull `rocm/atom-dev:nightly_202612071510` by digest. The image includes AITER, Triton and FlyDSL.
Run the host commands in this section from an empty working directory.

```bash
IMAGE=rocm/atom-dev@sha256:723e4d1562441a4465d6c15dccfa7f1c89a606b82fb14f359c8a7bd3c14e37cb
docker pull "$IMAGE"
```

### Check out the integrated branches

Clone both tracking branches, then fetch the commits used for the December 18 measurement. The ATOM branch checkout provides the guide and scripts. The detached ATOM worktree provides the tested five-operation runtime.

```bash
ATOM_BRANCH=dsv41-flash-mi308x-opt
git clone \
  --single-branch \
  --branch "$ATOM_BRANCH" \
  https://github.com/TianHao65/ATOM.git

git clone \
  --single-branch \
  --branch dsv41-flash-mi308x-opt \
  https://github.com/TianHao65/aiter.git

git -C ATOM fetch --no-tags --depth=1 origin \
  d86f764caa4a0ba458ec0f9a162d0a0688b20f89
git -C aiter fetch --no-tags --depth=1 origin \
  0077ce2197d28d671554e3a22891637644946f98

git -C ATOM worktree add \
  --detach \
  ../integrated \
  d86f764caa4a0ba458ec0f9a162d0a0688b20f89

ATOM_DIR="$PWD/integrated"
```

To run the paired three-operation baseline, fetch `93687554acd89688e7a642e4a041b88e83bb12da` into another detached worktree and select it as `ATOM_DIR`. To evaluate the current source on `ATOM_BRANCH`, select the branch checkout with the same pinned AITER provider in section 2.

```bash
ATOM_DIR="$PWD/ATOM"
git -C "$ATOM_DIR" rev-parse HEAD
```

<details>
<summary>Reproduce the December 10 comparison for #4385 only</summary>

This pair used ATOM [`9a59c3c0`][parent] → [`fdec29b7`][woa-sha] and the image's AITER [`e62e1a7e`][aiter-sha] in both arms.
Use [server_tp4_4385.sh](server_tp4_4385.sh) for both launches. It converts routed experts to `ptpc_fp8` online.

```bash
git -C ATOM fetch --no-tags --depth=1 origin \
  9a59c3c087bd62af576b2edef3be3667b70f88ca \
  fdec29b7bf9d18ccd25611edac1ab40e73d20cc6

git -C ATOM worktree add \
  --detach \
  ../before \
  9a59c3c087bd62af576b2edef3be3667b70f88ca

git -C ATOM worktree add \
  --detach \
  ../after \
  fdec29b7bf9d18ccd25611edac1ab40e73d20cc6
```

Before each Docker launch in section 2, select one arm in the host shell.

```bash
# Baseline
ATOM_DIR="$PWD/before"
unset ATOM_DSV41_DECODE_WOA_FP8
```

```bash
# Candidate
ATOM_DIR="$PWD/after"
export ATOM_DSV41_DECODE_WOA_FP8=1
```

Inside each fresh container, run the historical launcher.

```bash
bash /evaluation/server_tp4_4385.sh
```

Use `timing-before` and `timing-after` as separate client output directories, and `accuracy-before` and `accuracy-after` for the corresponding fresh GSM8K starts.

</details>

## 2. Set up the ATOM environment

### Runtime

The [integrated launcher](server_tp4.sh) verifies the image’s AITER base at [`e62e1a7e`][aiter-sha]. It extracts 23 pinned provider files from the read-only AITER clone into the disposable container. This preserves prebuilt native extensions.
The integrated measurements record the image ID and enabled features. The request log records each suffix seed. [Performance JSON](reports/serving/integrated-20261218/performance.json) · [Request log](reports/serving/integrated-20261218/requests.csv)

| Component | Version or setting |
|---|---|
| Checkpoint | [ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC][model] at `97cc9b32` |
| GPUs | 4 × MI308X, gfx942, 80 CUs per GPU, PTL `Enabled / VECTOR,F8` |
| Cache and experts | BF16 KV cache, 128-token KV pages, FP8 index cache, MXFP4 routed experts and one shared FP8 expert |
| [PyTorch](https://github.com/pytorch/pytorch) | `2.10.0+rocm7.2.4.lw.git3d3aa833` |
| [Transformers](https://github.com/huggingface/transformers) | `5.16.1` |
| [Triton](https://github.com/triton-lang/triton) | `3.9.0+amd.rocm7.2.0.git24d5394c` for the [grouped GEMV in #4385][woa-src] |
| [FlyDSL](https://github.com/ROCm/FlyDSL/tree/v0.5.5) | `0.5.5` in the image, used by mixed MoE and the original three-operation query projection |
| PyHIP and MoRI | No separate repository or revision was specified for either component. |

### Check the GPUs on the host

Before each launch, check utilization, VRAM and process ownership. Match the four idle GPUs to their PCI bus IDs and render devices.
Record PTL state and formats with read-only queries before and throughout each run.

```bash
amd-smi static \
  --limit \
  --bus \
  --gpu all \
  --json
```

Use only GPUs verified as `Enabled / VECTOR,F8`. Never change PTL. If a reading is unavailable, record it as unavailable and keep the evaluation pending.

### Launch the Docker container

Use the same host shell as in section 1. Set `MODEL_DIR` to the directory containing the pinned checkpoint files.
Replace the four example render devices with the ones verified above.

Use a fresh container for each run. The container sees GPUs 0–3. The host mounts both repositories read-only.

```bash
MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017-FP4PTPC

docker run \
  --rm \
  -it \
  --init \
  --network host \
  --ipc host \
  --cap-add SYS_NICE \
  --ulimit memlock=-1 \
  --device /dev/kfd \
  --device /dev/dri/renderD160 \
  --device /dev/dri/renderD168 \
  --device /dev/dri/renderD176 \
  --device /dev/dri/renderD184 \
  --volume "$ATOM_DIR:/app/ATOM:ro" \
  --volume "$PWD/aiter:/integration/aiter:ro" \
  --volume "$PWD/ATOM/evaluation/deepseek_v41_flash:/evaluation:ro" \
  --volume "$MODEL_DIR:/models/DeepSeek-V4.1-Flash-1017-FP4PTPC:ro" \
  --env ATOM_DSV41_DECODE_WOA_FP8 \
  --workdir /app/ATOM \
  --entrypoint /bin/bash \
  "$IMAGE"
```

## 3. Run the single-node TP4 benchmark

### 3.1. Launch the ATOM server

For the integrated build, run [server_tp4.sh](server_tp4.sh) inside the container. One server handles both prefill and decode.
DSpark and MTP are off. The launcher sets the model, port and TP4 options.

```bash
bash /evaluation/server_tp4.sh
```

<details>
<summary>Show the fixed server arguments</summary>

[numa_exec.py](numa_exec.py) interleaves memory across the NUMA nodes available to the server process.

```bash
exec python3 /evaluation/numa_exec.py python3 -m atom.entrypoints.openai_server \
  --model /models/DeepSeek-V4.1-Flash-1017-FP4PTPC \
  --served-model-name DeepSeek-V4.1-Flash-1017-FP4PTPC \
  --trust-remote-code \
  --host 127.0.0.1 \
  --server-port 28657 \
  --tensor-parallel-size 4 \
  --kv_cache_dtype bf16 \
  --index-cache-dtype fp8 \
  --max-model-len 102400 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.85 \
  --max-num-batched-tokens 8192 \
  --attn-prefill-chunk-size 8192 \
  --enable-prefix-caching \
  --block-size 16 \
  --state-checkpoint-interval-tokens 90000 \
  --state-checkpoint-demand \
  --level 0 \
  --cudagraph-capture-sizes '[1]'

```

</details>

### 3.2. Run the C1 client

Once the server is ready at `http://127.0.0.1:28657`, open a second host terminal in the working directory from section 1.
The [benchmark client](client_con1.py) needs NumPy and aiohttp. Run it once for the active server.

```bash
cd ATOM/evaluation/deepseek_v41_flash

python3 client_con1.py \
  --out timing-integrated
```

After each run, stop only your own server and exit its container. Verify that the port and GPUs are free.
To reproduce [#4385][woa], follow the two-arm instructions in section 1.

### 3.3. Check the benchmark results

Each output directory contains `BENCHMARK.json`, `metrics.csv` and `requests.jsonl`.
Check that the client exited successfully, `succeeded=8` and `cache_target_met=true`.
Keep all eight requests (`c1-r0` through `c1-r7`). Flag any overlap with other workloads and exclude affected windows from weekly reporting.

<details>
<summary>Warmup and metric definitions</summary>

The client checks a simple arithmetic prompt, primes a 90,000-token prefix (seed 42), then warms up the full 100K/1,500 shape (suffix seed 999).
The eight timed requests use suffix seeds 1000–1007, temperature 0, streaming and `ignore_eos=true`.

- **TTFT** measures the time from request start to the first nonempty content or reasoning chunk.
- **TPOT** is the time from that first chunk to the end of the stream divided by 1,499.
- **E2E** measures the time from request start through the SSE `[DONE]` event.
- **P50** applies to the three latencies. Divide 8 requests and 12,000 output tokens by the full timed window in seconds to get total QPS and output tokens/s. Divide total QPS by 4 for QPS per GPU.

Repeat the launch and client steps with a new output directory after restarting the server. Keep both windows. Compute the weekly P50 over all 16 timed requests, and divide their total output tokens by the sum of the two measured durations.

</details>

## 4. Profiling and analysis

For [#4386][wqb] on the official base, rank 0 spent **588.245 → 344.963 µs per Decode step (−41.36%)** across 40 layers on normalization, quantization, projection, Q RoPE and the KV window write. The chain used 120 → 40 launches. [Per-rank measurements](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/perfetto/operator-comparison.json) · [Trace views](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/README.md#benchmarking-and-profiling)

In the earlier [#4385][woa] study, rank 0 spent **657.56 → 461.69 µs per decode step (−29.79%)** on `wo_a` and FP8 quantization across 40 layers.
Inspect the [raw traces for all four ranks][woa-traces] or use `jq` to read the [per-rank comparison][woa-op].

```bash
PROFILE=https://raw.githubusercontent.com/TianHao65/ATOM/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/perfetto/operator-comparison.json
curl -fsSL "$PROFILE" |
  jq '.operator.decode_median_step_us | {before, after}'
```

<details>
<summary>Capture a separate 100K/24 profile</summary>

1. Use a separate copy of [server_tp4.sh](server_tp4.sh) for profiling. Replace `unset ATOM_TORCH_PROFILER_DIR` with `export ATOM_TORCH_PROFILER_DIR=/trace`, add `--torch-profiler-dir /trace` to the server arguments and mount a fresh writable directory at `/trace`.
2. On a fresh server, run only the warmup portion of [client_con1.py](client_con1.py). Stop after the cache check in `benchmark()`, before the eight timed requests. Keep the warmup at 1,500 output tokens (suffix seed 999).
3. Send `POST /start_profile`. Issue one request with `prompt_ids(0)` (suffix seed 1000), 100,000 input tokens and 24 output tokens. Verify 89,984 cached tokens. Send `POST /stop_profile` and save all four rank traces.
4. Sum prefill kernel times over both chunks. For decode, sum the kernel times across 40 layers per step, then take the median over matching steps. Use the unprofiled runs from section 3 for end-to-end metrics.

</details>

## 5. Run the GSM8K accuracy evaluation

Use a fresh TP4 server for each revision. Run [eval_gsm8k.py](eval_gsm8k.py) from `ATOM/evaluation/deepseek_v41_flash` in a separate Python 3.11+ environment.
Install [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) with its API dependencies for `local-completions`, [datasets](https://github.com/huggingface/datasets) and Transformers.

```bash
python3 -m pip install \
  'lm-eval[api]==0.4.13' \
  'datasets==5.2.0' \
  'transformers==5.16.1'
```

Make the checkpoint tokenizer available at `/models/DeepSeek-V4.1-Flash-1017-FP4PTPC` in the evaluation environment.
Save the train and test files from [openai/gsm8k at `740312ad`][dataset] under these names.

```text
gsm8k/train.parquet
gsm8k/test.parquet
```

For the integrated build, run the full evaluation on a fresh server.

```bash
python3 eval_gsm8k.py accuracy-integrated
```

The evaluator runs all 1,319 test questions with 3-shot prompts, greedy decoding, temperature 0, C1 and a 256-token generation cap.
Keep the checkpoint, tokenizer, evaluator, dataset, prompts, order, stop rules and serving options fixed across each pair.
Check `EVAL_STATUS.json` for `complete`. The evaluator verifies the task, data and prompt hashes and recomputes both exact-match scores from individual answers.

### Validation

**Integrated build · December 17, PTL34.** The same ATOM and AITER versions used for the December 18 serving comparison completed the matched full evaluation.

| Integrated configuration | ATOM | Strict match | Flexible extract |
|---|---|---:|---:|
| Three operations | [`93687554`](https://github.com/TianHao65/ATOM/commit/93687554acd89688e7a642e4a041b88e83bb12da) | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |
| Five operations | [`d86f764c`](https://github.com/TianHao65/ATOM/commit/d86f764caa4a0ba458ec0f9a162d0a0688b20f89) | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |

All 1,319 paired completions matched. The scored windows had PTL `Enabled / VECTOR,F8`. A separate replay of GSM8K question 0 exercised five-operation fusion in all 40 layers on all four ranks during one-row Decode. [Protocol](reports/serving/integrated-20261218/gsm8k-protocol.json) · [Scores](reports/serving/integrated-20261218/gsm8k.json) · [Per question](reports/serving/integrated-20261218/gsm8k-per-question.csv.gz) · [PTL](reports/serving/integrated-20261218/gsm8k-ptl.jsonl.gz) · [Dispatch](https://github.com/TianHao65/ATOM/blob/fd95ce7faae4f44c621072c907a8c16ccd63c0c4/integrated-20261218/dispatch.json)

**Official-base #4386 study**

| #4386 configuration | ATOM | Strict match | Flexible extract |
|---|---|---:|---:|
| No PR | [`10fb33f8`](https://github.com/TianHao65/ATOM/commit/10fb33f8de3674b70d7cdd7ed8a4b349f9efa368) | 1,230/1,319 | 1,229/1,319 |
| Three operations | [`64a504d8`](https://github.com/TianHao65/ATOM/commit/64a504d806248e2ec35bf8337a4f737bc2d77152) | 1,227/1,319 | 1,227/1,319 |
| Five operations | [`4b7ec190`](https://github.com/TianHao65/ATOM/commit/4b7ec1904244a773fc7bbd53d888754bc568c4ce) | 1,227/1,319 | 1,226/1,319 |

All three runs used matching 3-shot prompts, greedy decoding at temperature 0, C1 and a 256-token cap. The five-operation version scored three fewer correct answers than main under both rules. Separate traces of the first question confirmed 40 fused calls per Decode step on all four ranks for 58 steps. Only the three-operation build also launched 40 separate normalization and quantization kernels per step.

[Protocol](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/gsm8k-protocol.json) · [Scores](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/gsm8k.json) · [Per question](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/gsm8k-per-question.csv.gz) · [PTL](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/gsm8k-ptl.jsonl.gz) · [Three-operation trace audit](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/three-dispatch.json) · [Five-operation trace audit](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/validation/gsm8k-dispatch.json)

<details>
<summary>Historical GSM8K results · December 9–10</summary>

The original PRs used different revisions. The #4386 row covers the earlier three-operation kernel. All four MI308X GPUs reported PTL `Enabled / VECTOR,F8` throughout these scored runs.

| PR | strict-match | flexible-extract | Evidence |
|---|---:|---:|---|
| [#4384][s4] | 1220/1319 → 1224/1319 | 1220/1319 → 1225/1319 | [Protocol][s4-gsm8k-protocol] · [Scores][s4-gsm] · [Per question][s4-gsm8k-per-question] · [PTL][s4-gsm-ptl] |
| [#4385][woa] | 1220/1319 → 1220/1319 | 1220/1319 → 1220/1319 | [Protocol][woa-gsm8k-protocol] · [Scores][woa-gsm] · [Per question][woa-gsm8k-per-question] · [PTL][woa-gsm-ptl] |
| [#4386][wqb] | 1220/1319 → 1233/1319 | 1220/1319 → 1233/1319 | [Protocol][wqb-gsm8k-protocol] · [Scores][wqb-gsm] · [Per question][wqb-gsm8k-per-question] · [PTL][wqb-gsm-ptl] |
| [CSA][csa] | 1223/1319 → 1217/1319 | 1222/1319 → 1217/1319 | [Protocol][csa-gsm8k-protocol] · [Scores][csa-gsm] · [Per question][csa-gsm8k-per-question] · [PTL][csa-gsm-ptl] |

- [#4384][s4-path] used the fallback for all 1,319 short prompts (289–922 tokens). At the [two target shapes][s4-check], 8,192 × 49,024 and 2,048 × 50,048, all 5,242,880 top-512 indices per rank matched, including 96 padding rows.
- In separate replays of question 0, [#4385][woa-path] and [#4386][wqb-path] ran their optimized single-token decode kernels in all 40 layers on all four ranks. [CSA][csa-path] ran in both prefill and decode. These traces cover question 0 only. See the numerical checks for [#4385][woa-check], [#4386][wqb-check] and [CSA][csa-check].

</details>

## 6. Report weekly performance and operator changes

### Dashboard

| Field | Value |
|---|---|
| Project | DeepSeek-V4.1-Flash-1017 |
| Model | [ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC][model] · `97cc9b32` |
| Platform | 4 × AMD Instinct MI308X (gfx942, 80 CUs per GPU) |
| Parallelism | TP4 |
| Speculative | Off (DSpark disabled, MTP 0) |
| PD disaggregation | No (prefill and decode share one server) |
| Serving framework | ATOM |
| Deployment guide | [DeepSeek-V4.1-Flash-1017 ATOM Evaluation Guide](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/deepseek-v4.1-flash-1017-evaluation-guide.md) |

Read the current week from [dashboard.json](https://raw.githubusercontent.com/TianHao65/ATOM/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/dashboard.json) → `weekly_results[0]`. Match the row with `weekly_source=1` in [pr-comparisons.csv](https://raw.githubusercontent.com/TianHao65/ATOM/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/pr-comparisons.csv) and use the `*_after` fields. The JSON and CSV store E2E in milliseconds. The tables display it in seconds.

The current row combines two starts of the five-operation build. The paired CSV rows and `integration.comparison` give the three-operation baseline and changes. `stack` and `trackedRepos` identify the tested code. `integration.gsm8k` records the matching December 17 scores and proof links. `latest_operator_study` holds the separate official-base #4386 results. `weekly_history` preserves earlier measurements. Customer and KPI targets come from the project tracker.

<details>
<summary>Historical comparisons · December 9–10, 2026</summary>

The [December 7–13 weekly entry](https://github.com/TianHao65/ATOM/blob/ab924e224e88e72de45c2634551e44223db4bd47/evaluation/deepseek_v41_flash/deepseek-v4.1-flash-1017-evaluation-guide.md#weekly-performance) measured #4385 alone. Its primary run recorded 133.94 tokens/s and 11.156 s E2E. The #4386 rows below cover the original three-operation kernel.

Each December 10 PR used the same [ATOM baseline][parent] and [AITER revision][aiter-sha].
Each comparison measures a single change.

| PR and tested ATOM revision | Operator change | Rank 0 GPU time, before → after |
|---|---|---:|
| [#4384][s4] · [`5650ff55`][s4-sha] | Shard prefill Indexer rows across TP4 and gather top-512 indices | [60.84 → 16.70 ms (−72.55%)][s4-op] |
| [#4385][woa] · [`fdec29b7`][woa-sha] | Fuse decode `wo_a` grouped projection and FP8 quantization | [657.56 → 461.69 µs (−29.79%)][woa-op] |
| [#4386][wqb] · [`ba4ac34f`][wqb-sha] | Fuse decode `wq_b`, query RoPE and KV writes | [410.76 → 310.80 µs (−24.34%)][wqb-op] |
| [ATOM #1][csa] + [AITER #2][csa-aiter] · [`b27a7fec`][csa-sha] | Fuse HIP CSA and inverse RoPE during decode | [1,200.99 → 573.74 µs (−52.23%)][csa-op] |

Prefill times cover both chunks. Decode times are medians per step across 40 layers.
The [end-to-end comparisons](pr-comparisons.csv) use eight requests per run. Each restart has its own baseline.
[#4384][s4] reduced TTFT by more than 7% in both runs. For [#4386][wqb], the change in QPS reversed direction after restart.

| PR | Run | TTFT P50 (ms) | TPOT P50 (ms/token) | Total QPS (req/s) |
|---|---|---:|---:|---:|
| [#4384][s4] | [Primary][s4-run] | 584.79 → 540.28 (−7.61%) | 7.360 → 7.032 (−4.46%) | 0.085874 → 0.090213 (+5.05%) |
| [#4384][s4] | [Restart][s4-repeat] | 584.13 → 541.62 (−7.28%) | 7.041 → 7.218 (+2.52%) | 0.089750 → 0.088141 (−1.79%) |
| [#4385][woa] | [Primary][woa-run] | 584.79 → 585.47 (+0.12%) | 7.360 → 7.053 (−4.17%) | 0.085874 → 0.089296 (+3.98%) |
| [#4385][woa] | [Restart][woa-repeat] | 584.13 → 583.81 (−0.05%) | 7.041 → 6.962 (−1.12%) | 0.089750 → 0.090989 (+1.38%) |
| [#4386][wqb] | [Primary][wqb-run] | 584.79 → 585.87 (+0.19%) | 7.360 → 7.278 (−1.11%) | 0.085874 → 0.087113 (+1.44%) |
| [#4386][wqb] | [Restart][wqb-repeat] | 584.13 → 585.04 (+0.16%) | 7.041 → 7.038 (−0.04%) | 0.089750 → 0.089252 (−0.55%) |
| [CSA][csa] | [Primary][csa-run] | 586.50 → 493.08 (−15.93%) | 7.191 → 6.565 (−8.70%) | 0.087960 → 0.096682 (+9.92%) |

The December 9 CSA experiment counts once across both PRs. It increased QPS by 9.92% and reduced the GSM8K strict-match count by six.
Both runs used [ATOM `b27a7fec`][csa-sha] and AITER `e62e1a7e` with a [compatibility patch][patch] from [`e91b7ada`][csa-provider].
The original AITER base [lacked `spec_verify_pick`][compat]. Only `ATOM_DSV41_HIP_CSA` changed from `0` to `1`.

</details>

<details>
<summary>Historical PR branches, flags and review changes</summary>

| PR | Source branch | Enabled setting |
|---|---|---|
| [#4384][s4] | [feat/dsv41-gfx942-prefill-indexer-row-split][s4-branch] | `ATOM_DSV41_PREFILL_INDEXER_TP=1` on all ranks |
| [#4385][woa] | [perf/dsv41-gfx942-decode-woa-fp8][woa-branch] | `ATOM_DSV41_DECODE_WOA_FP8=1` |
| [#4386][wqb] | [perf/dsv41-gfx942-decode-q-kv-window][wqb-branch] | `ATOM_DSV41_DECODE_WQ_B_Q_KV=1` |
| CSA | [ATOM feat/dsv41-gfx942-hip-csa][csa-branch] · [AITER feat/gfx942-dsv41-hip-csa][provider-branch] | `ATOM_DSV41_HIP_CSA=1` |

After measurement, [`9f73faba`][s4-review] added regression tests for [#4384][s4].
For [#4385][woa], [`5ce88269`][woa-review] added tests and a source header. The [executable code stayed identical][woa-id].
The [S0–S8 cumulative report][history] used a different software stack.

</details>

### Weekly updates

1. Give each feature its own commit and English report in [reports](reports/README.md). Target the [tracking branch](#tracked-repositories) in the relevant ATOM or AITER repository. Include a before/after table and percentage change for each optimization in the PR description. Cross-link paired PRs and count the measurement once.
2. Add each comparison to [pr-comparisons.csv](pr-comparisons.csv), with a separate row for each restart. Compute change as `100 × (after / before − 1)`. Lower latency and higher throughput indicate improvement.
3. Move the previous weekly entry to `weekly_history`. Update the current `weekly_results`, `stack`, tested commits and the matching CSV row together. Set `weekly_source=1` on exactly one row. Publish combined performance only from a measured integration with verified PTL. Keep incomplete accuracy checks pending.

<details>
<summary>Operator PR description template</summary>

```markdown
## What
Operator, affected phase, shape, opt-in flag and fallback.

## Data
Date, hardware, PTL, model revision, runtime versions and workload.
Before and after ATOM / AITER SHAs, plus any patches and paired PR.

## Benchmarking and Profiling
| Metric | Before | After | Change (%) |
|---|---:|---:|---:|
| Operator time (unit, rank, scope) | | | |
| TTFT P50 (ms) | | | |
| TPOT P50 (ms/token) | | | |
| E2E P50 (ms) | | | |
| QPS total (req/s) | | | |
| QPS / GPU (req/s) | | | |
| Output (tok/s) | | | |

Link both runs, per-request timings and PTL receipts.
Include before and after screenshots for prefill and decode, each with a direct Perfetto link.
Report repeat results separately and flag any regressions or contention.

## Validation
Run matched 3-shot GSM8K at C1, temperature 0, with a 256-token generation cap.
Report strict-match and flexible-extract before and after, each out of 1,319.
Link the protocol, aggregate scores, per-question results and PTL receipts.
Describe dispatch coverage and link numerical checks for any fallback shapes.
```

</details>

[aiter-sha]: https://github.com/TianHao65/aiter/commit/e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0
[compat]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/validation/base-compatibility.json
[csa]: https://github.com/AFDEAPAC/ATOM/pull/1
[csa-aiter]: https://github.com/AFDEAPAC/aiter/pull/2
[csa-branch]: https://github.com/TianHao65/ATOM/tree/feat/dsv41-gfx942-hip-csa
[csa-check]: https://github.com/TianHao65/ATOM/tree/f44a67d075faa2d2f51b1c791d9e619757b2feb3/operator
[csa-gsm]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/gsm.json
[csa-gsm-ptl]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/gsm-ptl.jsonl.gz
[csa-gsm8k-per-question]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/gsm8k-per-question.csv.gz
[csa-gsm8k-protocol]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/gsm8k-protocol.json
[csa-op]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/perfetto/operator-comparison.json
[csa-path]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/coverage/README.md
[csa-provider]: https://github.com/TianHao65/aiter/commit/e91b7ada79204da24d50079cca7f8156d14d02af
[csa-run]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/ete.json
[csa-sha]: https://github.com/TianHao65/ATOM/commit/b27a7fecfd66385605bbfbb6e0b9bb2ca1b511b8
[dataset]: https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main
[history]: https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/README.md
[model]: https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/tree/97cc9b32c970864edce0f3fc186d3042b04e3a36
[parent]: https://github.com/ROCm/ATOM/commit/9a59c3c087bd62af576b2edef3be3667b70f88ca
[patch]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/validation/aiter-e62e1a7e-csa.patch
[protocol]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/protocol/serving.json
[provider-branch]: https://github.com/TianHao65/aiter/tree/feat/gfx942-dsv41-hip-csa
[s4]: https://github.com/ROCm/ATOM/pull/4384
[s4-branch]: https://github.com/TianHao65/ATOM/tree/feat/dsv41-gfx942-prefill-indexer-row-split
[s4-check]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/long-indexer.json
[s4-gsm]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm.json
[s4-gsm-ptl]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm-ptl.jsonl.gz
[s4-gsm8k-per-question]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm8k-per-question.csv.gz
[s4-gsm8k-protocol]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm8k-protocol.json
[s4-op]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/perfetto/operator-comparison.json
[s4-path]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/gsm8k-target-layers.json
[s4-repeat]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/repeat/ete.json
[s4-review]: https://github.com/TianHao65/ATOM/commit/9f73faba9e1b80a2d097b27f747ea4f984f60b6e
[s4-run]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/ete.json
[s4-sha]: https://github.com/TianHao65/ATOM/commit/5650ff551a1a908820fb9f002b0f3f72cae996d8
[woa]: https://github.com/ROCm/ATOM/pull/4385
[woa-branch]: https://github.com/TianHao65/ATOM/tree/perf/dsv41-gfx942-decode-woa-fp8
[woa-check]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/validation/checkpoint-op.json
[woa-gsm]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/gsm.json
[woa-gsm-ptl]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/gsm-ptl.jsonl.gz
[woa-gsm8k-per-question]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/gsm8k-per-question.csv.gz
[woa-gsm8k-protocol]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/gsm8k-protocol.json
[woa-id]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/validation/production-identity.json
[woa-op]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/perfetto/operator-comparison.json
[woa-path]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/validation/gsm8k-dispatch.json
[woa-repeat]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/repeat/ete.json
[woa-review]: https://github.com/TianHao65/ATOM/commit/5ce882694d5ea5ea29660c0657ae8fc3d8fb2f04
[woa-run]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/ete.json
[woa-sha]: https://github.com/TianHao65/ATOM/commit/fdec29b7bf9d18ccd25611edac1ab40e73d20cc6
[woa-src]: https://github.com/TianHao65/ATOM/blob/fdec29b7bf9d18ccd25611edac1ab40e73d20cc6/atom/model_ops/deepseek_v41/woa_m1.py
[woa-timeptl]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/ete-ptl.jsonl.gz
[woa-traces]: https://github.com/TianHao65/ATOM/tree/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/perfetto
[wqb]: https://github.com/ROCm/ATOM/pull/4386
[wqb-branch]: https://github.com/TianHao65/ATOM/tree/perf/dsv41-gfx942-decode-q-kv-window
[wqb-check]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/validation/wqb.json
[wqb-gsm]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/serving/gsm.json
[wqb-gsm-ptl]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/serving/gsm-ptl.jsonl.gz
[wqb-gsm8k-per-question]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/serving/gsm8k-per-question.csv.gz
[wqb-gsm8k-protocol]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/serving/gsm8k-protocol.json
[wqb-op]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/perfetto/operator-comparison.json
[wqb-path]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/validation/gsm8k-dispatch.json
[wqb-repeat]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/repeat/ete.json
[wqb-run]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/serving/ete.json
[wqb-sha]: https://github.com/TianHao65/ATOM/commit/ba4ac34fdba3d5a435059e7e0f522662eeba272b
