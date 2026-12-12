# DeepSeek-V4.1-Flash-1017 · ATOM Evaluation Guide

**MI308X × 4 · TP4 · C1 · 100K 输入 / 1,500 输出 · 命中 89,984 tokens**

[周报数据 JSON](dashboard.json) · [全部 PR 对照 CSV](pr-comparisons.csv) · [跟踪分支](#tracked-repositories) · [运行环境](#runtime) · [复现步骤](#reproduce) · [GSM8K](#validation) · [PR 模板](#weekly-updates)

## Dashboard

| Field | Value |
|---|---|
| Project | DeepSeek-V4.1-Flash-1017 |
| Model | [ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC][model] · `97cc9b32` |
| Platform | 4 × AMD Instinct MI308X，gfx942，80 CU / GPU |
| Parallelism | TP4 |
| Speculative | Off · DSpark 关闭，MTP 0 |
| PD disaggregation | No · Prefill 和 Decode 单机合部 |
| Serving framework | ATOM |
| Deployment guide | [DeepSeek-V4.1-Flash-1017 · ATOM Evaluation Guide](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/deepseek-v4.1-flash-1017-evaluation-guide.md) |

客户归属和 KPI 目标由项目台账维护。

### Tracked repositories

| 组件 | 持续跟踪的仓库和分支 | 2026-12-10 实测提交 |
|---|---|---|
| ATOM | [TianHao65/ATOM @ dsv41-flash-mi308x-opt](https://github.com/TianHao65/ATOM/tree/dsv41-flash-mi308x-opt) | [`fdec29b7`][woa-sha] · `ATOM_DSV41_DECODE_WOA_FP8=1` |
| AITER | [TianHao65/aiter @ dsv41-flash-mi308x-opt](https://github.com/TianHao65/aiter/tree/dsv41-flash-mi308x-opt) | [`e62e1a7e`][aiter-sha] · 镜像内原版 |

后续优化跟踪上面两个分支的 PR 和提交。[历史 PR](#operator-prs) 提供各算子的对照数据，原始 PR 所在仓库与跟踪仓库分开记录。

### Weekly performance

**2026-12-07 至 2026-12-13** · 12 月 10 日实测 · [ROCm/ATOM #4385][woa] · TP4 C1 · 每组 8 条请求

本周只取首轮 **After** 一列。重启复测用于核对波动。两轮 P50 TPOT 分别降低 **4.17%** 和 **1.12%**。

| Metric | Before | After · #4385 | Change |
|---|---:|---:|---:|
| TTFT P50 (ms) | 584.79 | **585.47** | +0.12% |
| TPOT P50 (ms/token) | 7.360 | **7.053** | −4.17% |
| QPS total (req/s) | 0.085874 | **0.089296** | +3.98% |
| QPS / GPU (req/s) | 0.021469 | **0.022324** | +3.98% |
| E2E P50 (s) | 11.619 | **11.156** | −3.98% |
| Output (tok/s) | 128.81 | **133.94** | +3.98% |

[首轮逐请求数据][woa-run] · [独立重启复测][woa-repeat] · [计时协议][protocol] · [PTL 记录][woa-timeptl]

[周报 JSON 原文](https://raw.githubusercontent.com/TianHao65/ATOM/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/dashboard.json) 中每周每个配置对应一条 `weekly_results`。[对照 CSV 原文](https://raw.githubusercontent.com/TianHao65/ATOM/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/pr-comparisons.csv) 中对应行的 `weekly_source=1`，取 `*_after` 列。QPS 单位为 req/s。历史 [S0–S8 累计优化报告][history] 单独统计。

## Runtime

| 组件 | 版本和用途 |
|---|---|
| PTL | `Enabled / VECTOR,F8` |
| Cache / MoE | BF16 KV，FP8 Indexer，128-token KV 页，按 `ptpc_fp8` 在线转换路由专家 |
| Server | `rocm/atom-dev:nightly_202612071510`，ROCm 7.2.4，[镜像 ID、启动参数及请求种子][protocol] |
| PyTorch / Transformers | [PyTorch](https://github.com/pytorch/pytorch) `2.10.0+rocm7.2.4.lw.git3d3aa833`，[Transformers](https://github.com/huggingface/transformers) `5.16.1` |
| Kernels | [Triton](https://github.com/triton-lang/triton) `3.9.0+amd.rocm7.2.0.git24d5394c`，#4385 采用 [Triton GEMV][woa-src] |
| FlyDSL | 镜像内 [ROCm/FlyDSL v0.5.5](https://github.com/ROCm/FlyDSL/tree/v0.5.5) 用于 #4386 的融合算子 |
| MoRI / PyHIP | 这组测试没有单独指定 MoRI 或 PyHIP 仓库及版本 |
| Evaluator | [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) `0.4.13`，[datasets](https://github.com/huggingface/datasets) `5.2.0`，[openai/gsm8k @ 740312ad][dataset] |

## Operator PRs

### 版本和算子耗时

12 月 10 日的三项 PR 各自对比 [ROCm/ATOM main 的 `9a59c3c0`][parent]，共用同一 AITER。周报版本只包含其中的 #4385。

点击 PR 编号查看改动，点击耗时查看各卡的测量记录。算子耗时来自单独采集的 100K / 24-token profile，取 rank 0。Prefill 合计两个 chunk，Decode 取每步 40 层合计的中位数。

| PR 和实测 ATOM | 该次唯一打开的优化 | GPU 耗时，优化前 → 后 |
|---|---|---:|
| [#4384][s4] · [`5650ff55`][s4-sha] | Prefill Indexer 按行分片，含 K512 汇总 | [60.84 → 16.70 ms (−72.55%)][s4-op] |
| [#4385][woa] · [`fdec29b7`][woa-sha] | Decode `wo_a` 分组投影融合 FP8 量化 | [657.56 → 461.69 µs (−29.79%)][woa-op] |
| [#4386][wqb] · [`ba4ac34f`][wqb-sha] | Decode `wq_b` 融合 Q RoPE 和 KV 写入 | [410.76 → 310.80 µs (−24.34%)][wqb-op] |
| [ATOM #1][csa] + [AITER #2][csa-aiter] · [`b27a7fec`][csa-sha] | Decode HIP CSA 融合 inverse RoPE | [1,200.99 → 573.74 µs (−52.23%)][csa-op] |

### 整模结果

首轮和重启复测分别使用各自的基线，三项独立 PR 的变化不能累加。每个窗口各 8 条请求，点击轮次查看原始值。#4384 两轮 TTFT 都降低了 7% 以上。#4386 的吞吐变化方向不一致。

| PR | 轮次 | TTFT (ms) | TPOT (ms/token) | QPS total (req/s) |
|---|---|---:|---:|---:|
| [#4384][s4] | [首轮][s4-run] | 584.79 → 540.28 (−7.61%) | 7.360 → 7.032 (−4.46%) | 0.085874 → 0.090213 (+5.05%) |
| [#4384][s4] | [复测][s4-repeat] | 584.13 → 541.62 (−7.28%) | 7.041 → 7.218 (+2.52%) | 0.089750 → 0.088141 (−1.79%) |
| [#4385][woa] | [首轮][woa-run] | 584.79 → 585.47 (+0.12%) | 7.360 → 7.053 (−4.17%) | 0.085874 → 0.089296 (+3.98%) |
| [#4385][woa] | [复测][woa-repeat] | 584.13 → 583.81 (−0.05%) | 7.041 → 6.962 (−1.12%) | 0.089750 → 0.090989 (+1.38%) |
| [#4386][wqb] | [首轮][wqb-run] | 584.79 → 585.87 (+0.19%) | 7.360 → 7.278 (−1.11%) | 0.085874 → 0.087113 (+1.44%) |
| [#4386][wqb] | [复测][wqb-repeat] | 584.13 → 585.04 (+0.16%) | 7.041 → 7.038 (−0.04%) | 0.089750 → 0.089252 (−0.55%) |
| [CSA][csa] | [首轮][csa-run] | 586.50 → 493.08 (−15.93%) | 7.191 → 6.565 (−8.70%) | 0.087960 → 0.096682 (+9.92%) |

12 月 9 日的 CSA 是一组跨仓试验，两个 PR 只记一次。两侧固定 [ATOM `b27a7fec`][csa-sha] 和 AITER `e62e1a7e` 加[兼容补丁][patch]，仅切换 `ATOM_DSV41_HIP_CSA=0/1`。补丁来自 [AITER `e91b7ada`][csa-provider]。原 PR 目标分支[缺少启动所需的接口][compat]。该次吞吐提高 9.92%，GSM8K 严格匹配少了 6 题。

<details>
<summary>源码分支、开关和评审更新</summary>

| 历史来源 | TianHao65 的 PR 源分支 | 运行时开关 |
|---|---|---|
| #4384 | [feat/dsv41-gfx942-prefill-indexer-row-split][s4-branch] | `ATOM_DSV41_PREFILL_INDEXER_TP=1`，四个 rank 取值一致 |
| #4385 | [perf/dsv41-gfx942-decode-woa-fp8][woa-branch] | `ATOM_DSV41_DECODE_WOA_FP8=1` |
| #4386 | [perf/dsv41-gfx942-decode-q-kv-window][wqb-branch] | `ATOM_DSV41_DECODE_WQ_B_Q_KV=1` |
| CSA | [ATOM feat/dsv41-gfx942-hip-csa][csa-branch] · [AITER feat/gfx942-dsv41-hip-csa][provider-branch] | `ATOM_DSV41_HIP_CSA=1` |

#4384 后续 [`9f73faba`][s4-review] 增加了回归测试。#4385 后续 [`5ce88269`][woa-review] 补充了测试和版权注释，[可执行代码一致][woa-id]。上表使用实际运行的提交。

</details>

## Reproduce

复现 [#4385][woa]。模型和端口 `28657` 已写在脚本中。默认 TP4、C1，每条压测请求生成 1,500 个 token。每次只需给客户端指定一个新的结果目录。

### 1. 准备环境

<details>
<summary>首次使用时下载镜像和两个实测版本</summary>

在宿主机的空目录执行。镜像内已包含 [AITER e62e1a7e][aiter-sha]，[启动脚本](server_tp4.sh)会核对版本。

```bash
docker pull \
  rocm/atom-dev@sha256:723e4d1562441a4465d6c15dccfa7f1c89a606b82fb14f359c8a7bd3c14e37cb

git clone \
  --single-branch \
  --branch dsv41-flash-mi308x-opt \
  https://github.com/TianHao65/ATOM.git

git -C ATOM worktree add \
  --detach ../before \
  9a59c3c087bd62af576b2edef3be3667b70f88ca

git -C ATOM worktree add \
  --detach ../after \
  fdec29b7bf9d18ccd25611edac1ab40e73d20cc6
```

</details>

启动前按 BDF 核对四张卡的 PTL、利用率、显存和进程归属。只使用已确认空闲且 PTL 为 `Enabled / VECTOR,F8` 的卡。全程保存只读记录。无法核验时标记 pending，禁止修改 PTL。

<details>
<summary>宿主机启动容器，示例为优化版</summary>

从上面的工作目录运行。把 `/data/models` 换成存放[模型目录][model]的父目录。四个 `renderD` 路径是原性能测试机的示例，按实际核验结果替换。容器内四张卡编号为 0–3。

- **基线**用 `$PWD/before`，删掉 `--env ATOM_DSV41_DECODE_WOA_FP8=1` 这一行。
- **优化版**用 `$PWD/after`，保留该行。

```bash
amd-smi static \
  --limit \
  --bus \
  --gpu all \
  --json
```

```bash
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
  --volume "$PWD/after:/app/ATOM:ro" \
  --env ATOM_DSV41_DECODE_WOA_FP8=1 \
  --volume "$PWD/ATOM/evaluation/deepseek_v41_flash:/evaluation:ro" \
  --volume /data/models:/models:ro \
  --workdir /app/ATOM \
  --entrypoint /bin/bash \
  rocm/atom-dev@sha256:723e4d1562441a4465d6c15dccfa7f1c89a606b82fb14f359c8a7bd3c14e37cb
```

</details>

### 2. 启动 ATOM

容器内执行 [server_tp4.sh](server_tp4.sh)。两版使用相同命令。

```bash
bash /evaluation/server_tp4.sh
```

<details>
<summary>查看 TP4 服务端参数</summary>

脚本通过 [numa_exec.py](numa_exec.py) 为服务进程设置 NUMA interleave。以下参数已写入脚本，启动时无需再传。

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
  --cudagraph-capture-sizes '[1]' \
  --online_quant_config '{"layer_quant_config":{"*.ffn.experts*":"ptpc_fp8"}}'
```

</details>

### 3. 运行 C1 压测

在宿主机的 `ATOM/evaluation/deepseek_v41_flash` 目录执行 [client_con1.py](client_con1.py)。依赖 NumPy 和 aiohttp。根据正在运行的服务选一条命令。

```bash
# 基线
python3 client_con1.py \
  --out timing-before
```

```bash
# 优化版
python3 client_con1.py \
  --out timing-after
```

每次测完只清理本次启动的服务，确认端口和 GPU 释放后再启动下一版。

- 先做算术检查，预填 90,000 tokens，再用种子 999 预热 100K / 1,500。实测使用相同前缀种子 42 和后缀种子 1000–1007。温度 0，忽略 EOS，流式返回。
- TTFT 从发出请求到首个非空正文或推理片段。TPOT 为首片段到流结束的用时除以 1,499。E2E 到 SSE `[DONE]`。三个延迟均取 8 条请求的 P50。
- 总 QPS = 8 ÷ 整个计时窗口秒数，每卡 QPS = 总 QPS ÷ 4。输出吞吐 = 12,000 ÷ 窗口秒数。只收录客户端成功退出、`succeeded=8`、`cache_target_met=true` 且无外部争用的完整窗口。
- 本页客户端把历史 PR 使用的中位数直接写入 `BENCHMARK.json`。核对 `requests.jsonl` 的 `c1-r0` 至 `c1-r7`。独立重启复测时更换目录，保留两轮。

### 4. Profiling

另启服务，设置 `ATOM_TORCH_PROFILER_DIR` 和同路径的 `--torch-profiler-dir`，执行相同预热。向 `/start_profile` 发 POST 后用种子 1000 请求 100K / 24，再向 `/stop_profile` 发 POST，保存四个 rank 的 trace。用 [#4385 的 GPU 记录][woa-op] 核对 Decode 每步 40 层的 GEMV 和 FP8 combine。此窗口仅用于算子分析。

## Validation

完整 GSM8K 测试集，3-shot，C1，贪心解码，温度 0，最多 256 个生成 token。每对使用相同的 checkpoint、tokenizer、评估器、题序、提示和停止规则，采样期间四卡 PTL 均为 `Enabled / VECTOR,F8`。每行按基线 → 候选列出正确数。

| 优化 | strict-match | flexible-extract | 证据 |
|---|---:|---:|---|
| [#4384][s4] | 1220/1319 → 1224/1319 | 1220/1319 → 1225/1319 | [协议][s4-gsm8k-protocol] · [总分][s4-gsm] · [逐题][s4-gsm8k-per-question] · [PTL][s4-gsm-ptl] |
| [#4385][woa] | 1220/1319 → 1220/1319 | 1220/1319 → 1220/1319 | [协议][woa-gsm8k-protocol] · [总分][woa-gsm] · [逐题][woa-gsm8k-per-question] · [PTL][woa-gsm-ptl] |
| [#4386][wqb] | 1220/1319 → 1233/1319 | 1220/1319 → 1233/1319 | [协议][wqb-gsm8k-protocol] · [总分][wqb-gsm] · [逐题][wqb-gsm8k-per-question] · [PTL][wqb-gsm-ptl] |
| [CSA][csa] | 1223/1319 → 1217/1319 | 1222/1319 → 1217/1319 | [协议][csa-gsm8k-protocol] · [总分][csa-gsm] · [逐题][csa-gsm8k-per-question] · [PTL][csa-gsm-ptl] |

- [#4384 的全部短题][s4-path] 走常规 Prefill。单独在 [8,192 × 49,024 和 2,048 × 50,048 两个目标形状][s4-check] 核对了每个 rank 的 5,242,880 个 K512 索引，含 96 个 padding 行，逐项一致。
- 独立回放第 0 题时，[#4385][woa-path]、[#4386][wqb-path] 在四个 rank 的 40 层单 token Decode 都命中优化，[CSA][csa-path] 在 Prefill 和 Decode 都命中。单题回放只说明该题的执行路径。[#4385 数值检查][woa-check] · [#4386 数值检查][wqb-check] · [CSA 目标形状][csa-check]

<details>
<summary>复现完整 GSM8K</summary>

在 Python 3.11 或更高版本的独立评估环境中安装上表的依赖。从 `evaluation/deepseek_v41_flash` 目录运行[评估脚本](eval_gsm8k.py)，模型和 tokenizer 位于 `/models/DeepSeek-V4.1-Flash-1017-FP4PTPC`。将固定版本的 [GSM8K main][dataset] 两个文件放在以下位置。

```text
gsm8k/train.parquet
gsm8k/test.parquet
```

每个版本单独启动服务，选择对应命令。脚本校验数据、任务和提示哈希，并逐题复算两种得分。

```bash
# 基线
python3 eval_gsm8k.py accuracy-before
```

```bash
# 优化版
python3 eval_gsm8k.py accuracy-after
```

</details>

## Weekly updates

1. 后续 ATOM、AITER 算子优化分别向上面的同名分支提交 PR。每项优化在 PR 描述中列出两版 SHA、唯一变更、算子耗时、整模数据和验证链接。跨仓配套 PR 互链，共用一个测量结果。
2. 将同配置的每轮 A/B 写入 [pr-comparisons.csv](pr-comparisons.csv)。变化百分比按 `100 × (after / before − 1)` 计算，延迟负值、吞吐正值表示改善。重启复测保留单独一行。
3. 仅将当周选定的实测组合写入 [dashboard.json](dashboard.json)。按配置和日期区分历史记录，保留实际 SHA。多个优化合并后需另测组合效果。未测或缺少 PTL、质量证据的项目标记为 pending。

<details>
<summary>可复制到优化 PR 描述的英文模板</summary>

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

Link both runs, per-request timings, PTL receipts and separate Prefill / Decode profiles.
Report repeat results separately and flag any regressions or contention.

## Validation
GSM8K strict-match and flexible-extract before and after, each out of 1,319.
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
