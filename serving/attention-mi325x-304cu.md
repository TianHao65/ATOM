# DeepSeek-V4.1-Flash Attention S2–S8 · MI325X 304 CU 适配评估

> **December 23 · MI308X.** The December 23 measurements cover MI308X only. The MI325X assessment below remains untested. [MI308X structure](../operators/README.md) · [Report home](../README.md)

**PTL 与测量状态**　MI308X（80 CU）的实测均为 `Enabled / VECTOR,F8`。MI325X（304 CU）的 PTL、算子性能、端到端性能和 GSM8K 均待实测。下文的 304 CU 分片数、工作组数和临时显存来自源码推算。[报告首页](../README.md)

Tianxing Wu 实现了 Decode Wave-Ballot Top-k 和双源 HIP CSA。TianHao65/ATOM 接入这两个 kernel，并实现了下文的 TP4 行分片、连续滑窗寻址和投影优化。[Top-k 原始实现](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L893-L958) · [CSA 原始实现](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L237-L325) · [S4 官方 PR #4384](https://github.com/ROCm/ATOM/pull/4384) · [S5 官方 PR #4385](https://github.com/ROCm/ATOM/pull/4385)

## What

从提交给官方 ATOM 的版本移植，**优先改 S4 的 Prefill Indexer 和 S5 的 Decode 输出投影**。两处都显式要求 80 CU，仅打开环境变量时，MI325X 仍走原路径。两处可共用一个设备判断（预计 5–8 行），在初始化时识别 **MI325X 产品型号、gfx942 和 304 个可见 CU**。MI300X 同样是 gfx942、304 CU。两项只改设备判断合计约 **11–24 行生产代码**（含共用判断）。304 CU 的参数单列，80 CU 继续使用已有配置。[AMD GPU 规格表](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html) · [AITER 的 gfx942 名称映射](https://github.com/ROCm/aiter/blob/e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0/aiter/jit/utils/chip_info.py#L691-L716)

### 需要改设备判断的两个官方 PR

<a id="s4"></a>

**S4 · Prefill Indexer 的 TP4 行分片（TTFT）**

- **启用入口，约 3–8 行。** 改 `atom/models/deepseek_v41/attention.py` 的 `Indexer._prefill_tp_rank()`，在 80 CU 判断旁接入 MI325X。保留原有 TP4、单请求、非 tentative Prefill、FP8 和形状条件。四个 rank 须一致开启 `ATOM_DSV41_PREFILL_INDEXER_TP=1`，因为每层都要 all-gather K512 的 int32 索引。`paged_scoring.py::_index_rows()` 已包含两个目标形状的四等分逻辑。[设备判断](https://github.com/ROCm/ATOM/blob/9f73faba9e1b80a2d097b27f747ea4f984f60b6e/atom/models/deepseek_v41/attention.py#L128-L160) · [调用处](https://github.com/ROCm/ATOM/blob/9f73faba9e1b80a2d097b27f747ea4f984f60b6e/atom/models/deepseek_v41/attention.py#L250-L265) · [形状与行分片](https://github.com/ROCm/ATOM/blob/9f73faba9e1b80a2d097b27f747ea4f984f60b6e/atom/model_ops/deepseek_v41/paged_scoring.py#L219-L235)
- **可选调参，再约 10–25 行。** 改 `atom/model_ops/indexer/score.py::_score_paged()` 的 FP8 调用。先比较每卡算全量行和 TP4 行分片加自动 scorer，再只对每卡 `512 × 50,048` 的尾块向 AITER 传 `SplitKV=2`，对照 304 CU 普通调度的自动值 4。首轮固定 `ChunkK=256`、`WavePerEU=2`，按最慢 rank 的打分、选 K 和 gather 总时延选值。[FP8 参数传入处](https://github.com/ROCm/ATOM/blob/9f73faba9e1b80a2d097b27f747ea4f984f60b6e/atom/model_ops/indexer/score.py#L223-L236) · [AITER 分片选择](https://github.com/ROCm/aiter/blob/e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0/aiter/ops/triton/attention/pa_mqa_logits.py#L733-L802)

<a id="s5"></a>

**S5 · Decode `wo_a` 分组 GEMV 与 per-token FP8 量化（TPOT）**

- **启用入口，约 3–8 行。** 改 `atom/model_ops/deepseek_v41/woa_m1.py::woa_m1_supported_device()`。`Attention.__init__()` 读取设备判断和 `ATOM_DSV41_DECODE_WOA_FP8`，`Attention._project_out()` 在单 token Decode 调用 `woa_m1_fp8()`。在 304 CU 上先沿用 2 个 K 分片，对照 `torch.bmm` 加独立 FP8 量化，测完整投影链。[设备判断](https://github.com/ROCm/ATOM/blob/5ce882694d5ea5ea29660c0657ae8fc3d8fb2f04/atom/model_ops/deepseek_v41/woa_m1.py#L11-L18) · [初始化](https://github.com/ROCm/ATOM/blob/5ce882694d5ea5ea29660c0657ae8fc3d8fb2f04/atom/models/deepseek_v41/attention.py#L374-L378) · [运行时分派](https://github.com/ROCm/ATOM/blob/5ce882694d5ea5ea29660c0657ae8fc3d8fb2f04/atom/models/deepseek_v41/attention.py#L484-L508)
- **可选调参，再约 12–25 行。** 若试 4 或 8 个 K 分片，同一 `woa_m1.py` 内改三处。`woa_m1_fp8()` 按 `splits` 分配 partial 并设置 grid，`_woa_m1_gemv()` 按 `block_k` 计算每片的 K 起点和范围，`_woa_m1_combine()` 读取全部 partial，仍为整行 2,048 个值输出一个 FP32 scale。每卡形状 `G=2, M=1, N=1024, K=4096`，2/4/8 片分别需要 16/32/64 KiB partial。[三个函数的源码](https://github.com/ROCm/ATOM/blob/5ce882694d5ea5ea29660c0657ae8fc3d8fb2f04/atom/model_ops/deepseek_v41/woa_m1.py#L21-L66)

若从**已集成的历史 S8 实验栈**起步，S4 的入口是 `Indexer._prefill_row_split()`，已有两个目标形状的分片。S5 的 `Attention._project_out()` 已向 `woa_m1()` 传 `block_n=4, block_k=2048, warps=4`。可直接在调用处按目标卡选参，S5 约 4–8 行。[S4 历史入口](../evidence/attention-followup/atom-attention.patch#L146-L176) · [S5 历史调用](../evidence/attention-followup/atom-attention.patch#L184-L210) · [S5 参数化实现](../operators/output-projection/evidence/dsv41_woa.py#L51-L68)

### 已有历史 S8 实现的调参入口

以下五项可先沿用 gfx942 路径。行数是把候选配置接入服务的生产代码估算，前提是所选分支已经集成对应算子。S2/S3/S6 通过现有 HIP launch 传参，S7/S8 的 Triton 配置在预热和 graph capture 前选定。

| 阶段与功能 | 文件与函数入口 | 304 CU 上怎么改、先比什么 | 预计改动 |
|---|---|---|---|
| <a id="s2"></a>**S2 · Decode 稳定 Top-k** | `atom/model_ops/deepseek_v41/ballot_topk.py` 的 `try_ballot_topk()` | `topk_ballot_parts()` 返回后，仅对 102,400 列的 K512 对测 `parts=2/4/8`（默认 8）。workspace 查询与 split launch 共用最终值，计时含清零与合并。16,384 和 51,200 列仍为单片。[改动位置](https://github.com/TianHao65/ATOM/blob/e26da2ae6e2b7a85bd8cde2a9f67f8238a3f276f/atom/model_ops/deepseek_v41/ballot_topk.py#L62-L91) | 5–10 行 |
| <a id="s3"></a>**S3 · Decode 双源 CSA 与逆 RoPE** | `atom/model_ops/deepseek_v41/hip_sparse_attention.py` 的 `hip_sparse_attention()` | `T=1, H=16, D=512`。在自动选择后、分配 workspace 前覆盖 `splits` 并传给 launch。SWA128 对测 `1/4/8`，CSA640 对测 `8/10/16/20`。默认分别为 8、20，计入 combine。[改动位置](../operators/sparse-attention/evidence/atom-adapter.patch#L147-L185) | 与 S6 共 8–16 行 |
| <a id="s6"></a>**S6 · Prefill CSA 连续滑窗寻址** | 同一 `hip_sparse_attention()` 的 Prefill 分支。AFDE 栈的 S3/S6 均改 `aiter/ops/sparse_attn_v4_gfx942.py` 的 `sparse_attn_v4_gfx942()` | **先查 128 行。** `T=128, H=16` 满长时从 80 CU 的 1 片变为 304 CU 自动 7 片，每次每卡多 28.11 MiB scratch 和一次 combine。固定同一 Prefill 库和 KV 页布局，对比 19 次调用合计的 `7 vs 1`。2,048/8,192 行仍为单片。[历史 selector](../operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L481-L515) · [AFDE 改动位置](https://github.com/AFDEAPAC/aiter/blob/e91b7ada79204da24d50079cca7f8156d14d02af/aiter/ops/sparse_attn_v4_gfx942.py#L145-L175) | 计入 S3，同一栈只改一处 |
| <a id="s7"></a>**S7 · Decode Q/KV 输入量化** | `atom/model_ops/deepseek_v41/mhc_pre_delayed.py` 的 `v41_mhc_pre_delayed()` | 在 `fuse_ptpc_quant` 分支按设备选 `reduce_warps=1/2/4/8`。先固定 producer 的 `TILE_K=32, NUM_KSPLIT=160`，确认命中 FP8 reducer，再计时 producer、reducer 和后续 `wqkv_a`（`M=1, N=1792, K=5120`）。[参数传入处](../operators/input-projection/evidence/atom-decode-dispatch.patch#L146-L158) · [reducer launch](../operators/input-projection/evidence/qkv_quant_mhc.py#L147-L169) | 3–8 行 |
| <a id="s8"></a>**S8 · Prefill `wo_a` 分组 BF16 投影** | `atom/models/deepseek_v41/attention.py` 的 `Attention._project_out()` 和同文件的 `_PREFILL_WOA_CONFIGS` | 按设备和 M 选配置，传入 AITER `batched_gemm_bf16(config=…)`。固定 `G=2, N=1024, K=4096`、单 K 分片。先测 `M=2048` 的 `128×128×64` 和 `64×128×64 / 128×64×64`（256 → 512 个工作组），再测 `M=8192`。计入下游量化。[配置与调用处](../operators/output-projection/evidence/prefill/atom-prefill-dispatch.patch#L19-L49) · [AITER 接口](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gemm/batched/batched_gemm_bf16.py#L274-L305) | 10–20 行 |

## Data

| 项目 | 配置 |
|---|---|
| 模型与请求 | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`，TP4 C1、DSpark off、BF16 KV、FP8 Indexer cache。每请求 100,000 入 / 1,500 出，复用 89,984 个输入 token。 |
| Prefill 与 Decode | 页长 128。S4 打分平面为 `8192 × 49024` 和 `2048 × 50048`，后者 1,952 行有效。TP4 分片后每卡分别算 2,048 和 512 行。Decode 使用 M1 graph。 |
| 代码版本 | 历史 S8 为 ATOM `5f6bdb75` 加实验补丁、AITER `ad0d5e20`。官方 PR 对照为 ATOM `9a59c3c0`、AITER `e62e1a7e`，S4/S5 的 GPU 实测提交分别为 `5650ff55` / `fdec29b7`。两套测量均用 ROCm 7.2.4、PyTorch 2.10.0。 |

[历史 S8 配置](attention-projections-tp4-100k.md#data) · [官方 PR 的固定协议](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/protocol/serving.json) · [各算子的 grid、分片公式和 workspace 推导](https://github.com/TianHao65/ATOM/blob/66cc46f6768ea8f6012efec22b872f6e35da4469/serving/attention-mi325x-304cu.md#data)

## Benchmarking and Profiling

下表为 **MI308X 实测**。S4、S5 各自与官方 parent 对比，两轮独立启服，每轮每侧 8 条请求。GPU 时间来自单独的 100K/24 rank 0 trace，其余指标来自 100K/1.5K 服务测试。百分比按首次 / 重启复测排列。

| 单独启用 | GPU 时间（parent → PR） | Δ P50 TTFT | Δ P50 TPOT | Δ P50 ETE | Δ Output tok/s |
|---|---|---:|---:|---:|---:|
| S4 · Prefill Indexer | 两个 chunk 的 6 条链含 gather，60.84 → **16.70 ms** | **−7.61% / −7.28%** | −4.46% / +2.52% | −4.63% / +1.98% | +5.05% / −1.79% |
| S5 · Decode 输出投影 | 每步 40 层含量化，657.56 → **461.69 µs** | +0.12% / −0.05% | **−4.17% / −1.12%** | −3.98% / −1.09% | +3.98% / +1.38% |

[S4 配对结果与 Perfetto](https://github.com/ROCm/ATOM/pull/4384) · [S5 配对结果与 Perfetto](https://github.com/ROCm/ATOM/pull/4385)

MI308X 历史累计 S8 在相同请求口径下测得 TTFT **435.54 ms**、TPOT **6.223 ms/token**、ETE **9.763 s**、输出 **153.56 tok/s**。[S8 请求与测量](attention-projections-tp4-100k.md#benchmarking-and-profiling)

**MI325X 复测口径。** 先逐 rank 核对产品名、PCI BDF 和可见 CU，只读记录 PTL 与格式、利用率、显存和进程归属。四卡均空闲且 PTL 为 `Enabled / VECTOR,F8` 时，依次测原路径、启用目标路径、调参后路径。各组使用同一批请求，预热后交替测量并独立重启复测。另抓四卡 100K/24 trace，S4 应在两个 chunk 的 3 个目标层每卡共出现 **6 次 ID all-gather**，S5 应在每个 M1 replay 的 **40 层各出现 GEMV 和 combine**。

## Validation

MI325X 的基线与候选均待验证。S2/S4 对照稳定参考核验有序 K512、同分及 `-1` padding。S3/S6 对照 FP32 参考核验逆 RoPE 后的 BF16 输出（最大绝对误差 ≤0.02），覆盖滑窗绕回。历史 S8 仅 split 模式允许输出复用 Q，AFDE wrapper 要求独立输出。S5/S7/S8 核验投影值、FP8 scale 和下游布局，并覆盖 M1、长 Prefill 与尾块 padding。[S4 长形状数值对照](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/long-indexer.json) · [CSA 边界用例](../operators/sparse-attention/evidence/full-prefix-s8/bench_prefill_csa.py#L269-L285) · [S5 权重数值对照](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/validation/checkpoint-op.json) · [S7 数值用例](../operators/input-projection/evidence/bench_decode_qkv.py#L97-L121) · [S8 布局和容差](../operators/output-projection/evidence/prefill/bench_prefill_woa.py#L117-L165)

**GSM8K** 使用全量 1,319 题，3-shot、温度 0、C1、最多生成 256 token。两侧固定模型、数据、evaluator、prompt 和停止规则。MI308X 上，S4 的短题全部走原路径，须另验上表的长形状。S5 的抽样 trace 在每个 M1 step 命中 40 层。实施后应在 MI308X 复核原分派与 grid，并复跑配对服务和 GSM8K。[验证规范](../REPORT_STANDARD.md#gsm8k-validation) · [S4 全题分派](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/gsm8k-target-layers.json) · [S5 分派记录](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/validation/gsm8k-dispatch.json)

| 平台与版本 | Strict exact match | Flexible exact match | 证据 |
|---|---:|---:|---|
| MI308X 官方 parent | 1,220/1,319（92.49%） | 1,220/1,319（92.49%） | [协议](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm8k-protocol.json)，下两行均含配对基线 |
| MI308X parent + S4 | 1,224/1,319（92.80%） | 1,225/1,319（92.87%） | [汇总](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm.json) · [逐题](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm8k-per-question.csv.gz) · [PTL](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm-ptl.jsonl.gz) |
| MI308X parent + S5 | 1,220/1,319（92.49%） | 1,220/1,319（92.49%） | [汇总](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/gsm.json) · [逐题](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/gsm8k-per-question.csv.gz) · [PTL](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/gsm-ptl.jsonl.gz) |
| MI308X 历史累计 S8 | 1,218/1,319（92.34%） | 1,217/1,319（92.27%） | [阶段成绩与审核记录](../evidence/gsm8k/stage-accuracy.json) |
| MI325X 基线 / 候选 | 待测 / 待测 | 待测 / 待测 | 待目标卡采集 |
