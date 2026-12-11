# DeepSeek-V4.1-Flash Attention S2–S8 · MI325X 304 CU 适配评估

**PTL 与测量状态**　截至 2026-12-11，文中实测来自 MI308X 80 CU，PTL 均为 `Enabled / VECTOR,F8`。MI325X 304 CU 的 PTL、单算子、TTFT、TPOT、ETE、吞吐和 GSM8K 均待实测。目标卡的默认分派、grid 和 workspace 按下列固定版本的源码推导。

Tianxing Wu 实现了 Decode Wave-Ballot Top-k 和双源 HIP CSA。TianHao65/ATOM 接入了这些 kernel，并实现和评估了 TP4 行分片及投影路径。本文覆盖 TP4 C1 的 S2–S8。[S2 原始 kernel](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L893-L958) · [S3 原始 kernel](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L237-L325) · [S4 官方 PR #4384](https://github.com/ROCm/ATOM/pull/4384) · [S5 官方 PR #4385](https://github.com/ROCm/ATOM/pull/4385) · [报告首页](../README.md)

S6 在 HIP CTA 内检查连续 KV 槽位，S7 在 mHC 归约时写出 FP8，S8 为 AITER 分组 BMM 选择长输入 tile。[S6 连续窗口实现](../operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L107-L143) · [S7 FP8 reducer](../operators/input-projection/evidence/qkv_quant_reducer.py) · [S8 分组 BMM 原始实现](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gemm/batched/batched_gemm_bf16.py#L274-L305)

## What

**TTFT 优先移植 S4 Prefill Indexer，TPOT 优先移植 S5 Decode 输出投影。** 两者在 MI308X 上有独立启服的正向结果，但官方 PR 都显式检查 80 CU。原样搬到 MI325X，即使打开开关，S4 仍在每卡计算全部 query 行，S5 仍走 BF16 分组矩阵乘和独立量化。先确认 304 CU 实际命中，再为目标形状选参数。[S4 设备与并行条件](https://github.com/ROCm/ATOM/blob/9f73faba9e1b80a2d097b27f747ea4f984f60b6e/atom/models/deepseek_v41/attention.py#L128-L160) · [S5 设备判断与 launch](https://github.com/ROCm/ATOM/blob/5ce882694d5ea5ea29660c0657ae8fc3d8fb2f04/atom/model_ops/deepseek_v41/woa_m1.py#L11-L65)

拿到目标卡时也要检查 **S6 的 128 行 Prefill**。S8 的 HIP selector 在这一档会从 80 CU 的单段变为 304 CU 的 7 分片，多出一次合并和 28.11 MiB 临时空间。这档适合先检查移植回退。MI308X 四卡 trace 中，19 次 128 行调用每卡合计约 1.72 ms，两个大 chunk 占约 83 ms，可分别核对。[S6 selector](../operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L481-L515) · [MI308X 原始四卡 trace](https://github.com/TianHao65/ATOM/tree/ddb44305e1674667d6b3d30d577c6f0264365a5f/perfetto/tp4-serving-comparison)

| 阶段与功能 | 304 CU 上首先核对 | 如何改、第一组对照 |
|---|---|---|
| [S4 · Prefill Indexer 行分片](#s4) | 官方 PR 默认回退。历史 S8 已有 TP4 分片 | 单独允许目标卡使用原行分片。先比全量行与四等分，再只为每卡 512 行对测自动 `SplitKV=4` 和固定 2 |
| [S5 · Decode 输出投影和 FP8 量化](#s5) | 官方 PR 默认回退。历史 S8 helper 已能传 tile | 先跑原两分片，整链与 `torch.bmm + per-token quant` 比，再调 GEMV tile 和分片数 |
| [S6 · Prefill CSA 连续滑窗寻址](#s6) | 历史 S8 下，128 行预测走 split + combine | 同一库、同一页布局对测自动 7 和固定 1，检查 19 次调用合计时延与 scratch |
| [S8 · Prefill BF16 分组输出投影](#s8) | 历史 S8 按 `gfx942 + M` 查配置，会沿用 80 CU tile | 优先测 M=2,048 的 256 与 512 个工作组，再单独测 M=8,192 |
| [S2 · Decode 稳定 K512 选择](#s2) | 单行三档宽度的默认 `parts` 仍为 1 / 1 / 8 | 对 102,400 列传 `parts=2/4/8`，计入 scratch 清零和合并 |
| [S3 · Decode CSA 和逆 RoPE](#s3) | 满长 SWA / CSA+SWA 的默认 `splits` 仍为 8 / 20 | 分两种形状计时，再按 40 层加权比较 split-stage + combine |
| [S7 · Decode Q/KV 输入量化](#s7) | 历史 mHC 配置按架构和 M 选，M=1 的 reducer 只有一个工作组 | 先确认模型命中该 reducer，再调 `reduce_warps`。计时包括后续 `wqkv_a` |

**参数从哪里改。** S2 的 `parts` 和 S3/S6 的 `splits` 是已有 HIP launch 实参。S4 从 AITER Python 接口传 scorer 参数。S5、S7、S8 的 tile 或 warp 数会选择新的 Triton JIT 特化，需先预热再 capture。S6 的 `CSA_PREFILL_WAVE_SLICES` 是构建宏，更改它需要重编 HIP 库。

**预计改动量**按已有接入点估算修改或新增的生产代码行。一处设备判断供多个算子复用。历史 S8 和官方 PR 是两种起点，按实际采用的一列预算。

| 改动位置 | 已装好 S2–S8 的实验栈 | 从对应官方 PR 起步 |
|---|---|---|
| 设备选择与配置 | 约 5–8 行，将已确认的产品型号、可见 CU 和形状加入配置选择。各 rank 在 graph capture 前完成 | S4、S5 共用同一判定，保留各自的环境开关和原有 80 CU 分支 |
| S4 `attention.py`、`paged_scoring.py`、`indexer/score.py` | 约 15–30 行，在符合条件的 FP8 band 调用处传 scorer 参数 | 已有分片和 gather。设备信息就绪后约 3–8 行增加 304 CU 入口。显式调 `ChunkK/SplitKV/WavePerEU` 再约 10–25 行传参 |
| S5 `attention.py`、`woa_m1.py` | 约 4–8 行，已有参数化的 `woa_m1` 可直接选配置 | 设备信息就绪后约 3–8 行启用原两分片。扫 4/8 分片另约 12–25 行同步修改 producer、combine、partial 和 grid |
| S2 `ballot_topk.py`、S3/S6 `hip_sparse_attention.py` | S2 约 5–10 行覆盖 `parts`。S3/S6 共用一个 split 选择点，合计约 8–16 行 | 这些估算以已有 HIP kernel 和适配器为前提。采用 AFDE 的 AITER CSA 接口时，split 选择点位于 AITER 的 Python wrapper |
| S7 `mhc_pre_delayed.py`、S8 `attention.py::_project_out` | S7 reducer 约 3–8 行。S8 两个 M 的 tile 表约 10–20 行 | 先确定所用分支确实调用相应实现，再估接入量。S8 可复用 AITER 已有的 BF16 grouped BMM API |

若为历史 S8 实验栈接入表中全部七项首轮配置，合计约 **50–100 行**。共用设备判断和 S3/S6 的 split 选择各计一次。范围不含 benchmark、测试、首次接入缺失的 kernel 或重写 HIP 线程布局。下文给出各行预算对应的调用点和不变量。

## Data

| 项目 | 固定口径 |
|---|---|
| 模型和服务 | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`。TP4、C1、DSpark off、BF16 KV、FP8 Indexer cache、M1 Decode graph |
| 请求与页布局 | 每个请求 100,000 入 / 1,500 出，实际复用 89,984 个输入 token。100K/24 profile 的两个大 Prefill chunk 为 8,192 行（上下文 98,048）和 1,952 个有效行补齐至 2,048 行（上下文 100,000）。有效模型页长 128 token |
| 历史 S8 实验栈 | ROCm 7.2.4、PyTorch 2.10.0、镜像 `cfd987217fc4`、ATOM `5f6bdb75` 加 S8 overlays、AITER `ad0d5e20`。另加载 S2 `7f36447a`、S3 `3dcbc414` 和 S6 连续 SWA 库 |
| 官方 PR 的独立实验 | 官方 parent `9a59c3c0`，AITER `e62e1a7e`、镜像 `28c39fc68580`。S4 的 MI308X 服务实测在 `5650ff55`，S5 在 `fdec29b7`。截至核对日，#4384、#4385 均在评审。两者在上述实测提交后的变更为测试或版权注释 |
| 目标硬件 | MI325X，CDNA 3、gfx942、304 CU（8 XCD × 38 CU）、wave64、256 GB HBM3E。每个 TP rank 使用一张完整 GPU。MI300X 同为 gfx942、304 CU |

[历史 S8 测试配置](attention-projections-tp4-100k.md#data) · [官方双臂工作负载与运行协议](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/protocol/serving.json) · [AMD MI325X 规格](https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html) · [ROCm 架构表](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html)

**四卡识别。** 将每个 rank 绑定的 device、PCI BDF、产品名、`gcnArchName`、`multi_processor_count` 和只读 PTL state/formats 记入同一份记录。固定版本 AITER 的 `get_device_name()` 将多个 gfx942 产品统一返回 `MI300`，不能单凭这个字符串识别 MI325X。绑定后可用 `amd-smi static --gpu all --asic --bus --limit --json` 记录产品名、BDF、PTL state 和 formats，再与各进程读取的产品名、可见 CU 对应。读不到的字段记为 `unavailable`，仅在四张卡均可确认 `Enabled / VECTOR,F8`、利用率与显存处于空闲水平且无其他使用者时启动计时。新配置按产品和实际 CU 单列，80 CU 保留已验证的参数和默认入口。涉及 S4 集合通信时，四个 rank 必须做出相同的启用决定，避免只有部分 rank 进入 all-gather。[AITER 设备名映射](https://github.com/ROCm/aiter/blob/e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0/aiter/jit/utils/chip_info.py#L691-L716) · [ATOM TP 分片开关与约束](https://github.com/ROCm/ATOM/pull/4384)

### Indexer

<a id="s4"></a>

#### S4 · Prefill FP8 打分、K512 选择与 TP4 行分片

ratio-2 的第 2、8、14 层各调用两次。每个 rank 持有完整 FP8 K cache，本地算连续四分之一的 query 行（32 heads × 128），随后 all-gather **int32 的 K512 ID**。官方 PR 的 `Indexer._prefill_tp_rank()` 先筛设备和并行配置。`score_topk_paged` 再按物理行宽分派。保留普通 TP4、单请求、非 tentative Prefill、无候选块约束等条件，以及对 KV consumer 的回退。官方开关是 `ATOM_DSV41_PREFILL_INDEXER_TP=1`。[设备和并行条件](https://github.com/ROCm/ATOM/blob/9f73faba9e1b80a2d097b27f747ea4f984f60b6e/atom/models/deepseek_v41/attention.py#L128-L160) · [Prefill step 门控](https://github.com/ROCm/ATOM/blob/9f73faba9e1b80a2d097b27f747ea4f984f60b6e/atom/models/deepseek_v41/attention.py#L250-L265) · [物理尺寸和 RowSplit](https://github.com/ROCm/ATOM/blob/9f73faba9e1b80a2d097b27f747ea4f984f60b6e/atom/model_ops/deepseek_v41/paged_scoring.py#L175-L235)

在 304 CU 上做以下三组，才能分别量出消除重复打分的收益和调 `SplitKV` 的收益。下表是**普通 gfx942 调度、一个完整 band、`ChunkK=256`、`WavePerEU=2` 时的预测**。表格中的两项分别对应 8,192 和 2,048 行桶。

| 304 CU 实验组 | 每卡实际评分行数 | scorer 的 `grid.x` | selector 的行数 | 收集 Indexer ID |
|---|---:|---:|---:|---|
| A · 官方 PR 原样，304 CU 走原路径 | 8,192 / 2,048 | 16,384 / 4,096 | 8,192 / 2,048 | 0 次 |
| B · 仅启用目标设备，scorer 取 auto | 2,048 / 512 | 4,096 / 2,048 | 2,048 / 512 | 每层每 chunk 1 次 |
| C · 在 B 上仅将 512 行的 `SplitKV` 改为 2 | 2,048 / 512 | 4,096 / 1,024 | 2,048 / 512 | 与 B 相同 |

一次 profile 中 B/C 各 rank 应有 **6 次**目标 ID gather。128-token 页在 ratio-2 下每页有 64 个压缩行，物理宽度为 `ceil(context/128)×64`，即 **49,024 / 50,048**。尾块最后一个有效 query 最多看见 50,000 个键。rank 3 的 512 行中有 416 行有效、96 行 padding。旧单算子的 16-token 页产生 50,000 列，复现服务时使用 50,048。B/C 完整 rank-local FP32 logits 平面是 **383.00 / 97.75 MiB**。本地 ID 为 **4 / 1 MiB**，收集后的形状分别占 **16 / 4 MiB**。实际 workspace 较小时以各 band 的真实行数重算。[128-token 页的长形状校验](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/long-indexer.json) · [80 CU 的实际 grid 和 gather](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/perfetto/after-indexer.json.gz)

在普通调度下，设 `L` 为 band 行数、`c=ceil(width/ChunkK)`、`b=max(1,ceil(WavePerEU×CU/L))`，自动 `SplitKV=min(c,2b,max(b,ceil(c/32)))`，scorer 的 `grid.x=L×SplitKV`。80 CU 的 512 行尾块自动取 2，304 CU 取 4。2,048 行本地大块两者均取 2。图捕获前核对 AITER 实际取得的 CU 数、scorer 实现与 workspace 分带。`get_num_sms()` 可能读取现有进程的 `CU_NUM`，应随配置记录。首次实验保持 cache、stable K512 和 gather 不变，随后才分别扫 `ChunkK=128/256/512` 和 `WavePerEU=1/2`。将可选参数只传到目标 FP8 band 的 `_score_paged` 调用，复用 `RowSplit` 的行划分。按四卡最慢 rank 的 **scorer + 选择 + gather** 选值。[AITER 接口与 selector](https://github.com/ROCm/aiter/blob/e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0/aiter/ops/triton/attention/pa_mqa_logits.py#L659-L676) · [SplitKV 与 grid](https://github.com/ROCm/aiter/blob/e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0/aiter/ops/triton/attention/pa_mqa_logits.py#L733-L802) · [CU 来源](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/utils/device_info.py#L35-L64) · [单卡扫参与 TP4 计时脚本](../operators/indexer-topk/evidence/prefill-row-partition/bench_prefill_indexer.py#L110-L207)

源码中的接入点是 `_score_paged` 调用 `_fp8_paged_mqa_logits` 的位置。下面仅示意 B/C 实验的参数差异，`mi325_tp4_partition` 表示已经在所有 rank 一致启用的 MI325X 分片路径。默认组沿用 AITER 的选择。

```python
opts = {}
if mi325_tp4_partition and (count, rows.width) == (512, 50048) and trial_split == 2:
    opts["SplitKV"] = 2
_fp8_paged_mqa_logits(..., KVBlockSize=cache.rows_per_block, Preshuffle=True, **opts)
```

官方 PR 对照的两份 MI308X trace 中均出现 `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle`。在目标卡要同时核对 schedule、grid 和后续 gather，单看符号无法识别分片。K512 的入口虽名为 `top_k_per_row_decode`，Prefill 也调用它。历史 `ad0d5e20` 在 80 CU 选用 11 bits/pass 的 HIP radix。若 304 CU 进入同一 HIP 分支则为 12 bits/pass。按实际 kernel 记录选择开销。[ATOM 实参](https://github.com/ROCm/ATOM/blob/9f73faba9e1b80a2d097b27f747ea4f984f60b6e/atom/model_ops/indexer/score.py#L223-L250) · [Gluon kernel 选择](https://github.com/ROCm/aiter/blob/e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0/aiter/ops/triton/attention/pa_mqa_logits.py#L430-L455) · [普通 grid 与实际启动](https://github.com/ROCm/aiter/blob/e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0/aiter/ops/triton/attention/pa_mqa_logits.py#L794-L824) · [HIP radix 位宽](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/csrc/kernels/topk_per_row_kernels.cu#L5364-L5373)

<a id="s2"></a>

#### S2 · Decode Wave-Ballot Top-k

每个 M1 step 有 8 次 stable K512 选择，物理宽 16,384 / 51,200 / 102,400 分别调用 4 / 3 / 1 次。历史 ATOM adapter 接受 gfx942，在两种 CU 数下三个宽度的自动 `parts` 都是 **1 / 1 / 8**。历史 selector 在 75,000 列以下选单组。单组最大宽度 100,352，最长行必须分片。首轮只改最长一行的 `parts`。2 是可显式传给 launcher 的候选，自动策略从 4 片起选。[ATOM launcher](https://github.com/TianHao65/ATOM/blob/e26da2ae6e2b7a85bd8cde2a9f67f8238a3f276f/atom/model_ops/deepseek_v41/ballot_topk.py#L35-L94) · [HIP selector 和已编译特化](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L961-L1037)

| 102,400 列，512 线程/组 | 每片列数 | `Vec` | workspace / 单行 |
|---|---:|---:|---:|
| `parts=2` | 51,200 | 25 | 66,048 B |
| `parts=4` | 25,600 | 16 | 131,584 B |
| `parts=8` | 12,800 | 8 | 262,656 B |

在 `topk_ballot_parts` 之后选择设备专属值，同一 `parts` 同时传给 workspace 查询和 split launch。历史 adapter 用 `torch.zeros` 准备 split scratch，会把清零录入 graph。比较整步 8 次选择时计入清零和最后一个工作组在同一 launch 内做的合并。并行 graph 使用独立 scratch。当前 HIP selector 首次调用时缓存 CU 数。对照组走目标版本 ATOM 的实际 stable Top-k 入口，保留 kernel 名、有效长度与物理宽度。[workspace 与 launch](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L1012-L1067) · [Decode 算子报告](../operators/indexer-topk/indexer-topk-tp4.md#decode-ballot)

### 压缩稀疏 Attention

<a id="s3"></a>

#### S3 · Decode 双源 HIP CSA 与逆 RoPE

`T=1, H=16, D=512, RoPE=64`。每步 2 层 SWA128、18 层 ratio-2 CSA+SWA、20 层 ratio-1 CSA+SWA。满长时自动 split 都是 **8（SWA）/ 20（CSA640）**。`s>1` 的第一段 grid 为 `(1,1,s)`、256 线程。后续 combine 为 `(1,1,32)`、64 线程，写出逆 RoPE 后的 BF16 结果。`s=1` 时只有一个 256 线程工作组。[HIP 分片与 combine](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L406-L514) · [MI308X 分片扫描](../operators/sparse-attention/csa-hip-tp4.md#decode-split-count-sweep)

首轮 SWA 比 `1/4/8`，CSA+SWA 比 `8/10/16/20`。切分点按 16 个键对齐。640 个键用 16 片时，每片最多 48 键，14 个工作组有有效 KV。20、24、32 片都只有 20 个工作组读有效 KV。24/32 还会增加 partial 并进入通用 combine。用 `2×SWA + 18×ratio2 + 20×ratio1` 的完整 split-stage 和 combine 总时延排序。[分片边界](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L295-L325)

<a id="s6"></a>

#### S6 · Prefill 连续滑窗 KV 寻址

每个大 chunk 先跑 2 次 SWA 和 18 次 CSA。此外还有 19 次 128 行 bounded replay 和 1 次单行调用。对 `H=16,T=128` 的满长度 CSA+SWA，按索引容量计算的 selector 从 `floor(3×80/128)=1` 变为 `floor(3×304/128)=7`。在 304 CU 的两组实验中固定同一批 Q、CSR 索引、模型页和库构建，两组都用最终的 `s` 计算 workspace 和 launch。[S8 HIP selector 与分派](../operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L481-L595)

| 128 行，每次、每 rank | 第一段 / combine 工作组 | split scratch | BF16 输出 |
|---|---:|---:|---|
| auto `s=7` | 896 / 4,096，通用 combine | 29,474,816 B（28.11 MiB） | S8 实验 adapter 可写回 Q。AFDE AITER wrapper 需独立 2 MiB |
| 强制 `s=1` | 128 / 0 | 0 B | 两种接口均需独立 2 MiB |

历史 S8 的专用 Prefill 库要求 `!decode && T>=128 && H==16`。当 `s=1`，kernel 逐行检查 extend 的 64–128 个 slot 是否连续、首项非负、末项地址不溢出。绕回或含无效 slot 的行走原 CSR 访问。[Prefill 专用库选择](../operators/sparse-attention/evidence/prefill-csa-study/serving/atom-prefill-adapter.patch#L19-L30)

S8 的 8,192 和 2,048 行在 304 CU 上仍为 unsplit。若使用 AFDE 的 AITER wrapper，所有 split 均要求输出与 Q/KV 分离，并在 wrapper 内选 split。原样调用该接口没有公开的 `splits` 参数，可在 Python wrapper 的自动选择后、workspace 查询前加 304 CU 形状覆盖。历史 S8 在 split 模式允许 Q/O 共用，重复计时须恢复输入 Q。[连续 slot 检查](../operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L107-L143) · [S8 的 Q/O 和 workspace](../operators/sparse-attention/evidence/atom-adapter.patch#L148-L185) · [AFDE AITER 输出约束](https://github.com/TianHao65/aiter/blob/e91b7ada79204da24d50079cca7f8156d14d02af/aiter/ops/sparse_attn_v4_gfx942.py#L130-L156)

复现时使用 128-token page、每页 320 个物理 BF16 行与相同 owner 偏移。历史 S6 库按 `--offload-arch=gfx942` 和 `-DCSA_PREFILL_WAVE_SLICES=1` 构建，后者源码默认 0。记录实际加载库的 SHA，比较 19 次 128 行的累计 GPU 时间及两个完整 chunk 的总时间。[构建开关](../operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L33-L43) · [已测库摘要](../operators/sparse-attention/evidence/prefill-csa-study/serving/prefill-csa-runtime.json#L65-L76) · [128-token 页 fixture](../operators/sparse-attention/evidence/full-prefix-s8/bench_prefill_csa.py#L337-L348)

### Attention 投影

<a id="s5"></a>

#### S5 · Decode 分组 GEMV 与 per-token FP8 量化

每 rank `G=2, M=1, N=1024, K=4096`。历史 S8 在 CSA 已融合逆 RoPE 后调用带 `block_n / block_k / num_warps` 的 `woa_m1`。官方 #4385 则接在 ATOM 自带的逆 RoPE 后，可独立使用。开关为 `ATOM_DSV41_DECODE_WOA_FP8=1`，只在普通单 token Decode、BF16 `wo_a` 和下游 per-token FP8 `wo_b` 等条件满足时命中。MI325X 原样运行该 PR 时仍落到 `torch.bmm` 和下游量化。[实验 helper](../operators/output-projection/evidence/dsv41_woa.py#L11-L68) · [官方 PR 的调用位置](https://github.com/ROCm/ATOM/blob/5ce882694d5ea5ea29660c0657ae8fc3d8fb2f04/atom/models/deepseek_v41/attention.py#L468-L508)

| `block_n / block_k / producer warps` | GEMV 工作组 | K 分片 | FP32 partial/rank |
|---|---:|---:|---:|
| 4 / 2,048 / 4，原配置 | 1,024 | 2 | 16 KiB |
| 8 / 2,048 / 4 | 512 | 2 | 16 KiB |
| 8 / 1,024 / 4 | 1,024 | 4 | 32 KiB |
| 8 / 512 / 4 | 2,048 | 8 | 64 KiB |

官方 PR 的 `_woa_m1_gemv` 以 `K//2` 寻址，`_woa_m1_combine` 只读两个 partial，`woa_m1_fp8` 分配 `(2,2048)`、launch `(256,2,2)`。第一轮在保留其他启用条件的前提下增加 MI325X 设备判断，沿用 `_woa_m1_gemv` 与 `_woa_m1_combine` 两个 launch。启用原两分片的 304 CU 候选应在每次 M1 replay 的 40 层各命中这两个 kernel，两个 Prefill chunk 都回退。第二轮如需改变分片数，将 `splits=K//block_k` 同步传给 producer 的 K 起点、combine 的读取范围、`(splits,2048)` 的分配及 `(N//block_n,2,splits)` 的 grid。无尾部 mask 的 tile 必须整除 N/K。combine 保持单个工作组、8 waves，先舍入 BF16，再为两个输出组的 2,048 个值计算一个 FP32 scale。[固定常量和输出类型](https://github.com/ROCm/ATOM/blob/5ce882694d5ea5ea29660c0657ae8fc3d8fb2f04/atom/model_ops/deepseek_v41/woa_m1.py#L21-L65)

轮换 40 层真实权重（每层每 rank 16 MiB，40 层共 640 MiB），分别记录 GEMV、combine 和整个 `wo_a + FP8`。测试脚本应把原值和全部入围 tile 都送入整链对比，避免只按 GEMV 排名前二就淘汰更快的组合。[真实权重测试](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/validation/checkpoint-op.json) · [历史参数筛选](../operators/output-projection/evidence/bench_woa.py#L236-L249)

<a id="s7"></a>

#### S7 · Decode mHC/RMSNorm 与 Q/KV 输入量化

`M=1, H=5120`，下游 A8W8 `wqkv_a` 的 `K=5120, N=1792`。历史 S8 的 producer 用 `TILE_K=32, NUM_KSPLIT=160`，输出 `[1,160,32]` FP32 partial（20 KiB）。reducer 只有 1 个工作组。同一份 AITER gfx942 配置按 M 选取。更多 CU 不会自动为这两个阶段重新选参。[AITER 配置选择](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/utils/mhc_config_utils.py#L181-L202) · [M≤16 的配置](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/configs/gfx942/triton/mhc/mhc_fused_post_pre_delayed_rmsnorm/DEFAULT.json#L1-L10)

先确认服务里实际执行的是该 Triton reducer。固定 producer，给历史 ATOM helper 的 `options` 传 `reduce_warps=1/2/4/8`，比较向量与分段实现。保留给 Indexer/compressor 的 BF16 输出，以及给 `wqkv_a` 的 FP8 和 scale。按 **producer + reducer + 投影** 计时。若 producer 仍占主要时间，可再加约 15–30 行目标配置，试 `(TILE_K, NUM_KSPLIT)=(32,80)`（80 个组、10 KiB partial）。保持 `H % (TILE_K×NUM_KSPLIT)==0` 和 `H % BLOCK_C==0`（当前 `BLOCK_C=1024`）。在 `TILE_K=32` 时，304 个 split 不满足 5,120 维的整除条件。目标变体传独立配置，保留共享 gfx942 默认表。[ATOM 调用与 S8 实际 warp 参数](../operators/input-projection/evidence/atom-decode-dispatch.patch#L146-L158) · [两段 grid 与 partial](../operators/input-projection/evidence/qkv_quant_mhc.py#L119-L169)

<a id="s8"></a>

#### S8 · Prefill BF16 分组输出投影

每 rank `G=2, N=1024, K=4096`，目标 `M=2048/8192`。历史 overlay 以 `gfx942` 和 M 取配置，304 CU 会继承 `128×128×64` tile。按设备和 M 分别选配置，同时保留连续 BF16 输入/权重条件、`[G,M,K]` 输入视图和转置输出视图。[历史 S8 tile 表与调用](../operators/output-projection/evidence/prefill/atom-prefill-dispatch.patch#L19-L49)

| M | 当前 `128×128×64` | 候选 `64×128×64` 或 `128×64×64` | 工作组数 / 304 CU |
|---|---:|---:|---:|
| 2,048，1,952 live | 256 个工作组 | 各 512 个 | 0.84 → 1.68 |
| 8,192 | 1,024 个工作组 | 各 2,048 个 | 3.37 → 6.74 |

工作组数为 `G×ceil(M/BM)×ceil(N/BN)`，实际驻留还取决于 VGPR、LDS 和 wave 数。首轮保持 `NUM_KSPLIT=1, num_warps=4, num_stages=2, waves_per_eu=2`，每次只动 M 或 N tile。2,048 行的 `GROUP_SIZE_M / matrix_instr_nonkdim` 原值是 4 / 16，8,192 行是 8 / 32。对测原生 `torch.bmm`、AITER (`backend="triton", config=None`)、沿用的 S8 tile 和两个候选 tile，均计入下游 FP8 量化。若与官方 #4313 的 K-major 权重布局比较，应计入权重复制。该 PR 的默认门控也是 80 CU，默认命中 4,096 和 8,192 行。显式设置行数阈值也仍受 80 CU 判断约束。[#4313 固定版本的门控](https://github.com/ROCm/ATOM/blob/3d2ce825f65df12d65815b07d942a1d9f7d1f0a5/atom/models/deepseek_v41/attention.py#L462-L477) · [单算子候选](../operators/output-projection/evidence/prefill/bench_prefill_woa.py#L14-L53)

若要试 split-K=2，AITER 的 `config` 需同时传 `NUM_KSPLIT=2` 和 `SPLITK_BLOCK_SIZE=2048`，外层 `splitK=None`。两种 M 将分别增加 32 / 128 MiB FP32 partial 和一次归约，单独作为下一轮测试。[AITER grouped BMM 与 partial 分配](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gemm/batched/batched_gemm_bf16.py#L274-L342)

## Benchmarking and Profiling

**MI308X 实测参照。** 12 月 10 日的两项官方 PR 均单独与官方 parent 对比，各做两次独立启服，每次两侧各 8 条请求。算子时间来自另抓的 100K/24 rank 0 trace。下面的数字用于确定移植优先级。

| MI308X 上独立启用的改动 | 对应算子 GPU 时间 | 两轮整模结果 |
|---|---|---|
| S4 Prefill Indexer，两个 chunk 共 6 条链 | 60.84 → **16.70 ms**，含候选的 ID gather | P50 TTFT **−7.61% / −7.28%**，16 对请求均更快出首 token。P50 ETE 为 −4.63% / +1.98% |
| S5 Decode `wo_a` 加量化，40 层每步 | 657.56 → **461.69 µs/步** | P50 TPOT **−4.17% / −1.12%**，P50 ETE **−3.98% / −1.09%** |

[S4 请求、复测和原始 Perfetto](https://github.com/ROCm/ATOM/pull/4384) · [S4 四卡计时](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/perfetto/operator-comparison.json) · [S5 请求、复测和原始 Perfetto](https://github.com/ROCm/ATOM/pull/4385) · [S5 四卡计时](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/perfetto/operator-comparison.json)

**MI325X 实验顺序。**

1. **记录原分派。** 固定 checkpoint、软件 revision、GPU 拓扑、权重布局和缓存参数，保存四卡 PTL 只读记录和设备身份。每个 PR 单独建对照，先确认开关关闭在目标卡上实际运行的 kernel。
2. **确认路径，再选参数。** S4 看每层的行数和 gather 次数，S5 看 M1 是否出现两段专用 kernel，S6 看 128 行是否出现 combine。按前述表格仅改一项参数，预热 JIT 和 graph 后交替测量。保存实际 grid/block、寄存器、LDS、spill、scratch 及逐轮 GPU-event 耗时。S3/S6 的旧脚本含 80 CU 或 `s=1` 断言，目标版本应从设备读取 CU 并按实验组核对 split。S4 的历史 `--tune` 是单卡入口，TP4 测试必须执行 ID gather。[S3 原脚本](../operators/sparse-attention/evidence/decode-split-sweep/bench_split.py#L239-L242) · [S6 原脚本](../operators/sparse-attention/evidence/prefill-csa-study/bench_prefill_csa.py#L224-L241) · [S4 TP4 计时代码](../operators/indexer-topk/evidence/prefill-row-partition/bench_prefill_indexer.py#L171-L207)
3. **用同一组四卡验证服务。** 每侧做 90K 前缀预填和一次目标形状预热，再在 profiler 关闭时跑相同种子的 8 条 100K/1.5K 请求，逐条核对 89,984 cached。至少用一次独立重启复测入围配置，报告 P50 TTFT、TPOT、ETE 和 12,000 个输出 token 除以整段计时窗口所得的吞吐。另抓相同输入的 100K/24 四 rank trace，按实际共同覆盖的 M1 replay 数归因。单次启动的 ETE 变化若被重启波动覆盖，仅报告能复现的算子或阶段收益。

| 平台与对照 | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s |
|---|---:|---:|---:|---:|
| MI308X 历史累计 S8，12 月 4 日参考 | 435.54 | 6.223 | 9.763 | 153.56 |
| MI325X 304 CU，选定软件栈的原分派 | 待测 | 待测 | 待测 | 待测 |
| 同一 MI325X 栈，目标路径启用、默认参数 | 待测 | 待测 | 待测 | 待测 |
| 同一 MI325X 栈，目标路径启用、调参后 | 待测 | 待测 | 待测 | 待测 |

[历史累计 S8 的请求、环境与测量](attention-projections-tp4-100k.md#benchmarking-and-profiling)

## Validation

| 阶段 | 304 CU 目标形状上的数值与分派验收 |
|---|---|
| S2 / S4 | 与稳定参考逐项比对有序 int32 ID。覆盖有效长度 0/511/512/513、跨分片同分、最后有效列和 `-1` padding。S2 做多次 graph replay。S4 校验各 rank 的连续 slot、gather 后的原行序和最后 96 行。两个真实形状每卡分别比对 4,194,304 和 1,048,576 个 ID。[逐 rank 数值用例](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/check_indexer.py) |
| S3 / S6 | 用独立 FP32 参考核对 sink、softmax 和逆 RoPE 后的 BF16 输出，沿用既有最大绝对误差 0.02。覆盖窗口绕回、重复或无效 slot、空行、短行和 padding。不同 split 会改变归约顺序，另报逐位差异。验证所用接口的 Q/O 别名约束，并做 eager 和 graph replay。[Decode 参考与边界](../operators/sparse-attention/evidence/decode-split-sweep/bench_split.py#L92-L151) · [Prefill 用例](../operators/sparse-attention/evidence/full-prefix-s8/bench_prefill_csa.py#L269-L285) |
| S5 | 对照 `torch.bmm + AITER per-token quant`，同时检查 FP32 scale、FP8 字节与反量化值、`wo_b` 收到的布局。历史阈值为相对 RMSE ≤ `5e-3`、相对 scale 误差 ≤ `2e-5`。覆盖全零行（候选 FP8 零、scale 0）、40 层权重、Prefill 尾部单行回退。[数值定义](../operators/output-projection/evidence/bench_woa.py#L96-L132) |
| S7 | 在 40 层权重和全零行上核对 residual、BF16、FP8 字节、FP32 scale、`wqkv_a` 输出及 pre/post/comb gate。沿用 gate 最大绝对误差 `1e-6`。S7 的全零量化约定为 scale 0、原始 FP8 字节 `0xff`。[验证用例](../operators/input-projection/evidence/bench_decode_qkv.py#L97-L121) |
| S8 | 检查 `[M,2,1024]` 输出 stride `(2048,1024,1)`。在 M=2,048 时额外检查末尾 96 个 padding 行为零。有效行沿用 BF16 相对 RMSE ≤ `1e-3`、反量化 FP8 相对 RMSE ≤ `5e-3`、scale 相对误差 ≤ `8e-3`。同时核对 128 行和 Prefill 尾部单行回退。[数值与布局检查](../operators/output-projection/evidence/prefill/bench_prefill_woa.py#L117-L165) |

**GSM8K。** 每个目标平台上用相同模型、tokenizer、数据集、evaluator、prompt、停止规则与服务配置，配对跑全量 1,319 题、3-shot、温度 0、C1、最多 256 个生成 token。每组附 strict/flexible 的正确数、逐题记录、PTL 收据和实际 dispatch。MI308X 官方基线见下表。S4 的 1,319 个短题均走普通 Prefill，最长 922 token，需用上述长形状验收。S5 在单独捕获的 GSM8K 题上每卡每个 M1 step 均命中 40 层专用投影。S8 的两个大 Prefill 形状同样须单独做数值检查。[验证规范](../REPORT_STANDARD.md#gsm8k-validation) · [S4 全题长度和分派](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/gsm8k-target-layers.json) · [S5 分派收据](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/validation/gsm8k-dispatch.json)

| 平台与版本 | Strict exact match | Flexible exact match | 协议、逐题结果和 PTL |
|---|---:|---:|---|
| MI308X 历史累计 S8 | 1,218/1,319（92.34%） | 1,217/1,319（92.27%） | [阶段记录](../evidence/gsm8k/stage-accuracy.json) |
| MI308X 官方 parent | 1,220/1,319（92.49%） | 1,220/1,319（92.49%） | [固定协议](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm8k-protocol.json) |
| MI308X parent + S4 | 1,224/1,319（92.80%） | 1,225/1,319（92.87%） | [汇总](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm.json) · [逐题](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm8k-per-question.csv.gz) · [PTL](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm-ptl.jsonl.gz) |
| MI308X parent + S5 | 1,220/1,319（92.49%） | 1,220/1,319（92.49%） | [汇总](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/gsm.json) · [逐题](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/gsm8k-per-question.csv.gz) · [PTL](https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/gsm-ptl.jsonl.gz) |
| MI325X 304 CU，基线 / 候选 | 待测 / 待测 | 待测 / 待测 | 待目标卡采集 |

**MI308X 回归。** 实施目标卡配置后，在原 MI308X 上逐 rank 对照产品判断、kernel、grid/block、workspace、输出布局及 graph replay，再复跑 100K/1.5K 和配对 GSM8K。当前这份适配评估仅涉及报告，MI308X 的隔离回归也待实施后验证。若参数进入编译图，设备专属配置必须在预热和 capture 前确定，并纳入会复用该图的缓存键。[S4 编译缓存键](https://github.com/ROCm/ATOM/blob/9f73faba9e1b80a2d097b27f747ea4f984f60b6e/atom/config.py#L4186-L4194) · [S5 编译缓存键](https://github.com/ROCm/ATOM/blob/5ce882694d5ea5ea29660c0657ae8fc3d8fb2f04/atom/config.py#L4185-L4190)
