# DeepSeek-V4.1-Flash Attention S2–S8 · MI325X 304 CU 适配评估

**PTL 与测量状态**　MI308X 历史测试的 PTL 均为 `Enabled / VECTOR,F8`。MI325X 的 PTL、单算子时延、端到端性能和 GSM8K 均待实测。下文按固定版本的源码推导 304 CU 的默认分派、工作组数和显存需求。

Tianxing Wu 实现了 AITER 的 S2 HIP Ballot Top-k 和 S3 HIP 稀疏 Attention。[S2 原始 kernel](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L893-L955) · [S3 原始 kernel](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L237-L325)

TianHao65/ATOM 接入这两个算子，并基于 ROCm/ATOM、AITER 实现了 S4–S8 的行切分、寻址和投影优化。[S4 FP8 scorer](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/attention/pa_mqa_logits.py#L645-L661) · [S5 grouped GEMV](../operators/output-projection/evidence/dsv41_woa.py#L11-L68) · [S6 连续窗口](../operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L107-L143) · [S7 mHC reducer](../operators/input-projection/evidence/qkv_quant_reducer.py) · [S8 grouped BMM](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gemm/batched/batched_gemm_bf16.py#L274-L305) · [报告首页](../README.md)

## What

范围为 DeepSeek-V4.1-Flash-1017-FP4PTPC 的 **TP4、C1**，覆盖 S8 服务栈中 S2–S8 的七个 Attention 算子。按源码推导，首轮优先测三个 Prefill 形状。

1. **S6，128 行 CSA。** 每次请求执行 19 次。默认分片从 MI308X 的 1 变为 MI325X 的 7，会从可使用连续窗口寻址的单段路径切换到带归约的两段路径。先对测自动 7 和固定 1。
2. **S4，每 rank 512 行 Indexer。** 默认 `SplitKV` 从 2 变为 4，评分工作组从 1,024 增至 2,048。先对测自动 4 和固定 2，计时包括四卡 ID 收集。
3. **S8，2,048 行输出投影。** 现有 tile 启动 256 个工作组。先与两种各启动 512 个工作组的 tile 对测，计时包括下游 FP8 量化。

S2、S3 和 S7 的 M1 Decode 每次只处理一行。选参时分别计入 Top-k 合并、CSA 归约和下游 Q/KV 投影的开销。

| 阶段 | ATOM 接入点 | 可调整的参数 | 预计生产代码量 |
|---|---|---|---:|
| [S2 Decode Top-k](#s2) | `ballot_topk.py::try_ballot_topk` | 已有 HIP launch 参数 `parts`，按物理行宽选值 | 5–10 行 |
| [S3 Decode CSA 与逆 RoPE](#s3) | `hip_sparse_attention.py::hip_sparse_attention` | 已有 HIP launch 参数 `splits`，分 SWA、CSA+SWA 两种形状 | 6–12 行 |
| [S4 Prefill Indexer](#s4) | `attention.py` → `paged_scoring.py` → `indexer/score.py::_score_paged` | 将 AITER 已支持的 `ChunkK / SplitKV / WavePerEU` 传到目标 FP8 band | 15–30 行 |
| [S5 Decode 输出投影](#s5) | `attention.py::_project_out` → `woa_m1` | Triton JIT 参数 `block_n / block_k / num_warps` | 4–8 行 |
| [S6 Prefill 连续 SWA 地址](#s6) | `hip_sparse_attention` 的 Prefill 库分支 | 复用 S3 的 `splits` 选择位置，比较 128 行 auto 和 unsplit | 4–10 行 |
| [S7 Decode Q/KV 输入投影](#s7) | `mhc_pre_delayed.py::v41_mhc_pre_delayed` | 通过已有 `options` 传 reducer 的 `reduce_warps / vector` | 3–8 行 |
| [S8 Prefill 输出投影](#s8) | `attention.py::_project_out` → `batched_gemm_bf16` | 按两个目标 M 传独立的 Triton tile 配置 | 10–20 行 |

首轮沿用现有 HIP ABI 和 Triton 算子，预计新增或修改 **约 55–105 行 ATOM Python**，含约 5–8 行共享设备判断，合计按有效行数取整。测试脚本另计。

后续若调整 S7 producer 的切分，另估 15–30 行。修改 S6 线程布局或突破 S2 的 8 分片上限均需修改 HIP kernel，代码量另估。

## Data

| 项目 | 实测口径或目标配置 |
|---|---|
| 模型与服务 | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`，TP4 C1，DSpark off，BF16 KV，FP8 index cache，M1 Decode graph |
| 请求 | 100,000 入 / 1,500 出，实际复用 89,984 个输入 token。两个大 Prefill 形状为 8,192 行和 2,048 行，后一形状有 1,952 个有效行 |
| 参考软件 | 镜像 `cfd987217fc4`，ROCm 7.2.4，PyTorch 2.10.0，ATOM `5f6bdb75` + S8 overlays，AITER `ad0d5e20`。S2 HIP 为 `7f36447a`，S3 HIP 为 `3dcbc414`，S6 单独加载连续 SWA 库 |
| MI308X 参考 | 每 rank 实际可见 80 CU。2026-12-04 node 34 的 S8 C1 基线为 P50 TTFT **435.54 ms**、TPOT **6.223 ms/token**、ETE **9.763 s**、**153.56 output tok/s** |
| MI325X 目标 | gfx942，满卡 304 CU（8 个 XCD，每个 38 CU），每个 TP rank 各用一张卡。MI300X 也有 gfx942、304 CU，设备型号须单独确认 |

[历史 S8 服务配置与测量](attention-projections-tp4-100k.md#data) · [四卡配对请求与 PTL](../evidence/attention-projections/ptl34-paired-serving.json) · [AMD GPU 硬件规格](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html)

**设备选择和图捕获。** 各 rank 绑定本卡后，核对产品型号和 `multi_processor_count`。运行时若只返回通用 gfx 名称，用该 rank 的 PCI BDF 查询产品名。仅在确认 MI325X、304 CU 且满足原有形状条件时选择目标配置，其余情况沿用 S8 默认值。

各卡在 graph capture 前完成设备识别、配置选择和预热。workspace 大小、输出与 Q 是否共用存储、launch 参数均从同一配置计算，使 capture 和 replay 使用相同布局。

### Indexer

<a id="s2"></a>

#### S2 · Decode Wave-Ballot Top-k

历史 trace 中，每个 M1 replay 的每个 rank 执行 8 次 stable K512。16,384、51,200、102,400 列的物理行宽分别出现 4、3、1 次。前两种默认各用 1 个工作组，最长行在 80 和 304 CU 上默认都用 8 个。

单组特化最多覆盖 100,352 列。对 102,400 列，首轮只比较已编译的分片 kernel。各配置每组均为 512 线程，即 8 个 wave64。[形状和历史 trace](../operators/indexer-topk/indexer-topk-tp4.md#decode-ballot) · [向量特化和 CU selector](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L961-L1037)

| 102,400 列的 `parts` | 每行工作组 | 每片列数 | 编译特化 `Vec` | 每个独立单行 workspace |
|---:|---:|---:|---:|---:|
| 2 | 2 | 51,200 | 25 | 66,048 B |
| 4 | 4 | 25,600 | 16 | 131,584 B |
| 8（当前） | 8 | 12,800 | 8 | 262,656 B |

在 `topk_ballot_parts` 返回后，只对已识别的目标长行覆盖 `parts`。让 `topk_ballot_workspace_bytes` 和 `topk_ballot_split_launch` 接收同一值。workspace 首次使用前清零，可并发执行的 graph 各有独立 workspace。

最后完成的工作组在同一次 launch 内合并结果。比较 2/4/8 的整次选择延迟，再按三种行宽的 4/3/1 次调用核算整步延迟。超出 8 片还涉及 HIP merge 实现。[ATOM 调用](https://github.com/TianHao65/ATOM/blob/e26da2ae6e2b7a85bd8cde2a9f67f8238a3f276f/atom/model_ops/deepseek_v41/ballot_topk.py#L62-L94) · [HIP workspace 与 launch](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L1031-L1070)

<a id="s4"></a>

#### S4 · Prefill FP8 Indexer scoring 与 TP4 行切分

ratio-2 的第 2、8、14 层各处理两个 Prefill chunk。每个 rank 保留完整本地 FP8 K cache，只对分给它的连续 query 行评分（32 heads × 128）。每行选出 stable K512，再用 in-place all-gather 收集四卡的 int32 ID。[ATOM 层与 shape guard](../evidence/attention-followup/atom-attention.patch#L145-L176) · [已测形状和 TP4 基线](../operators/indexer-topk/indexer-topk-tp4.md#prefill-fp8-indexer)

下表按完整的 rank-local band 和 `ChunkK=256 / WavePerEU=2` 计算。历史单算子测试采用 16-token 模型页，S8 服务采用 128-token 模型页。若 workspace 容量使 band 进一步切分，需按实际 launch 行数和物理 score 宽度重算。

| 每 rank 行数 × score 宽度 | 80 CU auto SplitKV / 工作组 | 304 CU auto SplitKV / 工作组 | FP32 logits 平面 | 本地 ID → gather 后 ID |
|---|---:|---:|---:|---:|
| 2,048 × 49,024（两种页布局） | 2 / 4,096 | 2 / 4,096 | 383.00 MiB | 4 → 16 MiB |
| 512 × 50,000（16-token 页，历史 fixture） | 2 / 1,024 | **4 / 2,048** | 97.66 MiB | 1 → 4 MiB |
| 512 × 50,048（128-token 页，S8 源码推导） | 2 / 1,024 | **4 / 2,048** | 97.75 MiB | 1 → 4 MiB |

**尾块的物理宽度。** 每个 128-token 模型页在 ratio-2 下有 64 个压缩行。100,000 个输入 token 对应 `ceil(100000/128)×64=50,048` 个物理列，最后一个有效 query 最多看到 50,000 个键，余下 48 列受 causal bound 屏蔽。两种尾块宽度都有 196 个 256 列的 chunk，auto split 相同。目标卡复测应按运行时的物理宽度构造输入。[历史 fixture 页大小](../operators/indexer-topk/evidence/prefill-row-partition/bench_prefill_indexer.py#L19-L37) · [ATOM Prefill 页表截取](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/model_ops/attentions/deepseek_v41/cache.py#L859-L875) · [每页压缩行数](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/model_ops/attentions/pool_layout/v41_pool_geometry.py#L293-L300) · [score 物理宽度](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/model_ops/deepseek_v41/paged_scoring.py#L160-L165)

**工作组和通信量。** 在普通 gfx942 grid 上，令 `L=band 行数`、`c=ceil(width/ChunkK)`、`b=max(1,ceil(WavePerEU×CU/L))`，自动 `SplitKV` 取 `min(c,2b,max(b,ceil(c/32)))`，grid 为 `L×SplitKV`。各 split 写入同一 logits 平面的不同列，RCCL 只收集选出的 ID。表中 ID 大小是各 rank 的逻辑张量大小。尾块 rank 3 的 512 行包含 416 个有效行和 96 个 padding 行，仍占完整 gather slot。[AITER scorer 公式](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/attention/pa_mqa_logits.py#L711-L735) · [grid 与 JIT 参数](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/attention/pa_mqa_logits.py#L775-L796)

**接入和选参。** 给 `RowSplit` 增加可选 scorer 配置，经 `score_topk_paged/score_topk_quantized → score_topk → _score_paged`，只在匹配的 FP8 band 转入 AITER。先对测 512 行的自动 4 和固定 2。随后固定 `SplitKV` 单独试 `ChunkK=128/256/512`、`WavePerEU=1/2`，有需要再扩展 `SplitKV=1/8`。

历史单卡 `ChunkK=512` 约 1.8% 的改善来自复制全部行的用例。TP4 应以四卡中最慢 rank 的 scorer + K512 + gather 计时选值，同时记录 cache 的 `rows_per_block`、物理宽度和每行有效键数。[ATOM scorer 调用](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/model_ops/indexer/score.py#L144-L202) · [行切分和 band 相交](../evidence/attention-followup/atom-attention.patch#L1-L52) · [现有 benchmark](../operators/indexer-topk/evidence/prefill-row-partition/bench_prefill_indexer.py#L67-L87)

**Top-k 分派核验。** 每行的 causal bound 独立，Prefill 也会调用 `top_k_per_row_decode(next_n=1, stable=True)`。MI308X trace 中是 11 bits/pass 的 HIP one-block radix。若 MI325X 走同一 HIP 路径，按源码每轮取 12 bits。AITER 会先尝试其他可用实现，须以 304 CU trace 的 kernel 名核对实际分派。[四卡 kernel 记录](../evidence/attention-followup/attention-chains.json) · [AITER 入口](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/topk.py#L1368-L1444) · [HIP radix 位宽](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/csrc/kernels/topk_per_row_kernels.cu#L5364-L5373)

### Compressed Sparse Attention

<a id="s3"></a>

#### S3 · Decode HIP CSA 与逆 RoPE

每 rank 的形状为 `T=1, H=16, D=512, RoPE=64`。40 层中有 2 层只处理 SWA128，其余 18 层 ratio-2 和 20 层 ratio-1 均处理 CSA K512 + SWA128。满长度时，80 和 304 CU 的自动分片相同，SWA 取 8，CSA+SWA 取 20。

当 `s>1`，第一段 grid 为 `(1,1,s)`，每组 256 线程。combine 的 grid 为 `(1,1,32)`，每组 64 线程，同时完成逆 RoPE。`s=1` 时，整个计算只启动一个 256 线程工作组。[HIP selector 与分派](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L406-L514) · [历史 split sweep](../operators/sparse-attention/csa-hip-tp4.md#decode-split-count-sweep)

在 auto selector 之后、分配 workspace 之前覆盖 split。首轮对 SWA128 比较 `1/4/8`，对 CSA640 比较 `8/10/16/20`。分别记录第一段和 combine，用 40 层实际调用次数加权。

分片按 16 个键对齐。一行满 640 键时，`s=16` 让每组最多处理 48 个键，只有 14 组读取有效 KV。`s=20/24/32` 都只有 20 组读取有效 KV，24 和 32 还会产生额外 partial 并进入通用 combine，留作诊断。[HIP 分片对齐](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L295-L325) · [ATOM scratch 和 launch](../operators/sparse-attention/evidence/atom-adapter.patch#L148-L185)

<a id="s6"></a>

#### S6 · Prefill 连续滑窗 KV 寻址

每次 C1 请求有两档大 Prefill chunk，各调用 2 次 SWA 和 18 次 CSA。之后还有 **19 次 128 行 bounded replay 和 1 次单行尾部调用**。两个大 chunk 在 304 CU 上仍为 unsplit，分派变化发生在 128 行 CSA+SWA。

当 `base_ctas=128`，80 CU 的默认分片为 `floor(3×80/128)=1`，304 CU 为 `floor(3×304/128)=7`。selector 按已分配的索引容量估算，每行实际访问量仍由 CSR 端点决定。下表比较两个分派的单次开销。[Prefill 调用权重](../operators/sparse-attention/evidence/prefill-csa-study/bench_prefill_csa.py#L55-L64) · [S6 选择逻辑](../operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L481-L515)

| 128 行，16 个本地头 | 第一段工作组 | combine 工作组 | 单次、每 rank 的临时存储和输出 |
|---|---:|---:|---|
| 304 CU 默认 `s=7` | 896（128×7） | 4,096（128×32，通用 combine） | 29,474,816 B（28.11 MiB）scratch，combine 可将 BF16 输出写回 Q |
| 候选 `s=1` | 128 | 0 | 0 B split scratch，另分配 2 MiB BF16 输出，Q 与输出分开 |

**连续寻址的条件。** `s=1` 时可以启用该路径。Prefill 适配器仅在 `!decode && T>=128 && H==16` 时选择专用库。kernel 逐行检查 extend 的 64–128 个 slot 是否相邻、首项是否非负、末项的整数运算是否溢出。绕回的环形窗口、重复或无效 slot 按 CSR 访问。[ATOM 库选择](../operators/sparse-attention/evidence/prefill-csa-study/serving/atom-prefill-adapter.patch#L19-L30) · [连续 slot 检查](../operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L107-L149)

**复测布局与构建。** 使用服务中的 128-token page、每页 320 个物理 BF16 行和现有 owner 偏移。若重编库，传 `--offload-arch=gfx942` 和 `-DCSA_PREFILL_WAVE_SLICES=1`，后者源码默认 0。记录实际加载库的摘要，并核对基线和候选的构建差异。[编译开关](../operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L33-L43) · [历史库摘要](../operators/sparse-attention/evidence/prefill-csa-study/serving/prefill-csa-runtime.json#L65-L76) · [128-token 页布局](../operators/sparse-attention/evidence/decode-combine/bench.py#L16-L26)

S3 和 S6 可共用一个 split 覆盖点。两侧各自用最终的 `s` 计算 scratch、决定输出是否与 Q 共用、调用 HIP kernel。128 行对测两条完整路径，另核对 2,048 行、8,192 行和最后单行的库与分派。表中 scratch 表示每 rank 的单次分配，峰值显存按实际同时存活的分配计算。[输出别名和 workspace](../operators/sparse-attention/evidence/atom-adapter.patch#L148-L185) · [unsplit、split 和 combine](../operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L530-L595)

下面是调用点示意。`measured_splits` 只收录已在目标卡验收的形状，缺项取原 selector 值。`phase` 区分 M1 Decode 和 128 行 bounded Prefill，`layout` 标识已验证的 KV 页布局，二者都取自图捕获时的上下文。

```python
splits = lib.sparse_attn_v4_gfx942_splits(tokens, heads, avg_keys, num_cus)
if is_mi325x_304cu_tp4_c1:
    key = (library_path, phase, layout, tokens, heads, avg_keys)
    splits = measured_splits.get(key, splits)
out = q if splits > 1 else torch.empty_like(q)
# 原有代码按最终 splits 调 workspace_bytes，并将相同 splits 传给 launch。
```

### Attention 输入与输出投影

<a id="s5"></a>

#### S5 · Decode `wo_a` grouped GEMV 与 FP8 量化

每 rank 为 `G=2, M=1, N=1024, K=4096`。只在 Decode、前段已融合逆 RoPE、权重和输入满足现有布局、下游接收 per-token FP8 时进入该路径。

第一段 grid 为 `(1024/block_n, 2, 4096/block_k)`。第二段固定一个 8-wave 工作组，合并两组共 2,048 个值，先舍入 BF16，再算整行 FP8 和一个 FP32 scale。第一段没有尾部 mask，`block_n` 和 `block_k` 分别选 1,024、4,096 的二次幂因子。融合调用还要求 `block_k<4096`。[ATOM 调用条件](../evidence/attention-followup/atom-attention.patch#L191-L218) · [GEMV、combine 与输出](../operators/output-projection/evidence/dsv41_woa.py#L26-L68)

| `block_n / block_k / num_warps` | 第一段工作组 | K 分片 | FP32 partial/rank |
|---|---:|---:|---:|
| 4 / 2048 / 4（S8） | 1,024 | 2 | 16 KiB |
| 8 / 2048 / 4 | 512 | 2 | 16 KiB |
| 8 / 1024 / 4 | 1,024 | 4 | 32 KiB |
| 8 / 512 / 4 | 2,048 | 8 | 64 KiB |

在 `_project_out` 给 `woa_m1` 传三个参数即可。轮换 40 层真实权重（每层每 rank 16 MiB），按完整 GEMV + combine + FP8 的时间排序。逐项对照第一段节省的时间和第二段读 partial 的代价。[原算子报告](../operators/output-projection/woa-m1-tp4.md#serving-profile) · [历史 benchmark 的融合候选筛选](../operators/output-projection/evidence/bench_woa.py#L236-L249)

<a id="s7"></a>

#### S7 · Decode mHC/RMSNorm 与 Q/KV 输入量化

`M=1, H=5120`，后续 A8W8 `wqkv_a` 每 rank 为 `N=1792`（1,280 Q + 512 KV）。现有入口还检查 per-token E4M3FNUZ 投影、`native_a8_group_rows is None`、`hc_attn_fn_packed is None`，并限定普通非 tentative Decode、`queries is None`。[投影与 Decode 分派条件](../operators/input-projection/evidence/atom-decode-dispatch.patch#L25-L65)

当前 producer 的 `TILE_K=32, NUM_KSPLIT=160`，产生 160 个工作组和 `[1,160,32]` FP32 partial（20 KiB）。reducer 的 grid 是 `(T,)`，C1 M1 只有一个工作组。把 `reduce_warps` 从 1 调到 4 会增加同一工作组内的 wave 数。首轮固定 producer，测试 `reduce_warps=1/2/4/8`、向量与分段实现，按 producer、reducer 和 `wqkv_a` 的合计时延选值。[ATOM reducer 调用](../operators/input-projection/evidence/atom-decode-dispatch.patch#L146-L158) · [两段 grid、配置和分配](../operators/input-projection/evidence/qkv_quant_mhc.py#L119-L169)

若 profile 指向 producer，再比较 `(TILE_K,NUM_KSPLIT)=(32,160)/(32,80)`。后一组为 80 个工作组、10 KiB partial，每个工作组处理的 K 区间更长。需满足 `H % (TILE_K×NUM_KSPLIT)==0`、`H % BLOCK_C==0`，并将同一 split 值传给两段 JIT 和 allocation。

保留原 BF16 输出给 Indexer/compressor，FP8 和 scale 给 `wqkv_a`。该 reducer 的全零行应为 scale 0、FP8 字节 `0xff`，按 S7 自身的 AITER 量化约定核对。[producer 约束](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/_triton_kernels/fusions/mhc_fused_post_pre_delayed_rmsnorm.py#L70-L79) · [BF16、amax 与全零处理](../operators/input-projection/evidence/qkv_quant_reducer.py#L88-L126)

<a id="s8"></a>

#### S8 · Prefill `wo_a` BF16 grouped BMM

每 rank 为 `G=2, N=1024, K=4096`，入口限定 gfx942 的 Prefill、连续 BF16 输入与连续匹配权重，且 `M∈{2048,8192}`。

首轮固定 `NUM_KSPLIT=1, num_warps=4, num_stages=2, waves_per_eu=2` 和 K tile 64，一次只改 M 或 N tile。当前 2,048 行用 `GROUP_SIZE_M=4, matrix_instr_nonkdim=16`，8,192 行用 `8,32`。这些参数控制程序调度次序和 MFMA 指令形状。[形状分派、配置和调用](../operators/output-projection/evidence/prefill/atom-prefill-dispatch.patch#L19-L49)

| M | 当前 `128×128×64` 工作组 | 候选 `64×128×64` 或 `128×64×64` 工作组 | 当前 → 候选的工作组数 / 304 CU |
|---:|---:|---:|---:|
| 2,048，1,952 live | 256 | 512 | 0.84 → 1.68 |
| 8,192 | 1,024 | 2,048 | 3.37 → 6.74 |

工作组数为 `G×ceil(M/BM)×ceil(N/BN)`。表中每 CU 的工作组数是一次 launch 的算术平均，实际驻留量还取决于 VGPR、LDS 和 wave 数。先比较 2,048 行的三个 tile，再为 8,192 行独立选值。两种形状均将下游 FP8 量化计入时延。

运行时按设备和形状查配置，保持 `backend="triton"`。输入取 `[G,M,K]` 视图，权重为 `[G,N,K]`，结果写入连续 `[M,G,N]` 的转置视图。tile 比较结束后再考虑 split-K=2，此时配置须同时传 `NUM_KSPLIT=2, SPLITK_BLOCK_SIZE=2048`，外层 `splitK` 保持 `None`。2,048 行需额外 32 MiB FP32 partial，8,192 行需额外 128 MiB，两种形状都增加一次归约。[Triton 调用接口](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gemm/batched/batched_gemm_bf16.py#L74-L80) · [BMM 和 split-K 分配](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gemm/batched/batched_gemm_bf16.py#L274-L342) · [可用 tile 与 JIT 设置](../operators/output-projection/evidence/prefill/bench_prefill_woa.py#L14-L53)

## Benchmarking and Profiling

**MI325X 对照设计。** 同一组 MI325X 上，基线为 S8 原分派，auto selector 读取实卡 CU。候选只为一个目标形状调整一项配置。两侧使用相同 checkpoint、镜像、TP rank 拓扑、cache 布局和请求。首轮三个 Prefill 形状测完后，再按实测热点排其余形状。

启动前只读核对四卡型号、可见 CU、利用率、VRAM、进程归属及 PTL 状态和格式。只在确认空闲且满足所需 PTL 条件的卡上计时，缺失读数记为 unavailable。端到端时延和算子 trace 分开采集。

| 测试环节 | 对照与记录 |
|---|---|
| 单算子 | 预热两侧全部 JIT/graph，在相同输入、实际 stride、页布局和权重轮换上交替执行。保存每轮原始 GPU-event 时间及配对差，独立重复有收益的配置。S4 保存各 rank 的算子与 gather 分项，按最慢 rank 选值。 |
| 端到端 | 对胜出配置独立启服，做 90K prefix prime、100K/1.5K 预热，每侧 8 个相同种子的 C1 请求。逐请求确认 89,984 cached 和 1,500 generated，保存 TTFT、TPOT、ETE、总 output tok/s 及流式停顿。若差异落在重复启动的波动内，保留 S8 默认。 |
| Profiling | 另采匹配的 100K/24 请求，对齐两个大 Prefill chunk、128 行 replay 和 M1 Decode。保存原始四 rank trace。对照记录 kernel 名、调用次数、grid/block、split、scratch，以及 Triton 候选的 VGPR/LDS、spill 和生成参数。以对应链路和整步时延判断调优价值。 |

**复测脚本。** 下列调整用于复现服务形状和比较候选，代码量在运行时改动之外另计。

| 范围 | 历史脚本的限制与适配方式 |
|---|---|
| S3 / S6 | 原脚本断言 80 CU，Prefill 还预期 128 行 `s=1`。将目标 CU 和预期 split 按 arm 显式传入并核对实际 launch，给 304 CU 基线保留 auto=7。S6 复用 `full-prefix-s8/bench_prefill_csa.py` 的输入，传 `--page-tokens 128`，对照两侧均加载 S8 的 CSA 库。S3 Decode 复用 `decode-combine/bench.py` 的 128-token 页输入。旧 split sweep 的 fixture 为 16-token 页。 [S3 断言](../operators/sparse-attention/evidence/decode-split-sweep/bench_split.py#L239-L242) · [S6 断言](../operators/sparse-attention/evidence/prefill-csa-study/bench_prefill_csa.py#L224-L241) · [完整页布局 fixture](../operators/sparse-attention/evidence/full-prefix-s8/bench_prefill_csa.py#L337-L348) |
| S4 | 现有 `--tune` 面向单卡，TP4 默认只构造一组 row-partition 参数。新增同样做 ID gather 的 TP4 候选，复用现有最慢 rank 汇总。保留原 fixture 做重放，并按目标运行时的 page geometry 再测。 [候选与 rank 计时](../operators/indexer-topk/evidence/prefill-row-partition/bench_prefill_indexer.py#L110-L132) · [TP4 参数限制和汇总](../operators/indexer-topk/evidence/prefill-row-partition/bench_prefill_indexer.py#L171-L207) |
| S5 / S7 / S8 | S5 原脚本先按独立 GEMV 排名前二，再测融合量化。把原配置和全部入围参数送入完整链路测试。S7 的确认名单只含部分 reducer。S8 的 quick/confirm 锁定历史 tile。将新设备选出的实际参数连同原配置一起复测。 [S5 筛选](../operators/output-projection/evidence/bench_woa.py#L236-L249) · [S7 确认名单](../operators/input-projection/evidence/bench_decode_qkv.py#L177-L189) · [S8 tile 筛选](../operators/output-projection/evidence/prefill/bench_prefill_woa.py#L175-L194) |

| MI325X TP4 C1，100K/1.5K | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) | Output tok/s |
|---|---:|---:|---:|---:|
| 当前 S8 原分派 | 待测 | 待测 | 待测 | 待测 |
| S8 + 304 CU 胜出配置 | 待测 | 待测 | 待测 | 待测 |

## Validation

| 阶段 | 目标形状的数值与分派验收 |
|---|---|
| S2 / S4 | 与稳定参考比对完整有序 int32 ID。覆盖有效长度 0/511/512/513、跨分片同分、尾端有效列和 `-1` padding。S2 验证同一 graph 多次 replay。S4 逐 rank 核对各自 slot，并检查 gather 后的原行序，含 rank 3 末尾 96 个 padding 行。 |
| S3 / S6 | 用独立 FP32 attention 参考核对带 sink 和逆 RoPE 的 BF16 输出，沿用已有最大绝对误差 0.02。覆盖 SWA 绕回、重复/无效 slot、paged CSA、空或短行和填充。记录逐位一致率。不同 split 会改变归约顺序。S6 在 128 行的 split 模式覆盖 Q/O alias，在 unsplit 模式覆盖独立输出，分别做 eager 和 graph replay。对会写回 Q 的路径，每轮恢复初始 Q。原 Prefill 脚本的逐位条件适用于归约顺序相同的变体，跨 split 时另报逐位差异并按 FP32 参考及 padding 验收。 [Decode 参考与边界](../operators/sparse-attention/evidence/decode-split-sweep/bench_split.py#L92-L151) · [Prefill 原验证条件](../operators/sparse-attention/evidence/full-prefix-s8/bench_prefill_csa.py#L269-L285) |
| S5 | 对照 `torch.bmm + AITER per-token quant`，比较 BF16 舍入后结果、FP8 反量化值和每行 scale。原融合用例的相对 RMSE 上限为 `5e-3`，相对 scale 误差上限为 `2e-5`。检查下游 `wo_b` 输入布局以及 Prefill 不误入 M1 guard。S5 combine 的全零行写 FP8 零和 scale 0，单独记录原始字节与反量化结果。 [原精度检查](../operators/output-projection/evidence/bench_woa.py#L96-L132) |
| S7 | 在 40 层权重和全零用例上比对 residual、BF16、FP8 字节、FP32 scale 和 `wqkv_a` 输出。原用例要求这些结果一致，pre/post/comb gate 最大绝对误差 `1e-6`。记录 producer/reducer grid，核对是否仍消除每步 40 次独立量化。 [原数值用例](../operators/input-projection/evidence/bench_decode_qkv.py#L97-L121) |
| S8 | 检查输出 stride `(2048,1024,1)`、M=2,048 的末尾 96 行为零，以及有效行的 BF16、反量化 FP8 和 scale。沿用最大 BF16 相对 RMSE `1e-3`、反量化 FP8 相对 RMSE `5e-3`、相对 scale 误差 `8e-3`。RMSE 按每层全部有效元素的范数计算，scale 误差取有效行最大值。确认 128 行和 Prefill 尾部单行回到原分派。 [原数值与布局检查](../operators/output-projection/evidence/prefill/bench_prefill_woa.py#L117-L165) |

**MI308X 隔离回归。** 实施后在同一组 MI308X 上对照原 S8 和带 MI325X 选择逻辑的 S8。逐 rank 核对各形状的设备判断、kernel、launch 参数、workspace、布局和图捕获，确认仍走原配置，再按同一口径复测 C1。MI325X 单独在目标卡上验收。

**GSM8K。** 在每个平台内配对比较原 S8 和候选。固定 checkpoint、tokenizer、数据集和 evaluator 修订、prompt 哈希、停止规则及 serving 参数。全量 1,319 题，3-shot、C1、温度 0、最多生成 256 token。提交 strict/flex 正确题数、百分比、逐题证据、协议、PTL 记录及实际分派。

历史 S8 的短题走了 S4 Indexer 和 S8 输出投影的原路径。验收这两项调优时，还需附 100K 下实际长形状的数值验证。下表单列已发布的 MI308X 历史成绩和两个平台的待测项。[报告规范](../REPORT_STANDARD.md#gsm8k-validation) · [历史 GSM8K 成绩、协议与收据](../evidence/gsm8k/stage-accuracy.json) · [S8 长形状分派](attention-projections-tp4-100k.md#benchmarking-and-profiling)

| 平台与版本 | strict-match | flexible-extract |
|---|---:|---:|
| MI308X 已发布 S8，历史参考 | 1,218/1,319（92.34%） | 1,217/1,319（92.27%） |
| MI308X 本次移植回归，原 S8 / 带 304 CU 选择逻辑 | 待测 / 待测 | 待测 / 待测 |
| MI325X 304 CU，原 S8 / 候选 | 待测 / 待测 | 待测 / 待测 |
