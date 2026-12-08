# DeepSeek-V4.1-Flash Attention S2–S8 · MI325X 304 CU 适配评估

**PTL**　引用的 MI308X 数据均来自 `Enabled / VECTOR,F8`。MI325X 的 PTL 状态、性能和数值结果待实测。本次交付为源码评估和改动方案。

S2/S3 来自 Tianxing Wu 的 AITER HIP 实现。S4–S8 的 ATOM 接入和融合方案来自 TianHao65/ATOM，复用 ROCm/ATOM 与 ROCm/AITER 的原始实现。各阶段的代码入口列在下文。[AITER Ballot Top-k](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L893-L1070) · [AITER HIP CSA](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L4-L27) · [ATOM 原始 Attention](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/models/deepseek_v41/attention.py) · [已发布阶段表](../README.md#attention-follow-up-100k-serving)

## What

MI308X 实测环境可见 80 CU。MI325X 满卡为 304 CU，两者均为 `gfx942`。S2、S3、S5、S7、S8 可以沿用现有 launch 接口试参，S4 要把 scorer 已支持的参数传到 ATOM 调用点。S6 首先要确认 128 行 replay 的自动分派，它在 304 CU 上会选择 split 路径。范围为 S2–S8 的 Attention，MoE 沿用当前配置。[AMD GPU 规格](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html)

**MI308X 兼容策略。** 未来接入调优值时，在现有形状 guard 内按每个 rank 的设备型号、可见 CU 数和算子形状选配置。仅已确认是 MI325X 且当前设备可见 304 CU 的目标形状使用新配置。MI308X、其他设备和其他形状沿用各自的现有调用与 fallback。设备信息在注册 CUDA Graph 前确定，配置进入对应的 launch，以及 workspace、输出布局等依赖参数的分配逻辑。`gfx942 + 304 CU` 本身无法区分 MI325X 和同为 304 CU 的 MI300X。[AMD GPU 规格](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html)

## Data

| 项目 | 配置 |
|---|---|
| 模型 | DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32` |
| 源码 | ATOM `5f6bdb75` + S8 overlays，AITER `ad0d5e20`。S2 HIP Ballot 来自 `7f36447a`，S3 HIP CSA 来自 `3dcbc414`，S6 使用连续 SWA 变体 |
| MI308X 参考环境 | gfx942，进程可见 80 CU，ROCm 7.2.4，PyTorch 2.10.0，PTL `Enabled / VECTOR,F8` |
| MI325X 目标环境 | gfx942，确认每个 rank 可见 304 CU，TP4。加载并验证与目标 ROCm/AITER ABI 匹配的 HIP 库，预热实际形状触发 Triton JIT |
| Serving 口径 | TP4 C1，DSpark off，BF16 KV，FP8 index cache，8,192-token Prefill chunk，M1 Decode graph，100K 入 / 1.5K 出，每请求命中 89,984 缓存 token |

[S6–S8 serving 配置及原始测量](attention-projections-tp4-100k.md#data) · [S2/S4 Indexer](../operators/indexer-topk/indexer-topk-tp4.md#data) · [S3/S6 CSA](../operators/sparse-attention/csa-hip-tp4.md#data)

### 改动位置和代码量

代码量按预计新增或修改的有效源码行估算，含调用点和配置，测试及生成文件另计。配置值由 304 CU 实测决定。

| 阶段与算子 | 当前参数及 304 CU 适配性 | 代码改法 | 预计代码量 |
|---|---|---|---:|
| **S2 · Decode Wave-Ballot Top-k** | `M=1, K=512`。物理宽度 16,384 / 51,200 / 102,400 的自动 `parts` 分别是 `1 / 1 / 8`。102,400 列可用现有 HIP ABI 测 `parts=2…8`。 | `atom/model_ops/deepseek_v41/ballot_topk.py::try_ballot_topk` 在 `topk_ballot_parts` 后对目标设备和长行选择 `parts`。用同一值计算并清零 workspace，再传给 `topk_ballot_split_launch`。短行继续走 unsplit。 [ATOM launcher](https://github.com/TianHao65/ATOM/blob/e26da2ae6e2b7a85bd8cde2a9f67f8238a3f276f/atom/model_ops/deepseek_v41/ballot_topk.py#L62-L91) · [AITER HIP ABI](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L1012-L1070) | 5–10 行 ATOM |
| **S3 · Decode HIP CSA 与逆 RoPE** | `M=1, H=16, D=512, RoPE=64` 每 rank。SWA128 和 CSA K512 + SWA128 在 304 CU 上仍分别自动选 `8 / 20` splits。HIP 接口支持 `1…32`，24 和 32 走通用 combine。 | `atom/model_ops/deepseek_v41/hip_sparse_attention.py::hip_sparse_attention` 在自动选择之后、workspace 分配之前，按 Decode 形状区分 SWA 与 CSA+SWA，覆盖 `splits`。同一值控制 scratch、输出 alias 和 `sparse_attn_v4_gfx942_launch`。 [ATOM adapter](../operators/sparse-attention/evidence/atom-adapter.patch#L148-L185) · [HIP selector 与 launch](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L406-L514) | 6–12 行 ATOM |
| **S4 · Prefill FP8 Indexer scoring 与 TP4 行切分** | 每 rank 2,048 × 49,024 或 512 × 50,000，FP8 Q/K，32 heads × 128，stable K512。现用 `ChunkK=256, WavePerEU=2, SplitKV=auto`。按默认公式，完整的 2,048 / 512 行 band 在 80 CU 上选 `SplitKV=2 / 2`，在 304 CU 上选 `2 / 4`。stable HIP radix 源码会从 11 改用 12 bits/pass。 | 在 `atom/model_ops/indexer/score.py::_score_paged` 的 `_fp8_paged_mqa_logits(...)` 调用传 `ChunkK / SplitKV / WavePerEU`。从已匹配的 DeepSeek FP8 TP4 `RowSplit` 入口传入可选配置，其他调用保持默认参数。保留 K512 和 ID all-gather，先验证 radix 实际分派。 [ATOM 行切分](../evidence/attention-followup/atom-attention.patch#L145-L176) · [ATOM scorer 调用](https://github.com/ROCm/ATOM/blob/5f6bdb75c19a0e4bc57512ef425973d53f0f54f4/atom/model_ops/indexer/score.py#L144-L202) · [AITER scorer 参数](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/attention/pa_mqa_logits.py#L645-L735) · [Radix CU 条件](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/csrc/kernels/topk_per_row_kernels.cu#L4994-L5004) · [Radix bits/pass](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/csrc/kernels/topk_per_row_kernels.cu#L5364-L5373) | 15–30 行 ATOM |
| **S5 · Decode `wo_a` grouped GEMV + FP8** | `G=2, M=1, N=1024, K=4096`。`block_n / block_k / warps=4 / 2048 / 4`，当前 2 个 K splits。 | 在 `atom/models/deepseek_v41/attention.py::_project_out` 给 `woa_m1` 传目标卡的 3 个配置值。`block_n`、`block_k` 取能整除 N、K 的 2 的幂，融合路径要求 `block_k < 4096`。保留现有 8-wave combine，输出为整行 2,048 个 FP8 值加一个 FP32 scale。 [ATOM 调用](../evidence/attention-followup/atom-attention.patch#L191-L218) · [Triton wrapper](../operators/output-projection/evidence/dsv41_woa.py#L51-L67) | 4–8 行 ATOM |
| **S6 · Prefill CSA 连续 SWA 地址** | `H=16, D=512`。2,048 和 8,192 行在 304 CU 上仍为 unsplit。128 行 CSA+SWA replay 按源码从 `1 → 7` splits，转为普通 CSR 的 split + combine，需约 28.1 MiB scratch/rank。连续地址优化仅在 unsplit 分派启用。 | 在 `hip_sparse_attention.py::hip_sparse_attention` 已有 Prefill 专用库分支内，对 128 行 CSA+SWA 比较自动 `7` 和固定 `1`。若实测选择 `1`，复用 S3 的 split 选择位置，分配非 alias 的输出。改变固定的 4 waves、256 threads、16-head tile 或 LDS 布局时才改 HIP 源文件并重编译。 [ATOM Prefill 分派](../operators/sparse-attention/evidence/prefill-csa-study/serving/atom-prefill-adapter.patch#L19-L30) · [HIP selector 与分派](../operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L481-L594) | 4–10 行 ATOM，复用 S3 入口 |
| **S7 · Decode mHC/RMSNorm + FP8** | `M=1, H=5120`，下游 `wqkv_a` 为 `N=1792, K=5120`。S7 reducer 当前 `reduce_warps=1, vector=True`，每 token 1 个 reducer workgroup。producer 使用 `TILE_K=32, NUM_KSPLIT=160`。 | 在 `atom/model_ops/deepseek_v41/mhc_pre_delayed.py::v41_mhc_pre_delayed` 通过已有 `options` 传 `reduce_warps` 和 `vector`。若后续再调 producer，producer、reducer、`[T, NUM_KSPLIT, 32]` FP32 scratch 共用同一个配置，并满足 `5120 % (TILE_K * NUM_KSPLIT) == 0`。 [ATOM 调用](../operators/input-projection/evidence/atom-decode-dispatch.patch#L146-L158) · [Triton wrapper](../operators/input-projection/evidence/qkv_quant_mhc.py#L119-L169) | 3–8 行 ATOM，首轮仅调 reducer |
| **S8 · Prefill `wo_a` BF16 grouped BMM** | `G=2, N=1024, K=4096`。`M=2048`（1,952 live）和 `8192` 都用 `128×128×64`、4 waves、2 stages，`GROUP_SIZE_M / matrix_instr_nonkdim` 分别为 `4 / 16`、`8 / 32`。两个形状分别 launch 256 和 1,024 个 workgroup。 | 在 `attention.py::_PREFILL_WOA_CONFIGS` 旁补目标卡的两组 shape 配置，经 `_project_out` 传给 `batched_gemm_bf16(..., config=config, backend="triton")`。首轮用 `NUM_KSPLIT=1`，为 M=2048 比较更小的 M/N tiles。 [ATOM 配置与调用](../operators/output-projection/evidence/prefill/atom-prefill-dispatch.patch#L19-L49) · [AITER BMM](https://github.com/ROCm/aiter/blob/ad0d5e208eb2d49ab658c3c161aa5c3502dfc2a1/aiter/ops/triton/gemm/batched/batched_gemm_bf16.py) | 10–20 行 ATOM |

首轮全覆盖估计 **约 55–105 行 ATOM Python**，其中约 5–8 行用于共享设备条件。各阶段可独立接入实测有收益的配置。Triton 参数交给现有 JIT 生成变体。若后续评估 S7 producer 配置同步，另估约 15–30 行 ATOM。S6 HIP tile 重排属于后续 kernel 改动，需先确定线程和 LDS 方案再估算。

S3/S6 共用的调用顺序如下。对于 MI308X，`mi325x_splits` 查表分支不生效，现有 selector 结果继续决定原有分派。配置以实测为准。[现有 workspace 和 launch wiring](../operators/sparse-attention/evidence/atom-adapter.patch#L148-L185)

```python
# 方案示意。shape 包含 Decode/Prefill、行数、本地 heads 和 KV 路径。
splits = lib.sparse_attn_v4_gfx942_splits(tokens, heads, avg_keys, visible_cus)
if is_mi325x and visible_cus == 304:
    splits = mi325x_splits.get(shape, splits)
# 随后用 splits 决定 workspace、out 是否与 q 共用，以及 HIP launch。
```

## Benchmarking and Profiling

MI325X 的 TTFT、TPOT、ETE、out tok/s 与 Perfetto 均待采集。对照使用同一组 MI325X 上的现有 S8 配置和调优后的 S8。单算子逐项测试，胜出配置再组合跑八组匹配的请求。完成目标形状预热后关闭 profiler 采集 ETE，另采一组 trace 核对各 rank 的 dispatch、split 数及算子耗时。[现有 S8 测量与 Perfetto](attention-projections-tp4-100k.md#benchmarking-and-profiling)

| 阶段 | 首轮对照 |
|---|---|
| S2 / S3 | S2 在 102,400 列比 `parts=2/4/8`，复测两个短宽度。S3 的 SWA 比 `1/4/8`，CSA+SWA 比 `8/10/16/20/24/32`。分别记录 split 和 combine，再比较完整链路。 |
| S4 | TP4 rank-local 两个形状分别测 `ChunkK=128/256/512`、`SplitKV=auto/1/2/4/8`、`WavePerEU=1/2`。计时覆盖 FP8 scorer、stable K512 和 RCCL all-gather。现有 `bench_prefill_indexer.py` 的参数 sweep 需扩到 TP4 arm。 |
| S5 / S7 | 沿用 S5 的 GEMV tile 候选，计时包含 combine 和 FP8。S7 先固定 160 partials 对照 `reduce_warps=1/2/4/8`，计时包含 producer、reducer、`wqkv_a`。 |
| S6 / S8 | S6 先测 128 行 `auto=7` 对固定 `1`，再确认两档大 Prefill 及末尾单行的分派。S8 分别测 M=2,048 与 8,192，M=2,048 先比 `64×128×64` 或 `128×64×64` 和现有 tile，计时覆盖 BMM 与后续 FP8 量化。 |

[S3 split sweep](../operators/sparse-attention/evidence/decode-split-sweep/bench_split.py#L155-L164) · [S4 scorer sweep](../operators/indexer-topk/evidence/prefill-row-partition/bench_prefill_indexer.py#L110-L132) · [S5 GEMV sweep](../operators/output-projection/evidence/bench_woa.py#L18-L25) · [S6 Prefill replay](../operators/sparse-attention/evidence/prefill-csa-study/bench_prefill_csa.py#L224-L234) · [S7 reducer sweep](../operators/input-projection/evidence/bench_decode_qkv.py#L19-L26) · [S8 BMM sweep](../operators/output-projection/evidence/prefill/bench_prefill_woa.py#L14-L63)

## Validation

- **设备与分派。** 性能采样前只读记录 GPU 型号、可见 CU、利用率、VRAM、进程归属和 PTL 状态及格式。S3/S6 benchmark 现有 80 CU 断言改为检查本次目标 CU 数，S6 分别检查 auto 和固定 split。回归核对 MI308X 仍使用已发布的 S8 调用配置和形状 guard。 [S3 CU 断言](../operators/sparse-attention/evidence/decode-split-sweep/bench_split.py#L239-L242) · [S6 CU 断言](../operators/sparse-attention/evidence/prefill-csa-study/bench_prefill_csa.py#L347-L351)
- **目标形状数值。** S2/S4 核对 stable K512 ID、tie、边界和 `-1` padding，S4 额外核对 all-gather 后的顺序。S3/S6 比较带逆 RoPE 的 BF16 输出，覆盖 wrapped SWA、paged CSA 和 128 行 replay。S5/S7/S8 检查 BF16/FP8 输出、FP32 scale 及下游投影差异。所有候选都核对 eager 与 CUDA Graph replay 的一致性。
- **GSM8K。** 此源码评估的 baseline/candidate 分数均为 pending。实施后按现有规范在 PTL `Enabled / VECTOR,F8` 的 MI308X 上做隔离回归，baseline/candidate 分别跑全量 1,319 题、3-shot、C1、温度 0、256-token 上限，并报告 strict/flex 的正确数。MI325X 候选的数值和分派另在目标卡验证。MI308X 历史 S8 的 Prefill Indexer 和 `wo_a` 在短题上走原有路径，长形状覆盖由 100K profile 及目标形状数值检查补齐。 [报告规范](../REPORT_STANDARD.md#gsm8k-validation) · [历史 S0–S8 GSM8K 审计](../evidence/gsm8k/stage-accuracy.json)
