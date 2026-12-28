# Compare S8 and AFDEAPAC across prefill and decode

[Evaluation guide](../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Original study](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/serving/tp4-serving-operator-comparison.md) · [Stage validation](../validation/README.md)

**AFDEAPAC → S8** increased throughput from 131.68 to 153.50 tok/s. Sparse attention with inverse RoPE accounted for the largest GPU savings.

Separate study · [Ordered input and fused output projections](integrated-20261223/README.md) · 197.66 output tokens/s at TP4 C1 on 100K/1.5K. [Decode structure and per-layer timings](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md)

**MI308X · PTL `Enabled / VECTOR,F8` · TP4 C1 · 100K input / 1.5K output**

This comparison uses Bobo's AFDEAPAC ATOM branch at `9abc75ea` and TianHao65/ATOM's cumulative S8 configuration. Tianxing Wu contributed the AITER Wave-Ballot Top-k and HIP sparse attention kernels. Luo Cheng contributed the mixed FP4/FP8 MoE kernels. The S8 integration adds TP4 Indexer query-row partitioning, contiguous sliding-window KV addressing and projection specializations. [AFDEAPAC branch at the tested revision](https://github.com/AFDEAPAC/ATOM/tree/9abc75ea907781493783e756a1513373bac7ed64) · [Ballot Top-k source](https://github.com/ROCm/aiter/blob/7f36447ac7a235d15d8de7b4598c2c167d85da67/csrc/kernels/topk_ballot_kernels.cu#L893) · [HIP sparse attention source](https://github.com/ROCm/aiter/blob/3dcbc414ca0bc0c061a7073cd4dfaa10de97f550/csrc/kernels/sparse_attn_v4_gfx942_kernels.cu#L237) · [Tested MoE design](https://github.com/luocheng25/aiter/blob/cdf48a3bd9546780f3b8fac62d0a42ec8a4ad5fb/aiter/ops/flydsl/kernels/mega_moe_tp_gfx942/README.md) · [Original two-stage MoE report](https://github.com/luocheng25/aiter/blob/moe-a8w4-roofline-M29/aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/README.md) · [Report overview](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/README.md)

## What

On eight paired requests, S8 increased output throughput from **131.68 to 153.50 tok/s** and reduced P50 ETE from **11.388 to 9.767 s**. Sparse attention with inverse RoPE saved the most GPU time in both phases. The next largest saving came from TP4 Indexer row partitioning in Prefill and fused expert computation with TP reduction in Decode. AFDEAPAC retained an advantage in mHC/RMSNorm outside the Decode Q/KV input chain. [Four-rank operator breakdown](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/tp4-serving-comparison/operator-comparison.json)

The two configurations differ in ATOM, AITER and the expert weight representation. The profile measures each operator in its running model. Isolating one operator's contribution to ETE would require changing it alone on the same stack.

## Data

| Parameter | AFDEAPAC ATOM | S8 |
|---|---|---|
| ATOM | `9abc75ea`, unmodified `dsv41-gfx942-fp8-kv` branch | `5f6bdb75` with the S1–S8 overlays |
| Runtime | ROCm 7.2.4, PyTorch 2.10.0, image `28c39fc68580`, AITER `e62e1a7e`, Triton 3.9, FlyDSL 0.5.5 | ROCm 7.2.4, PyTorch 2.10.0, image `cfd987217fc4`, AITER `ad0d5e20`, Triton 3.8, FlyDSL 0.5.3 |
| Expert weights | Converts the 384 routed experts to per-channel FP8 PTPC at load time. The shared expert uses FP8. | Keeps 384 routed experts in MXFP4 and the shared expert in FP8. M1 Decode Down also performs TP reduction. |
| MoE geometry | H=5,120, global I=2,304, local I=576, E385, top-7 (six routed + one shared) | Same |

**Serving conditions.** Both runs used node 52 GPUs 0–3, the same DeepSeek-V4.1-Flash-1017-FP4PTPC checkpoint `97cc9b32`, DSpark off, BF16 KV, FP8 Indexer cache and an M1 Decode graph. Each server primed a 90K prefix, warmed up once at the target shape, then timed eight identical C1 prompts with the profiler off. Every timed request had 100,000 input tokens, 89,984 cached tokens and 1,500 generated tokens. The effective KV page size was 128. AFDEAPAC ran in a compatible ROCm development image. The AITER revision used in its Alibaba delivery is unconfirmed. [Model configuration](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/blob/97cc9b32c970864edce0f3fc186d3042b04e3a36/config.json) · [AFDEAPAC expert loading recipe](https://github.com/AFDEAPAC/ATOM/blob/9abc75ea907781493783e756a1513373bac7ed64/atom/models/deepseek_v41/config.py#L49-L55) · [Paired requests, runtime and PTL receipts](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/tp4-serving-comparison/paired-serving.json)

| Operator | Dimensions on one TP rank |
|---|---|
| Sparse attention + inverse RoPE | 16 local Q heads, one latent KV head, head dimension 512, RoPE width 64. Two SWA-only layers use a 128-token window. The other 38 layers also use compressed KV with K512. |
| FP8 Indexer scoring + stable K512 | 32 query heads of dimension 128. The targeted Prefill calls occur in layers 2, 8 and 14. S8 assigns 2,048 or 512 query rows per rank and gathers int32 IDs. Decode has eight K512 selections per M1 replay. |
| Attention input and output projections | Decode `wqkv_a` has M=1, K=5,120, N=1,792 (1,280 Q + 512 KV). Grouped `wo_a` has G=2, K=4,096, N=1,024. Its targeted Prefill row counts are 8,192 and 2,048. |

## Benchmarking and Profiling

### End-to-end serving

| Concurrency | Output tok/s | P50 TTFT (ms) | P50 TPOT (ms/token) | P50 ETE (s) |
|---:|---:|---:|---:|---:|
| 1 · AFDEAPAC → S8 | 131.68 → 153.50 (+16.57%) | 585.28 → 431.65 (−26.25%) | 7.205 → 6.227 (−13.57%) | 11.388 → 9.767 (−14.24%) |

S8 had lower TTFT, TPOT and ETE in all eight pairs. Latencies are request medians. Throughput uses all 12,000 output tokens over each arm's complete timed window. The S8 reference on node 34 recorded 435.54 ms TTFT, 6.223 ms/token TPOT, 9.763 s ETE and 153.56 tok/s. The table compares the two starts on node 52. [S6–S8 serving report](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/serving/attention-projections-tp4-100k.md)

Across the eight request pairs, the **mean ETE saving was 1.619 s**. The first token arrived 0.151 s earlier on average. The remaining 1,499 token intervals accounted for **1.467 s (90.6%)** of the mean saving. These are client-side stream timings, including host overhead. [Per-request decomposition](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/tp4-serving-comparison/paired-serving.json)

### Operator timing on the matched 100K/24 profile

The separate profiling request used the first timed prompt (seed 1000) and generated 24 tokens. It ran after the same prefix prime and target-shape warmup. The client reported 89,984 cached tokens. The scheduler resumed at 89,856, one 128-token page earlier. The first Prefill chunk had 8,192 live rows at context 98,048. The final chunk had 1,952 live rows in a 2,048-row graph bucket at context 100,000. Each rank then replayed 24 single-token Decode steps.

The tables show **rank 0** on each stack. The final column gives the smallest and largest saving when matching ranks 0–3 individually. Prefill sums the GPU durations in each chain across both chunks. Decode sums the calls within each M1 replay, then takes the median across 24 replays. Four ranks execute concurrently. Both profiles used the same input token IDs, but the 24-token output hashes differed. Later Decode steps can therefore route to different experts. [Profile workload, PTL and dispatch receipts](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/tp4-serving-comparison/profile-receipts.json) · [Per-rank timings, kernel names and per-replay differences](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/tp4-serving-comparison/operator-comparison.json)

#### Prefill · GPU work across both chunks

| Operator and S8 stage | AFDEAPAC (ms) | S8 (ms) | Reduction on rank 0 | Saved per rank (ms) |
|---|---:|---:|---:|---:|
| [Sparse attention + inverse RoPE · S3/S6](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/csa-hip-tp4.md#what) | 174.54 | 85.01 | 51.29% | 89.19–89.61 |
| [FP8 Indexer scoring + stable K512 + ID gather · S4](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/indexer-topk-tp4.md#prefill-fp8-indexer) | 60.53 | 16.57 | 72.62% | 43.77–43.96 |
| [Routed and shared experts through TP reduction · S1](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/fused-a8w4-moe-tp4.md#what) | 134.39 | 111.71 | 16.88% | 21.73–22.68 |
| [Grouped `wo_a` output projection + FP8 quantization · S8](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/woa-m1-tp4.md#prefill-bf16-grouped-output-projection) | 39.03 | 19.01 | 51.30% | 20.03–20.19 |

- **Sparse attention.** AFDEAPAC launches inverse RoPE after attention. S8 fuses it into the HIP attention epilogue and directly addresses contiguous sliding-window KV in eligible Prefill calls. The 60 attention calls took 121 GPU launches on AFDEAPAC and 61 on S8. S3 and S6 were active together. [AFDEAPAC attention dispatch](https://github.com/AFDEAPAC/ATOM/blob/9abc75ea907781493783e756a1513373bac7ed64/atom/models/deepseek_v41/attention.py#L755-L806) · [S8 Prefill addressing](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/evidence/prefill-csa-study/prefill_4wave_linear.cu#L107-L143)
- **Indexer.** AFDEAPAC scored all query rows on every rank. S8 scored a quarter of the rows per rank, selected stable K512 locally and gathered the IDs. All six gathers are included. [Indexer patch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/attention-followup/atom-attention.patch#L145-L176)
- **MoE.** The measured chain includes the six routed contributions, the shared contribution and the final TP reduction. S8 used rank-local expert computation followed by ATOM all-reduce in Prefill. [MoE Prefill adapter](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/evidence/mega-tp-m2/m2-prefill-rank-local.patch)
- **Output projection.** The comparison covers the 20 large-shape `wo_a` calls in each chunk, with their downstream quantization. AFDEAPAC used BF16 `torch.bmm` and S8 used a tuned Triton grouped BMM. The second chunk also contained 19 bounded 128-row calls and one single-row call, which followed the fallback and sit outside this projection row. [AFDEAPAC output projection](https://github.com/AFDEAPAC/ATOM/blob/9abc75ea907781493783e756a1513373bac7ed64/atom/models/deepseek_v41/attention.py#L459-L481) · [S8 shape and tile dispatch](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/prefill/atom-prefill-dispatch.patch#L19-L49)

#### Decode · P50 GPU work per generated step

| Operator and S8 stage | AFDEAPAC (µs) | S8 (µs) | Reduction on rank 0 | Saved per rank (µs) |
|---|---:|---:|---:|---:|
| [Sparse attention + inverse RoPE · S3](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/sparse-attention/csa-hip-tp4.md#decode-split-count-sweep) | 1,208.25 | 536.92 | 55.56% | 668.36–672.77 |
| [Routed and shared experts through TP reduction · S1](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/fused-moe/fused-a8w4-moe-tp4.md#serving-dispatch) | 1,354.93 | 849.70 | 37.29% | 459.52–505.22 |
| [Grouped `wo_a` GEMV + FP8 quantization · S5](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/woa-m1-tp4.md#serving-profile) | 657.86 | 458.82 | 30.26% | 199.04–204.20 |
| [Stable K512 Indexer selection, including scratch reset · S2](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/indexer-topk/indexer-topk-tp4.md#decode-ballot) | 369.33 | 255.57 | 30.80% | 113.76–117.54 |
| [mHC/RMSNorm through Q/KV input projection · S7](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/qkv-input-tp4.md#what) | 1,094.47 | 1,087.89 | 0.60% | 6.58–13.59 |

- **Sparse attention and MoE.** S8 used 80 attention launches per replay against 118 on AFDEAPAC. In MoE, AFDEAPAC ran Gate/Up, Down and a separate Lamport TP all-reduce in each of 40 layers. S8 ran mixed-weight Gate/Up and fused Down+TP, reducing the count from 120 to 80. The MoE row starts after routing has produced IDs and weights. [S8 Gate/Up](https://github.com/luocheng25/aiter/blob/cdf48a3bd9546780f3b8fac62d0a42ec8a4ad5fb/aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/decode_a8w4.py#L1208) · [S8 Down and TP reduction](https://github.com/luocheng25/aiter/blob/cdf48a3bd9546780f3b8fac62d0a42ec8a4ad5fb/aiter/ops/flydsl/kernels/mega_moe_tp_gfx942/decode_tp.py#L665)
- **Output projection and Top-k.** S8 splits the grouped GEMV along K and quantizes its result while combining the partials. Its eight Wave-Ballot K512 calls cover four rows of width 16,384, three of 51,200 and one of 102,400. The long row requires one workspace reset. S8's selector-only P50 was 250.59 µs and the reset's own P50 was 4.86 µs. The table takes the median of their combined time per replay. [S8 Decode projection](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/dsv41_woa.py) · [S8 K512 launcher](https://github.com/TianHao65/ATOM/blob/e26da2ae6e2b7a85bd8cde2a9f67f8238a3f276f/atom/model_ops/deepseek_v41/ballot_topk.py#L35-L94)
- **Q/KV input projection.** This was the smallest positive difference. AFDEAPAC already used a gfx942 assembly mHC path in 37 of 40 attention input layers. The complete chain through `wqkv_a` took 0.60–1.24% less GPU time on S8 across ranks in this trace. [S8 single-wave reducer](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/input-projection/evidence/qkv_quant_reducer.py)

**Where AFDEAPAC led.** The 121 Prefill mHC/RMSNorm calls took **42.16 ms** on AFDEAPAC and **65.73 ms** on S8 (rank 0). The separate 40 Decode FFN mHC/RMSNorm calls took **581.68 µs** and **756.29 µs** respectively. Including all kernel families and gaps, the rank-0 GPU span was 545.88 → 401.21 ms across the two Prefill chunks and 7.774 → 6.491 ms per median Decode replay. A GPU span measures the interval from the first kernel start to the last kernel end. [Full breakdown](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/tp4-serving-comparison/operator-comparison.json)

### Perfetto

The native selections use the complete rank-0 traces. Prefill shows the first layer’s `wo_a` projection and FP8 quantization in the 8,192-row chunk. Decode shows the first layer’s experts after routing through TP reduction in M1 replay 13. Layer positions are inferred from model order. The blue area spans the selected launches. The Slices table also lists the enclosing forward annotation. The capture manifest retains the importer’s overlapping-event diagnostics and verifies the individual GPU slices against their original timestamps. [Original four-rank traces and attribution code](https://github.com/TianHao65/ATOM/tree/ddb44305e1674667d6b3d30d577c6f0264365a5f/perfetto/tp4-serving-comparison) · [Native selections](https://raw.githubusercontent.com/TianHao65/ATOM/ddb44305e1674667d6b3d30d577c6f0264365a5f/perfetto/tp4-serving-comparison/capture-manifest.json) · [SHA-256 manifest](https://raw.githubusercontent.com/TianHao65/ATOM/ddb44305e1674667d6b3d30d577c6f0264365a5f/perfetto/tp4-serving-comparison/SHA256SUMS)

#### Prefill output projection

**AFDEAPAC**

![AFDEAPAC Prefill output projection](https://raw.githubusercontent.com/TianHao65/ATOM/ddb44305e1674667d6b3d30d577c6f0264365a5f/perfetto/tp4-serving-comparison/prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fddb44305e1674667d6b3d30d577c6f0264365a5f%2Fperfetto%2Ftp4-serving-comparison%2Fafdeapac.rank0.trace.json.gz&visStart=5937209609835193&visEnd=5937209612335193&table=slice&ts=5937209610304230&dur=1545006)

**S8**

![S8 Prefill output projection](https://raw.githubusercontent.com/TianHao65/ATOM/ddb44305e1674667d6b3d30d577c6f0264365a5f/perfetto/tp4-serving-comparison/prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fddb44305e1674667d6b3d30d577c6f0264365a5f%2Fperfetto%2Ftp4-serving-comparison%2Fs8.rank0.trace.json.gz&visStart=5938362436672897&visEnd=5938362439172897&table=slice&ts=5938362437541715&dur=739403)

#### Decode experts and TP reduction

**AFDEAPAC**

![AFDEAPAC Decode experts and TP reduction](https://raw.githubusercontent.com/TianHao65/ATOM/ddb44305e1674667d6b3d30d577c6f0264365a5f/perfetto/tp4-serving-comparison/decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fddb44305e1674667d6b3d30d577c6f0264365a5f%2Fperfetto%2Ftp4-serving-comparison%2Fafdeapac.rank0.trace.json.gz&visStart=5937210246418856&visEnd=5937210246538856&table=slice&ts=5937210246461876&dur=17999)

**S8**

![S8 Decode experts and TP reduction](https://raw.githubusercontent.com/TianHao65/ATOM/ddb44305e1674667d6b3d30d577c6f0264365a5f/perfetto/tp4-serving-comparison/decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2Fddb44305e1674667d6b3d30d577c6f0264365a5f%2Fperfetto%2Ftp4-serving-comparison%2Fs8.rank0.trace.json.gz&visStart=5938362966847212&visEnd=5938362966967212&table=slice&ts=5938362966896472&dur=11759)

## Validation

### GSM8K

Both stacks ran the full `openai/gsm8k` test split on node 34, GPUs 0–3, using 3-shot prompts, greedy decoding at temperature 0, C1 and a 256-token cap. The AFDEAPAC and S8 evaluations ran independently on the same cards. The S8 checkpoint, serving flags, image, 18 source overlays and kernel dependencies matched its performance configuration. The 1,319 prompts and targets matched by hash, and each filter scored each question exactly once. [Evaluation protocol](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/tp4-serving-comparison/gsm8k-protocol.json) · [Aggregate and dispatch audit](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/tp4-serving-comparison/gsm8k.json)

| Stack | Strict match | Flexible extract |
|---|---:|---:|
| AFDEAPAC | 1,215/1,319 (92.12%) | 1,216/1,319 (92.19%) |
| S8 | 1,218/1,319 (92.34%) | 1,217/1,319 (92.27%) |

S8 answered three more questions correctly under strict match and one more under flexible extract. On strict match, 31 questions were correct only on S8 and 28 only on AFDEAPAC. The two stacks produced identical visible text on 270 questions. PTL qualified in all 248 AFDEAPAC and 225 S8 samples. Ten AFDEAPAC samples saw another GPU context during loading. Both scoring windows had zero sampled external contexts. [Per-question scores and output hashes](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/tp4-serving-comparison/gsm8k-per-question.csv.gz) · [PTL receipts](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/tp4-serving-comparison/gsm8k-ptl.jsonl.gz)

### Target shapes and serving checks

- **Prefill coverage.** GSM8K's longest prompt was 922 tokens. S8 used the original Prefill Indexer and output projection on those prompts. The 100K profiles verified dispatch on the two large shapes. A separate PTL-qualified TP4 parity test used S8's actual scorer and in-place ID gather on 128-token pages. At 8,192 × 49,024 and 2,048 × 50,048 it matched all **4,194,304** and **1,048,576** stable K512 IDs on each rank, including padded rows. The same test reproduced the stable reference on graph replay at all three Decode Ballot widths. One VRAM-only sample appeared 1.97 s after the numerical results were written. [Indexer numerical checks](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/tp4-serving-comparison/indexer-numerics.json) · [Test source](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/tp4-serving-comparison/verify_indexer.py)
- **Prefill projection accuracy.** Across six checkpoint layers and both large shapes, the existing target-shape test measured a maximum BF16 relative RMSE of `3.77e-5` and dequantized FP8 relative RMSE of `2.87e-4`. All padded outputs were zero. [Projection numerical checks](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/operators/output-projection/evidence/prefill/prefill-woa.json)
- **Timed serving and profiling.** The arithmetic smoke check passed on both stacks. The eight timed prompt hashes, cache hits and output lengths matched. One of eight SSE output hashes matched. All **61 AFDEAPAC** and **55 S8** benchmark PTL samples qualified. The separate profile sessions had 19 and 20 qualifying monitor samples respectively. On S8 the closest PTL reads bracketed the short captured request. The monitors saw zero external contexts during serving timing and profiling. [Paired request evidence](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/tp4-serving-comparison/paired-serving.json) · [Four-rank profile receipts](https://github.com/TianHao65/ATOM/blob/1dab1e3737f7250910ffd08cc9210f61592eb042/evidence/tp4-serving-comparison/profile-receipts.json)
