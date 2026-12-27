# #4385 projection checks on MI308X

[ATOM e00fbfd3](https://github.com/ROCm/ATOM/commit/e00fbfd331c65dfd977481c72f95a46fee1c1fcb) · [AITER 130008b1](https://github.com/ROCm/aiter/commit/130008b1c226477b97acdcf0a54c7e162444ceb5) · DeepSeek-V4.1-Flash-1017-FP4PTPC `97cc9b32`

## Where the nine FP8 differences come from

I ran each TP4 shard sequentially on a single 80-CU MI308X with PTL `Enabled / VECTOR,F8`. I used all 40 checkpoint layers and four seeded BF16 input rows per shard and layer. This gives 640 single-token projections at `G=2, M=1, N=1024, K=4096`. The weights are real and the activations are synthetic.

| Comparison | Different FP8 bytes / 1,310,720 | Largest relative L2 after dequantization | Largest relative L2 at BF16 `wo_b` output |
|---|---:|---:|---:|
| Fused vs original BMM + AITER | 9 | 7.023e-4 | 1.613e-3 |
| Original vs FP64 reference | 7 | 7.023e-4 | 1.613e-3 |
| Fused vs FP64 reference | 6 | 1.830e-4 | 8.436e-4 |

The reference accumulates the grouped projection in FP64, rounds once to BF16 and uses the same AITER per-token quantizer. All paths use the checkpoint's FP8 `wo_b` shard through AITER's preshuffled GEMM. The last column measures the output before the TP all-reduce. Each error is the maximum over rows of the norm of the difference divided by the norm of the second row in the comparison.

The BF16 projections differed at 200 positions. Nine of those differences survived FP8 quantization, one per affected row. All 640 original and fused FP32 scales matched exactly. I also added the two FP32 partials, rounded to BF16 and passed that row through the original AITER quantizer. At identical BF16 inputs the fused quantizer matched **every byte and scale**. This isolates the observed differences to reduction order in this sample. Both projections can round differently from the FP64 reference.

The earlier layer 19 example reproduced on rank 0, seed 20485, column 441. The FP64 dot product was 0.7636720947921276, just above the BF16 midpoint 0.763671875. BMM returned 0.76171875 and the fused path returned 0.765625, rounding to FP8 codes representing 26 and 28 with the same scale. Here the fused value matched the reference. At rank 1, layer 11, seed 20486, the original matched the reference instead.

[All nine examples](differences.json) · [All 640 projections](precision.json) · [Reproduction script](check.py) · [GPU and revision](run.json) · [PTL samples](ptl.jsonl)

The script reads `/weights/model.safetensors.index.json` and writes `precision.json` in its working directory. Run it with the pinned ATOM checkout on `PYTHONPATH` and the stock AITER image recorded above. Two preliminary runs produced identical JSON. Each recorded one ambiguous process sample during teardown of its own Python PID. The published run kept the worker alive through the final sample and passed the ownership checks.

## Dispatch and graph replay

[22 CPU cases](https://github.com/ROCm/ATOM/blob/e00fbfd331c65dfd977481c72f95a46fee1c1fcb/tests/test_v41_attention_projection.py#L126-L260) exercise the real attention constructor and `_project_out` with stubbed GPU operations. Eligible Decode passes the original FP8 buffer and FP32 scale to `wo_b` as `[1,1,2048]` and `[1,1,1]`. The other 21 cases retain BMM and pass no external scale, including flag-off, single-row Prefill, tentative steps and incompatible quantization.

[32 projection tests](projection.log) passed as part of the [431-test CPU suite](cpu.log). [Three MI308X graph tests](graph.log) cover both split halves, one scale across groups, changed input, a zero row and BF16 peaks of `2^-121` and `2^-131`. The separate [native ATOM replay](../gsm8k/dispatch.json) checks which kernels actually ran in the service.
