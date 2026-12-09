# BF16 compressed sparse attention on MI308X

**PTL was `Enabled / VECTOR,F8` on GPU 4 of node 34.** All 54 monitor samples qualified and recorded zero external GPU contexts.

The baseline calls sparse attention and inverse RoPE from AFDEAPAC/ATOM `9abc75ea`. The candidate uses AFDEAPAC/aiter PR #2 at `e91b7ada`. The synthetic Q and KV fixtures use the FP4PTPC checkpoint’s RoPE and TP4 geometry. Decode is graph replay and Prefill is eager. Each standalone input runs on one GPU. [ATOM baseline](https://github.com/AFDEAPAC/ATOM/tree/9abc75ea907781493783e756a1513373bac7ed64) · [AITER candidate](https://github.com/TianHao65/aiter/tree/e91b7ada79204da24d50079cca7f8156d14d02af) · [Exact input fixture mounted at /bench-fixture](https://github.com/TianHao65/ATOM/blob/e73f961949a04e7ffe3a69fefa37b3bec6ecee3d/operators/sparse-attention/evidence/bench_atom_sparse_attention.py)

[Benchmark source](operator-benchmark.py) · [Per-round times and numerical differences](metrics.json) · [Read-only PTL and process receipts](operator-validation.json) · [JIT and GPU test output](operator-runtime.log)
