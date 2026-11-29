# MI308X operator reports

**The reported benchmarks used AMD GPUs with PTL `Enabled / VECTOR,F8`.**
Each report starts with the tested devices and their PTL readbacks.

| Report | Tested workloads |
|---|---|
| [Indexer top-k](operators/indexer-topk/indexer-topk-tp4.md) | DeepSeek-V4.1-Flash-1017 TP4 C1, stable K=512, 100K/150 serving and 100K/24 profiling |
| [CSA sparse attention and inverse RoPE](operators/sparse-attention/csa-hip-tp4.md) | DeepSeek-V4.1-Flash-1017 TP4 C1, 100K/150 serving, 100K/24 profiling and isolated Decode batches 1/4/8 |
| [Luocheng fused A8W4 MoE](operators/fused-moe/luocheng-a8w4-moe.md) | DeepSeek-V4.1-Flash-1017-FP4PTPC TP4 C1, fused E385/K7 M=1 operator, 100K/150 serving and 100K/24 profiling |
