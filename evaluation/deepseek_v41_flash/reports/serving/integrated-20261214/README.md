<a name="integrated-serving--deepseek-v41-flash-1017"></a>

# DeepSeek-V4.1-Flash-1017 · Three-operation query fusion

[Ordered input and fused output projections](../../serving/integrated-20261223/README.md) · [Decode structure](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md)

[Evaluation guide](../../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Workbook](integrated.xlsx) · [Performance JSON](performance.json) · [Per-start CSV](timings.csv) · [Requests](requests.csv) · [PTL samples](ptl.jsonl.gz)

| Metric | Unit | **Pooled · 16 requests** | Primary · 8 | Restart · 8 |
|---|---|---:|---:|---:|
| TTFT P50 | ms | **399.53** | 399.58 | 399.42 |
| TPOT P50 | ms/token | **5.875** | 5.933 | 5.874 |
| E2E P50 | s | **9.205** | 9.292 | 9.202 |
| Total QPS | req/s | **0.107747** | 0.107559 | 0.107936 |
| QPS per GPU | req/s | **0.026937** | 0.026890 | 0.026984 |
| Output | tokens/s | **161.62** | 161.34 | 161.90 |

## Tested configuration

[ATOM ab924e22](https://github.com/TianHao65/ATOM/commit/ab924e224e88e72de45c2634551e44223db4bd47) and [AITER 0077ce21](https://github.com/TianHao65/aiter/commit/0077ce2197d28d671554e3a22891637644946f98) ran on four AMD Instinct MI308X GPUs with TP4, C1 and PTL `Enabled / VECTOR,F8`. The [launcher](../../../server_tp4.sh) applied 23 provider files to the image's AITER base `e62e1a7e`. The [checkpoint](https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/tree/97cc9b32c970864edce0f3fc186d3042b04e3a36) used BF16 KV, FP8 Indexer cache, MXFP4 routed experts and a shared FP8 expert. DSpark and MTP were off.

The measured build uses the three-operation query kernel. The [#4386 five-operation results](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/README.md) use a different ATOM base, AITER revision and MoE configuration. These measurements cannot isolate the effect of that PR.

## Measurement

Each fresh server primed a 90,000-token prefix and warmed up with a full-size request. Each of the eight timed requests per server had 100,000 input tokens, 89,984 cache hits and 1,500 generated tokens. The two runs used the same eight suffix seeds. All eight pairs had matching input and output hashes.

The pooled latency is the median of 16 individual requests. Throughput is 24,000 generated tokens divided by 148.496267 seconds of measured service. The denominator excludes startup, warmup and restart time. The independent restart changed E2E by −0.96% and output throughput by +0.35%.

## Validation

Both runs passed the timing audit. Each latency CV stayed below 5% and the maximum gap between streamed content chunks stayed below 100 ms. The two timed windows contained 34 and 33 GPU samples with no observed foreign context. PTL was verified before, during and after both runs. The servers and ports were released.

**Integrated GSM8K is pending.** The arithmetic smoke check passed. The [three-version GSM8K scores](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/README.md#validation) cover the separate operator study only.
