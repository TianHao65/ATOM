<a name="december-24-integration-repeat-on-mi308x"></a>

# Combined decode optimizations on MI308X

**200.55 output tok/s** on four MI308X GPUs. The integrated build delivers **44.59% more throughput than official main** and **58.33% more than the original ATOM build (S0)**.

MI308X × 4 · TP4 · C1 · 100,000 input · 89,984 cached · 1,500 output · DSpark off · P50 latencies

| Metric | [S0](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json) | [main](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/pr-main-20261224.md#stable-starts) | [Latest](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/integrated-20261224.md) |
|---|---:|---:|---:|
| Output<br>tok/s | 126.67 | 138.70 | **200.55** |
| TTFT ms | 613.67 | 581.52 | **398.80** |
| TPOT ms | 7.411 | 6.817 | **4.726** |
| QPS | 0.08445 | 0.09247 | **0.13370** |
| E2E (s) | 11.727 | 10.802 | **7.486** |

| Change | Latest vs. S0 | Latest vs. main |
|---|---:|---:|
| tok/s & QPS | **+58.33%** | **+44.59%** |
| TTFT | −35.01% | −31.42% |
| TPOT | −36.24% | −30.68% |
| E2E | −36.16% | −30.69% |

S0 is the unoptimized build. Official main is ROCm/ATOM [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522). Latest is the tested integration of `ca1512a` (ATOM) and `620b037` (AITER). All builds used the same eight inputs. GPU sets, software versions, expert formats and warmups differed. S0 retains the slow first request (1.46 s TTFT). [Compare the three configurations](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#original-atom-and-latest-build)

## What changed

| Comparison | Baseline → optimized | What it measures |
|---|---:|---|
| [Mixed experts and fused TP reduction](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/fused-moe/fused-a8w4-moe-tp4.md#end-to-end-serving) | 126.67 → **134.85 tok/s** (+6.46%) | S0 → S1 keeps routed weights in MXFP4 and combines the Down projection with TP reduction |
| [Three to five Q/KV operations](../../../reports/serving/integrated-20261218/README.md) | 158.77 → **163.56 tok/s** (+3.02%) | Fold Q/KV RMSNorm and FP8 query quantization into the kernel that projects Q, applies RoPE and writes KV |
| [Input and output projections](../../../reports/serving/integrated-20261223/README.md) | 187.91 → **197.66 tok/s** (+5.19%) | Dedicated `wqkv_a` and fused `wo_b` with the five-operation Q/KV kernel present in both builds |
| [Q/KV prefetch only](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/integrated-20261224.md#benchmarking-and-profiling) | 193.59 → **194.96 tok/s** (+0.71%) | Start the weight reads inside the existing fused kernel |
| [Prefetch, packed mHC, FP8 reuse and K512](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/integrated-20261224.md) | 193.59 → **200.55 tok/s** (+3.60%) | Reuse packed attention weights, the GateUp input and Indexer candidates alongside Q/KV prefetch |

Read each row against its own control. Other changes between builds include sparse attention, the Indexer, Engram and routing. The projection build is the control for the last two rows. It measured 197.66 tok/s on GPUs 0–3 and 193.59 tok/s on GPUs 2–5. The combined gain includes prefetch. The percentages do not add up to the full-stack gain.

<details>
<summary>Matched serving comparisons for the projections and the combined build</summary>

| Serving metric | [Projection pair](../integrated-20261223/README.md) | [Combined build](performance.json) |
|---|---:|---:|
| Output (tok/s) | 187.91 → **197.66** (+5.19%) | 193.59 → **200.55** (+3.60%) |
| TTFT P50 (ms) | 394.97 → **395.67** (+0.18%) | 399.39 → **398.80** (−0.15%) |
| TPOT P50 (ms) | 5.051 → **4.788** (−5.19%) | 4.899 → **4.726** (−3.54%) |
| QPS (req/s) | 0.125273 → **0.131771** (+5.19%) | 0.129061 → **0.133703** (+3.60%) |
| E2E P50 (s) | 7.966 → **7.575** (−4.91%) | 7.743 → **7.486** (−3.32%) |

Each column uses its own baseline. The projection comparison averaged two starts per build on GPUs 0–3. The combined comparison used the stable repeat on GPUs 2–5. Its first reference start exceeded the 5% TTFT variation limit. The projection build reached **197.66 tok/s**, up **56.04%** from S0 across the two stacks.

</details>

At TP4 and concurrency 1 with DSpark disabled, the stable matched repeat improved from **193.59 to 200.55 output tokens/s (+3.60%)**. The full report covers all six starts, including the first reference start that exceeded the TTFT variation limit.

[Full report, validation and reproduction](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/integrated-20261224.md) · [Evaluation guide](../../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Dashboard JSON](../../../dashboard.json)

[Performance JSON](performance.json) · [GSM8K scores](gsm8k.json) · [Workbook](integrated.xlsx)

[Implementation and tree checks](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/evidence/integrated-20261224/reproduce.md) · [Module analysis](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#module-timings)
