# December 24 integration repeat on MI308X

**Original ATOM (S0)** · Dec 1 · **Official main and latest build** · Dec 24, 2026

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

**Official main** · ROCm/ATOM [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522), measured Dec 24. Both starts passed the stability checks. The latest integration saved **3.315 s** per request vs. main and **4.241 s** vs. S0 at the median.

All runs used the same eight inputs. GPU sets, software versions, expert precision and warmup differed. S0 includes the slow first request (1.46 s TTFT). [Compare the three configurations](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#original-atom-and-latest-build)

<details>
<summary>Same-day comparisons for the Dec 23 projections and Dec 24 integration</summary>

The Dec 23 build reached **197.66 tok/s (+56.04% vs. S0)**. The table below uses each day’s own control to isolate the additional changes.

| Serving metric | [Dec 23 · Projections](../integrated-20261223/README.md) | [Dec 24 · Latest](performance.json) |
|---|---:|---:|
| Output (tok/s) | 187.91 → **197.66** (+5.19%) | 193.59 → **200.55** (+3.60%) |
| TTFT P50 (ms) | 394.97 → **395.67** (+0.18%) | 399.39 → **398.80** (−0.15%) |
| TPOT P50 (ms) | 5.051 → **4.788** (−5.19%) | 4.899 → **4.726** (−3.54%) |
| QPS (req/s) | 0.125273 → **0.131771** (+5.19%) | 0.129061 → **0.133703** (+3.60%) |
| E2E P50 (s) | 7.966 → **7.575** (−4.91%) | 7.743 → **7.486** (−3.32%) |

Each column shows the same-day baseline → optimized result. Dec 23 averages two starts per build on GPUs 0–3. Dec 24 uses the stable repeat on GPUs 2–5.

</details>

At TP4 and concurrency 1 with DSpark disabled, the stable matched repeat improved from **193.59 to 200.55 output tokens/s (+3.60%)**. The full report covers all six starts, including the first reference start that exceeded the TTFT variation limit.

[Full report, validation and reproduction](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/serving/integrated-20261224.md) · [Evaluation guide](../../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Dashboard JSON](../../../dashboard.json)

[Performance JSON](performance.json) · [GSM8K scores](gsm8k.json) · [Workbook](integrated.xlsx)
