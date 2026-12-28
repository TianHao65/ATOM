# December 24 integration repeat on MI308X

MI308X × 4 · TP4 · C1 · 100,000 input tokens · 89,984 cached · 1,500 output · DSpark off

| Serving metric | [Dec 23 · Projections](../integrated-20261223/README.md) | [Dec 24 · Latest](performance.json) |
|---|---:|---:|
| Output (tok/s) | 187.91 → **197.66** (+5.19%) | 193.59 → **200.55** (+3.60%) |
| TTFT P50 (ms) | 394.97 → **395.67** (+0.18%) | 399.39 → **398.80** (−0.15%) |
| TPOT P50 (ms) | 5.051 → **4.788** (−5.19%) | 4.899 → **4.726** (−3.54%) |
| QPS (req/s) | 0.125273 → **0.131771** (+5.19%) | 0.129061 → **0.133703** (+3.60%) |
| E2E P50 (s) | 7.966 → **7.575** (−4.91%) | 7.743 → **7.486** (−3.32%) |

Each column shows the same-day baseline → optimized result. Dec 23 averages two starts per build on GPUs 0–3. Dec 24 uses the stable repeat on GPUs 2–5.

**Latest vs. Dec 23** · Throughput and QPS rose 1.47%, TPOT fell 1.31%, and E2E fell 1.17%. TTFT rose 0.79%. This comparison includes the change in GPUs.

At TP4 and concurrency 1 with DSpark disabled, the stable matched repeat improved from **193.59 to 200.55 output tokens/s (+3.60%)**. The full report covers all six starts, including the first reference start that exceeded the TTFT variation limit.

[Full report, validation and reproduction](https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/serving/integrated-20261224.md) · [Evaluation guide](../../../deepseek-v4.1-flash-1017-evaluation-guide.md) · [Dashboard JSON](../../../dashboard.json)

[Performance JSON](performance.json) · [GSM8K scores](gsm8k.json) · [Workbook](integrated.xlsx)
