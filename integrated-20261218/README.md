# ATOM #4386 · Integrated MI308X profiles

[Evaluation guide](https://github.com/TianHao65/ATOM/blob/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/deepseek-v4.1-flash-1017-evaluation-guide.md) · [Kernel code](https://github.com/TianHao65/ATOM/blob/d86f764caa4a0ba458ec0f9a162d0a0688b20f89/atom/model_ops/deepseek_v41/decode_query_window.py) · [Full trace hashes](SHA256SUMS) · [Capture manifest](capture-manifest.json)

Three operations at ATOM [`93687554`](https://github.com/TianHao65/ATOM/commit/93687554acd89688e7a642e4a041b88e83bb12da) and five at [`d86f764c`](https://github.com/TianHao65/ATOM/commit/d86f764caa4a0ba458ec0f9a162d0a0688b20f89) used the same AITER [`0077ce21`](https://github.com/TianHao65/aiter/commit/0077ce2197d28d671554e3a22891637644946f98) provider, MXFP4 routed experts and TP4 with DSpark disabled. The earlier [official-base study](../three-way/README.md) used different expert weights.

## Long context

On December 18, 2026, we captured a separate C1 request with 100,000 input tokens, 89,984 cache hits and 24 generated tokens on four MI308X GPUs. All four ranks completed 23 Decode replays. Each replay used the changed path in all 40 layers. Rank 0 spent **490.323 → 353.680 µs per step** on the query chain, down **27.87%**. The median span from first to last GPU kernel in the forward graph was **6.113 → 5.975 ms**. Use the guide for unprofiled, full-length request latency.

[Timings and dispatch](profile-100k.json) · [PTL receipts](profile-100k-ptl.jsonl.gz) · [All eight original traces](100k/) · [Position links](links.json)

These rank 0 views show layer 10 (index 9). Each pair uses the same time scale. The screenshots show a single example, while the timings above use the median of the per-step sums. Each link targets the first GPU kernel of the selection.

Perfetto reported 26 overlapping complete events on each rank 0 import. We kept the original timestamps and verified each highlighted GPU slice against the source file. The Prefill view after integration includes a 27 ns overlap with the next attention kernel. Only the three query kernels count toward the selected query work.

### Prefill before · Three operations

First 8,192-token chunk · 466.359 µs of GPU work. The ordinary path keeps Q/KV normalization with quantization, FP8 projection and RoPE/window writes separate.

![Prefill before · Three operations](prefill-before.png)

[Open prefill before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F135227dd8473c39cd1125ad4b64367645778d664%2Fintegrated-20261218%2F100k%2Fbefore.rank0.trace.json.gz&visStart=6699462936672843&visEnd=6699462938672843&table=slice&ts=6699462937439618&dur=40959)

### Prefill after · Five operations

First 8,192-token chunk · 471.920 µs of GPU work. The ordinary path keeps Q/KV normalization with quantization, FP8 projection and RoPE/window writes separate.

![Prefill after · Five operations](prefill-after.png)

[Open prefill after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F135227dd8473c39cd1125ad4b64367645778d664%2Fintegrated-20261218%2F100k%2Fafter.rank0.trace.json.gz&visStart=6699745408044146&visEnd=6699745410044146&table=slice&ts=6699745408808185&dur=41839)

### Decode before · Three operations

Replay 13 · 12.319 µs of GPU work. Separate dual normalization and FP8 Q quantization precede `wq_b_q_kv_lane`.

![Decode before · Three operations](decode-before.png)

[Open decode before in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F135227dd8473c39cd1125ad4b64367645778d664%2Fintegrated-20261218%2F100k%2Fbefore.rank0.trace.json.gz&visStart=6699463249298481&visEnd=6699463249388481&table=slice&ts=6699463249337321&dur=4400)

### Decode after · Five operations

Replay 13 · 8.679 µs of GPU work. One `qknr_kernel` call covers the full query chain.

![Decode after · Five operations](decode-after.png)

[Open decode after in Perfetto](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FTianHao65%2FATOM%2F135227dd8473c39cd1125ad4b64367645778d664%2Fintegrated-20261218%2F100k%2Fafter.rank0.trace.json.gz&visStart=6699745718863088&visEnd=6699745718953088&table=slice&ts=6699745718903749&dur=8679)

## GSM8K dispatch

On December 17 the same two integrated builds replayed the 551-token prompt for GSM8K question 0 and produced identical answers. All four ranks completed 58 single-row Decode replays. The query chain used 80 → 40 launches per step. Rank 0 GPU work fell from 496.142 to 354.521 µs per step (−28.54%). These separate profiles cover one question. The guide links the matched, unprofiled evaluations of all 1,319 questions.

[Dispatch](dispatch.json) · [Per-step timings](kernel-timings.json) · [PTL receipts](dispatch-ptl.jsonl.gz) · [All eight original traces](gsm8k/)
