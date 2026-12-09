# GSM8K sparse attention dispatch

**PTL was `Enabled / VECTOR,F8` on node 34, MI308X GPUs 0–3.** This separate replay ran GSM8K test question 0, with the same 3-shot prompt, greedy decoding, stop strings and 256-token cap as the full evaluation. The CSA switch was on. The profiler recorded all four TP ranks. [Capture and source revisions](coverage.json) · [PTL, occupancy and cleanup](ptl.json)

| Phase | Shape | HIP dispatch on each rank |
|---|---|---|
| Prefill | 551 prompt tokens, graph padded to 1,024; 40 layers | 39 unsplit calls used the contiguous-window-capable specialization. One bounded final-layer query used split attention and the fused inverse-RoPE combine. |
| Decode | C1, one active token per replay, 58 captured replays | Each replay ran 40 split attention calls. Two window-only layers used 8 splits, and 38 compressed-KV layers used 20 splits. All 2,320 combines fused inverse RoPE. |

The replay returned 58 tokens and stopped at a configured stop string. Its raw completion matched question 0 byte for byte in both full evaluations on node 52. Both arms returned `18` under strict-match and flexible-extract. Each rank ran HIP in both phases with zero separate inverse-RoPE kernels. The Prefill specialization checks each sliding window before using linear addressing. The trace identifies the specialization and cannot distinguish the per-window branch inside a launch. [Exact request and response](replay-example.json) · [Per-forward kernel counts](gpu-dispatch.json.gz) · [Prompt, response hashes and scores from question 0 in the full evaluations](scored-doc0.json)

The profiler ran on a separate server from the scored 1,319-question sessions. These counts describe question 0. Open the full traces for [rank 0](gsm8k-doc0.rank0.trace.json.gz), [rank 1](gsm8k-doc0.rank1.trace.json.gz), [rank 2](gsm8k-doc0.rank2.trace.json.gz) or [rank 3](gsm8k-doc0.rank3.trace.json.gz). [Verification script](verify.py) · [SHA-256 manifest](SHA256SUMS)
