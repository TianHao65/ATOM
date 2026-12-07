"""Infer full-prefix CSA eligibility from complete C1 GSM8K serving logs."""

import ast
import json
import re


ARRIVAL = re.compile(r"Request (\d+) arrived, input tokens: (\d+)")
PREFILL = re.compile(
    r"Scheduled prefill batch: 1 reqs, (\d+) new tokens "
    r"\(done: (\[.*?\]), new: (\[.*?\])\), req_ids: (\(.*?\))"
)
TOPK = 512
WINDOW = 128


def infer_full_prefix_coverage(preceding, scored, model_config, expected=1319):
    """Score only shape eligibility, using the pinned ATOM CSR contracts."""
    startup = preceding.decode(errors="replace")
    log = scored.decode(errors="replace")
    text_config = model_config.get("text_config", model_config)
    ratios = text_config["compress_ratios"][:text_config["num_hidden_layers"]]
    decoder_start = max(text_config["kv_source_layer_ids"])
    ratio_one_layers = [i for i in range(decoder_start, len(ratios) - 1) if ratios[i] == 1]
    required = (
        "'enable_decoder_swa_bounded_replay': True",
        "'enable_encoder_swa_bounded_replay': True",
        "'kv_cache_dtype': 'bf16'",
        "'speculative_config': None",
        "'data_parallel_size': 1",
        "'tensor_parallel_size': 4",
        "'kv_transfer_config': '{}'",
        "Decoder SWA bounded replay:",
    )
    if (not all(marker in startup for marker in required)
            or (text_config["index_topk"], text_config["sliding_window"],
                text_config["num_attention_heads"]) != (TOPK, WINDOW, 64)
            or set(ratios[:decoder_start]) != {0, 2}
            or not ratio_one_layers):
        raise ValueError("Coverage requires the S8 BF16 TP4 C1 Prefill configuration")

    arrivals = [(int(req), int(tokens)) for req, tokens in ARRIVAL.findall(log)]
    prompts = dict(arrivals)
    prefill = {}
    for total, done, new, keys in PREFILL.findall(log):
        request, = ast.literal_eval(keys)
        start, = json.loads(done)
        rows, = json.loads(new)
        if request in prefill or rows != int(total) or rows < WINDOW:
            raise ValueError("Expected one complete, at least 128-row step per request")
        prefill[request] = (start, rows)
    completions = re.findall(r'"POST /v1/completions HTTP/[^ ]+" (\d+)', log)
    if (not expected == len(arrivals) == len(prompts) == len(prefill)
            == log.count("Scheduled prefill batch: ")
            or completions != ["200"] * expected
            or prompts != {request: start + rows for request, (start, rows) in prefill.items()}):
        raise ValueError("Scored log does not establish the full C1 finishing Prefill schedule")

    # One logged forward per arriving prompt. On any prefix hit the encoder's
    # StateTransfer.replay rebuilds state, so cached_until is zero. A positive
    # replay floor can only reduce the old-window term in _indptr_scan.
    encoder_bound = max(
        min((pos + 1) // 2, TOPK) + max(start - max(pos - WINDOW + 1, 0), 0)
        for start, rows in prefill.values()
        for pos in range(start, start + rows)
    )
    # DecoderGraph uses one 128-row tail per finishing prompt. The tail's SWA
    # floor is its first position and cached_until is zero. Its prefix counts
    # only compressed rows, reaching 512 in ratio-1 layers at position 511.
    tail_counts = [min(WINDOW, max(context - TOPK + 1, 0)) for context in prompts.values()]
    return {
        "complete_logged_prompts": expected,
        "scheduled_done_tokens_max": max(start for start, _ in prefill.values()),
        "context_max": max(prompts.values()),
        "encoder_ratio_2_prefix_slots_upper_bound": encoder_bound,
        "encoder_excluded_by_length": encoder_bound < TOPK,
        "ratio_1_bounded_replay_layers_zero_based": ratio_one_layers,
        "prompts_with_eligible_bounded_replay_rows": sum(count > 0 for count in tail_counts),
        "prompts_with_all_128_bounded_replay_rows_eligible": tail_counts.count(WINDOW),
        "eligible_rows_per_ratio_1_layer": sum(tail_counts),
        "eligible_query_layer_pairs_per_rank": sum(tail_counts) * len(ratio_one_layers),
        "basis": "Logged C1 schedule and ATOM CSR semantics. No device branch counter.",
    }
