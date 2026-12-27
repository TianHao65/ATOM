#!/usr/bin/env python3
"""Measure eight C1 requests with a shared 90K prefix and report P50 latencies."""

import argparse
import asyncio
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import time

import aiohttp
import numpy as np


MODEL = "DeepSeek-V4.1-Flash-1017-FP4PTPC"
HOST = "127.0.0.1"
PORT = 28657
OUTPUT_TOKENS = 1_500
INPUT_TOKENS = 100_000
PREFIX_TOKENS = 90_000
PREFIX_SEED = 42
SUFFIX_SEED = 1000
TARGET_WARMUP_SEED = 999
REQUEST_INDICES = range(8)
TOKEN_LOW, TOKEN_HIGH = 16, 120_000
EXPECTED_CACHED_TOKENS = 89_984
TIMEOUT_SECONDS, CONNECT_TIMEOUT_SECONDS = 1800, 60
SMOKE_PROMPT = "What is 17 multiplied by 19? Give the final number."
PROMPT_TEXT = "Benchmark request using supplied token IDs."
PREFIX = np.random.default_rng(PREFIX_SEED).integers(TOKEN_LOW, TOKEN_HIGH, PREFIX_TOKENS).tolist()


def prompt_ids(index):
    suffix = np.random.default_rng(SUFFIX_SEED + index).integers(
        TOKEN_LOW, TOKEN_HIGH, INPUT_TOKENS - PREFIX_TOKENS
    ).tolist()
    return PREFIX + suffix


def input_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


async def request(session, url, model, ids, output_tokens, label, output_dir, seed=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT_TEXT}],
        "prompt_token_ids": ids,
        "max_tokens": output_tokens,
        "ignore_eos": True,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    started_utc = utc_now()
    started_unix = time.time()
    started = time.perf_counter()
    first = usage = finish_reason = request_id = http_status = None
    chunks = []
    content, reasoning = [], []
    finished = False
    try:
        async with session.post(url, json=body) as response:
            http_status = response.status
            if http_status != 200:
                raise RuntimeError(f"{label}: HTTP {http_status}: {(await response.text())[:1000]}")
            async for line in response.content:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    finished = True
                    break
                item = json.loads(data)
                if item.get("error"):
                    raise RuntimeError(str(item["error"]))
                request_id = item.get("id") or request_id
                if item.get("usage"):
                    usage = item["usage"]
                for choice in item.get("choices", []):
                    delta = choice.get("delta") or {}
                    content_delta = delta.get("content")
                    reasoning_delta = delta.get("reasoning_content") or delta.get("reasoning")
                    if content_delta or reasoning_delta:
                        received = time.perf_counter()
                        if first is None:
                            first = received
                        chunks.append(received - started)
                        if content_delta:
                            content.append(content_delta)
                        if reasoning_delta:
                            reasoning.append(reasoning_delta)
                    finish_reason = choice.get("finish_reason") or finish_reason
        ended = time.perf_counter()
        if not finished or usage is None:
            raise RuntimeError(f"{label}: incomplete stream or missing usage")
        if usage.get("prompt_tokens") != len(ids) or usage.get("completion_tokens") != output_tokens:
            raise RuntimeError(f"{label}: wrong token lengths: {usage}")
        if output_tokens > 1 and first is None:
            raise RuntimeError(f"{label}: missing generated content or reasoning")
        failure = None
    except Exception as error:
        ended = time.perf_counter()
        failure = error

    finished_unix = time.time()
    output = json.dumps(["".join(content), "".join(reasoning)], ensure_ascii=False).encode()
    row = {
        "label": label,
        "status": "succeeded" if failure is None else "failed",
        "request_id": request_id,
        "model": model,
        "http_status": http_status,
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "started_unix": started_unix,
        "finished_unix": finished_unix,
        "start_s": started,
        "first_s": first,
        "end_s": ended,
        "content_chunk_offsets_s": chunks,
        "input_tokens": len(ids),
        "output_tokens": output_tokens,
        "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
        "finish_reason": finish_reason,
        "stream_done": finished,
        "usage": usage,
        "e2e_ms": (ended - started) * 1000,
        "ttft_ms": None if first is None else (first - started) * 1000,
        "tpot_ms": None if output_tokens <= 1 or first is None else (ended - first) * 1000 / (output_tokens - 1),
        "suffix_seed": seed,
        "input_ids_sha256": input_hash(ids),
        "output_sha256": hashlib.sha256(output).hexdigest() if failure is None else None,
        "output_bytes": len(output) if failure is None else None,
    }
    if failure is not None:
        row["error"] = str(failure)
    with (output_dir / "requests.jsonl").open("a", encoding="utf-8") as output:
        output.write(json.dumps(row) + "\n")
    if failure is not None:
        raise failure
    return row


async def benchmark(args):
    args.out.mkdir(parents=True, exist_ok=False)
    url = f"http://{args.host}:{args.port}/v1/chat/completions"
    execution = {
        "url": url,
        "model": args.model,
        "tensor_parallel_size": 4,
        "concurrency": 1,
        "input_tokens": INPUT_TOKENS,
        "output_tokens": args.output_tokens,
        "prefix_tokens": PREFIX_TOKENS,
        "prefix_seed": PREFIX_SEED,
        "suffix_seeds": [SUFFIX_SEED + index for index in REQUEST_INDICES],
        "token_id_range": [TOKEN_LOW, TOKEN_HIGH],
        "prefix_ids_sha256": input_hash(PREFIX),
        "warmup": {
            "smoke_max_tokens": 512, "reasoning_effort": 1, "prefix_output_tokens": 1,
            "target_shape_suffix_seed": TARGET_WARMUP_SEED,
            "target_shape_output_tokens": args.output_tokens,
        },
        "request_options": {
            "ignore_eos": True, "temperature": 0.0, "top_p": 1.0, "stream": True,
            "stream_options": {"include_usage": True},
        },
        "metrics": {
            "ttft": "request start to first nonempty content or reasoning delta",
            "tpot": "(end of SSE stream minus first nonempty delta) / (output tokens - 1)",
            "e2e": "request start through SSE [DONE]",
            "output_sha256": "UTF-8 JSON array of fully assembled content and reasoning strings",
        },
    }
    (args.out / "WORKLOAD.json").write_text(json.dumps(execution, indent=2) + "\n", encoding="utf-8")
    timeout = aiohttp.ClientTimeout(
        total=TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS, sock_read=TIMEOUT_SECONDS
    )
    async with aiohttp.ClientSession(timeout=timeout) as session:
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": SMOKE_PROMPT}],
            "temperature": 0.0,
            "max_tokens": 512,
            "reasoning_effort": 1,
        }
        async with session.post(url, json=body) as response:
            smoke = await response.json()
            (args.out / "smoke-response.json").write_text(
                json.dumps(smoke, indent=2) + "\n", encoding="utf-8"
            )
            if response.status != 200 or not smoke.get("choices"):
                raise RuntimeError(f"Model smoke failed: {smoke}")
            answer = smoke["choices"][0].get("message", {}).get("content") or ""
            if "323" not in answer:
                raise RuntimeError(f"Model smoke did not return 323: {smoke}")
        await request(session, url, args.model, PREFIX, 1, "shared-prefix-warmup-c1", args.out)
        warmup = await request(
            session, url, args.model, prompt_ids(TARGET_WARMUP_SEED - SUFFIX_SEED), args.output_tokens,
            "target-shape-warmup-c1", args.out, seed=TARGET_WARMUP_SEED,
        )
        if warmup["cached_tokens"] != EXPECTED_CACHED_TOKENS:
            raise RuntimeError("Target-shape warmup did not hit the expected cached prefix")
        semaphore = asyncio.Semaphore(1)

        async def one(index):
            ids = prompt_ids(index)
            async with semaphore:
                return await request(
                    session, url, args.model, ids, args.output_tokens,
                    f"c1-r{index}", args.out, seed=SUFFIX_SEED + index,
                )

        rows = await asyncio.gather(*(one(index) for index in REQUEST_INDICES))
    if any(row["cached_tokens"] is None for row in rows):
        raise RuntimeError("Missing cache telemetry; cache rate cannot be verified")
    rates = [row["cached_tokens"] / row["input_tokens"] for row in rows]
    span = max(row["end_s"] for row in rows) - min(row["start_s"] for row in rows)
    summary = {
        "concurrency": 1,
        "tensor_parallel_size": 4,
        "model": args.model,
        "succeeded": len(rows),
        "input_tokens": INPUT_TOKENS,
        "output_tokens": args.output_tokens,
        "ttft_ms": statistics.median(row["ttft_ms"] for row in rows),
        "tpot_ms": statistics.median(row["tpot_ms"] for row in rows),
        "e2e_ms": statistics.median(row["e2e_ms"] for row in rows),
        "stat": "P50",
        "qps_total": len(rows) / span,
        "qps_per_gpu": len(rows) / span / 4,
        "output_tokens_per_s": sum(row["output_tokens"] for row in rows) / span,
        "cache_rate_mean": statistics.mean(rates),
        "cache_rate_min": min(rates),
        "cache_rate_max": max(rates),
        "duration_s": span,
        "cache_target_met": all(row["cached_tokens"] == EXPECTED_CACHED_TOKENS for row in rows),
    }
    (args.out / "BENCHMARK.json").write_text(json.dumps([summary], indent=2) + "\n", encoding="utf-8")
    with (args.out / "metrics.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["cache_target_met"]:
        raise RuntimeError("Expected exactly 89,984 cached tokens on all eight requests")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--output-tokens", type=int, default=OUTPUT_TOKENS)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.check_inputs:
        print(json.dumps({f"c1-r{index}": input_hash(prompt_ids(index)) for index in REQUEST_INDICES}, indent=2))
        return
    if args.out is None:
        parser.error("--out is required for a benchmark")
    if not 1 <= args.port <= 65535 or args.output_tokens < 2:
        parser.error("port must be in 1..65535 and output length must allow TPOT measurement")
    asyncio.run(benchmark(args))


if __name__ == "__main__":
    main()
