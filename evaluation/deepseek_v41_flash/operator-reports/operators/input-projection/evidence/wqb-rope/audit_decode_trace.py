"""Measure the Decode wq_b → RoPE/window chains in original Chrome traces."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median


DECODE_M1 = "decode[bs=1 tok=1 d=1]"


def span(first, last):
    return last["ts"] + last["dur"] - first["ts"]


def audit(trace_path):
    with gzip.open(trace_path, "rt") as file:
        trace = json.load(file)
    queues = defaultdict(list)
    for event in trace["traceEvents"]:
        if event.get("cat") == "kernel":
            queues[(event["pid"], event["tid"])].append(event)
    for queue in queues.values():
        queue.sort(key=lambda event: event["ts"])

    samples = []
    for scope in trace["traceEvents"]:
        if scope.get("cat") != "gpu_user_annotation" or scope.get("name") != DECODE_M1:
            continue
        begin, end = scope["ts"], scope["ts"] + scope["dur"]
        kernels = [
            k for k in queues[(scope["pid"], scope["tid"])] if begin - .001 <= k["ts"] < end + .001
        ]
        split_indices = [
            i for i, k in enumerate(kernels) if "sparse_attn_v4_split_stage" in k["name"]
        ]
        if not split_indices:
            continue
        if len(split_indices) != 40:
            raise ValueError(f"{trace_path}: expected 40 Decode attention layers")

        chains = []
        for i in split_indices:
            recent = kernels[max(0, i - 7):i]
            gemm_indices = [k for k, launch in enumerate(recent) if "kernel_gemm" in launch["name"]]
            if not gemm_indices:
                raise ValueError(f"{trace_path}: no wq_b preceding Decode CSA")
            q_index = gemm_indices[-1]
            window = [launch for launch in recent[q_index + 1:] if launch["name"] == "_rope_window_kernel"]
            if len(window) > 1:
                raise ValueError(f"{trace_path}: two window launches follow one Q projection")
            chains.append([recent[q_index], *window])
        windows = sum(len(chain) - 1 for chain in chains)
        if windows not in (0, 40):
            raise ValueError(f"{trace_path}: mixed window launch paths across layers ({windows})")

        samples.append({
            "start_us": begin,
            "graph_span_us": span(kernels[0], kernels[-1]),
            "gemm_work_us": sum(chain[0]["dur"] for chain in chains),
            "window_work_us": sum(chain[1]["dur"] for chain in chains if len(chain) == 2),
            "window_launches": windows,
            "chain_work_us": sum(k["dur"] for chain in chains for k in chain),
            "chain_span_us": sum(span(chain[0], chain[-1]) for chain in chains),
            "first_gemm_and_window": [
                {"name": k["name"], "ts_us": k["ts"], "duration_us": k["dur"],
                 "grid": k.get("args", {}).get("grid")} for k in chains[0]
            ],
        })
    if len(samples) != 24:
        raise ValueError(f"{trace_path}: expected 24 Decode replays, got {len(samples)}")
    samples.sort(key=lambda item: item["start_us"])
    keys = ("graph_span_us", "gemm_work_us", "window_work_us", "chain_work_us", "chain_span_us")
    return {
        "file": str(trace_path),
        "sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "rank": trace["distributedInfo"]["rank"],
        "replays": len(samples),
        "chains_per_replay": 40,
        "window_launches_per_replay": sorted({s["window_launches"] for s in samples}),
        "p50": {key: median(s[key] for s in samples) for key in keys},
        "replay_13": samples[12],
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    options = parser.parse_args()
    print(json.dumps([audit(path) for path in options.traces], indent=2))


if __name__ == "__main__":
    main()
