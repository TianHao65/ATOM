#!/usr/bin/env python3
"""Locate the twenty M2048 attention wo_b reductions per rank."""

import argparse
import gzip
import hashlib
import importlib.util
import json
from decimal import Decimal
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
PROJECTION_AUDIT = PROJECT / "atom_v41_attention_projection_20261204/analysis/compare_serving.py"
spec = importlib.util.spec_from_file_location("projection_audit", PROJECTION_AUDIT)
projection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(projection)


def find_rank(trace_path, kernel):
    with gzip.open(trace_path, "rt") as stream:
        trace = json.load(stream, parse_float=Decimal)
    scopes = [
        (scope, kernels) for scope, kernels in projection.CSA.phases(trace["traceEvents"])
        if scope["name"].startswith("prefill[bs=1 tok=1952/2048 ctx=100000 ")
    ]
    if len(scopes) != 1:
        raise RuntimeError(f"Expected one M2048 serving chunk in {trace_path}, got {len(scopes)}")
    scope, kernels = scopes[0]
    tracks, indices = projection.timelines(kernels)
    calls = []
    for first, _, gemm in projection.prefill_outputs(kernels):
        if projection.WOA_TRITON not in first["name"]:
            continue
        track = tracks[(gemm["pid"], gemm["tid"])]
        reduce = track[indices[id(gemm)] + 1]
        if kernel not in reduce["name"]:
            raise RuntimeError(f"Expected {kernel} after a target wo_b in {trace_path}, got {reduce['name']}")
        calls.append({
            "wo_b_ns": int(gemm["ts"] * 1000),
            "reduce_ns": int(reduce["ts"] * 1000),
            "reduce_duration_ns": int(reduce["dur"] * 1000),
            "name": reduce["name"],
        })
    if len(calls) != 20:
        raise RuntimeError(f"Expected 20 M2048 wo_b reductions in {trace_path}, got {len(calls)}")
    return {
        "rank": trace["distributedInfo"]["rank"],
        "trace_name": trace_path.name,
        "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "scope": scope["name"],
        "count": len(calls),
        "gpu_work_us": sum(call["reduce_duration_ns"] for call in calls) / 1000,
        "calls": calls,
    }


def collect(directory, kernel):
    ranks = [find_rank(trace, kernel) for trace in sorted(directory.glob("rank_*/*.trace.json.gz"))]
    if [row["rank"] for row in ranks] != [0, 1, 2, 3]:
        raise RuntimeError(f"Expected four TP4 traces in {directory}")
    return ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="trace directory of control")
    parser.add_argument("--candidate", type=Path, help="trace directory of M2048 RCCL candidate")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = collect(args.baseline, "cross_device_reduce_2stage")
    result = {"baseline": baseline}
    if args.candidate:
        candidate = collect(args.candidate, "ncclDevKernel_Generic_4")
        result["candidate"] = candidate
        result["rank_changes_us"] = [b["gpu_work_us"] - a["gpu_work_us"]
                                     for a, b in zip(baseline, candidate, strict=True)]
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
