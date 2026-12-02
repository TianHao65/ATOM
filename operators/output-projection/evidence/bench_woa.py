#!/usr/bin/env python3
"""Graph benchmark for the rank-local V4.1 M=1 grouped output projection."""

import argparse
import functools
import hashlib
import json
from pathlib import Path
from statistics import median
import struct

import torch
import triton

from dsv41_woa import GROUPS, INPUT, OUTPUT, woa_m1


LAYER_COUNT = 40
TP_SIZE = 4
CONFIGS = (
    (2, 4096, 1), (2, 4096, 4), (4, 4096, 4), (8, 4096, 4), (16, 4096, 8),
    (4, 2048, 4), (8, 2048, 4), (16, 2048, 4),
    (4, 1024, 4), (8, 1024, 4), (16, 1024, 4),
    (8, 512, 4),
)


def load_tp_slice(path, key, rank, rows, cols, tag, dtype):
    with path.open("rb") as shard:
        header_size = struct.unpack("<Q", shard.read(8))[0]
        meta = json.loads(shard.read(header_size))[key]
        if meta["shape"] != [TP_SIZE * rows, cols] or meta["dtype"] != tag:
            raise ValueError(f"Unexpected checkpoint tensor for {key}: {meta}")
        shard.seek(8 + header_size + meta["data_offsets"][0] + rank * rows * cols)
        data = bytearray(shard.read(rows * cols))
    if len(data) != rows * cols:
        raise ValueError(f"Truncated checkpoint tensor: {key}")
    return torch.frombuffer(data, dtype=torch.uint8).view(dtype).reshape(rows, cols)


def load_weights(model, rank):
    from atom.model_ops.blockscale import dequantize_fp8_weight

    config = model / "config.json"
    index = model / "model.safetensors.index.json"
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (config, index)}
    index = json.loads(index.read_text())["weight_map"]
    weights = []
    for layer in range(LAYER_COUNT):
        prefix = f"layers.{layer}.attn.wo_a"
        w_key, s_key = f"{prefix}.weight", f"{prefix}.scale"
        w = load_tp_slice(
            model / index[w_key], w_key, rank, GROUPS * OUTPUT, INPUT,
            "F8_E4M3", torch.float8_e4m3fn,
        ).cuda()
        s = load_tp_slice(
            model / index[s_key], s_key, rank, GROUPS * OUTPUT // 32, INPUT // 32,
            "F8_E8M0", torch.float8_e8m0fnu,
        ).cuda()
        weights.append(dequantize_fp8_weight(w, s).view(GROUPS, OUTPUT, INPUT))
    return weights, hashes


def baseline(x, w, y):
    torch.bmm(x.transpose(0, 1), w.transpose(1, 2), out=y.transpose(0, 1))


def quantize(y, q, s):
    from aiter.ops.quant import dynamic_per_token_scaled_quant

    dynamic_per_token_scaled_quant(q, y.view(1, -1), s)


def skinny(op, cu_count, x, w, y):
    for group in range(GROUPS):
        op(w[group], x[:, group], y[:, group], 1, cu_count)


def dynamic_quantized(op, x, w, y, q, s):
    op(x, w, y)
    quantize(y, q, s)


def fused_quantized(config, x, w, y, q, s):
    woa_m1(x, w, q, *config, scale=s)


def make_output(device, quant_dtype):
    y = torch.empty((1, GROUPS, OUTPUT), dtype=torch.bfloat16, device=device)
    q = torch.empty((1, GROUPS * OUTPUT), dtype=quant_dtype, device=device)
    s = torch.empty((1, 1), dtype=torch.float32, device=device)
    return y, q, s


def validate(op, inputs, weights, quant_dtype, is_quantized):
    ref = make_output(inputs[0].device, quant_dtype)
    got = make_output(inputs[0].device, quant_dtype)
    different = 0
    total = 0
    relative_rmse = 0.0
    max_abs = 0.0
    scale_relative_error = 0.0
    for layer in (0, 2, 8, 14, 20, 39):
        x, w = inputs[layer], weights[layer]
        if is_quantized:
            dynamic_quantized(baseline, x, w, *ref)
            op(x, w, *got)
            raw_ref, raw_got = ref[1].view(torch.uint8), got[1].view(torch.uint8)
            a, b = ref[1].float() * ref[2], got[1].float() * got[2]
            scale_error = ((got[2] - ref[2]).abs() / ref[2].clamp_min(1e-12)).max().item()
            scale_relative_error = max(scale_relative_error, scale_error)
        else:
            baseline(x, w, ref[0])
            op(x, w, got[0])
            raw_ref, raw_got = ref[0].view(torch.int16), got[0].view(torch.int16)
            a, b = ref[0].float(), got[0].float()
            torch.testing.assert_close(a, b, rtol=8e-3, atol=2e-5)
        different += int((raw_ref != raw_got).sum().item())
        total += raw_ref.numel()
        diff = a - b
        max_abs = max(max_abs, diff.abs().max().item())
        relative_rmse = max(relative_rmse, (diff.norm() / a.norm().clamp_min(1e-12)).item())
    if is_quantized:
        if relative_rmse > 5e-3 or scale_relative_error > 2e-5:
            raise ValueError(
                f"Fused quantitative outputs exceed tolerance: relative RMSE={relative_rmse}, "
                f"relative scale error={scale_relative_error}"
            )
    return dict(
        samples=6, total_elements=total, different_bit_patterns=different,
        max_abs_error=max_abs, max_relative_rmse=relative_rmse,
        max_relative_scale_error=scale_relative_error,
    )


def make_graph(op, inputs, weights, quant_dtype, repeat_first, is_quantized):
    device = inputs[0].device
    y, q, s = make_output(device, quant_dtype)
    out = (y, q, s) if is_quantized else (y,)
    indices = (0,) * LAYER_COUNT if repeat_first else range(LAYER_COUNT)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for layer in (0, LAYER_COUNT - 1):
            op(inputs[layer], weights[layer], *out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for layer in indices:
            op(inputs[layer], weights[layer], *out)
    graph.replay()
    torch.cuda.synchronize()
    return graph, out


def measure(graphs, rounds, replays):
    out = {name: [] for name in graphs}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for attempt in range(rounds):
        order = graphs if attempt % 2 == 0 else reversed(graphs)
        for name in order:
            graph = graphs[name][0]
            graph.replay()
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            out[name].append(start.elapsed_time(end) * 1000 / (replays * LAYER_COUNT))
    return {name: {"p50_us": median(samples), "rounds_us": samples} for name, samples in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tp-rank", default=0, choices=range(TP_SIZE), type=int)
    parser.add_argument("--rounds", default=7, type=int)
    parser.add_argument("--replays", default=64, type=int)
    args = parser.parse_args()
    if not args.receipt.is_file():
        parser.error("Missing device, PTL and GPU ownership receipt")

    from aiter import dtypes
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if torch.cuda.device_count() != 1 or get_gfx_runtime() != "gfx942":
        raise RuntimeError("Expected exactly one selected gfx942 device")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    weights, hashes = load_weights(args.model, args.tp_rank)
    generator = torch.Generator(device=device).manual_seed(62742)
    inputs = [
        torch.randn(1, GROUPS, INPUT, dtype=torch.bfloat16, generator=generator, device=device)
        for _ in range(LAYER_COUNT)
    ]
    candidates = {"torch.bmm": baseline}
    errors = {}
    try:
        from aiter import wv_splitk_small_fp16_bf16
    except ImportError as error:
        errors["aiter.wv_splitk_small"] = f"{type(error).__name__}: {error}"
    else:
        candidates["aiter.wv_splitk_small"] = functools.partial(
            skinny, wv_splitk_small_fp16_bf16, props.multi_processor_count,
        )
    configs_by_name = {}
    for config in CONFIGS:
        block_n, block_k, warps = config
        name = f"triton_n{block_n}_k{block_k}_w{warps}"
        configs_by_name[name] = config
        candidates[name] = functools.partial(woa_m1, block_n=block_n, block_k=block_k, warps=warps)

    validation = {}
    graphs = {name: {} for name in ("one_weight", "rotate_40_weights")}

    def check_arm(name, op, is_quantized):
        try:
            validation[name] = validate(op, inputs, weights, dtypes.fp8, is_quantized)
            for repeat_first, group in ((True, "one_weight"), (False, "rotate_40_weights")):
                graphs[group][name] = make_graph(op, inputs, weights, dtypes.fp8, repeat_first, is_quantized)
        except Exception as error:
            errors[name] = f"{type(error).__name__}: {error}"
            for group in graphs.values():
                group.pop(name, None)
        if name in errors:
            print(f"{name}: {errors[name]}", flush=True)

    for name, op in candidates.items():
        check_arm(name, op, is_quantized=False)
    if "torch.bmm" in errors:
        raise RuntimeError(errors["torch.bmm"])
    measurements = {name: measure(arms, args.rounds, args.replays) for name, arms in graphs.items()}

    quant_candidates = {"torch.bmm+aiter_quant": functools.partial(dynamic_quantized, baseline)}
    split_candidates = sorted(
        (name for name in configs_by_name if name not in errors and configs_by_name[name][1] < INPUT),
        key=lambda name: measurements["rotate_40_weights"][name]["p50_us"],
    )
    for name in split_candidates[:2]:
        quant_candidates[f"{name}+aiter_quant"] = functools.partial(dynamic_quantized, candidates[name])
        quant_candidates[f"{name}+fused_quant"] = functools.partial(fused_quantized, configs_by_name[name])
    for arms in graphs.values():
        arms.clear()
    for name, op in quant_candidates.items():
        check_arm(name, op, is_quantized=True)
    if "torch.bmm+aiter_quant" in errors:
        raise RuntimeError(errors["torch.bmm+aiter_quant"])
    quant_measurements = {name: measure(arms, args.rounds, args.replays) for name, arms in graphs.items()}

    result = {
        "shape": {"groups": GROUPS, "m": 1, "n_per_group": OUTPUT, "k": INPUT, "tensor_parallel": TP_SIZE},
        "strides": {"input_mgk": inputs[0].stride(), "weight_gnk": weights[0].stride(), "output_mgn": (2048, 1024, 1)},
        "dtypes": {"input": "bfloat16", "weight": "bfloat16", "accumulator": "float32", "quantized_output": str(dtypes.fp8)},
        "checkpoint": {"name": args.model.name, "metadata_sha256": hashes, "layers": LAYER_COUNT, "tp_rank": args.tp_rank},
        "device": {"name": props.name, "gfx": props.gcnArchName, "cu_count": props.multi_processor_count},
        "runtime": {"torch": torch.__version__, "triton": triton.__version__, "hip": torch.version.hip},
        "weight_working_set_mib": LAYER_COUNT * GROUPS * OUTPUT * INPUT * 2 // 2**20,
        "rounds": args.rounds, "graph_replays_per_round": args.replays, "calls_per_graph": LAYER_COUNT,
        "input_seed": 62742, "input_type": "synthetic random BF16 attention output",
        "capture": "Preallocated output, graph CUDA events, alternating order, one untimed replay per round",
        "launch_receipt_sha256": hashlib.sha256(args.receipt.read_bytes()).hexdigest(),
        "validation": validation, "errors": errors, "gemv": measurements, "gemv_and_quant": quant_measurements,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
