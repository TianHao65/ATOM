"""Compare S6 wo_a with BF16 AITER grouped BMM on gfx942."""

import argparse
import functools
import json
from pathlib import Path
from statistics import median
import time

import torch

from checkpoint import GROUPS, INPUT, LAYER_COUNT, OUTPUT, load_weights

# BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, waves/workgroup, stages, MFMA M/N
TILES = (
    (32, 64, 128, 4, 4, 2, 16),
    (64, 64, 64, 4, 4, 2, 16),
    (64, 64, 128, 4, 4, 2, 16),
    (64, 128, 32, 4, 4, 2, 16),
    (64, 128, 64, 4, 4, 2, 16),
    (64, 128, 64, 8, 4, 2, 32),
    (64, 128, 128, 4, 4, 2, 16),
    (64, 256, 64, 8, 8, 2, 16),
    (128, 64, 64, 4, 4, 2, 16),
    (128, 64, 128, 4, 4, 2, 16),
    (128, 128, 32, 4, 4, 2, 16),
    (128, 128, 64, 4, 4, 2, 16),
    (128, 128, 64, 8, 4, 2, 32),
    (128, 128, 64, 8, 4, 3, 16),
    (128, 128, 128, 4, 8, 2, 16),
    (128, 256, 32, 8, 8, 2, 16),
    (128, 256, 64, 4, 8, 2, 32),
    (256, 64, 64, 4, 4, 2, 16),
    (256, 128, 32, 4, 8, 2, 16),
    (256, 128, 64, 4, 8, 2, 32),
    (256, 256, 32, 4, 8, 2, 32),
)
CONFIRM_TILES = ((128, 128, 64, 4, 4, 2, 16), (128, 128, 64, 8, 4, 2, 32))
SHAPES = ((8192, 8192), (2048, 1952), (128, 128), (1, 1))


def torch_bmm(x, w, y):
    torch.bmm(x.transpose(0, 1), w.transpose(1, 2), out=y.transpose(0, 1))


def config(tile):
    m, n, k, group, warps, stages, mfma = tile
    return dict(
        BLOCK_SIZE_M=m, BLOCK_SIZE_N=n, BLOCK_SIZE_K=k, GROUP_SIZE_M=group,
        num_warps=warps, num_stages=stages, waves_per_eu=2,
        matrix_instr_nonkdim=mfma, cache_modifier=None,
        NUM_KSPLIT=1, SPLITK_BLOCK_SIZE=INPUT,
    )


def aiter_bmm(x, w, y, *, tile=None):
    from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import batched_gemm_bf16

    batched_gemm_bf16(
        x.transpose(0, 1), w, YQ=y.transpose(0, 1),
        config=None if tile is None else config(tile), backend="triton",
    )


def make_output(rows):
    return torch.empty((rows, GROUPS, OUTPUT), dtype=torch.bfloat16, device="cuda")


def make_graph(op, inputs, weights, layers, quant=False):
    y = make_output(inputs[0].shape[0])
    if quant:
        from aiter import dtypes
        from aiter.ops.quant import dynamic_per_token_scaled_quant

        q = torch.empty((y.shape[0], GROUPS * OUTPUT), dtype=dtypes.fp8, device="cuda")
        s = torch.empty((y.shape[0], 1), dtype=torch.float32, device="cuda")

    def run():
        for layer in layers:
            op(inputs[layer % len(inputs)], weights[layer], y)
            if quant:
                dynamic_per_token_scaled_quant(q, y.view(q.shape), s)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    torch.cuda.synchronize()
    # Captured nodes retain addresses, so the Python tensors must outlive replay.
    return graph, (y, q, s) if quant else (y,)


def measure(graphs, rounds, replays, layers):
    samples = {name: [] for name in graphs}
    windows = {name: [] for name in graphs}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for round_no in range(rounds):
        order = list(graphs)
        if round_no % 2:
            order.reverse()
        for name in order:
            graph = graphs[name][0]
            graph.replay()
            window_start = time.time()
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            windows[name].append([window_start, time.time()])
            samples[name].append(start.elapsed_time(end) * 1000 / (replays * layers))
    return {name: {"p50_us": median(times), "rounds_us": times, "time_windows_unix": windows[name]}
            for name, times in samples.items()}


def validate(op, inputs, weights, live, layers):
    from aiter import dtypes
    from aiter.ops.quant import dynamic_per_token_scaled_quant

    rows = inputs[0].shape[0]
    expected, actual = make_output(rows), make_output(rows)
    q_ref = torch.empty((rows, GROUPS * OUTPUT), dtype=dtypes.fp8, device="cuda")
    q_got = torch.empty_like(q_ref)
    s_ref = torch.empty((rows, 1), dtype=torch.float32, device="cuda")
    s_got = torch.empty_like(s_ref)
    metrics = dict(
        bf16_differences=0, fp8_differences=0, elements=0,
        max_abs_error=0.0, max_bf16_relative_rmse=0.0,
        max_fp8_relative_rmse=0.0, max_scale_relative_error=0.0,
    )
    for layer in layers:
        x, w = inputs[layer % len(inputs)], weights[layer]
        expected.fill_(float("nan"))
        actual.fill_(float("nan"))
        torch_bmm(x, w, expected)
        op(x, w, actual)
        if not torch.isfinite(actual).all().item():
            raise ValueError("BMM did not write finite values to the entire output")
        if live < rows and actual[live:].count_nonzero().item():
            raise ValueError("Padded rows must remain zero")
        assert actual.stride() == (GROUPS * OUTPUT, OUTPUT, 1)
        dynamic_per_token_scaled_quant(q_ref, expected.view(q_ref.shape), s_ref)
        dynamic_per_token_scaled_quant(q_got, actual.view(q_got.shape), s_got)
        a, b = expected[:live].float(), actual[:live].float()
        da, db = q_ref[:live].float() * s_ref[:live], q_got[:live].float() * s_got[:live]
        metrics["bf16_differences"] += (expected[:live] != actual[:live]).sum().item()
        metrics["fp8_differences"] += (q_ref[:live].view(torch.uint8) != q_got[:live].view(torch.uint8)).sum().item()
        metrics["elements"] += a.numel()
        metrics["max_abs_error"] = max(metrics["max_abs_error"], (a - b).abs().max().item())
        metrics["max_bf16_relative_rmse"] = max(
            metrics["max_bf16_relative_rmse"], ((a - b).norm() / a.norm().clamp_min(1e-12)).item(),
        )
        metrics["max_fp8_relative_rmse"] = max(
            metrics["max_fp8_relative_rmse"], ((da - db).norm() / da.norm().clamp_min(1e-12)).item(),
        )
        metrics["max_scale_relative_error"] = max(
            metrics["max_scale_relative_error"],
            ((s_ref[:live] - s_got[:live]).abs() / s_ref[:live].clamp_min(1e-12)).max().item(),
        )
    if (metrics["max_bf16_relative_rmse"] > 1e-3
            or metrics["max_fp8_relative_rmse"] > 5e-3
            or metrics["max_scale_relative_error"] > 8e-3):
        raise ValueError(f"Numerical check failed: {metrics}")
    return metrics


def benchmark_shape(rows, live, weights, generator, confirm, quick):
    from aiter.ops.triton._triton_kernels.gemm.batched.batched_gemm_bf16 import _get_config

    inputs = [
        torch.randn((rows, GROUPS, INPUT), dtype=torch.bfloat16, device="cuda", generator=generator)
        for _ in range(4)
    ]
    for x in inputs:
        x[live:].zero_()

    candidates = {"S6 torch.bmm": torch_bmm, "AITER Triton default": aiter_bmm}
    configs = {"AITER Triton default": _get_config(rows, OUTPUT, INPUT, B=GROUPS)[0]}
    if rows >= 2048:
        for tile in TILES:
            name = "AITER Triton " + "x".join(str(value) for value in tile)
            if confirm and tile not in CONFIRM_TILES:
                continue
            configs[name] = config(tile)
            candidates[name] = functools.partial(aiter_bmm, tile=tile)

    if quick:
        chosen_tile = CONFIRM_TILES[1] if rows == 8192 else CONFIRM_TILES[0]
        name = "AITER Triton " + "x".join(str(value) for value in chosen_tile)
        candidates = {key: candidates[key] for key in ("S6 torch.bmm", name)}
        configs = {name: configs[name]}
    graphs, errors = {}, {}
    tune_layers = range(0, LAYER_COUNT, 5)
    for name, op in candidates.items():
        print(f"M={rows}: {name} validation", flush=True)
        try:
            validate(op, inputs, weights, live, (0,))
            print(f"M={rows}: {name} graph", flush=True)
            graphs[name] = make_graph(op, inputs, weights, tune_layers)
        except Exception as error:
            errors[name] = f"{type(error).__name__}: {error}"
            print(f"M={rows}: {name}: {errors[name]}", flush=True)
    base = "S6 torch.bmm"
    if base not in graphs:
        raise RuntimeError(errors[base])
    tuning = measure(graphs, 3, 3, len(tune_layers))
    fastest = sorted((name for name in graphs if name != base), key=lambda name: tuning[name]["p50_us"])
    graphs.clear()
    selected = [base] + fastest[:3]
    validation, standalone, chain = {}, {}, {}
    for name in selected:
        op = candidates[name]
        try:
            validation[name] = validate(op, inputs, weights, live, (0, 2, 8, 14, 20, 39))
            standalone[name] = make_graph(op, inputs, weights, range(LAYER_COUNT))
            chain[name] = make_graph(op, inputs, weights, range(LAYER_COUNT), quant=True)
        except Exception as error:
            errors[name] = f"{type(error).__name__}: {error}"
            standalone.pop(name, None)
            chain.pop(name, None)
    if base not in chain:
        raise RuntimeError(errors[base])
    result = {
        "rows": rows, "live_rows": live, "configs": configs, "errors": errors,
        "tuning": tuning, "validation": validation,
        "wo_a": measure(standalone, 5 if quick else 7, 4 if quick else 12, LAYER_COUNT),
        "wo_a+FP8": measure(chain, 5 if quick else 7, 4 if quick else 12, LAYER_COUNT),
    }
    print(f"M={rows}: {json.dumps({name: v['p50_us'] for name, v in result['wo_a+FP8'].items()})}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp-rank", type=int, choices=range(4), default=0)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if torch.cuda.device_count() != 1 or get_gfx_runtime() != "gfx942":
        raise RuntimeError("Expected exactly one selected gfx942 device")
    props = torch.cuda.get_device_properties(0)
    receipt = json.loads(Path("/results/before-exec-ptl.json").read_text())
    weights, hashes = load_weights(Path("/model"), args.tp_rank)
    generator = torch.Generator(device="cuda").manual_seed(61842)
    result = {
        "parameters": {"groups": GROUPS, "n": OUTPUT, "k": INPUT, "tp_rank": args.tp_rank,
                       "cu_count": props.multi_processor_count, "torch": torch.__version__,
                       "checkpoint_metadata_sha256": hashes, "ptl": receipt,
                       "seed": 61842, "weight_layers": LAYER_COUNT},
        "shapes": [],
    }
    out = Path("/results/prefill-woa.json")
    shapes = SHAPES[:2] if args.quick else SHAPES
    for rows, live in shapes:
        result["shapes"].append(benchmark_shape(rows, live, weights, generator, args.confirm, args.quick))
        out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
