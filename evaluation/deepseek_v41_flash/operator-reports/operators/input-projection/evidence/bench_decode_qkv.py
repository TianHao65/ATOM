"""Compare S6 mHC -> FP8 -> wqkv_a with a fused mHC reducer."""

import argparse
import functools
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
import time

import torch

from checkpoint import Checkpoint, LAYER_COUNT
from qkv_quant_mhc import mhc_fused_post_pre_delayed_rmsnorm as fused_mhc


HIDDEN, OUTPUT = 5120, 1792
VARIANTS = {
    "row vector, 1 wave": (True, 1),
    "row vector, 2 waves": (True, 2),
    "1024-column stripes, 1 wave": (False, 1),
    "1024-column stripes, 2 waves": (False, 2),
    "row vector, 4 waves": (True, 4),
    "row vector, 8 waves": (True, 8),
    "row vector, 16 waves": (True, 16),
    "1024-column stripes, 4 waves": (False, 4),
    "1024-column stripes, 8 waves": (False, 8),
}
BASE = "S6 separate AITER quantization"


def layer_states(root, cfg):
    from aiter.ops.shuffle import shuffle_weight
    from atom.model_ops.utils import normalize_e4m3fn_to_e4m3fnuz

    generator = torch.Generator(device="cuda").manual_seed(61021)
    ckpt = Checkpoint(root)
    states = []
    for layer in range(LAYER_COUNT):
        prefix = f"layers.{layer}"
        part_names = ("attn.wq_a", "attn.wkv")
        w = torch.cat([ckpt.tensor(f"{prefix}.{part}.weight").view(torch.uint8) for part in part_names])
        s = torch.cat([ckpt.tensor(f"{prefix}.{part}.weight_scale") for part in part_names])
        w, s, _ = normalize_e4m3fn_to_e4m3fnuz(w.view(torch.float8_e4m3fn), s)
        assert w.shape == (OUTPUT, HIDDEN) and s.shape == (OUTPUT, 1)
        w = shuffle_weight(w, layout=(16, 16))
        residual = torch.randn((1, 4, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=generator)
        with_post = layer != 0 and layer not in cfg["engram_layer_ids"]
        if layer == 0:
            pre = torch.tensor([[1., 0., 0., 0.]], device="cuda")
        else:
            pre = torch.rand((1, 4), device="cuda", generator=generator)
        args = (
            residual, ckpt.tensor(f"{prefix}.hc_attn_fn"),
            ckpt.tensor(f"{prefix}.hc_attn_scale"), ckpt.tensor(f"{prefix}.hc_attn_base"),
            cfg["rms_norm_eps"], cfg["hc_eps"], cfg["hc_eps"], 2.0,
            cfg["hc_sinkhorn_iters"], pre,
        )
        options = {
            "norm_weight": ckpt.tensor(f"{prefix}.attn_norm.weight"),
            "norm_eps": cfg["rms_norm_eps"],
        }
        if with_post:
            options.update(
                sublayer_out=torch.randn((1, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=generator),
                post_layer_mix=torch.rand((1, 4, 1), device="cuda", generator=generator) * 2,
                comb_res_mix=torch.rand((1, 4, 4), device="cuda", generator=generator) / 2,
            )
        states.append((args, options, w, s))
    return states


def run(state, variant=None, project=True, quantize=True):
    from aiter import dtypes
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle
    from aiter.ops.quant import per_token_quant_hip
    from aiter.ops.triton.fusions.mhc_fused_post_pre_delayed_rmsnorm import (
        mhc_fused_post_pre_delayed_rmsnorm,
    )

    args, options, weight, weight_scale = state
    if variant is None:
        residual, post, comb, h, pre = mhc_fused_post_pre_delayed_rmsnorm(*args, **options)
        if not quantize:
            return residual, post, comb, h, pre
        q, s = per_token_quant_hip(h, quant_dtype=dtypes.fp8)
    else:
        vector, reduce_warps = variant
        residual, post, comb, (h, q, s), pre = fused_mhc(
            *args, **options, vector=vector, reduce_warps=reduce_warps,
        )
    projection = gemm_a8w8_bpreshuffle(q, weight, s, weight_scale) if project else None
    return residual, post, comb, h, pre, q, s, projection


def validate(op, states):
    names = ("residual", "post", "comb", "bf16", "pre", "fp8", "scale", "qkv")
    normal = dict.fromkeys(names, 0)
    zero = dict.fromkeys(names, 0)
    gate_max_abs = dict.fromkeys(("post", "pre", "comb"), 0.0)
    zero_fp8_bytes = None
    trials = [(state, normal) for state in states]
    for location in (0, 1, 14, 39):
        args, options, w, s = states[location]
        zeros = dict(options, norm_weight=torch.zeros_like(options["norm_weight"]))
        trials.append(((args, zeros, w, s), zero))
    for state, differences in trials:
        expected, actual = run(state), op(state)
        for name, x, y in zip(names, expected, actual):
            if name == "fp8":
                x, y = x.view(torch.uint8), y.view(torch.uint8)
                if differences is zero:
                    zero_fp8_bytes = [x.unique().tolist(), y.unique().tolist()]
            differences[name] += (x != y).count_nonzero().item()
            if name in gate_max_abs:
                gate_max_abs[name] = max(gate_max_abs[name], (x-y).abs().max().item())
    hard_fail = any(normal[name] or zero[name] for name in ("residual", "bf16", "scale", "qkv"))
    if hard_fail or normal["fp8"] or zero["fp8"] or max(gate_max_abs.values()) > 1e-6:
        raise ValueError(f"Decode precision failed: normal={normal}, zero={zero}, gates={gate_max_abs}")
    result = {"cases": len(trials), "normal_differences": normal, "zero_differences": zero,
              "zero_fp8_bytes_reference_candidate": zero_fp8_bytes, "max_gate_absolute_error": gate_max_abs}
    print(result, flush=True)
    return result


def make_graph(op, states):
    def chain():
        return [op(state) for state in states]

    eager = chain()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = chain()
    graph.replay()
    torch.cuda.synchronize()
    for reference, actual in zip(eager[-1], outputs[-1]):
        if reference is not None:
            lhs, rhs = reference.view(torch.uint8), actual.view(torch.uint8)
            if not torch.equal(lhs, rhs):
                raise ValueError("Last-layer output changed during graph replay")
    return graph, outputs


def measure(graphs, rounds=9, replays=64):
    results = {name: [] for name in graphs}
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
            results[name].append(start.elapsed_time(end) * 1000 / (replays * LAYER_COUNT))
    return {name: {"p50_us_per_layer": median(times), "rounds_us_per_layer": times, "time_windows_unix": windows[name]}
            for name, times in results.items()}


def main():
    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.ops.triton.utils.mhc_config_utils import get_mhc_fused_post_pre_delayed_rmsnorm_config

    if torch.cuda.device_count() != 1 or get_gfx_runtime() != "gfx942":
        raise RuntimeError("Expected exactly one selected gfx942 device")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    root = Path("/model")
    cfg = json.loads((root / "config.json").read_text())["text_config"]
    states = layer_states(root, cfg)
    candidates = {BASE: run}
    variants = VARIANTS if not args.confirm else {
        name: VARIANTS[name] for name in ("row vector, 1 wave", "row vector, 4 waves")
    }
    candidates.update({name: functools.partial(run, variant=variant) for name, variant in variants.items()})
    graphs, validation, errors = {}, {}, {}
    for name, op in candidates.items():
        print(f"Validating {name}", flush=True)
        try:
            if name != BASE:
                validation[name] = validate(op, states)
            graphs[name] = make_graph(op, states)
        except Exception as error:
            errors[name] = f"{type(error).__name__}: {error}"
            print(f"{name}: {errors[name]}", flush=True)
    if BASE not in graphs:
        raise RuntimeError(errors[BASE])
    chain = measure(graphs)
    graphs.clear()
    for name in chain:
        graphs[name] = make_graph(functools.partial(candidates[name], project=False), states)
    graphs["S6 mHC only"] = make_graph(functools.partial(run, project=False, quantize=False), states)
    result = {
        "parameters": {"m": 1, "n": OUTPUT, "k": HIDDEN, "hc_mult": 4,
                       "cu_count": torch.cuda.get_device_properties(0).multi_processor_count,
                       "torch": torch.__version__, "flydsl": version("flydsl"), "layers": LAYER_COUNT,
                       "no_owed_post_layers": [0] + cfg["engram_layer_ids"],
                       "rms_norm_eps": cfg["rms_norm_eps"], "hc_eps": cfg["hc_eps"],
                       "sinkhorn_iterations": cfg["hc_sinkhorn_iters"],
                       "mHC_config": get_mhc_fused_post_pre_delayed_rmsnorm_config(1),
                       "checkpoint_metadata_sha256": {
                           name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                           for name in ("config.json", "model.safetensors.index.json")
                       },
                       "ptl": json.loads(Path("/results/before-exec-ptl.json").read_text())},
        "variants": variants, "errors": errors, "validation": validation,
        "mHC+FP8+wqkv_a": chain, "mHC+FP8": measure(graphs),
    }
    Path("/results/decode-qkv.json").write_text(json.dumps(result, indent=2) + "\n")
    print({name: times["p50_us_per_layer"] for name, times in chain.items()}, flush=True)


if __name__ == "__main__":
    main()
