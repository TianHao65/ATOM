#!/usr/bin/env python3
"""Measure the DeepSeek FP4PTPC MoE layer with TP4 and real checkpoint weights."""

import argparse
import contextlib
from datetime import timedelta
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

from load_tp4_layer import EXPERTS, HIDDEN, INTERMEDIATE, LOCAL, TP, load_tp4_layer


ROUTED_TOPK = 6
LIMIT = 10.0
ROUTED_SCALE = 1.5
FP8_MAX = 240.0
REVISION = "97cc9b32c970864edce0f3fc186d3042b04e3a36"
FP8 = torch.float8_e4m3fnuz
SHARED_ARGUMENTS = ("shared_w1", "shared_w1_scale", "shared_w2", "shared_w2_scale")


def emit(phase, **data):
    if dist.get_rank() == 0:
        print(json.dumps(dict(phase=phase, **data), allow_nan=False), flush=True)


def load_weights(model, layer, rank):
    (w13, s13), (w2, s2) = load_tp4_layer(model, layer, rank)
    padded = w13.shape[1] // 2
    native = (
        torch.cat((w13[:, :LOCAL], w13[:, padded : padded + LOCAL]), dim=1),
        torch.cat((s13[:, :LOCAL], s13[:, padded : padded + LOCAL]), dim=1),
        w2[:, :, : LOCAL // 2].contiguous(),
        s2[:, :, : LOCAL // 32].contiguous(),
    )
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]

    def read(key, window=slice(None)):
        with safe_open(model / index[key], framework="pt", device="cpu") as shard:
            return shard.get_slice(key)[window].contiguous().cuda()

    prefix = f"layers.{layer}.ffn."
    local_slice = slice(rank * LOCAL, (rank + 1) * LOCAL)
    shared = {}
    for name in ("w1", "w3", "w2"):
        key = f"{prefix}shared_experts.{name}"
        weight_slice = (slice(None), local_slice) if name == "w2" else local_slice
        scale_slice = slice(None) if name == "w2" else local_slice
        weight = read(f"{key}.weight", weight_slice)
        scale = read(f"{key}.weight_scale", scale_slice).flatten()
        if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32:
            raise ValueError(f"Unexpected checkpoint dtype in {key}")
        # Same OCP E4M3 -> gfx942 FNUZ conversion as the original PTPC load path.
        bits = weight.view(torch.uint8)
        bits.masked_fill_(bits == 0x80, 0)
        shared[name] = bits, scale.mul_(2)
    gate, gate_s = shared["w1"]
    up, up_s = shared["w3"]
    down, down_s = shared["w2"]
    shared = (
        torch.cat((gate, up)).view(FP8),
        torch.cat((gate_s, up_s)),
        down.view(FP8),
        down_s,
    )
    router = (read(f"{prefix}gate.weight").float(), read(f"{prefix}gate.bias").float())
    return native, shared, router


def make_inputs(m, router, seed, rank):
    x = torch.empty((m, HIDDEN), device="cuda", dtype=torch.bfloat16)
    ids = torch.empty((m, ROUTED_TOPK + 1), device="cuda", dtype=torch.int32)
    weights = torch.empty_like(ids, dtype=torch.float32)
    if rank == 0:
        generator = torch.Generator(device="cuda").manual_seed(seed)
        x.normal_(generator=generator)
        gate, bias = router
        scores = F.softplus(x.float() @ gate.T).sqrt()
        routed_ids = (scores + bias).topk(ROUTED_TOPK, dim=-1).indices
        routed_weights = scores.gather(1, routed_ids)
        ids[:, :ROUTED_TOPK] = routed_ids
        weights[:, :ROUTED_TOPK] = (
            routed_weights / routed_weights.sum(dim=-1, keepdim=True) * ROUTED_SCALE
        )
        ids[:, -1].fill_(EXPERTS)
        weights[:, -1].fill_(1)
    for tensor in (x, weights, ids):
        dist.broadcast(tensor, src=0)
    return x, weights, ids


def dequant_mxfp4(q, scale):
    lookup = q.new_tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        dtype=torch.float32,
    )
    nibbles = torch.stack((q & 15, q >> 4), dim=-1).flatten(-2).long()
    values = lookup[nibbles].unflatten(-1, (-1, 32))
    factor = torch.exp2(scale.float() - 127)
    return (values * factor.unsqueeze(-1)).flatten(-2)


def prepare_original(native, shared):
    from aiter import QuantType, get_hip_quant
    from aiter.ops.shuffle import shuffle_weight

    quantize = get_hip_quant(QuantType.per_Token)
    output = []
    for packed, codes, shared_weight, shared_scale in (
        (*native[:2], *shared[:2]),
        (*native[2:], *shared[2:]),
    ):
        experts, rows, packed_cols = packed.shape
        cols = packed_cols * 2
        weight = torch.empty((experts + 1, rows, cols), device=packed.device, dtype=FP8)
        scale = torch.empty((experts + 1, rows), device=packed.device, dtype=torch.float32)
        for start in range(0, experts, 8):
            end = min(start + 8, experts)
            dense = dequant_mxfp4(packed[start:end], codes[start:end]).to(torch.bfloat16)
            q, s = quantize(dense.reshape(-1, cols), quant_dtype=FP8)
            shuffled = shuffle_weight(q.view(end - start, rows, cols), layout=(16, 16))
            weight[start:end].view(torch.uint8).copy_(shuffled.view(torch.uint8))
            scale[start:end].copy_(s.reshape(end - start, rows))
        shuffled_shared = shuffle_weight(shared_weight, layout=(16, 16))
        weight[-1].view(torch.uint8).copy_(shuffled_shared.view(torch.uint8))
        scale[-1].copy_(shared_scale)
        weight.is_shuffled = True
        output.extend((weight, scale))
    return output


def prepare_candidate(args, rank, device, cpu_group, native, shared):
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility.fp4_utils import e8m0_shuffle
    from m2_runtime import load_candidate

    m2 = load_candidate(args.candidate_source)
    cfg = m2.MegaMoeTPConfig(
        rank=rank,
        world_size=TP,
        model_dim=HIDDEN,
        inter_dim=LOCAL,
        experts=EXPERTS,
        topk=ROUTED_TOPK,
        max_local_tokens=(max(args.tokens) + TP - 1) // TP,
        swiglu_limit=LIMIT,
        comm_mode="ar",
    )
    w1, s1, w2, s2 = native
    return m2.MegaMoeTPGfx942(
        cfg,
        w1=shuffle_weight(w1.view(torch.float4_e2m1fn_x2), layout=(16, 16)),
        w1_scale=e8m0_shuffle(s1.flatten(0, 1)),
        w2=shuffle_weight(w2.view(torch.float4_e2m1fn_x2), layout=(16, 16)),
        w2_scale=e8m0_shuffle(s2.flatten(0, 1)),
        cpu_group=cpu_group,
        device=device,
        **dict(zip(SHARED_ARGUMENTS, shared)),
    )


def quantize_rows(x):
    scale = x.abs().amax(dim=-1, keepdim=True)
    scale = scale / torch.full_like(scale, FP8_MAX)
    scale = torch.where(scale == 0, 1.0, scale)
    return (x / scale).to(FP8).float() * scale


def reference(inputs, native, shared):
    """Compute FP32 TP4 references with and without FP8 activation rounding."""
    x, weights, ids = inputs
    x = torch.stack((x.float(), quantize_rows(x.float())))
    w13, s13, w2, s2 = native
    sw13, ss13, sw2, ss2 = shared
    routed_ids = ids[:, :ROUTED_TOPK].reshape(-1).long()
    order = torch.argsort(routed_ids, stable=True)
    counts = routed_ids.bincount(minlength=EXPERTS).tolist()
    y = torch.zeros_like(x)

    def run_expert(rows, gateup, down):
        gate, up = (rows @ gateup.T).chunk(2, dim=-1)
        mid = F.silu(gate.clamp(max=LIMIT)) * up.clamp(-LIMIT, LIMIT)
        mid[1] = quantize_rows(mid[1])
        return mid @ down.T

    start = 0
    for expert, count in enumerate(counts):
        if count:
            entries = order[start : start + count]
            tokens = entries // ROUTED_TOPK
            slots = entries % ROUTED_TOPK
            out = run_expert(
                x[:, tokens], dequant_mxfp4(w13[expert], s13[expert]),
                dequant_mxfp4(w2[expert], s2[expert]),
            )
            y.index_add_(1, tokens, out * weights[tokens, slots, None])
            start += count
    y += run_expert(x, sw13.float() * ss13[:, None], sw2.float() * ss2[:, None])
    dist.all_reduce(y)
    return tuple(y)


def metrics(found, expected):
    found, expected = found.double(), expected.double()
    if not bool(torch.isfinite(found).all()):
        return {"finite": False}
    delta = found - expected
    energy = found.square().sum() + expected.square().sum()
    return {
        "finite": True,
        "relative_l2": (delta.norm() / expected.norm().clamp_min(1e-12)).item(),
        "calc_diff": (delta.square().sum() / energy.clamp_min(1e-12)).item(),
        "max_abs": delta.abs().max().item(),
        "max_abs_over_ref_max": (
            delta.abs().max() / expected.abs().max().clamp_min(1e-12)
        ).item(),
        "cosine": F.cosine_similarity(found.flatten(), expected.flatten(), dim=0).item(),
    }


def replicated_output(x):
    replicas = [torch.empty_like(x) for _ in range(TP)]
    dist.all_gather(replicas, x)
    return all(torch.equal(replicas[0], replica) for replica in replicas[1:])


def capture(call, cpu_group, custom=None):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    dist.barrier(group=cpu_group)
    graph = torch.cuda.CUDAGraph()
    registration = custom.capture() if custom else contextlib.nullcontext()
    with registration:
        with torch.cuda.graph(graph):
            out = call()
    return graph, out


def timings(graphs, cpu_group, repeats, windows, candidate):
    measurements = {name: [] for name in graphs}
    for window in range(windows):
        arms = list(graphs)
        if window % 2:
            arms.reverse()
        for name in arms:
            graph, _ = graphs[name]
            torch.cuda.synchronize()
            dist.barrier(group=cpu_group)
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin = time.time()
            start.record()
            for _ in range(repeats):
                graph.replay()
            end.record()
            end.synchronize()
            mine = start.elapsed_time(end) * 1000 / repeats
            local = (mine, begin, time.time())
            ranks = [None] * TP
            dist.all_gather_object(ranks, local, group=cpu_group)
            measurements[name].append({
                "ranks_us": [entry[0] for entry in ranks],
                "worst_rank_us": max(entry[0] for entry in ranks),
                "started_unix": min(entry[1] for entry in ranks),
                "finished_unix": max(entry[2] for entry in ranks),
            })
    if candidate is not None:
        candidate.check_errors()
    return measurements


def profile_graphs(args, m, seed, graphs, cpu_group, candidate):
    """Export the original rank-0 Kineto traces outside benchmark timing."""
    is_rank_zero = dist.get_rank() == 0
    if is_rank_zero:
        args.profile_dir.mkdir(parents=True, exist_ok=True)
    for arm, (graph, _) in graphs.items():
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)
        profiler = (
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            )
            if is_rank_zero else contextlib.nullcontext()
        )
        with profiler:
            dist.barrier(group=cpu_group)
            for _ in range(args.profile_replays):
                graph.replay()
            torch.cuda.synchronize()
        if arm == "mega_moe_roofline_m2":
            candidate.check_errors()
        if is_rank_zero:
            name = f"m{m}-{arm}-rank0.trace.json.gz"
            trace = args.profile_dir / name
            profiler.export_chrome_trace(str(trace))
            emit(
                "profile", m=m, arm=arm, seed=seed, rank=0,
                replays=args.profile_replays, file=name,
                sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
            )
        dist.barrier(group=cpu_group)


@torch.inference_mode()
def run(args, rank, device, cpu_group):
    import aiter
    from aiter import ActivationType, QuantType
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from aiter.fused_moe import fused_moe

    props = torch.cuda.get_device_properties(device)
    if not props.gcnArchName.startswith("gfx942") or props.multi_processor_count != 80:
        raise RuntimeError(f"Expected MI308X 80-CU gfx942, got {props}")
    torch.backends.cuda.matmul.allow_tf32 = False
    config_bytes = (args.model / "config.json").read_bytes()
    config = json.loads(config_bytes)["text_config"]
    for name, expected in (
        ("hidden_size", HIDDEN), ("moe_intermediate_size", INTERMEDIATE),
        ("n_routed_experts", EXPERTS), ("n_shared_experts", 1),
        ("num_experts_per_tok", ROUTED_TOPK), ("swiglu_limit", LIMIT),
        ("routed_scaling_factor", ROUTED_SCALE),
    ):
        if config[name] != expected:
            raise ValueError(f"Expected checkpoint {name}={expected}, got {config[name]}")
    emit(
        "setup", checkpoint_revision=REVISION,
        config_sha256=hashlib.sha256(config_bytes).hexdigest(),
        layer=args.layer, tp=TP, h=HIDDEN, global_i=INTERMEDIATE, local_i=LOCAL,
        e=EXPERTS + 1, topk=ROUTED_TOPK + 1, swiglu_limit=LIMIT,
        shared_expert=EXPERTS, routed_scaling=ROUTED_SCALE, mode="ar",
        arch=props.gcnArchName, cus=props.multi_processor_count, device=props.name,
        tokens=args.tokens, seed=args.seed, cases=args.cases, repeats=args.repeats,
        windows=args.windows, arms=args.arms, torch_version=torch.__version__,
        hip_version=torch.version.hip, aiter_module=aiter.__file__,
        flydsl_version=importlib.metadata.version("flydsl"),
        aiter_config_fmoe=os.environ.get("AITER_CONFIG_FMOE"),
        timing_scope="Post-routing MoE plus TP4 output all-reduce; max rank per event window.",
    )

    native, shared, router = load_weights(args.model, args.layer, rank)
    original = args.arms in ("both", "original")
    custom = None
    candidate = None
    if original:
        w13, s13, w2, s2 = prepare_original(native, shared)
        custom = CustomAllreduce(group=cpu_group, device=device)
    if args.arms in ("both", "m2"):
        candidate = prepare_candidate(args, rank, device, cpu_group, native, shared)
    accepted = True
    try:
        for m in args.tokens:
            all_windows = {}
            for index in range(args.cases):
                seed = args.seed + index
                inputs = make_inputs(m, router, seed, rank)
                exact_ref, fp8_ref = reference(inputs, native, shared)
                calls = {}
                paths = {}
                if original:
                    def baseline():
                        y = fused_moe(
                            inputs[0], w13, w2, inputs[1], inputs[2],
                            activation=ActivationType.Silu, quant_type=QuantType.per_Token,
                            w1_scale=s13, w2_scale=s2, swiglu_limit=LIMIT,
                        )
                        # Same gfx942 custom collective implementation used by ATOM's TP path.
                        if not custom.disabled and custom.should_custom_plain_ar(y):
                            return custom.custom_all_reduce(y)
                        dist.all_reduce(y)
                        return y

                    use_custom = not custom.disabled and custom.should_custom_plain_ar(inputs[0])
                    paths["original_fp8_ptpc"] = {
                        "operator": "aiter.fused_moe",
                        "tp_reduce": "CustomAllreduce" if use_custom else "RCCL",
                        "lamport_enabled": getattr(custom, "lamport_enabled", None) if use_custom else None,
                    }
                    calls["original_fp8_ptpc"] = baseline
                if candidate is not None:
                    calls["mega_moe_roofline_m2"] = lambda: candidate.forward(*inputs)

                checks = {}
                graphs = {}
                for arm, call in calls.items():
                    dist.barrier(group=cpu_group)
                    eager = call().clone()
                    if arm == "mega_moe_roofline_m2":
                        candidate.check_errors()
                        paths[arm] = list(candidate.last_path)
                    graph, graph_out = capture(
                        call, cpu_group, custom if arm == "original_fp8_ptpc" else None,
                    )
                    dist.barrier(group=cpu_group)
                    graph.replay()
                    torch.cuda.synchronize()
                    graph_matches = torch.equal(eager, graph_out)
                    if arm == "mega_moe_roofline_m2":
                        candidate.check_errors()
                    fp8_errors = metrics(graph_out, fp8_ref)
                    all_same = replicated_output(graph_out)
                    passed = fp8_errors["finite"] and all_same
                    if arm == "mega_moe_roofline_m2":
                        passed = (
                            passed and graph_matches and fp8_errors["calc_diff"] <= 1e-3
                            and fp8_errors["max_abs_over_ref_max"] <= 0.045
                        )
                    checks[arm] = {
                        "graph_matches_eager_bits": graph_matches,
                        "all_four_outputs_identical": all_same,
                        "fp32_exact_inputs": metrics(graph_out, exact_ref),
                        "fp32_with_fp8_activation_rounding": fp8_errors,
                        "passed": passed,
                    }
                    accepted &= passed
                    graphs[arm] = (graph, graph_out)
                emit(
                    "validation", m=m, seed=seed, paths=paths,
                    routing_sha256=hashlib.sha256(inputs[2].cpu().numpy().tobytes()).hexdigest(),
                    checks=checks,
                    cross_arm=metrics(
                        graphs["mega_moe_roofline_m2"][1], graphs["original_fp8_ptpc"][1],
                    ) if len(graphs) == 2 else None,
                )
                measured = timings(
                    graphs, cpu_group, args.repeats, args.windows, candidate,
                )
                emit("timing", m=m, seed=seed, measurements=measured)
                for arm, values in measured.items():
                    all_windows.setdefault(arm, []).extend(row["worst_rank_us"] for row in values)
                if args.profile_dir and m in args.profile_tokens and index == args.cases - 1:
                    profile_graphs(args, m, seed, graphs, cpu_group, candidate)
                del graphs
            emit(
                "summary", m=m, median_us={
                    arm: statistics.median(values) for arm, values in all_windows.items()
                },
            )
        emit("complete", accepted=accepted)
        return accepted
    finally:
        if candidate is not None:
            candidate.close()
        if custom is not None:
            custom.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--layer", type=int, default=20)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--seed", type=int, default=42117)
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=300)
    parser.add_argument("--windows", type=int, default=7)
    parser.add_argument("--arms", choices=("both", "original", "m2"), default="both")
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument("--profile-tokens", type=int, nargs="+", default=[1, 2048])
    parser.add_argument("--profile-replays", type=int, default=4)
    parser.add_argument(
        "--candidate-source", type=Path,
        default=Path(__file__).resolve().parents[1] / "sources" / "aiter",
    )
    args = parser.parse_args()
    if min(*args.tokens, *args.profile_tokens, args.cases, args.repeats, args.windows,
           args.profile_replays) < 1:
        parser.error("Token counts, cases, repeats, windows and profile replays must be positive")
    if len(args.tokens) != len(set(args.tokens)):
        parser.error("Token counts must be distinct")
    if torch.cuda.device_count() != TP or int(os.environ["WORLD_SIZE"]) != TP:
        raise RuntimeError("Run with torchrun --nproc-per-node=4 on four verified idle GPUs")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    timeout = timedelta(minutes=15)
    dist.init_process_group(backend="nccl", timeout=timeout)
    cpu_group = dist.new_group(backend="gloo", timeout=timeout)
    try:
        return 0 if run(args, rank, device, cpu_group) else 1
    finally:
        dist.destroy_process_group(cpu_group)
        dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
