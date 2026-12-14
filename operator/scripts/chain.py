"""Compare the parent, original PR and fused Q/KV normalization on M=1.

Each arm starts with the same BF16 slices of a packed [1,1792] latent. A graph
contains either layer 9 alone or the projection chains for all 40 layers in
order, with distinct checkpoint weights. No attention or index builders run.
"""

from dataclasses import replace
import hashlib
from importlib.metadata import version
from itertools import permutations
import json
from pathlib import Path
from statistics import median, pstdev
import time
from types import SimpleNamespace

import torch
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle
from atom.model_ops.deepseek_v41.decode_query_window import decode_query_window
from atom.model_ops.deepseek_v41.rope_window import rope_quant_window
from atom.model_ops.layernorm import DualRMSNormPerToken
from atom.models.deepseek_v41.pool_geometry import build_v41_pool_geometry

import checkpoint
import fixture
import original


MODEL = Path("/models/DeepSeek-V4.1-Flash-1017-FP4PTPC")
OUT = Path("/results/chain.json")
ARMS = ("main", "three", "five")
LAYER = 9
SEED = 61027
SENTINEL = -4096
TIMED_POSITION = 100_000
CASES = (
    (0, 0, 0),
    (1, 1, 0),
    (126, 0, 0),
    (127, 1, 0),
    (128, 1, 0),
    (511, 0, 0),
    (512, 1, 0),
    (1022, 0, 0),
    (1023, 1, 0),
    (99999, 0, 0),
    (524288, 1, 0),
    (0, 0, -1),
    (TIMED_POSITION, 1, 0),
)

# The public wrappers share a torch.ops.aiter name. Call the two distinct
# Python launchers so that each one invokes its own FlyDSL factory.
triple = original.decode_query_window.__wrapped__
five = decode_query_window.__wrapped__


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_states(config):
    fixture.MODEL_ROOT = MODEL
    fixture.TRAINED_POSITION = max(pos for pos, _, _ in CASES)
    tensors = checkpoint.Checkpoint(MODEL)
    geo = build_v41_pool_geometry(
        SimpleNamespace(**config),
        block_size=128,
        kv_dtype="bf16",
        speculative_tokens=0,
        index_fp4=False,
        index_layout=None,
    )
    states = fixture.layer_states(config, rank=0, count=40)
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    # Draw layer 9 first to share the single-token input of matrix.py.
    for i in [LAYER] + [j for j in range(40) if j != LAYER]:
        s = states[i]
        s.layer_id = i
        s.geometry = geo.window(i, 1)
        packed = torch.randn(
            (1, fixture.K + fixture.D),
            device="cuda",
            dtype=torch.bfloat16,
            generator=rng,
        )
        s.query, s.kv = packed.split((fixture.K, fixture.D), dim=-1)
        s.q_norm_weight = tensors.tensor(f"layers.{i}.attn.q_norm.weight")
        s.kv_norm_weight = tensors.tensor(f"layers.{i}.attn.kv_norm.weight")
        eps = config["rms_norm_eps"]
        s.norm = DualRMSNormPerToken(
            SimpleNamespace(weight=s.q_norm_weight, eps=eps),
            SimpleNamespace(weight=s.kv_norm_weight, eps=eps),
            f"layers.{i}.qk_norm",
            quant_dtype=torch.float8_e4m3fnuz,
        )
        s.position.fill_(TIMED_POSITION)
        s.step.slots = s.step.slots.int()
    return states


def forward(arm, s, pool, window):
    tail = (
        pool,
        s.step.batch_ids,
        s.step.cu_seqlens_q,
        s.step.slots,
        window.ring_start,
        window.slot_rows,
    )
    if arm == "five":
        return five(
            s.query,
            s.weight,
            s.q_norm_weight,
            s.kv_norm_weight,
            s.weight_scale,
            s.cos,
            s.sin,
            s.position,
            s.kv,
            *tail,
        )
    qr, scale, kv = s.norm(s.query, s.kv)
    if arm == "three":
        q = triple(
            qr, s.weight, scale, s.weight_scale, s.cos, s.sin, s.position, kv, *tail
        )
    else:
        q = gemm_a8w8_bpreshuffle(
            qr, s.weight, scale, s.weight_scale, dtype=torch.bfloat16
        ).view(1, fixture.H, fixture.D)
        rope_quant_window(
            q,
            kv,
            s.cos,
            s.sin,
            s.position,
            rope_dim=fixture.ROPE,
            ring=(pool, s.step, window),
        )
    return q, qr, scale


def capture(arm, layers):
    layout = layers[0].geometry
    rows = layout.ring_start + 2 * layout.slot_rows
    pool = torch.empty((rows, fixture.D), dtype=torch.bfloat16, device="cuda")

    def run():
        return [forward(arm, s, pool, s.geometry) for s in layers]

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    return graph, outputs, pool


def differences(ref, actual, ref_pool, pool, layers):
    """Count unequal storage elements and retain the largest absolute errors."""
    mismatches = dict(q=0, kv=0, qr=0, scale=0)
    max_abs = dict.fromkeys(mismatches, 0.0)
    errors = []
    bits = {
        torch.bfloat16: torch.int16,
        torch.float8_e4m3fnuz: torch.uint8,
        torch.float32: torch.int32,
    }

    def compare(name, x, y, layer):
        if x.dtype != y.dtype or x.shape != y.shape:
            errors.append(
                dict(
                    layer=layer,
                    output=name,
                    expected=[list(x.shape), str(x.dtype)],
                    actual=[list(y.shape), str(y.dtype)],
                )
            )
        if x.numel() != y.numel():
            mismatches[name] += max(x.numel(), y.numel())
            max_abs[name] = None
            return
        x, y = x.reshape(-1), y.reshape(-1)
        a, b = x.view(bits[x.dtype]), y.view(bits[y.dtype])
        if x.dtype == y.dtype and torch.equal(a, b):
            return
        count = (a != b).sum().item() if x.dtype == y.dtype else x.numel()
        mismatches[name] += count
        delta = (x.float() - y.float()).abs().max().item()
        if max_abs[name] is not None:
            max_abs[name] = max(max_abs[name], delta) if delta < float("inf") else None
        errors.append(dict(layer=layer, output=name, mismatches=count))

    for s, expected, observed in zip(layers, ref, actual, strict=True):
        for name, x, y in zip(("q", "qr", "scale"), expected, observed, strict=True):
            compare(name, x, y, s.layer_id)
    compare("kv", ref_pool, pool, None)
    return dict(
        bitwise_equal=not errors, mismatches=mismatches, max_abs=max_abs, errors=errors
    )


def check_replay(graphs, layers, pos, slot, batch):
    for s in layers:
        s.position.fill_(pos)
        s.step.slots.fill_(slot)
        s.step.batch_ids.fill_(batch)
    for j, (graph, outputs, pool) in enumerate(graphs.values()):
        for q, qr, scale in outputs:
            q.fill_(j + 1)
            qr.view(torch.uint8).fill_(j + 1)
            scale.fill_(-1 - j)
        pool.fill_(SENTINEL)
        graph.replay()
    torch.cuda.synchronize()
    _, ref, ref_pool = graphs["main"]
    expected = [] if batch < 0 else [s.geometry.index(slot, pos) for s in layers]
    writes = {}
    comparisons = {}
    for arm, (_, outputs, pool) in graphs.items():
        rows = (pool != SENTINEL).any(dim=1).nonzero().flatten().tolist()
        writes[arm] = rows == expected
        if arm != "main":
            comparisons[arm] = differences(ref, outputs, ref_pool, pool, layers)
    return dict(
        position=pos,
        slot=slot,
        batch=batch,
        bitwise_equal=all(writes.values()) and all(
            result["bitwise_equal"] for result in comparisons.values()
        ),
        expected_ring_writes=writes,
        comparisons=comparisons,
    )


def measure(layers):
    graphs = {arm: capture(arm, layers) for arm in ARMS}
    # The final replay leaves all arms at the live timed position and slot.
    cases = [check_replay(graphs, layers, *case) for case in CASES]
    orders = list(permutations(ARMS)) * 2
    repeats = 256 if len(layers) == 1 else 64
    raw = {arm: [] for arm in ARMS}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for order in orders:
        for arm in order:
            graph = graphs[arm][0]
            for _ in range(4):
                graph.replay()
            wall = time.time()
            start.record()
            for _ in range(repeats):
                graph.replay()
            end.record()
            end.synchronize()
            raw[arm].append(
                dict(
                    start=wall,
                    stop=time.time(),
                    us=start.elapsed_time(end) * 1000 / repeats,
                )
            )
    summary = {}
    for arm, rows in raw.items():
        values = [r["us"] for r in rows]
        summary[arm] = dict(
            median_us=median(values), cv=pstdev(values) / (sum(values) / len(values))
        )
    for arm in ARMS[:-1]:
        summary[arm]["delta_to_five_pct"] = 100 * (
            summary["five"]["median_us"] / summary[arm]["median_us"] - 1
        )
    print(len(layers), summary, flush=True)
    return dict(
        layers=len(layers),
        layer_indices=[s.layer_id for s in layers],
        cases=cases,
        position=TIMED_POSITION,
        rounds=len(orders),
        orders=orders,
        repeats=repeats,
        summary=summary,
        raw=raw,
    )


def large_ring(s):
    """Check a write above 4 GiB, its low alias, all other rows and padding."""
    low = 19
    row_bytes = fixture.D * 2
    offset = (1 << 32) // row_bytes + low
    far_window = replace(s.geometry, ring_start=offset)
    ref_window = replace(s.geometry, ring_start=0)
    far = torch.empty(
        (offset + 128, fixture.D), dtype=torch.bfloat16, device="cuda"
    )
    small = torch.empty((128, fixture.D), dtype=torch.bfloat16, device="cuda")
    s.position.zero_()
    s.step.slots.zero_()
    cases = []
    for batch in (0, -1):
        s.step.batch_ids.fill_(batch)
        small.fill_(SENTINEL)
        ref = forward("main", s, small, ref_window)
        for arm in ARMS[1:]:
            far.fill_(SENTINEL)
            actual = forward(arm, s, far, far_window)
            result = differences([ref], [actual], small[0], far[offset], [s])
            # Scan in bounded tiles to avoid multi-GiB temporary masks.
            untouched = torch.ones((), device="cuda", dtype=torch.bool)
            for region in (far[:offset], far[offset + 1 :]):
                for tile in region.split(65536, dim=0):
                    untouched &= (tile == SENTINEL).all()
            correct_write = bool((far[offset] != SENTINEL).any()) == (batch == 0)
            cases.append(
                dict(
                    arm=arm,
                    batch=batch,
                    low_alias_untouched=bool((far[low] == SENTINEL).all()),
                    non_target_rows_untouched=bool(untouched),
                    correct_write=correct_write,
                    comparison=result,
                    passed=correct_write and bool(untouched) and result["bitwise_equal"],
                )
            )
    return dict(
        layer=LAYER,
        byte_offset=offset * row_bytes,
        cases=cases,
        passed=all(case["passed"] for case in cases),
    )


def main():
    if torch.cuda.device_count() != 1 or get_gfx_runtime() != "gfx942":
        raise RuntimeError("Need exactly one assigned MI308X")
    legacy_hash = sha256(original.__file__)
    if legacy_hash != "36df0ceff5761fb467db7e26278a427b9cb5668a7e44549ff1a3b3ae446e0bba":
        raise ValueError("Unexpected original three-operation PR implementation")
    if triple is five:
        raise RuntimeError("Launchers are not distinct")
    config = json.loads((MODEL / "config.json").read_text())["text_config"]
    states = load_states(config)
    result = dict(
        three_op_source_sha256=legacy_hash,
        protocol=dict(
            checkpoint=MODEL.name,
            checkpoint_index_sha256=sha256(MODEL / "model.safetensors.index.json"),
            sources={
                "chain.py": sha256(__file__),
                "fixture.py": sha256(fixture.__file__),
                "checkpoint.py": sha256(checkpoint.__file__),
                "decode_query_window.py": sha256(five.__code__.co_filename),
            },
            tp=4,
            rank=0,
            seed=SEED,
            rms_norm_eps=config["rms_norm_eps"],
            torch=torch.__version__,
            flydsl=version("flydsl"),
            inputs="Seeded BF16 [1,1792] split into Q and KV, real layer weights.",
            units="GPU microseconds per complete chain replay.",
            arms=dict(
                main="DualRMSNormPerToken, wq_b and rope_quant_window",
                three="DualRMSNormPerToken and original projection/window fusion",
                five="Fused dual RMSNorm, Q quantization, wq_b, Q RoPE and KV ring",
            ),
        ),
        first=measure([states[LAYER]]),
        all_layers=measure(states),
        large_ring=large_ring(states[LAYER]),
    )
    result["passed"] = result["large_ring"]["passed"] and all(
        case["bitwise_equal"]
        for mode in ("first", "all_layers")
        for case in result[mode]["cases"]
    )
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["passed"]:
        raise AssertionError("Mismatch details recorded in /results/chain.json")


if __name__ == "__main__":
    main()
