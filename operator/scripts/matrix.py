"""Measure DeepSeek-V4.1's layer 9 Q and KV path using TP4 rank-0 weights.

The parent and candidate receive the same BF16 slices from a packed latent.
Prefill visits every absolute position, in chunks of up to 8,192 tokens. Its
deferred ring write follows RoPE here because attention is outside the scope.
"""

from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle
from atom.model_ops.attentions.deepseek_v41.metadata import BatchStep, RequestSpan
from atom.model_ops.deepseek_v41.rope_window import rope_quant_window
from atom.model_ops.layernorm import DualRMSNormPerToken
from atom.model_ops.v4_kernels.state_writes import swa_write
from atom.models.deepseek_v41.pool_geometry import build_v41_pool_geometry

# The runner may mount the unchanged checkpoint helpers alongside this file
# or expose the adjacent wqb directory as a read-only mount.
from candidate import try_fused

if not Path(__file__).with_name("fixture.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "wqb"))
import checkpoint
import fixture


MODEL = Path("/models/DeepSeek-V4.1-Flash-1017-FP4PTPC")
OUT = Path("/results")
LENGTHS = tuple(1024 << n for n in range(10))
CHUNK = 8192
CONTEXT = 100_000
LAYER = 9
SEED = 61027
ROUNDS = 10
DECODE_STEPS_PER_GRAPH = 8
DECODE_REPLAYS = 32
SENTINEL = -4096


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases():
    for length in LENGTHS:
        yield "prefill", length, 1
    for batch in range(1, 129):
        yield "decode_batch", CONTEXT, batch
    for length in LENGTHS:
        yield "decode_context", length, 1


def inputs(template, phase, length, batch):
    """Preserve the stride and storage offsets from the packed wqkv_a output."""
    decode = phase != "prefill"
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    for start in ([length] if decode else range(0, length, CHUNK)):
        tokens = batch if decode else min(CHUNK, length - start)
        positions = (
            torch.full((tokens,), start, dtype=torch.int64, device="cuda")
            if decode
            else torch.arange(start, start + tokens, dtype=torch.int64, device="cuda")
        )
        packed = torch.randn(
            (tokens, fixture.K + fixture.D),
            device="cuda",
            dtype=torch.bfloat16,
            generator=rng,
        )
        query, kv = packed.split((fixture.K, fixture.D), dim=-1)
        yield SimpleNamespace(
            query=query,
            kv=kv,
            qk_norm=template.qk_norm,
            q_norm_weight=template.qk_norm.q_norm.weight,
            kv_norm_weight=template.qk_norm.k_norm.weight,
            eps=template.qk_norm.q_norm.eps,
            layer_id=LAYER,
            position=positions,
            cos=template.cos,
            sin=template.sin,
            weight=template.weight,
            weight_scale=template.weight_scale,
            geometry=template.geometry,
            decode=decode,
            batch=batch,
            start=start,
        )


def allocate(data):
    """Give each arm and each chunk independent output storage for validation."""
    s = SimpleNamespace(**vars(data))
    tokens, batch = s.position.numel(), s.batch
    per_request = tokens // batch
    s.step = BatchStep(
        requests=tuple(
            RequestSpan(i, s.start, i * per_request, per_request, batch - i)
            for i in range(batch)
        ),
        positions=s.position,
        cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32, device="cuda")
        * per_request,
        slots=torch.arange(batch, 0, -1, dtype=torch.int32, device="cuda"),
        batch_ids=(
            torch.arange(batch, dtype=torch.int32, device="cuda")
            if s.decode
            else torch.zeros(tokens, dtype=torch.int32, device="cuda")
        ),
        block_tables=torch.zeros((batch, 1), dtype=torch.int32, device="cuda"),
        scheduled_tokens=tokens,
        max_q_len=per_request,
        is_prefill=not s.decode,
        swa_replay_start=torch.zeros(batch, dtype=torch.int32, device="cuda"),
        swa_cached_until=torch.zeros(batch, dtype=torch.int32, device="cuda"),
    )
    rows = s.geometry.ring_start + (batch + 1) * s.geometry.slot_rows
    s.pool = torch.empty((rows, fixture.D), dtype=torch.bfloat16, device="cuda")
    return s


def forward(s, geo, enabled):
    step, pool = s.step, s.pool
    step.begin_forward()
    result = try_fused(s, pool, step, geo) if enabled else None
    if result is not None:
        if not step.decode:
            raise AssertionError("Prefill requires the unmodified KV attention source")
        if isinstance(result, tuple):
            q, qr, qr_scale = result
        else:
            q, qr, qr_scale = result, None, None
        return q, None, "fused", qr, qr_scale

    qr, qr_scale, kv_normed = s.qk_norm(s.query, s.kv)
    q = gemm_a8w8_bpreshuffle(
        qr, s.weight, qr_scale, s.weight_scale, dtype=torch.bfloat16
    ).view(step.running_tokens, fixture.H, fixture.D)
    current = None if step.decode else torch.empty_like(kv_normed)
    rope_quant_window(
        q,
        kv_normed,
        s.cos,
        s.sin,
        step.positions,
        rope_dim=fixture.ROPE,
        qat=current,
        ring=(pool, step, s.geometry) if step.decode else None,
    )
    if not step.decode:
        swa_write(
            current,
            step.positions,
            step.cu_seqlens_q,
            step.slots,
            pool,
            s.geometry,
            min(step.max_q_len, s.geometry.ring_slots),
        )
    return q, current, "fallback" if enabled else "parent", qr, qr_scale


def capture(data, geo, enabled, repeats):
    states = [allocate(chunk) for chunk in data]

    def run():
        return [forward(s, geo, enabled) for s in states]

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            outputs = run()
    # Discard any warmup values. Distinct poisons expose missing graph writes.
    poison = -123 if enabled else -456
    for s, (q, current, _, qr, qr_scale) in zip(states, outputs):
        s.pool.fill_(SENTINEL)
        q.fill_(poison)
        if current is not None:
            current.fill_(poison)
        if qr is not None:
            qr.view(torch.uint8).fill_(0xFF if enabled else 0x77)
            qr_scale.fill_(poison)
    graph.replay()
    torch.cuda.synchronize()
    return graph, (states, outputs)


def validate(graphs, geo):
    parents, before = graphs["parent"][1]
    candidates, after = graphs["enabled"][1]
    counts = dict(query=0, kv_payload=0, pool=0, qr=0, qr_scale=0)
    differences = {}
    for i, (a, b) in enumerate(zip(parents, candidates)):

        def same(name, x, y):
            if x.dtype != y.dtype or x.shape != y.shape:
                raise AssertionError((name, i, x.shape, x.dtype, y.shape, y.dtype))
            if x.dtype == torch.bfloat16:
                x, y = x.view(torch.int16), y.view(torch.int16)
            elif x.dtype == torch.float8_e4m3fnuz:
                x, y = x.view(torch.uint8), y.view(torch.uint8)
            elif x.dtype == torch.float32:
                x, y = x.view(torch.int32), y.view(torch.int32)
            if not torch.equal(x, y):
                differences[name] = differences.get(name, 0) + (x != y).sum().item()
            counts[name] += x.numel()

        same("query", before[i][0], after[i][0])
        if after[i][3] is not None:
            same("qr", before[i][3], after[i][3])
            same("qr_scale", before[i][4], after[i][4])
        if not a.decode:
            same("kv_payload", before[i][1], after[i][1])
        same("pool", a.pool, b.pool)
        # Check the parent wrote precisely the expected slots as well.
        rows = (a.pool != SENTINEL).any(dim=1).nonzero().flatten().tolist()
        expected = sorted(
            a.geometry.index(request.slot, p)
            for request in a.step.requests
            for p in range(
                max(request.position, request.end - geo.window_size), request.end
            )
        )
        if rows != expected:
            raise AssertionError(
                ("unexpected ring destinations", i, rows[:10], expected[:10])
            )
    return counts, differences


def measure(template, geo, phase, length, batch):
    data = list(inputs(template, phase, length, batch))
    prefill = phase == "prefill"
    repeats = 1 if prefill else DECODE_STEPS_PER_GRAPH
    replays = max(1, 8 // len(data)) if prefill else DECODE_REPLAYS
    graphs = {
        "parent": capture(data, geo, False, repeats),
        "enabled": capture(data, geo, True, repeats),
    }
    compared, mismatches = validate(graphs, geo)
    routes = {output[2] for output in graphs["enabled"][1][1]}
    if len(routes) != 1:
        raise AssertionError(("mixed routing", routes))
    # fixture.measure divides the graph time by this count. Here each unit
    # is a full prefill across all chunks or a single batch of decode rows.
    warmup = 12 if len(data) == 1 else 3
    for _ in range(warmup):
        for graph, _ in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    timing = fixture.measure(graphs, repeats, ROUNDS, replays)
    parent = timing["parent"]["p50_us_per_layer"]
    enabled = timing["enabled"]["p50_us_per_layer"]
    return dict(
        phase=phase,
        context_tokens=length,
        batch=batch,
        rows_per_call=data[0].position.numel(),
        chunks=len(data),
        first_position=data[0].start,
        last_position=length - 1 if prefill else length,
        route=routes.pop(),
        bitwise_equal=not mismatches,
        mismatched_elements=mismatches,
        compared_elements=compared,
        parent_us=parent,
        enabled_us=enabled,
        latency_change_pct=100 * (enabled / parent - 1),
        warmup_replays=warmup,
        units_per_graph=repeats,
        replays_per_round=replays,
        timing=timing,
    )


def main():
    if torch.cuda.device_count() != 1 or get_gfx_runtime() != "gfx942":
        raise RuntimeError("Need exactly one assigned MI308X")
    config = json.loads((MODEL / "config.json").read_text())["text_config"]
    fixture.MODEL_ROOT = MODEL
    fixture.TRAINED_POSITION = max(LENGTHS)
    template = fixture.layer_states(config, rank=0, count=LAYER + 1)[LAYER]
    tensors = checkpoint.Checkpoint(MODEL)
    eps = config["rms_norm_eps"]
    q_weight = tensors.tensor(f"layers.{LAYER}.attn.q_norm.weight")
    kv_weight = tensors.tensor(f"layers.{LAYER}.attn.kv_norm.weight")
    if q_weight.shape != (fixture.K,) or kv_weight.shape != (fixture.D,):
        raise ValueError("Unexpected RMSNorm weight shape")
    if q_weight.dtype != torch.bfloat16 or kv_weight.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 RMSNorm weights")
    template.qk_norm = DualRMSNormPerToken(
        SimpleNamespace(weight=q_weight, eps=eps),
        SimpleNamespace(weight=kv_weight, eps=eps),
        f"layers.{LAYER}.qk_norm",
        quant_dtype=torch.float8_e4m3fnuz,
    )
    template.weight.is_shuffled = True
    geo = build_v41_pool_geometry(
        SimpleNamespace(**config),
        block_size=128,
        kv_dtype="bf16",
        speculative_tokens=0,
        index_fp4=False,
        index_layout=None,
    )
    template.geometry = geo.window(LAYER, 1)
    protocol = dict(
        checkpoint=MODEL.name,
        checkpoint_index_sha256=sha256(MODEL / "model.safetensors.index.json"),
        sources={
            "matrix.py": sha256(Path(__file__)),
            "candidate.py": sha256(Path(__file__).with_name("candidate.py")),
            "fixture.py": sha256(Path(fixture.__file__)),
            "checkpoint.py": sha256(Path(checkpoint.__file__)),
        },
        torch=torch.__version__,
        flydsl=version("flydsl"),
        triton=version("triton"),
        tp=4,
        rank=0,
        layer=LAYER,
        rms_norm_eps=eps,
        compress_ratio=config["compress_ratios"][LAYER],
        dimensions=dict(N=fixture.N, K=fixture.K, heads=fixture.H, head_dim=fixture.D),
        seed=SEED,
        activations="Seeded BF16 [M,1792] split into Q and KV with row stride 1792.",
        weights="Checkpoint Q and KV RMSNorm, TP4 rank-0 wq_b weights and scales.",
        geometry=asdict(geo),
        window=asdict(template.geometry),
        pages_reserved=1,
        chunk_size=CHUNK,
        lengths=LENGTHS,
        rounds=ROUNDS,
        timing="GPU events, alternating arm order, median across complete rounds.",
        scope="Layer 9 Q/KV RMSNorm, per-token FP8 Q, wq_b, RoPE and KV update.",
        units="us per full prefill or per decode step. Context excludes the new decode token.",
    )
    results = []
    with (OUT / "matrix.jsonl").open("x") as output:
        for case in cases():
            row = measure(template, geo, *case)
            print(json.dumps(row), file=output, flush=True)
            print(*case, row["route"], row["parent_us"], row["enabled_us"], flush=True)
            results.append(row)
    (OUT / "matrix.json").write_text(
        json.dumps(dict(protocol=protocol, results=results), indent=2) + "\n"
    )
    if any(not row["bitwise_equal"] for row in results):
        raise AssertionError("Bitwise differences recorded in /results/matrix.json")


if __name__ == "__main__":
    main()
