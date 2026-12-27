# SPDX-License-Identifier: MIT
"""Compare the Decode projection on all TP4 shards, sequentially on one GPU."""

import hashlib
import json
from pathlib import Path

import torch
from aiter.ops import gemm_op_a8w8 as gemm
from aiter.ops.quant import dynamic_per_token_scaled_quant
from aiter.ops.shuffle import shuffle_weight
from safetensors import safe_open

from atom.model_ops.blockscale import dequantize_fp8_weight
from atom.model_ops.deepseek_v41 import woa_m1 as op
from atom.model_ops.utils import normalize_e4m3fn_to_e4m3fnuz

ROOT = Path("/weights")
INDEX = ROOT / "model.safetensors.index.json"
FILES = json.loads(INDEX.read_text())["weight_map"]
SEEDS = (20485, 4385, 9995, 1017)
G, N, K = 2, 1024, 4096
WIDTH = G * N


def load(key, rows=slice(None), cols=slice(None)):
    with safe_open(str(ROOT / FILES[key]), framework="pt", device="cpu") as f:
        return f.get_slice(key)[rows, cols].contiguous().cuda()


def weights(layer, rank):
    def part(width):
        return slice(rank * width, (rank + 1) * width)

    p = f"layers.{layer}.attn."
    wa = dequantize_fp8_weight(
        load(p + "wo_a.weight", part(WIDTH)),
        load(p + "wo_a.scale", part(WIDTH // 32)),
    )
    wb, sb, _ = normalize_e4m3fn_to_e4m3fnuz(
        load(p + "wo_b.weight", cols=part(WIDTH)), load(p + "wo_b.weight_scale")
    )
    assert wb.shape == (5120, WIDTH) and sb.shape == (5120, 1)
    return wa.view(G, N, K), shuffle_weight(wb, layout=(16, 16)), sb


def quant(y):
    q = torch.empty((1, WIDTH), device="cuda", dtype=torch.float8_e4m3fnuz)
    s = torch.empty((1, 1), device="cuda", dtype=torch.float32)
    dynamic_per_token_scaled_quant(q, y.view(1, WIDTH), s)
    return q, s


def compare(x, wa, wb, sb):
    # Match the ATOM bmm layout and AITER per-token quantizer.
    y = x.new_empty((1, G, N))
    torch.bmm(x.transpose(0, 1), wa.transpose(1, 2), out=y.transpose(0, 1))
    off, on = quant(y), op.woa_m1_fp8(x, wa)

    # Reconstruct the split BF16 row to isolate reduction from quantization.
    partial = torch.empty((2, WIDTH), device="cuda", dtype=torch.float32)
    op._woa_m1_gemv[(N // op._GEMV_BLOCK_N, G, 2)](
        x, wa, partial, K, N, op._GEMV_BLOCK_N, num_warps=op._GEMV_WARPS
    )
    split = (partial[0] + partial[1]).bfloat16().view_as(y)
    check = quant(split)
    # Vary only the accumulator precision for the independent reference.
    acc = torch.bmm(x.transpose(0, 1).double(), wa.transpose(1, 2).double())
    ref_y = acc.bfloat16().view_as(y)
    ref = quant(ref_y)

    def project(pair):
        q, s = pair
        return gemm.gemm_a8w8_bpreshuffle(q, wb, s, sb, dtype=torch.bfloat16)

    def mismatch(a, b):
        return int((a.view(torch.uint8) != b.view(torch.uint8)).sum())

    def relative(a, b):
        return float((a.float() - b.float()).norm() / b.float().norm())

    a, b, r = [q.float() * s for q, s in (off, on, ref)]
    u, v, t = [project(pair) for pair in (off, on, ref)]
    details = []
    for j in (off[0].float() != on[0].float()).flatten().nonzero().flatten().tolist()[:8]:
        details.append(dict(
            column=j, fp64=float(acc.flatten()[j]),
            bf16_off_on_ref=[float(z.flatten()[j]) for z in (y, split, ref_y)],
            fp8_off_on_ref=[float(p[0].float()[0, j]) for p in (off, on, ref)],
        ))
    return dict(
        bf16_diff=int((y != split).sum()),
        fp8_diff=mismatch(on[0], off[0]),
        scale_diff=int(not torch.equal(off[1], on[1])),
        fp8_off_vs_ref=mismatch(off[0], ref[0]),
        fp8_on_vs_ref=mismatch(on[0], ref[0]),
        fp8_on_vs_split_aiter=mismatch(on[0], check[0]),
        scale_on_vs_split_aiter=int(not torch.equal(on[1], check[1])),
        wob_diff=int((v != u).sum()),
        scale_rel=relative(on[1], off[1]),
        dequant_rel=relative(b, a),
        dequant_off_vs_ref_rel=relative(a, r),
        dequant_on_vs_ref_rel=relative(b, r),
        wob_rel=relative(v, u),
        wob_off_vs_ref_rel=relative(u, t),
        wob_on_vs_ref_rel=relative(v, t),
        examples=details,
    )


@torch.no_grad()
def main():
    assert op.woa_m1_supported_device()
    rows = []
    for rank in range(4):
        # Rank 0, seed 20485 reproduces the original 40-layer probe.
        rng = {s: torch.Generator().manual_seed(s + rank) for s in SEEDS}
        for layer in range(40):
            w = weights(layer, rank)
            for seed, generator in rng.items():
                x = torch.randn(1, G, K, generator=generator).bfloat16().cuda()
                rows.append(dict(
                    rank=rank, seed=seed + rank, layer=layer, **compare(x, *w)
                ))
        print(f"Checked rank {rank}", flush=True)
    keys = rows[0].keys() - {"rank", "layer", "seed", "examples"}
    summary = {
        k: (max if k.endswith("_rel") else sum)(row[k] for row in rows)
        for k in sorted(keys)
    }
    result = dict(
        index_sha256=hashlib.sha256(INDEX.read_bytes()).hexdigest(),
        rows=len(rows), fp8_bytes=len(rows) * WIDTH, wob_values=len(rows) * 5120,
        totals_and_max_relative_l2=summary,
    )
    print(json.dumps(result), flush=True)
    Path("precision.json").write_text(
        json.dumps(dict(result, per_row=rows), allow_nan=False, indent=2) + "\n"
    )
    assert summary["dequant_rel"] < 0.025 and summary["scale_rel"] < 0.01


if __name__ == "__main__":
    main()
