"""Check reported negative underflow in the gfx942 decode query/window op."""

import json
from types import SimpleNamespace

import torch
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle
from aiter.ops.shuffle import shuffle_weight

from atom.model_ops.attentions.pool_layout.v4_pool_geometry import WindowParams
from atom.model_ops.deepseek_v41.decode_query_window import decode_query_window
from atom.model_ops.deepseek_v41.rope_window import rope_quant_window
from atom.model_ops.layernorm import DualRMSNormPerToken


def main():
    device = "cuda"
    props = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1
    assert props.gcnArchName.split(":", 1)[0] == "gfx942"
    assert props.multi_processor_count == 80
    fnuz = torch.float8_e4m3fnuz
    bf16 = torch.bfloat16
    rng = torch.Generator(device=device).manual_seed(942)

    def random(shape):
        return torch.randn(shape, device=device, generator=rng)

    packed = random((1, 1792)).to(bf16)
    q, kv = packed.split((1280, 512), dim=-1)
    q_gamma = torch.ones(1280, dtype=bf16, device=device)
    kv_gamma = random((512,)).to(bf16)
    norm = DualRMSNormPerToken(
        SimpleNamespace(weight=q_gamma, eps=1e-20),
        SimpleNamespace(weight=kv_gamma, eps=1e-20),
        quant_dtype=fnuz,
    )
    weight = shuffle_weight((random((8192, 1280)) * 16).to(fnuz))
    weight_scale = random((8192, 1)).abs().add_(0.01)
    angles = random((512, 32))
    cos, sin = angles.cos().to(bf16), angles.sin().to(bf16)
    position = torch.zeros(1, dtype=torch.int64, device=device)
    step = SimpleNamespace(
        batch_ids=torch.zeros(1, dtype=torch.int32, device=device),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
        slots=torch.zeros(1, dtype=torch.int32, device=device),
    )
    window = WindowParams(19, 192, 128, 128, 128)
    pool = torch.empty((384, 512), dtype=bf16, device=device)
    reference_pool = torch.empty_like(pool)

    def fused():
        return decode_query_window(
            q=q,
            weight=weight,
            q_norm_weight=q_gamma,
            kv_norm_weight=kv_gamma,
            weight_scale=weight_scale,
            cos=cos,
            sin=sin,
            positions=position,
            kv=kv,
            pool=pool,
            batches=step.batch_ids,
            cu=step.cu_seqlens_q,
            slots=step.slots,
            ring_start=window.ring_start,
            slot_rows=window.slot_rows,
        )

    fused()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused()

    def comparison(result, expected, expected_prefix):
        actual_q, actual_latent, actual_scale = result
        expected_q, expected_latent, expected_scale = expected
        actual_bytes = actual_latent.view(torch.uint8)
        expected_bytes = expected_latent.view(torch.uint8)
        prefix = actual_bytes.flatten()[: len(expected_prefix)].tolist()
        return {
            "prefix_bytes": prefix,
            "matches_oracle_prefix": prefix == expected_prefix,
            "latent_nan_bytes": int((actual_bytes == 0x80).sum().item()),
            "projected_q_nonfinite": int((~actual_q.isfinite()).sum().item()),
            "latent_exact": torch.equal(actual_bytes, expected_bytes),
            "scale_exact": torch.equal(actual_scale, expected_scale),
            "projected_q_exact": torch.equal(
                actual_q.view(torch.int16), expected_q.view(torch.int16)
            ),
            "kv_ring_exact": torch.equal(
                pool.view(torch.int16), reference_pool.view(torch.int16)
            ),
        }

    candidates = [
        ("copilot", [-(2.0**-24)], [0x00], 127, 0),
        (
            "neighbors",
            [-(2.0**-25), -(2.0**-19), -(2.0**-18), 2.0**-19, 2.0**-18, 0.0],
            [0x00, 0x00, 0x81, 0x00, 0x01, 0x00],
            128,
            1,
        ),
        (
            "signed_powers_of_two",
            [sign * 2.0**exp for sign in (-1, 1) for exp in range(-30, -15)],
            None,
            259,
            1,
        ),
    ]
    rows = []
    for name, values, expected_prefix, pos, slot in candidates:
        vals = torch.tensor(values, dtype=bf16)
        # All other Q lanes and every Q gamma are one. The common RMS factor
        # cancels against amax, so the exact normalized/scale ratio is 240*x.
        oracle = (vals.float() * 240).to(fnuz).view(torch.uint8).tolist()
        if expected_prefix is not None:
            assert oracle == expected_prefix
        q.fill_(1)
        q[0, : len(values)].copy_(vals)
        position.fill_(pos)
        step.slots.fill_(slot)
        reference_pool.fill_(9)
        qr, scale, kv_normed = norm(q, kv)
        ref = gemm_a8w8_bpreshuffle(qr, weight, scale, weight_scale, dtype=bf16).view(
            1, 16, 512
        )
        rope_quant_window(
            ref,
            kv_normed,
            cos,
            sin,
            position,
            rope_dim=64,
            ring=(reference_pool, step, window),
        )
        reference = ref, qr, scale
        reference_bytes = qr.view(torch.uint8)
        pool.fill_(9)
        eager = comparison(fused(), reference, oracle)
        pool.fill_(9)
        graph.replay()
        replay = comparison(captured, reference, oracle)
        rows.append(
            {
                "case": name,
                "input_q_prefix": vals.float().tolist(),
                "oracle_prefix_bytes": oracle,
                "position": pos,
                "slot": slot,
                "reference": {
                    "prefix_bytes": reference_bytes.flatten()[: len(values)].tolist(),
                    "latent_nan_bytes": int((reference_bytes == 0x80).sum().item()),
                    "projected_q_nonfinite": int((~ref.isfinite()).sum().item()),
                    "q_scale": float(scale.item()),
                },
                "fused_eager": eager,
                "fused_replay": replay,
            }
        )
    print(
        "Q_UNDERFLOW_RESULT",
        json.dumps(
            {
                "device": props.name,
                "gfx": props.gcnArchName,
                "cu": props.multi_processor_count,
                "torch": torch.__version__,
                "hip": torch.version.hip,
                "seed": 942,
                "shape_mnk": [1, 8192, 1280],
                "cases": rows,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
