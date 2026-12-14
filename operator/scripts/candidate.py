from types import SimpleNamespace as NS
from atom.models.deepseek_v41.attention import Attention
from atom.model_ops.deepseek_v41.decode_query_window import decode_query_window


def try_fused(s, pool, step, geometry):
    layer = NS(
        spec=NS(layer_id=s.layer_id),
        qk_norm=s.qk_norm,
        wq_b=NS(
            weight=s.weight,
            weight_scale=s.weight_scale,
            bias=None,
            is_output_padded=False,
            native_a8_group_rows=None,
        ),
        _decode_query_window_op=decode_query_window,
    )
    cache = NS(
        geometry=geometry,
        pool=pool,
        num_pages=1,
        kv_fp8=False,
        packed=False,
        window_fp8=False,
    )
    rope = NS(rope_dim=64, cos_cache=s.cos, sin_cache=s.sin)
    return Attention._try_decode_query_window(
        layer, s.query, s.kv, cache, step, rope
    )
