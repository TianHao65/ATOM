# SPDX-License-Identifier: MIT
"""V4.1 FP4PTPC on gfx942. Fuse TP4 reduction only on one-row decode."""

import logging
from functools import partial

import torch
import torch.distributed as dist
from aiter import ActivationType
from aiter.dist.parallel_state import get_tp_group
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.shuffle import shuffle_weight
from aiter.utility.fp4_utils import e8m0_shuffle

from atom.config import get_current_atom_config
from atom.model_ops.communication_op import tensor_model_parallel_all_reduce
from atom.model_ops.moe import Mxfp4MoEMethod
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


class Dsv41M2Method(Mxfp4MoEMethod):
    """Use ATOM's MXFP4 loader and router with AITER's mixed expert kernels."""

    def __init__(self, quant_config, moe):
        config = get_current_atom_config()
        if (
            get_gfx_runtime() != "gfx942"
            or moe.tp_size != 4
            or moe.dp_size != 1
            or moe.use_ep
            or moe.moe_parallel_config.pcp_merge
            or moe.moe_parallel_config.dp_logical_ratio != 1
            or config.eplb_enable
            or config.enable_tbo
            or config.moe_backend != "standard"
            or moe.in_dtype != torch.bfloat16
            or config.speculative_config is not None
            or config.load_dummy
        ):
            raise ValueError(
                "Mega MoE TP M2 needs gfx942, TP4 DP1, BF16 and standard MoE "
                "without EP, TBO, speculative decoding or dummy weights"
            )
        super().__init__(quant_config, moe)
        self.use_triton = False
        self.use_triton_decode = False
        self.routed_rows_wire = None

    def process_weights_after_loading(self, layer):
        if (
            layer.num_fused_shared_experts != 1
            or layer.w13_bias is not None
            or layer.w2_bias is not None
            or self.static_input_scales
            or layer.activation != ActivationType.Silu
            or layer.apply_router_weight_on_input
            or layer.reduce_results
            or self.hidden_size != 5120
            or self.intermediate_size != 576
            or layer.intermediate_size_per_partition != 576
            or self.num_experts != 385
            or layer.top_k != 6
            or layer.swiglu_limit != 10.0
        ):
            raise ValueError(
                "Mega MoE TP M2 expects H5120 I576, six routed and one shared "
                "expert per token, dynamic activations and SwiGLU clamp 10"
            )
        shared = layer.shared_expert_staging.take_ptpc(layer)
        backend, local_forward = prepare_m2(layer, self.num_experts - 1, shared)
        layer.mega_tp_m2 = backend
        layer.mega_tp_m2_local_forward = local_forward
        # M2 owns its shuffled weights. Drop the checkpoint-layout copies.
        for parameter in (
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
        ):
            parameter.data = parameter.new_empty(0)

    def get_fused_moe_quant_config(self, layer):
        return None

    def apply(self, layer, x, topk_weights, topk_ids, **kwargs):
        x = x.contiguous()
        context = get_forward_context().context
        if x.shape[0] == 1 and context is not None and not context.is_prefill:
            return layer.mega_tp_m2(x, topk_weights, topk_ids)

        # The last bounded replay can have just one row. Keep every prefill
        # and larger decode on rank-local kernels with the normal ATOM sum.
        local = layer.mega_tp_m2_local_forward(
            x,
            layer.mega_tp_m2._weights,
            topk_weights,
            topk_ids,
            output=torch.empty_like(x),
        )
        return tensor_model_parallel_all_reduce(local)


def prepare_m2(layer, routed_experts, shared):
    """Prepare the backend and its rank-local fallback for the layer."""
    from aiter.ops.flydsl import mega_moe_tp_gfx942 as candidate

    group = get_tp_group()
    max_tokens = get_current_atom_config().max_num_batched_tokens
    cfg = candidate.MegaMoeTPConfig(
        rank=layer.tp_rank,
        world_size=layer.tp_size,
        model_dim=layer.hidden_size,
        inter_dim=layer.intermediate_size_per_partition,
        experts=routed_experts,
        topk=layer.top_k,
        max_local_tokens=(max_tokens + layer.tp_size - 1) // layer.tp_size,
        swiglu_limit=layer.swiglu_limit,
        comm_mode="ar",
    )
    shared_w1, shared_s1, shared_w2, shared_s2 = shared
    backend = candidate.MegaMoeTPGfx942(
        cfg,
        w1=shuffle_weight(layer.w13_weight[:routed_experts], layout=(16, 16)),
        w1_scale=e8m0_shuffle(layer.w13_weight_scale[:routed_experts].flatten(0, 1)),
        w2=shuffle_weight(layer.w2_weight[:routed_experts], layout=(16, 16)),
        w2_scale=e8m0_shuffle(layer.w2_weight_scale[:routed_experts].flatten(0, 1)),
        shared_w1=shared_w1,
        shared_w1_scale=shared_s1,
        shared_w2=shared_w2,
        shared_w2_scale=shared_s2,
        group=group.device_group,
        cpu_group=group.cpu_group,
        device=layer.w13_weight.device,
    )
    # Preserve the TP version's local kernel choices and deterministic
    # route sums. Omit the hooks that own peer communication.
    moe = candidate.moe_a8w4
    hooks = moe._TPHooks(
        stream_routes=backend._stream_routes(),
        decode_max_m=backend._decode_tier_max_m(),
        stream_pipe=backend._stream_pipe(),
        stream_slim=backend._stream_slim(),
        shared_gemm=candidate._shared_gemm_cfg,
        unpad=bool(candidate.UNPAD_I),
    )
    local_forward = partial(
        moe._flydsl_moe_a8w4_ptpc_tp,
        swiglu_limit=layer.swiglu_limit,
        hooks=hooks,
    )
    return backend, local_forward


def m2_layers(model):
    return [
        (name, module.mega_tp_m2)
        for name, module in model.named_modules()
        if hasattr(module, "mega_tp_m2")
    ]


def _watchdog_errors(layers):
    flags = torch.cat([backend.error_flag() for _, backend in layers]).tolist()
    return {name: bits for (name, _), bits in zip(layers, flags) if bits}


def m2_startup_check(model, stage, *, prepare=False):
    layers = m2_layers(model)
    if not layers:
        return
    group = get_tp_group()
    torch.cuda.synchronize()
    if prepare:
        dist.barrier(group=group.cpu_group)
        # M2 shares the peer workspace and compiled kernels across layers.
        # Its AR prepare API accepts ceil(rows / TP).
        layers[0][1].prepare((1,))
    local = _watchdog_errors(layers)
    peers = [None] * group.world_size
    dist.all_gather_object(peers, local, group=group.cpu_group)
    if any(peers):
        raise RuntimeError(f"Mega MoE TP M2 watchdog at {stage}: {peers}")
    if group.rank_in_group == 0:
        logger.info("Mega MoE TP M2 startup %s: all watchdogs clear", stage)


def close_m2_layers(model):
    """Close the symmetric workspace and report watchdog failures on this rank."""
    layers = m2_layers(model)
    if not layers:
        return
    errors = _watchdog_errors(layers)
    for _, backend in layers:
        backend.close()
    if errors:
        raise RuntimeError(f"Mega MoE TP M2 watchdog errors: {errors}")
