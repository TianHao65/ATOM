# SPDX-License-Identifier: MIT
"""TP4 reduction for a 20 MiB rank-local wo_b output."""

import torch
from aiter.dist.parallel_state import get_tp_group
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.model_ops.communication_op import tensor_model_parallel_all_reduce


@torch_compile_guard(gen_fake=lambda local: torch.empty_like(local), mutates_args=[])
def prefill_wo_b_reduce(local: torch.Tensor) -> torch.Tensor:
    communicator = get_tp_group().device_communicator
    rccl = getattr(communicator, "pynccl_comm", None)
    if rccl is not None and not rccl.disabled:
        result = rccl.all_reduce(local)
        if result is not None:
            return result
    return tensor_model_parallel_all_reduce(local)
