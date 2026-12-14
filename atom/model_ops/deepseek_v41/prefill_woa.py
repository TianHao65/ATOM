# SPDX-License-Identifier: MIT
"""MI308X TP4 BF16 grouped output projection for the long prefill chunks."""

from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import batched_gemm_bf16


def prefill_woa(x, weight, out):
    # Keep the caller's interleaved output view so wo_b needs no copy.
    group_size, instr = {2048: (4, 16), 8192: (8, 32)}[x.shape[0]]
    batched_gemm_bf16(
        x.transpose(0, 1),
        weight,
        YQ=out.transpose(0, 1),
        backend="triton",
        config={
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": group_size,
            "num_warps": 4,
            "num_stages": 2,
            "waves_per_eu": 2,
            "matrix_instr_nonkdim": instr,
            "cache_modifier": None,
            "NUM_KSPLIT": 1,
            "SPLITK_BLOCK_SIZE": 4096,
        },
    )
