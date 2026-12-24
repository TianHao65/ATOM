#!/bin/bash
set -eu
cd "$(dirname "$0")"
n=$1
case "$n" in
    4384)
        set -- tests/models/deepseek_v41/test_indexer.py \
               tests/test_config_compile_hash.py \
               tests/model_ops/test_sparse_indexer_chunk.py \
               tests/test_deepseek_v4_transfer_regions.py \
               tests/test_fp4_prefill_tp_split.py \
               tests/test_fp4_prefill_plane.py \
               tests/model_ops/test_indexer_layout.py \
               tests/model_ops/test_indexer_workspace.py \
               tests/test_indexer_cp_gate.py \
               tests/test_vllm_deepseek_v41_attention_copy.py
        ;;
    4385|4386)
        set -- tests/test_deepseek_v41_prefill_tile.py \
               tests/test_deepseek_v41_a8w4_attention.py \
               tests/test_vllm_deepseek_v41_attention_copy.py \
               tests/test_v41_attention_projection.py \
               tests/test_side_stream.py \
               tests/test_v41_plugin_runtime_contract.py \
               tests/test_v41_plugin_refusals.py \
               tests/test_indexer_cp_gate.py \
               tests/test_envs.py \
               tests/distributed/test_ulysses_config.py \
               tests/test_config_compile_hash.py \
               tests/test_compile_hash_arch.py \
               tests/test_compile_hash_spec.py
        ;;
esac
bash cpu.sh "$n" "$@" >"test-$n.log" 2>&1 || { tail -24 "test-$n.log"; exit 1; }
echo "$n"
tail -6 "test-$n.log"
