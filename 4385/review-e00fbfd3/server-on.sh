#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1017-FP4PTPC on four selected MI308X GPUs.
set -euo pipefail
cd /app/ATOM

# Use the AITER revision shipped in the measured image.
aiter_sha=$(git -c safe.directory=/app/aiter-test \
  -C /app/aiter-test \
  rev-parse HEAD)
if [[ "$aiter_sha" != 130008b1c226477b97acdcf0a54c7e162444ceb5 ]]; then
  echo "Unexpected AITER commit $aiter_sha" >&2
  exit 1
fi

export ATOM_DSV41_DECODE_WOA_FP8=1
export HIP_VISIBLE_DEVICES=0,1,2,3
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH=/app/ATOM
export OMP_NUM_THREADS=4

export ATOM_DSV41_MHC_BACKEND=auto
export ATOM_MONO_ENABLE=0
export ATOM_DISABLE_MMAP=false
ATOM_ONLINE_QUANT_INFO_DIR=$(mktemp -d)
export ATOM_ONLINE_QUANT_INFO_DIR
export AITER_REUSE_IDENTICAL_COMM_GROUPS=1
export AITER_LOG_LEVEL=WARNING

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

export ATOM_USE_TRITON_MOE=0


unset ATOM_TORCH_PROFILER_DIR

exec python3 /evaluation/numa_exec.py python3 -m atom.entrypoints.openai_server \
  --model /models/DeepSeek-V4.1-Flash-1017-FP4PTPC \
  --served-model-name DeepSeek-V4.1-Flash-1017-FP4PTPC \
  --trust-remote-code \
  --host 127.0.0.1 \
  --server-port 28657 \
  --tensor-parallel-size 4 \
  --kv_cache_dtype bf16 \
  --index-cache-dtype fp8 \
  --max-model-len 102400 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.85 \
  --max-num-batched-tokens 8192 \
  --attn-prefill-chunk-size 8192 \
  --enable-prefix-caching \
  --block-size 16 \
  --state-checkpoint-interval-tokens 90000 \
  --state-checkpoint-demand \
  --online_quant_config '{"layer_quant_config":{"*.ffn.experts*":"ptpc_fp8"}}' \
  --level 0 \
  --cudagraph-capture-sizes '[1]'
