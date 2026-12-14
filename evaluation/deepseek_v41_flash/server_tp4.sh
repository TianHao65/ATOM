#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1017-FP4PTPC on four selected MI308X GPUs.
set -euo pipefail
cd /app/ATOM

# Use the AITER revision shipped in the measured image.
aiter_sha=$(git -c safe.directory=/app/aiter-test \
  -C /app/aiter-test \
  rev-parse HEAD)
if [[ "$aiter_sha" != e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0 ]]; then
  echo "Unexpected AITER commit $aiter_sha" >&2
  exit 1
fi

# Keep the image's native extensions and CK dependencies. Extract the pinned
# provider files into this disposable container only, before Python imports AITER.
provider=0077ce2197d28d671554e3a22891637644946f98
git -c safe.directory=/integration/aiter \
  -C /integration/aiter \
  archive "$provider" \
  aiter/jit/optCompilerConfig.json \
  aiter/ops/sparse_attn_v4_gfx942.py \
  aiter/ops/topk_ballot_gfx942.py \
  csrc/kernels/sparse_attn_v4_gfx942_kernels.cu \
  csrc/kernels/topk_ballot_kernels.cu \
  aiter/ops/flydsl/mega_moe_tp_gfx942.py \
  aiter/ops/flydsl/moe_a8w4.py \
  aiter/ops/flydsl/kernels/mega_moe_tp_gfx942 \
  'aiter/ops/flydsl/kernels/moe_gemm_2stage/gfx9_fp8/*_a8w4.py' |
  tar -xf - -C /app/aiter-test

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

# Mixed experts keep the original checkpoint weights. Do not convert to FP8.
export ATOM_USE_TRITON_MOE=0
export ATOM_DSV41_LUOCHENG_MOE=mega_tp_m2

# Indexer and compressed sparse attention
export ATOM_DSV41_BALLOT_TOPK=1
export ATOM_DSV41_PREFILL_INDEXER_TP=1
export ATOM_DSV41_HIP_CSA=1

# Input and output projections
export ATOM_DSV41_DECODE_MHC_FP8=1
export ATOM_DSV41_DECODE_WQ_B_Q_KV=1
export ATOM_DSV41_DECODE_WOA_FP8=1
export ATOM_DSV41_PREFILL_WOA_BMM=1
export ATOM_DSV41_PREFILL_WOB_RCCL=1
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
  --level 0 \
  --cudagraph-capture-sizes '[1]'
