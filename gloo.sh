#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
image=sha256:d767fac901aa3047f7020a6656fad9d546d174c9ae6623ff580a2c5da324864e
n=$1
shift
docker run --rm --network none --workdir /app/ATOM \
    --volume "$PWD/idx-uniform-gloo.py:/app/idx-uniform-gloo.py:ro" --volume "$PWD/pr4384:/app/ATOM:ro" \
    --env HIP_VISIBLE_DEVICES=-1 --env ROCR_VISIBLE_DEVICES=-1 \
    --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONPATH=/app/ATOM \
    --env OMP_NUM_THREADS=2 --env GPU_ARCHS=gfx942 \
    --entrypoint bash "$image" -ec '
      exec python3 -B /app/idx-uniform-gloo.py
    ' bash "$@"
