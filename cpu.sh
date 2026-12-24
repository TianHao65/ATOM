#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
image=sha256:d767fac901aa3047f7020a6656fad9d546d174c9ae6623ff580a2c5da324864e
n=$1
shift
docker run --rm --network none --workdir /app/ATOM \
    --volume "$PWD/pr$n:/app/ATOM:ro" \
    --env HIP_VISIBLE_DEVICES=-1 --env ROCR_VISIBLE_DEVICES=-1 \
    --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONPATH=/app/ATOM \
    --env OMP_NUM_THREADS=2 --env GPU_ARCHS=gfx942 \
    --entrypoint bash "$image" -ec '
      # Hide GPU packages only inside this disposable, offline container.
      for name in aiter triton flydsl; do
          path=$(python3 -B -c "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec(\"$name\").origin).parent)")
          case "$path" in
              /app/aiter-test/aiter|/opt/venv/lib/python3.12/site-packages/*) mv "$path" "/tmp/disabled-$name";;
              *) echo "Unexpected module $path"; exit 2;;
          esac
      done
      exec python3 -B -m pytest -p no:cacheprovider -q -rs --disable-warnings --tb=short "$@"
    ' bash "$@"
