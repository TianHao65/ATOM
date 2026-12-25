# Reproduce the December 24 integration

[Serving report](../../serving/integrated-20261224.md) · [Measured environment and hashes](manifest.json) · [Artifact checksums](SHA256SUMS)

## Source trees

Use clean sibling clones of [TianHao65/ATOM](https://github.com/TianHao65/ATOM) and [TianHao65/aiter](https://github.com/TianHao65/aiter) at their published `dsv41-flash-mi308x-opt` branches. The [reference ATOM](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74) and [reference AITER](https://github.com/TianHao65/aiter/commit/49a234a9e08ca58f2ec0362d59ada9224bc13f5c) commits must be available locally.

In the parent directory of those clones, set `patch_dir` to the absolute path of this report's [patches](patches). Use independent clones for the candidates so each mounted checkout contains its Git metadata.

```bash
git -C ATOM checkout --detach 274a5eeda8852b99bf8d7a258a99e1ae4461cc74
git -C aiter checkout --detach 49a234a9e08ca58f2ec0362d59ada9224bc13f5c
git clone --no-hardlinks --no-checkout aiter aiter-combined
git clone --no-hardlinks --no-checkout ATOM atom-combined
git clone --no-hardlinks --no-checkout ATOM atom-prefetch
git -C aiter-combined checkout --detach 49a234a9e08ca58f2ec0362d59ada9224bc13f5c
git -C atom-combined checkout --detach 274a5eeda8852b99bf8d7a258a99e1ae4461cc74
git -C atom-prefetch checkout --detach 274a5eeda8852b99bf8d7a258a99e1ae4461cc74

git -C aiter-combined am "$patch_dir"/aiter/*.patch
git -C atom-combined am "$patch_dir"/atom/*.patch
git -C atom-prefetch am "$patch_dir"/prefetch/*.patch
```

Compare `git rev-parse 'HEAD^{tree}'` in each patched checkout with the measured digests.

| Checkout | Expected tree |
|---|---|
| `aiter-combined` | `488e919ab7bfa115d8bfef9202d8b146ff215d5e` |
| `atom-combined` | `5612652c9d718ec1147ecad920efe3202bd6704f` |
| `atom-prefetch` | `7645151bead954ebe01f3de1e00f19996e2580c6` |

The measured ATOM commit `ca1512a` and the compact patch series ending at `27e3085` have the same tree. The measured AITER commit is `620b037`. Applying the mail patches can produce different commit IDs, so use the tree digests.

## Serving

Follow the [pinned container and GPU setup](https://github.com/TianHao65/ATOM/blob/875a27abc82a66cf8615d4af0a37f90987ad1777/evaluation/deepseek_v41_flash/deepseek-v4.1-flash-1017-evaluation-guide.md#1-prepare-the-deepseek-v41-flash-1017-image-for-mi308x-gfx942) and keep the measured checkpoint and image. Use four idle MI308X devices with one-hop XGMI links across two NUMA nodes. Record read-only PTL state and format for all four devices before each start and through timing and scoring. The experiment used `Enabled / VECTOR,F8`.

Use the pinned [server launcher](https://github.com/TianHao65/ATOM/blob/875a27abc82a66cf8615d4af0a37f90987ad1777/evaluation/deepseek_v41_flash/server_tp4.sh) and its [NUMA wrapper](https://github.com/TianHao65/ATOM/blob/875a27abc82a66cf8615d4af0a37f90987ad1777/evaluation/deepseek_v41_flash/numa_exec.py). The measured launcher copied a prebuilt Top-6 module. The published launcher overlays the same provider files, rebuilds that module inside the benchmark container and checks the measured digest.

| Arm | ATOM tree mounted at `/app/ATOM` | AITER provider mounted at `/integration/aiter` |
|---|---|---|
| Reference | `ATOM` | `aiter` |
| Q/KV prefetch | `atom-prefetch` | `aiter` |
| Combined | `atom-combined` | `aiter-combined` |

Use the following shell fragment inside the benchmark container. Set `combined=1` for the combined arm and `capture=1` for the repeat series. The repeat configured the profiler at launch, timed the serving requests with profiling inactive and started capture afterward.

```bash
set -euo pipefail
launcher=$(mktemp)
trap 'rm -f "$launcher"' EXIT
provider=$(git -c safe.directory=/integration/aiter -C /integration/aiter rev-parse HEAD)
if [[ ${combined:-0} == 1 ]]; then
  export ATOM_DSV41_MHC_PACKED=1
  export ATOM_DSV41_M2_PREQUANT=1
  export ATOM_DSV41_REUSE_K512_BLOCKS=1
fi
edits=(-e "s/^provider=49a234a9e08ca58f2ec0362d59ada9224bc13f5c$/provider=$provider/")
if [[ ${capture:-0} == 1 ]]; then
  mkdir -p /bench/results/trace
  edits+=(-e 's|^unset ATOM_TORCH_PROFILER_DIR$|export ATOM_TORCH_PROFILER_DIR=/bench/results/trace|')
  edits+=(-e 's|--host 127.0.0.1|--torch-profiler-dir /bench/results/trace --host 127.0.0.1|')
fi
sed "${edits[@]}" /evaluation/server_tp4.sh > "$launcher"
bash "$launcher"
```

For each fresh server, run the pinned [100K client](https://github.com/TianHao65/ATOM/blob/875a27abc82a66cf8615d4af0a37f90987ad1777/evaluation/deepseek_v41_flash/client_con1.py) at C1 with its default 1,500 output tokens and a new output directory. The measured client performs the arithmetic check, prefix prime, warmup, and eight timed requests. Reproduce the order in [runs.csv](runs.csv). Verify 89,984 cached tokens and compare completion hashes, timing windows, latency variation and streaming gaps against the [measurement records](performance.json).

For the matched evaluator settings, see the [GSM8K protocol](gsm8k/combined/protocol.json). Use the frozen GSM8K train and test Parquet files, `lm_eval` 0.4.13's stock GSM8K task, the pinned checkpoint tokenizer, and the prompt hashes and seed list in that protocol. The [aggregate and per-question files](gsm8k/combined) and [separate dispatch captures](profiles) document the scored and profiled runs.
