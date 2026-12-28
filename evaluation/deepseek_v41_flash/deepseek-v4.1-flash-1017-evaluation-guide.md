# DeepSeek-V4.1-Flash-1017 ATOM Evaluation Guide

## Results

**200.55 output tok/s** on four MI308X GPUs. The integrated build delivers **44.59% more throughput than official main** and **58.33% more than the original ATOM build (S0)**.

[FP4PTPC][model] · MI308X × 4 · TP4 · C1 · 100,000 input · 89,984 cached · 1,500 output · DSpark off · P50 latencies

| Metric | [S0](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/fused-moe/evidence/mega-tp-m2/ptl52-m2-ete-paired.json) | [main](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/pr-main-20261224.md#stable-starts) | [Latest](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/integrated-20261224.md) |
|---|---:|---:|---:|
| Output<br>tok/s | 126.67 | 138.70 | **200.55** |
| TTFT ms | 613.67 | 581.52 | **398.80** |
| TPOT ms | 7.411 | 6.817 | **4.726** |
| QPS | 0.08445 | 0.09247 | **0.13370** |
| E2E (s) | 11.727 | 10.802 | **7.486** |
| QPS/GPU | 0.02111 | 0.02312 | **0.03343** |

| Change | Latest vs. S0 | Latest vs. main |
|---|---:|---:|
| tok/s & QPS | **+58.33%** | **+44.59%** |
| TTFT | −35.01% | −31.42% |
| TPOT | −36.24% | −30.68% |
| E2E | −36.16% | −30.69% |

S0 is the unoptimized build. Official main is ROCm/ATOM [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522). Latest is the tested integration of `ca1512a` (ATOM) and `620b037` (AITER). All builds used the same eight inputs. GPU sets, software versions, expert formats and warmups differed. S0 retains the slow first request (1.46 s TTFT). [Compare the three configurations](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#original-atom-and-latest-build)

[Reproduce the combined build](#tracked-repositories) · [Run the client](#32-run-the-c1-client) · [Operator walkthrough](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md) · [Validation](#validation) · [Dashboard data](dashboard.json)

## What the optimizations change

The [S0–S8 operator studies](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/README.md#attention-follow-up-100k-serving) cover the move from online FP8 experts to mixed experts, TP4 sharding, sparse attention and grouped projections. The integration builds on those paths.

**Prefill.** The TP4 Indexer splits eligible query rows across ranks. Contiguous window addressing reduces KV lookup work, and grouped BF16 `wo_a` handles large tiles. [Prefill Indexer](reports/indexer/prefill-tp4.md) · [KV window](reports/sparse-attention/prefill-window.md) · [Grouped output](reports/output-projection/prefill-woa.md)

### Operator results

**Decode.** A single row passes through attention, the Indexer on selected layers, the output projection and the experts. Follow the links for each operator’s rationale, source and accuracy checks.

The two projection kernels reduce the cost of entering and leaving attention. The combined build keeps both kernels and reuses weights, candidate blocks and activations.

| Part of the forward pass | What changed | GPU work before → after |
|---|---|---:|
| Attention input | [Pack mHC weights](./reports/input-projection/decode-mhc-four-wave.md#packed-attention-mhc) and reuse the packed values during decode | 512.223 → 472.289 µs (−7.80%) |
| QKV projection | [Project one FP8 row](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/input-projection/wqkv-a-mi308x.md) with a dedicated `wqkv_a` kernel | 314.603 → 250.123 µs (−20.50%) |
| Query and KV window | [Prefetch `wq_b` tiles](./reports/input-projection/decode-wqb-rope-kv.md#qkv-prefetch) while the fused query kernel finishes normalization | 349.501 → 273.162 µs (−21.84%) |
| Sparse Indexer | [Reuse candidate blocks](./reports/indexer/decode-ballot.md#reuse-candidate-blocks) for the final K512 selection | 55.622 → 48.776 µs (−12.31%) |
| Attention output | [Reduce and quantize inside `wo_b`](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/output-projection/wo-ab-mi308x.md) so the projection no longer needs a separate combine launch | 641.048 → 481.120 µs (−24.95%) |
| Mixed experts | [Share the FP8 activation](./reports/fused-moe/mixed-a8w4-tp4.md#reuse-the-fp8-activation) between FFN mHC and GateUp | 34.202 → 33.001 µs (−3.51%) |

The two projection rows come from a [rank 0 profile](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/evidence/integrated-20261223/modules.csv) across 40 layers. The other four use [isolated replays](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/evidence/integrated-20261224/operators/screening.csv). Attention mHC and Q/KV cover 40 layers. The Indexer covers one layer 20 call. The expert row covers layer 20 from FFN mHC through Down and TP reduction. These scopes overlap, so use the serving measurements for the combined gain.

[Isolated replays][dec24-integrated] · [Attention mHC][dec24-mhc-check] · [Q/KV prefetch][dec24-qkv-check] · [FFN and MoE][dec24-moe-check] · [Indexer][dec24-indexer-check]

[Full operator index](reports/README.md) · [GPU profiles](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#module-timings) · [Implementation by module](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#implementation-by-module)

<a name="weekly-performance"></a>

### Matched comparisons

| Comparison | Baseline → optimized | What it measures |
|---|---:|---|
| [Mixed experts and fused TP reduction](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/fused-moe/fused-a8w4-moe-tp4.md#end-to-end-serving) | 126.67 → **134.85 tok/s** (+6.46%) | S0 → S1 keeps routed weights in MXFP4 and combines the Down projection with TP reduction |
| [Three to five Q/KV operations](./reports/serving/integrated-20261218/README.md) | 158.77 → **163.56 tok/s** (+3.02%) | Fold Q/KV RMSNorm and FP8 query quantization into the kernel that projects Q, applies RoPE and writes KV |
| [Input and output projections](./reports/serving/integrated-20261223/README.md) | 187.91 → **197.66 tok/s** (+5.19%) | Dedicated `wqkv_a` and fused `wo_b` with the five-operation Q/KV kernel present in both builds |
| [Q/KV prefetch only](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/integrated-20261224.md#benchmarking-and-profiling) | 193.59 → **194.96 tok/s** (+0.71%) | Start the weight reads inside the existing fused kernel |
| [Prefetch, packed mHC, FP8 reuse and K512](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/integrated-20261224.md) | 193.59 → **200.55 tok/s** (+3.60%) | Reuse packed attention weights, the GateUp input and Indexer candidates alongside Q/KV prefetch |

Read each row against its own control. Other changes between builds include sparse attention, the Indexer, Engram and routing. The projection build is the control for the last two rows. It measured 197.66 tok/s on GPUs 0–3 and 193.59 tok/s on GPUs 2–5. The combined gain includes prefetch. The percentages do not add up to the full-stack gain.

Each start timed eight requests. The first combined run reached 202.58 tok/s, but its reference exceeded the TTFT variation limit. The dashboard uses the complete stable pair, `base-r2` and `all-r2`. All 1,319 GSM8K generations matched in the combined, prefetch-only and reference builds.

[Combined report][dec24-integrated] · [Excel](reports/serving/integrated-20261224/integrated.xlsx) · [Per-start results][dec24-runs] · [Requests][dec24-requests] · [Serving PTL][dec24-serving-ptl] · [Validation](#validation) · [Dashboard JSON](dashboard.json) · [CSV](pr-comparisons.csv)

<details>
<summary>Matched serving comparisons for the projections and the combined build</summary>

| Serving metric | [Projection pair](reports/serving/integrated-20261223/README.md) | [Combined build](reports/serving/integrated-20261224/README.md) |
|---|---:|---:|
| Output (tok/s) | 187.91 → **197.66** (+5.19%) | 193.59 → **200.55** (+3.60%) |
| TTFT P50 (ms) | 394.97 → **395.67** (+0.18%) | 399.39 → **398.80** (−0.15%) |
| TPOT P50 (ms) | 5.051 → **4.788** (−5.19%) | 4.899 → **4.726** (−3.54%) |
| QPS (req/s) | 0.125273 → **0.131771** (+5.19%) | 0.129061 → **0.133703** (+3.60%) |
| E2E P50 (s) | 7.966 → **7.575** (−4.91%) | 7.743 → **7.486** (−3.32%) |
| QPS per GPU | 0.031318 → **0.032943** (+5.19%) | 0.032265 → **0.033426** (+3.60%) |

Each column uses its own baseline. The projection comparison averaged two starts per build on GPUs 0–3. The combined comparison used the stable repeat on GPUs 2–5. Its first reference start exceeded the 5% TTFT variation limit. The projection build reached **197.66 tok/s**, up **56.04%** from S0 across the two stacks.

</details>

<a name="december-23--integrated-serving"></a>

<details>
<summary>Projection builds, validation and measurement files</summary>

The two projection changes saved 391 ms per request on the matched prompts. Both builds included the five-operation query and KV-window kernel. ATOM changed from `9a33bc0` to `274a5ee` with AITER `49a234a` on both sides.

Each build ran twice with eight timed requests per fresh start. The projection comparison averages the two start medians for latency and the two full-window rates for throughput. All 16 paired outputs matched. Both builds scored **1,220/1,319 (92.49%)** on strict and flexible GSM8K, with identical generations for every question.

[Integrated report](reports/serving/integrated-20261223/README.md) · [Excel](reports/serving/integrated-20261223/integrated.xlsx) · [Per-start results](reports/serving/integrated-20261223/timings.csv) · [Requests](reports/serving/integrated-20261223/requests.csv) · [PTL](reports/serving/integrated-20261223/ptl.jsonl.gz) · [Dashboard JSON](dashboard.json) · [CSV](pr-comparisons.csv)

The [five-operation build](reports/serving/integrated-20261218/README.md) delivered 163.56 tokens/s. The [three-operation build](reports/serving/integrated-20261214/README.md) delivered 161.62 tokens/s. The 5.19% increase uses the projection reference.

| Projection change | Rank 0 per decode step, 40 layers | Latency change |
|---|---:|---:|
| [Ordered FP8 `wqkv_a`](reports/serving/integrated-20261223/README.md#input-projection) | 314.603 → 250.123 µs | −20.50% |
| [Fused `wo_a` reduction and `wo_b`](reports/serving/integrated-20261223/README.md#output-projection) | 641.048 → 481.120 µs | −24.95% |

The projection profile captured 731 → 691 forward kernels per step on each rank. [Four-rank evidence](reports/serving/integrated-20261223/kernels.json) · [Validation](#validation) · [All module reports](reports/README.md) · [Reproduction](#tracked-repositories)

</details>

<a name="december-24--individual-prs-against-atom-main"></a>

<details>
<summary>Individual PRs against main and query fusion variants</summary>

Each PR ran alone with online PTPC FP8 experts on MI308X TP4, C1. The combined build uses mixed A8W4 experts. These results have separate baselines.

| ATOM build | Output tok/s | TTFT (ms) | TPOT (ms/token) | E2E (s) |
|---|---:|---:|---:|---:|
| Main [`918343dc`](https://github.com/ROCm/ATOM/commit/918343dc8d8b42e779a1684bd43fe82fce3d6522) | 138.70 | 581.52 | 6.817 | 10.802 |
| [#4384](https://github.com/ROCm/ATOM/pull/4384) · Prefill Indexer TP4 · [`3b48a999`](https://github.com/ROCm/ATOM/commit/3b48a999102788e833e2e8e28fcb46e4690ed554) | 139.51 (+0.58%) | **536.53 (−7.74%)** | 6.811 (−0.08%) | 10.746 (−0.52%) |
| [#4385](https://github.com/ROCm/ATOM/pull/4385) · Decode `wo_a` + FP8 · [`2f8f2280`](https://github.com/ROCm/ATOM/commit/2f8f2280896c20d3b7dac6dde328ac0ecc00eab2) | **142.91 (+3.03%)** | 581.39 (−0.02%) | 6.608 (−3.06%) | 10.489 (−2.90%) |
| [#4386](https://github.com/ROCm/ATOM/pull/4386) · Decode Q/KV fusion · [`8976ab95`](https://github.com/ROCm/ATOM/commit/8976ab954196d64463109ceda2878f614bf7fcc3) | 139.42 (+0.52%) | 582.13 (+0.11%) | 6.775 (−0.62%) | 10.739 (−0.58%) |

For each metric, compare one stable start per PR with the mean of two stable main starts. Each start contained eight timed requests. Four other PR starts missed the stability limits. Including those starts puts all three PRs below main in pooled throughput. [Later switch A/B validation](#individual-pr-validation) uses each PR revision as its own control.

[Full comparison](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/pr-main-20261224.md) · [Excel](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/evidence/pr-main-20261224/pr-comparison.xlsx) · [Summary JSON](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/evidence/pr-main-20261224/summary.json) · [All nine starts](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/evidence/pr-main-20261224/runs.csv) · [72 requests](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/evidence/pr-main-20261224/requests.csv) · [PTL samples](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/evidence/pr-main-20261224/ptl.csv)

The #4385 retest at `6d38a453` used four starts in off/on/on/off order. One enabled start met the stability limits at 141.50 tokens/s, 581.17 ms TTFT, 6.670 ms TPOT and 10.579 s E2E. Both disabled starts and the other enabled start had multi-second stream gaps. The [merge-head retest](https://github.com/TianHao65/ATOM/blob/ac0835220f6f4dd646bb339f8ec7293a3c7c963a/4385/review-e00fbfd3/README.md) at `e00fbfd3` separately measured 138.24 → 142.79 tok/s (+3.29%) with the switch off and on. [Four-start results][pr4385-serving]

### Operator PRs

**Three operations vs. five in #4386**

The [#4386](https://github.com/ROCm/ATOM/pull/4386) study compares the original projection, RoPE and KV write fusion with a kernel that also handles Q/KV RMSNorm and FP8 Q quantization. Both PR builds use the same ATOM base, AITER `e62e1a7e` and online PTPC FP8 experts. The five-operation integrated measurements use AITER `0077ce21`, MXFP4 routed experts and the other integrated optimizations.

| Warm prefix · E2E P50 | No PR | Three operations | Five operations | Five vs no PR | Five vs three |
|---|---:|---:|---:|---:|---:|
| Round 1 | 11.080 s | 11.292 s | **10.909 s** | −1.54% | −3.39% |
| Round 2 | 11.344 s | 11.057 s | **10.940 s** | −3.56% | −1.06% |

The 1K–512K input sweep at C1 and the C1–128 concurrency sweep at 1K input each generated 128 tokens per request. At 512K the E2E gain over main was below 0.1% in both rounds. Higher concurrency showed no consistent benefit. The two TP4 groups shared one host. Some timed requests coincided with server startup on the other group, including the second-round five-operation warm requests and C2–128 waves.

[Report](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/README.md) · [Excel](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/ATOM-4386-PTL34-20261216.xlsx) · [Round 1 CSV](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/results.csv) · [Round 2 CSV](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/round2-results.csv) · [Timing windows](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/windows.json)

[Matched GSM8K scores](#validation) · [All reports by module](reports/README.md) · [Dashboard fields](#dashboard) · [Setup](#tracked-repositories)

</details>

<a name="reproduce"></a>

## 1. Prepare the DeepSeek-V4.1-Flash-1017 image for MI308X (gfx942)

### Tracked repositories

**Use the combined path below to reproduce 200.55 tok/s.** The default [server launcher](server_tp4.sh) alone runs the 197.66 tok/s projection build. The combined build needs both patched source trees and the launcher settings in [section 3.1](#31-launch-the-atom-server).

| Target | ATOM | AITER | What to run |
|---|---|---|---|
| Combined integration | `ca1512a` | `620b037` | Apply the [verified patches](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/evidence/integrated-20261224/patches), check both trees and run the combined launcher below |
| Integration control | `274a5ee` | `49a234a` | Use the projection code with the same profiling configuration as the combined build |
| Projection comparison | `9a33bc0` → `274a5ee` | `49a234a` | Use the separate projection commands on fresh servers |
| Upstream control | `918343dc` | `130008b1` | [Official main setup with online PTPC FP8 experts](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/pr-main-20261224.md#data) |

Both working repositories track `dsv41-flash-mi308x-opt`. The branches carry documentation and may advance beyond the measured revisions. Start from the pinned projection commits below. [Source manifest](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/evidence/integrated-20261224/manifest.json) · [Full reproduction notes][dec24-reproduce]

| Repository | Tracking branch | Projection base commit |
|---|---|---|
| [TianHao65/ATOM](https://github.com/TianHao65/ATOM) | [dsv41-flash-mi308x-opt](https://github.com/TianHao65/ATOM/tree/dsv41-flash-mi308x-opt) | [`274a5eeda8852b99bf8d7a258a99e1ae4461cc74`](https://github.com/TianHao65/ATOM/commit/274a5eeda8852b99bf8d7a258a99e1ae4461cc74) |
| [TianHao65/aiter](https://github.com/TianHao65/aiter) | [dsv41-flash-mi308x-opt](https://github.com/TianHao65/aiter/tree/dsv41-flash-mi308x-opt) | [`49a234a9e08ca58f2ec0362d59ada9224bc13f5c`](https://github.com/TianHao65/aiter/commit/49a234a9e08ca58f2ec0362d59ada9224bc13f5c) |

The projection-only control uses ATOM [`9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d`](https://github.com/TianHao65/ATOM/commit/9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d) with the same AITER provider, image and checkpoint. The integration includes the five-operation query path, mixed A8W4 experts, packed projection weights, the MI308X router, TP4 Engram projection and a single-row LM head.

<details>
<summary>Features and implementation links</summary>

| Module | Optimizations enabled by [server_tp4.sh](server_tp4.sh) on eligible shapes |
|---|---|
| MoE | [Mixed A8W4 and TP4 reduction](reports/fused-moe/mixed-a8w4-tp4.md) |
| Indexer | [Prefill row sharding](reports/indexer/prefill-tp4.md) · [Decode Wave-Ballot top-512](reports/indexer/decode-ballot.md) |
| Sparse attention | [HIP CSA and inverse RoPE](reports/sparse-attention/hip-csa.md) · [Contiguous KV window](reports/sparse-attention/prefill-window.md) · [Full 512-slot prefix](reports/sparse-attention/prefill-full-prefix.md) |
| Input projection | [Ordered single-row `wqkv_a`](reports/serving/integrated-20261223/README.md#input-projection) · [Four-wave mHC and FP8](reports/input-projection/decode-mhc-four-wave.md) · [Five-operation Decode query fusion](reports/serving/integrated-20261218/README.md) |
| Output projection | [Fused `wo_a` reduction and `wo_b`](reports/serving/integrated-20261223/README.md#output-projection) · [Decode `wo_a` and FP8](reports/output-projection/decode-woa-fp8.md) · [Prefill BF16 `wo_a`](reports/output-projection/prefill-woa.md) · [Prefill `wo_b` RCCL](reports/output-projection/prefill-wob-rccl.md) |

[Feature commits and historical comparisons](reports/README.md) · [S0–S8 validation](reports/validation/README.md) · [Integration tests](https://github.com/TianHao65/ATOM/commit/86f519d932a2a63048d8b3f52d8a2be5c4cc1b98)

</details>

### Pull the ROCm 7.2.4 image

Pull the measured `rocm/atom-dev` image by digest. The image includes AITER, Triton and FlyDSL.
Start in a working directory with space for the two repositories and their worktrees.

```bash
IMAGE=rocm/atom-dev@sha256:723e4d1562441a4465d6c15dccfa7f1c89a606b82fb14f359c8a7bd3c14e37cb
docker pull "$IMAGE"
```

### Check out the integrated branches

Run the following from a fresh working directory. Use separate clones for the patched ATOM and AITER trees so the launcher can read Git metadata from each mounted repository.

```bash
BRANCH=dsv41-flash-mi308x-opt

git clone \
  --single-branch \
  --branch "$BRANCH" \
  https://github.com/TianHao65/ATOM.git

git clone \
  --single-branch \
  --branch "$BRANCH" \
  https://github.com/TianHao65/aiter.git

git -C aiter cat-file -e 49a234a9e08ca58f2ec0362d59ada9224bc13f5c^{commit}

git -C aiter checkout --detach 49a234a9e08ca58f2ec0362d59ada9224bc13f5c
git clone \
  --single-branch \
  --branch dsv41-gfx942-ballot-topk-report \
  https://github.com/TianHao65/ATOM.git atom-evidence

git -C atom-evidence checkout --detach 8c3d426973228f145e2866f2e26ec6b7f2d8b1bf
EVIDENCE="$PWD/atom-evidence/evidence/integrated-20261224"
(cd "$EVIDENCE" && sha256sum -c SHA256SUMS)

git clone --no-hardlinks --no-checkout ATOM atom-combined
git clone --no-hardlinks --no-checkout aiter aiter-combined
git -C atom-combined checkout --detach 274a5eeda8852b99bf8d7a258a99e1ae4461cc74
git -C aiter-combined checkout --detach 49a234a9e08ca58f2ec0362d59ada9224bc13f5c
git -C atom-combined am "$EVIDENCE"/patches/atom/*.patch
git -C aiter-combined am "$EVIDENCE"/patches/aiter/*.patch

git -C atom-combined rev-parse 'HEAD^{tree}'
git -C aiter-combined rev-parse 'HEAD^{tree}'

ATOM_DIR="$PWD/atom-combined"
AITER_DIR="$PWD/aiter-combined"
```

Check the tree IDs before launching. Replaying the patches can produce different commit IDs.

| Checkout | Expected source tree |
|---|---|
| `atom-combined` | `5612652c9d718ec1147ecad920efe3202bd6704f` |
| `aiter-combined` | `488e919ab7bfa115d8bfef9202d8b146ff215d5e` |

<details>
<summary>Prepare the integration control or the projection comparison</summary>

Use the unpatched ATOM clone to create the two projection worktrees. The integration control uses the projection candidate.

```bash
git -C ATOM worktree add \
  --detach \
  ../integrated \
  274a5eeda8852b99bf8d7a258a99e1ae4461cc74

git -C ATOM worktree add \
  --detach \
  ../reference \
  9a33bc06ef69d8edbeaaf3a40ce871a46d8a7b6d

ATOM_DIR="$PWD/integrated"
AITER_DIR="$PWD/aiter"
```

For the **integration control**, keep these paths and set `combined=0` inside the container. For the **projection pair**, use `$PWD/reference` for the baseline and `$PWD/integrated` for the candidate with the [projection launchers](#launch-reference).

</details>

<details>
<summary>Reproduce the standalone comparison for #4385 only</summary>

This pair used ATOM [`9a59c3c0`][parent] → [`fdec29b7`][woa-sha] and the image's AITER [`e62e1a7e`][aiter-sha] in both arms.
Use [server_tp4_4385.sh](server_tp4_4385.sh) for both launches. It converts routed experts to `ptpc_fp8` online.

```bash
git -C ATOM fetch --no-tags --depth=1 origin \
  9a59c3c087bd62af576b2edef3be3667b70f88ca \
  fdec29b7bf9d18ccd25611edac1ab40e73d20cc6

git -C ATOM worktree add \
  --detach \
  ../before \
  9a59c3c087bd62af576b2edef3be3667b70f88ca

git -C ATOM worktree add \
  --detach \
  ../after \
  fdec29b7bf9d18ccd25611edac1ab40e73d20cc6
```

Use `AITER_DIR="$PWD/aiter"`. Before each Docker launch in section 2, select one arm in the host shell.

```bash
# Baseline
ATOM_DIR="$PWD/before"
unset ATOM_DSV41_DECODE_WOA_FP8
```

```bash
# Candidate
ATOM_DIR="$PWD/after"
export ATOM_DSV41_DECODE_WOA_FP8=1
```

Inside each fresh container, run the historical launcher.

```bash
bash /evaluation/server_tp4_4385.sh
```

Use `timing-before` and `timing-after` as separate client output directories, and `accuracy-before` and `accuracy-after` for the corresponding fresh GSM8K starts.

</details>

## 2. Set up the ATOM environment

### Runtime

The [launcher](server_tp4.sh) checks the image's AITER base at [`e62e1a7e`][aiter-sha], then overlays 33 provider files from the selected AITER provider in the disposable container. It rebuilds the Top-6 routing module and checks its SHA-256 against the binary used for the measurement. The source rebuild produced the same binary in the pinned image. The timed runs used a prebuilt copy.

[Combined performance](reports/serving/integrated-20261224/performance.json) · [Combined requests][dec24-requests] · [Projection performance JSON](reports/serving/integrated-20261223/performance.json) · [Projection request log](reports/serving/integrated-20261223/requests.csv)

| Component | Version or setting |
|---|---|
| Checkpoint | [ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC][model] at `97cc9b32` |
| GPUs | 4 × MI308X, gfx942, 80 CUs per GPU, PTL `Enabled / VECTOR,F8` |
| Cache and experts | BF16 KV cache, 128-token KV pages, FP8 index cache, MXFP4 routed experts and one shared FP8 expert |
| [PyTorch](https://github.com/pytorch/pytorch) | `2.10.0+rocm7.2.4.lw.git3d3aa833` |
| [Transformers](https://github.com/huggingface/transformers) | `5.16.1` |
| [Triton](https://github.com/triton-lang/triton) | `3.9.0+amd.rocm7.2.0.git24d5394c` for the [grouped GEMV in #4385][woa-src] |
| [FlyDSL](https://github.com/ROCm/FlyDSL/tree/v0.5.5) | `0.5.5` in the image, used by mixed MoE and the reference projections |
| PyHIP and MoRI | Neither component required a separate checkout for this run. |

### Check the GPUs on the host

Before each launch, check utilization, VRAM and process ownership. Match the four idle GPUs to their PCI bus IDs and render devices.
Record PTL state and formats with read-only queries before and throughout each run.

```bash
amd-smi static \
  --limit \
  --bus \
  --gpu all \
  --json
```

Use only GPUs verified as `Enabled / VECTOR,F8`. Never change PTL. If a reading is unavailable, record it as unavailable and keep the evaluation pending.

### Launch the Docker container

Use the same host shell as in section 1 with `ATOM_DIR` and `AITER_DIR` set for the selected build. Set `MODEL_DIR` to the directory containing the pinned checkpoint files.
Replace the four example render devices with the ones verified above.

Use a fresh container for each run. The container sees GPUs 0–3. The host mounts both repositories read-only.

```bash
MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017-FP4PTPC

docker run \
  --rm \
  -it \
  --init \
  --network host \
  --ipc host \
  --cap-add SYS_NICE \
  --ulimit memlock=-1 \
  --device /dev/kfd \
  --device /dev/dri/renderD128 \
  --device /dev/dri/renderD136 \
  --device /dev/dri/renderD144 \
  --device /dev/dri/renderD152 \
  --volume "$ATOM_DIR:/app/ATOM:ro" \
  --volume "$AITER_DIR:/integration/aiter:ro" \
  --volume "$PWD/ATOM/evaluation/deepseek_v41_flash:/evaluation:ro" \
  --volume "$MODEL_DIR:/models/DeepSeek-V4.1-Flash-1017-FP4PTPC:ro" \
  --env ATOM_DSV41_DECODE_WOA_FP8 \
  --workdir /app/ATOM \
  --entrypoint /bin/bash \
  "$IMAGE"
```

## 3. Run the single-node TP4 benchmark

### 3.1. Launch the ATOM server

**Combined build and control.** In the fresh container, set `combined=1` for the combined build, or `combined=0` for its control. Use `capture=1` on both sides for the matched repeat. This configures the profiler but keeps recording off during timing. For the scored GSM8K launches, use `capture=0`.

```bash
combined=1
capture=1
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

The temporary launcher reads the mounted provider’s commit. With `combined=1` it also enables the three combined-build switches. Q/KV weight prefetch is part of the patched ATOM kernel. It needs no extra switch.

<a name="launch-reference"></a>

<details>
<summary>Projection comparison only · 187.91 → 197.66 tok/s</summary>

For the projection candidate, run the [fixed TP4 launcher](server_tp4.sh) in the container. One server handles prefill and decode, with speculative decoding off. The launcher sets `ATOM_DSV41_WQKV_MI308X=1` and `ATOM_DSV41_WOB_MI308X=1`. Keep ordered accumulation for this measurement.

```bash
bash /evaluation/server_tp4.sh
```

For the reference build, start the container with the reference worktree and remove the two new exports from a temporary launcher inside that container.

```bash
sed \
  -e '/^export ATOM_DSV41_WOB_MI308X=/d' \
  -e '/^export ATOM_DSV41_WQKV_MI308X=/d' \
  /evaluation/server_tp4.sh > /tmp/reference.sh

bash /tmp/reference.sh
```

</details>

<details>
<summary>Show the common server arguments before the profiler edits</summary>

[numa_exec.py](numa_exec.py) interleaves memory across the NUMA nodes available to the server process.

```bash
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

```

</details>

### 3.2. Run the C1 client

Once the server is ready at `http://127.0.0.1:28657`, open a second host terminal in the working directory from section 1.
The [benchmark client](client_con1.py) needs NumPy and aiohttp. Run it once for the active server.

```bash
cd ATOM/evaluation/deepseek_v41_flash

python3 client_con1.py \
  --out timing-combined
```

Use a new output directory for every start, for example `timing-control` for the integration control. After each run, stop only your own server and exit its container. Verify that the port and GPUs are free.
To reproduce [#4385][woa], follow the two-arm instructions in section 1.

### 3.3. Check the benchmark results

Each output directory contains `BENCHMARK.json`, `metrics.csv` and `requests.jsonl`.
Check that the client exited successfully, `succeeded=8` and `cache_target_met=true`.
Keep all eight requests (`c1-r0` through `c1-r7`). Flag any overlap with other workloads and exclude affected windows from weekly reporting.

<details>
<summary>Warmup and metric definitions</summary>

The client checks a simple arithmetic prompt, primes a 90,000-token prefix (seed 42), then warms up the full 100K/1,500 shape (suffix seed 999).
The eight timed requests use suffix seeds 1000–1007, temperature 0, streaming and `ignore_eos=true`.

- **TTFT** measures the time from request start to the first nonempty content or reasoning chunk.
- **TPOT** is the time from that first chunk to the end of the stream divided by 1,499.
- **E2E** measures the time from request start through the SSE `[DONE]` event.
- **P50** applies to the three latencies. Divide 8 requests and 12,000 output tokens by the full timed window in seconds to get total QPS and output tokens/s. Divide total QPS by 4 for QPS per GPU.

For the **combined comparison**, use the single stable repeat per build (`base-r2` and `all-r2`). The [run ledger][dec24-runs] includes all six starts and the isolated Q/KV variant.

For the **projection comparison**, run four independent starts in reference, candidate, candidate, reference order. Use a fresh output directory for each. For each arm, average the two per-start P50 values and average the two full-window rates. Retain all requests and flag a start if any latency CV exceeds 5% or the largest gap between content chunks exceeds 100 ms. The [excluded starts](reports/serving/integrated-20261223/excluded.json) include the early baseline with a 12.89 s request and the trial that missed the three-dimensional serving input.

</details>

## 4. Profiling and analysis

**Combined path.** [Four-rank timings][dec24-module-timings] show a reduction in forward span from 4,793–4,798 to 4,565–4,570 µs per decode step across rank medians. The combined path uses 690 launches per step, down from 691. [Operator breakdown](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#combined-build) · [Dispatch][dec24-gsm-dispatch]

**Projection pair.** The following traces isolate `wqkv_a` and `wo_b` on the same five-operation Q/KV path.

[Prefill control](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/README.md#prefill) · [Input Perfetto](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/input-projection/wqkv-a-mi308x.md#perfetto) · [Output Perfetto](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/output-projection/wo-ab-mi308x.md#perfetto) · [Per-layer CSV](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/evidence/integrated-20261223/layers.csv)

[Layer 10](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/operators/README.md#layer-10) shows the repeated 16 → 15 launch sequence. The ordered input projection replaces a GEMM one for one. The output path retains the packed `wo_a` GEMV, then combines the partial reduction and FP8 quantization with `wo_b`. The TP4 sum follows. Layers with additional Indexer or Engram work also save one launch.

[Projection kernel measurements](reports/serving/integrated-20261223/kernels.json) cover separate profiling runs. The 100K request generated 24 tokens for profiling. Every rank recorded 23 decode steps, with 40 calls per step to each new kernel. The forward span fell from 4,990–4,996 µs to 4,760–4,765 µs across rank medians. The serving measurements used the full 1,500-token output with profiling disabled.

<details>
<summary>Earlier operator traces for #4385 and #4386</summary>

For [#4386][wqb] on the official base, rank 0 spent **588.245 → 344.963 µs per Decode step (−41.36%)** across 40 layers on normalization, quantization, projection, Q RoPE and the KV window write. The chain used 120 → 40 launches. [Per-rank measurements](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/perfetto/operator-comparison.json) · [Trace views](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/README.md#benchmarking-and-profiling)

In the earlier [#4385][woa] study, rank 0 spent **657.56 → 461.69 µs per decode step (−29.79%)** on `wo_a` and FP8 quantization across 40 layers.
Inspect the [raw traces for all four ranks][woa-traces] or use `jq` to read the [per-rank comparison][woa-op].

```bash
PROFILE=https://raw.githubusercontent.com/TianHao65/ATOM/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/perfetto/operator-comparison.json
curl -fsSL "$PROFILE" |
  jq '.operator.decode_median_step_us | {before, after}'
```

</details>

<details>
<summary>Capture a separate projection-pair 100K/24 profile</summary>

1. For the projection study, use a separate copy of [server_tp4.sh](server_tp4.sh) for profiling. Replace `unset ATOM_TORCH_PROFILER_DIR` with `export ATOM_TORCH_PROFILER_DIR=/trace`, add `--torch-profiler-dir /trace` to the server arguments and mount a fresh writable directory at `/trace`.
2. On a fresh server, run only the warmup portion of [client_con1.py](client_con1.py). Stop after the cache check in `benchmark()`, before the eight timed requests. Keep the warmup at 1,500 output tokens (suffix seed 999).
3. Send `POST /start_profile`. Issue one request with `prompt_ids(0)` (suffix seed 1000), 100,000 input tokens and 24 output tokens. Verify 89,984 cached tokens. Send `POST /stop_profile` and save all four rank traces.
4. Sum prefill kernel times over both chunks. For decode, sum the kernel times across 40 layers per step, then take the median over matching steps. Use the unprofiled runs from section 3 for end-to-end metrics.

</details>

## 5. Run the GSM8K accuracy evaluation

Use a fresh TP4 server for each revision. Run [eval_gsm8k.py](eval_gsm8k.py) from `ATOM/evaluation/deepseek_v41_flash` in a separate Python 3.11+ environment.
Install [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) with its API dependencies for `local-completions`, [datasets](https://github.com/huggingface/datasets) and Transformers.

```bash
python3 -m pip install \
  'lm-eval[api]==0.4.13' \
  'datasets==5.2.0' \
  'transformers==5.16.1'
```

Make the checkpoint tokenizer available at `/models/DeepSeek-V4.1-Flash-1017-FP4PTPC` in the evaluation environment.
Save the train and test files from [openai/gsm8k at `740312ad`][dataset] under these names.

```text
gsm8k/train.parquet
gsm8k/test.parquet
```

Use a fresh server for each arm. Set the checkpoint directory in the evaluator shell to the same local snapshot mounted by the server. The guide client uses port 28657 by default.

```bash
MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017-FP4PTPC
python3 eval_gsm8k.py \
  accuracy-integrated \
  --tokenizer "$MODEL_DIR"
```

The evaluator runs all 1,319 test questions with 3-shot prompts, greedy decoding, temperature 0, C1 and a 256-token generation cap.
Keep the checkpoint, tokenizer, evaluator, dataset, prompts, order, stop rules and serving options fixed across each pair.
Check `EVAL_STATUS.json` for `complete`. The evaluator verifies the task, data and prompt hashes and recomputes both exact-match scores from individual answers.

### Validation

<a name="december-24--integrated-build"></a>

#### Combined build

| Configuration | ATOM | AITER | Strict match | Flexible extract | Exact generations vs reference |
|---|---|---|---:|---:|---:|
| Reference | `274a5ee` | `49a234a` | 1,220/1,319 | 1,220/1,319 | Reference |
| Q/KV prefetch | `c9a883c` | `49a234a` | 1,220/1,319 | 1,220/1,319 | 1,319/1,319 |
| Combined | `ca1512a` | `620b037` | 1,220/1,319 | 1,220/1,319 | 1,319/1,319 |

All four MI308X GPUs reported PTL `Enabled / VECTOR,F8` throughout scoring. A separate replay of question 0 recorded 58 decode steps per rank. In the combined build, Q/KV, packed attention mHC, FFN mHC dual output and FP8 GateUp ran across all 40 layers, and the candidate K512 path ran once per step. The [100K Indexer check][dec24-indexer-check] verifies selected IDs at the target shape.

- Combined · [Protocol][dec24-gsm-protocol] · [Scores][dec24-gsm-scores] · [Per-question results][dec24-gsm-questions] · [PTL][dec24-gsm-ptl] · [Dispatch][dec24-gsm-dispatch]
- Q/KV prefetch · [Protocol][dec24-prefetch-protocol] · [Scores][dec24-prefetch-scores] · [Per-question results][dec24-prefetch-questions] · [PTL][dec24-prefetch-ptl]

#### Individual PR validation

Each full GSM8K pair ran with the relevant switch off and on at the same PR revision, using the same MI308X TP4 setup and verified PTL `Enabled / VECTOR,F8`. The earlier serving comparison against `918343dc` has its own [validation scope](https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/pr-main-20261224.md#validation). GSM8K against that main revision is pending.

| PR and ATOM revision | Strict match, off → on | Flexible extract, off → on | Exact generations |
|---|---:|---:|---:|
| [#4384][s4] · `3b48a999` | 1,220/1,319 → 1,218/1,319 | 1,220/1,319 → 1,217/1,319 | 388/1,319 |
| [#4385][woa] · `6d38a453` | 1,215/1,319 → 1,222/1,319 | 1,214/1,319 → 1,221/1,319 | 361/1,319 |
| [#4386][wqb] · `8976ab95` | 1,226/1,319 → 1,219/1,319 | 1,226/1,319 → 1,218/1,319 | 410/1,319 |

Both #4384 arms used replicated Indexer scoring on GSM8K. A separate MI308X test matched every selected ID at both split-scoring shapes. In separate question-0 replays, #4385 and #4386 each exercised all 40 layers in all 58 decode steps per rank. [Protocols, scores, per-question results, PTL, dispatch and target-shape checks][pr-validation]

<a name="december-23--mi308x-tp4-ptl52"></a>

#### Projection pair

| Configuration | ATOM | Strict match | Flexible extract |
|---|---|---:|---:|
| Reference | `9a33bc0` | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |
| Ordered projections | `274a5ee` | 1,220/1,319 (92.49%) | 1,220/1,319 (92.49%) |

All 1,319 generated responses matched. Both arms used PTL `Enabled / VECTOR,F8` throughout scoring. A separate replay of question 0 recorded 58 single-token decode steps per rank. Both optimized projections ran on all 40 layers in every candidate step.

[Protocol](reports/serving/integrated-20261223/gsm8k-protocol.json) · [Scores](reports/serving/integrated-20261223/gsm8k.json) · [Per-question evidence](reports/serving/integrated-20261223/gsm8k-per-question.csv.gz) · [PTL receipts](reports/serving/integrated-20261223/gsm8k-ptl.jsonl.gz) · [Dispatch](reports/serving/integrated-20261223/kernels.json)

<details>
<summary>Earlier validation studies</summary>

[Three versus five operations](reports/serving/integrated-20261218/README.md#validation)

**Official-base #4386 study**

| #4386 configuration | ATOM | Strict match | Flexible extract |
|---|---|---:|---:|
| No PR | [`10fb33f8`](https://github.com/TianHao65/ATOM/commit/10fb33f8de3674b70d7cdd7ed8a4b349f9efa368) | 1,230/1,319 | 1,229/1,319 |
| Three operations | [`64a504d8`](https://github.com/TianHao65/ATOM/commit/64a504d806248e2ec35bf8337a4f737bc2d77152) | 1,227/1,319 | 1,227/1,319 |
| Five operations | [`4b7ec190`](https://github.com/TianHao65/ATOM/commit/4b7ec1904244a773fc7bbd53d888754bc568c4ce) | 1,227/1,319 | 1,226/1,319 |

All three runs used matching 3-shot prompts, greedy decoding at temperature 0, C1 and a 256-token cap. The five-operation version scored three fewer correct answers than main under both rules. Separate traces of the first question confirmed 40 fused calls per Decode step on all four ranks for 58 steps. Only the three-operation build also launched 40 separate normalization and quantization kernels per step.

[Protocol](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/gsm8k-protocol.json) · [Scores](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/gsm8k.json) · [Per question](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/gsm8k-per-question.csv.gz) · [PTL](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/gsm8k-ptl.jsonl.gz) · [Three-operation trace audit](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/three-way/three-dispatch.json) · [Five-operation trace audit](https://github.com/TianHao65/ATOM/blob/08a708a7ec87adf8cb1b84907cd000e661db10ff/validation/gsm8k-dispatch.json)

<details>
<summary>Standalone PR and CSA scores</summary>

The original PRs used different revisions. The #4386 row covers the earlier three-operation kernel. All four MI308X GPUs reported PTL `Enabled / VECTOR,F8` throughout these scored runs.

| PR | strict-match | flexible-extract | Evidence |
|---|---:|---:|---|
| [#4384][s4] | 1220/1319 → 1224/1319 | 1220/1319 → 1225/1319 | [Protocol][s4-gsm8k-protocol] · [Scores][s4-gsm] · [Per question][s4-gsm8k-per-question] · [PTL][s4-gsm-ptl] |
| [#4385][woa] | 1220/1319 → 1220/1319 | 1220/1319 → 1220/1319 | [Protocol][woa-gsm8k-protocol] · [Scores][woa-gsm] · [Per question][woa-gsm8k-per-question] · [PTL][woa-gsm-ptl] |
| [#4386][wqb] | 1220/1319 → 1233/1319 | 1220/1319 → 1233/1319 | [Protocol][wqb-gsm8k-protocol] · [Scores][wqb-gsm] · [Per question][wqb-gsm8k-per-question] · [PTL][wqb-gsm-ptl] |
| [CSA][csa] | 1223/1319 → 1217/1319 | 1222/1319 → 1217/1319 | [Protocol][csa-gsm8k-protocol] · [Scores][csa-gsm] · [Per question][csa-gsm8k-per-question] · [PTL][csa-gsm-ptl] |

- [#4384][s4-path] used the fallback for all 1,319 short prompts (289–922 tokens). At the [two target shapes][s4-check], 8,192 × 49,024 and 2,048 × 50,048, all 5,242,880 top-512 indices per rank matched, including 96 padding rows.
- In separate replays of question 0, [#4385][woa-path] and [#4386][wqb-path] ran their optimized single-token decode kernels in all 40 layers on all four ranks. [CSA][csa-path] ran in both prefill and decode. These traces cover question 0 only. See the numerical checks for [#4385][woa-check], [#4386][wqb-check] and [CSA][csa-check].

</details>

</details>

<a name="6-report-weekly-performance-and-operator-changes"></a>

## 6. Publish the results

### Dashboard

| Field | Value |
|---|---|
| Project | DeepSeek-V4.1-Flash-1017 |
| Model | [ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC][model] · `97cc9b32` |
| Platform | 4 × AMD Instinct MI308X (gfx942, 80 CUs per GPU) |
| Parallelism | TP4 |
| Speculative | Off (DSpark disabled, MTP 0) |
| PD disaggregation | No (prefill and decode share one server) |
| Serving framework | ATOM |
| Deployment guide | [Evaluation guide](#deepseek-v41-flash-1017-atom-evaluation-guide) |

Read `weekly_results[0]` from [dashboard.json](dashboard.json) and match it to the only `weekly_source=1` row in [pr-comparisons.csv](pr-comparisons.csv). The [combined report][dec24-integrated] gives the measured code and all starts. The weekly entry uses the stable repeat, with one eight-request start per arm. The projection measurement is in `weekly_history`.

For automated updates, use the [raw dashboard JSON](https://raw.githubusercontent.com/TianHao65/ATOM/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/dashboard.json) and [raw comparison CSV](https://raw.githubusercontent.com/TianHao65/ATOM/dsv41-flash-mi308x-opt/evaluation/deepseek_v41_flash/pr-comparisons.csv). Read `latest_operator_study` for the independent PRs against main and `latest_pr_validation` for the later same-revision switch comparisons. The CSV leaves `requests_per_arm` blank where a mean of two main starts (16 requests) is compared with one PR start (8 requests). [All nine starts](https://github.com/TianHao65/ATOM/blob/2039bba587f9c3a3662a1593b9cf879e008ddab4/evidence/pr-main-20261224/runs.csv)

<details>
<summary>Standalone controls and kernel settings</summary>

The [standalone projection entry](https://github.com/TianHao65/ATOM/blob/ab924e224e88e72de45c2634551e44223db4bd47/evaluation/deepseek_v41_flash/deepseek-v4.1-flash-1017-evaluation-guide.md#weekly-performance) measured #4385 alone. Its primary run recorded 133.94 tokens/s and 11.156 s E2E. The #4386 rows below cover the original three-operation kernel.

Each standalone PR in this table used the same [ATOM baseline][parent] and [AITER revision][aiter-sha].
Each comparison measures a single change.

| PR and tested ATOM revision | Operator change | Rank 0 GPU time, before → after |
|---|---|---:|
| [#4384][s4] · [`5650ff55`][s4-sha] | Shard prefill Indexer rows across TP4 and gather top-512 indices | [60.84 → 16.70 ms (−72.55%)][s4-op] |
| [#4385][woa] · [`fdec29b7`][woa-sha] | Fuse decode `wo_a` grouped projection and FP8 quantization | [657.56 → 461.69 µs (−29.79%)][woa-op] |
| [#4386][wqb] · [`ba4ac34f`][wqb-sha] | Fuse decode `wq_b`, query RoPE and KV writes | [410.76 → 310.80 µs (−24.34%)][wqb-op] |
| [ATOM #1][csa] + [AITER #2][csa-aiter] · [`b27a7fec`][csa-sha] | Fuse HIP CSA and inverse RoPE during decode | [1,200.99 → 573.74 µs (−52.23%)][csa-op] |

Prefill times cover both chunks. Decode times are medians per step across 40 layers.
The [end-to-end comparisons](pr-comparisons.csv) use eight requests per run. Each restart has its own baseline.
[#4384][s4] reduced TTFT by more than 7% in both runs. For [#4386][wqb], the change in QPS reversed direction after restart.

| PR | Run | TTFT P50 (ms) | TPOT P50 (ms/token) | Total QPS (req/s) |
|---|---|---:|---:|---:|
| [#4384][s4] | [Primary][s4-run] | 584.79 → 540.28 (−7.61%) | 7.360 → 7.032 (−4.46%) | 0.085874 → 0.090213 (+5.05%) |
| [#4384][s4] | [Restart][s4-repeat] | 584.13 → 541.62 (−7.28%) | 7.041 → 7.218 (+2.52%) | 0.089750 → 0.088141 (−1.79%) |
| [#4385][woa] | [Primary][woa-run] | 584.79 → 585.47 (+0.12%) | 7.360 → 7.053 (−4.17%) | 0.085874 → 0.089296 (+3.98%) |
| [#4385][woa] | [Restart][woa-repeat] | 584.13 → 583.81 (−0.05%) | 7.041 → 6.962 (−1.12%) | 0.089750 → 0.090989 (+1.38%) |
| [#4386][wqb] | [Primary][wqb-run] | 584.79 → 585.87 (+0.19%) | 7.360 → 7.278 (−1.11%) | 0.085874 → 0.087113 (+1.44%) |
| [#4386][wqb] | [Restart][wqb-repeat] | 584.13 → 585.04 (+0.16%) | 7.041 → 7.038 (−0.04%) | 0.089750 → 0.089252 (−0.55%) |
| [CSA][csa] | [Primary][csa-run] | 586.50 → 493.08 (−15.93%) | 7.191 → 6.565 (−8.70%) | 0.087960 → 0.096682 (+9.92%) |

The paired CSA experiment counts once across both PRs. It increased QPS by 9.92% and reduced the GSM8K strict-match count by six.
Both runs used [ATOM `b27a7fec`][csa-sha] and AITER `e62e1a7e` with a [compatibility patch][patch] from [`e91b7ada`][csa-provider].
The original AITER base [lacked `spec_verify_pick`][compat]. Only `ATOM_DSV41_HIP_CSA` changed from `0` to `1`.

</details>

<details>
<summary>Historical PR branches, flags and review changes</summary>

| PR | Source branch | Enabled setting |
|---|---|---|
| [#4384][s4] | [feat/dsv41-gfx942-prefill-indexer-row-split][s4-branch] | `ATOM_DSV41_PREFILL_INDEXER_TP=1` on all ranks |
| [#4385][woa] | [perf/dsv41-gfx942-decode-woa-fp8][woa-branch] | `ATOM_DSV41_DECODE_WOA_FP8=1` |
| [#4386][wqb] | [perf/dsv41-gfx942-decode-q-kv-window][wqb-branch] | `ATOM_DSV41_DECODE_WQ_B_Q_KV=1` |
| CSA | [ATOM feat/dsv41-gfx942-hip-csa][csa-branch] · [AITER feat/gfx942-dsv41-hip-csa][provider-branch] | `ATOM_DSV41_HIP_CSA=1` |

After measurement, [`9f73faba`][s4-review] added regression tests for [#4384][s4].
For [#4385][woa], [`5ce88269`][woa-review] added tests and a source header. The [executable code stayed identical][woa-id].
The [S0–S8 cumulative report][history] used a different software stack.

</details>

<a name="weekly-updates"></a>

### Update the dashboard feed

1. Give each feature its own commit and English report in [reports](reports/README.md). Target the [tracking branch](#tracked-repositories) in the relevant ATOM or AITER repository. Include a before/after table and percentage change for each optimization in the PR description. Cross-link paired PRs and count the measurement once.
2. Add each comparison to [pr-comparisons.csv](pr-comparisons.csv), with a separate row for each restart. Compute change as `100 × (after / before − 1)`. Lower latency and higher throughput indicate improvement.
3. Move the previous weekly entry to `weekly_history`. Update the current `weekly_results`, `stack`, tested commits and the matching CSV row together. Set `weekly_source=1` on exactly one row. Publish combined performance only from a measured integration with verified PTL. Keep incomplete accuracy checks pending.

<details>
<summary>Operator PR description template</summary>

```markdown
## What
Operator, affected phase, shape, opt-in flag and fallback.

## Data
Hardware, PTL, model revision, runtime versions and workload.
Before and after ATOM / AITER SHAs, plus any patches and paired PR.

## Benchmarking and Profiling
| Metric | Before | After | Change (%) |
|---|---:|---:|---:|
| Operator time (unit, rank, scope) | | | |
| TTFT P50 (ms) | | | |
| TPOT P50 (ms/token) | | | |
| E2E P50 (ms) | | | |
| QPS total (req/s) | | | |
| QPS / GPU (req/s) | | | |
| Output (tok/s) | | | |

Link both runs, per-request timings and PTL receipts.
Include before and after screenshots for prefill and decode, each with a direct Perfetto link.
Report repeat results separately and flag any regressions or contention.

## Validation
Run matched 3-shot GSM8K at C1, temperature 0, with a 256-token generation cap.
Report strict-match and flexible-extract before and after, each out of 1,319.
Link the protocol, aggregate scores, per-question results and PTL receipts.
Describe dispatch coverage and link numerical checks for any fallback shapes.
```

</details>

[aiter-sha]: https://github.com/TianHao65/aiter/commit/e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0
[dec24-integrated]: https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/integrated-20261224.md
[dec24-gsm-dispatch]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/profiles/combined-dispatch.json
[dec24-gsm-protocol]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/gsm8k/combined/protocol.json
[dec24-gsm-ptl]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/gsm8k/combined/ptl.jsonl.gz
[dec24-gsm-questions]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/gsm8k/combined/per-question.csv.gz
[dec24-gsm-scores]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/gsm8k/combined/scores.json
[dec24-indexer-check]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/operators/index04_1.json
[dec24-mhc-check]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/operators/mhcp01_1.json
[dec24-module-timings]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/profiles/modules.csv
[dec24-moe-check]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/operators/moe05.json
[dec24-prefetch-protocol]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/gsm8k/prefetch/protocol.json
[dec24-prefetch-ptl]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/gsm8k/prefetch/ptl.jsonl.gz
[dec24-prefetch-questions]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/gsm8k/prefetch/per-question.csv.gz
[dec24-prefetch-scores]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/gsm8k/prefetch/scores.json
[dec24-qkv-check]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/operators/query02.json
[dec24-reproduce]: https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/serving/integrated-20261224.md#reproduce-the-source-trees
[dec24-requests]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/requests.csv
[dec24-runs]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/runs.csv
[dec24-serving-ptl]: https://github.com/TianHao65/ATOM/blob/8c3d426973228f145e2866f2e26ec6b7f2d8b1bf/evidence/integrated-20261224/serving-ptl.jsonl.gz
[pr-validation]: https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/README.md
[pr4385-serving]: https://github.com/TianHao65/ATOM/blob/96ac87474ce3d42d4fc75bc2cdfc39b6e2dc0644/4385/serving/summary.json
[compat]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/validation/base-compatibility.json
[csa]: https://github.com/AFDEAPAC/ATOM/pull/1
[csa-aiter]: https://github.com/AFDEAPAC/aiter/pull/2
[csa-branch]: https://github.com/TianHao65/ATOM/tree/feat/dsv41-gfx942-hip-csa
[csa-check]: https://github.com/TianHao65/ATOM/tree/f44a67d075faa2d2f51b1c791d9e619757b2feb3/operator
[csa-gsm]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/gsm.json
[csa-gsm-ptl]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/gsm-ptl.jsonl.gz
[csa-gsm8k-per-question]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/gsm8k-per-question.csv.gz
[csa-gsm8k-protocol]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/gsm8k-protocol.json
[csa-op]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/perfetto/operator-comparison.json
[csa-path]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/coverage/README.md
[csa-provider]: https://github.com/TianHao65/aiter/commit/e91b7ada79204da24d50079cca7f8156d14d02af
[csa-run]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/serving/ete.json
[csa-sha]: https://github.com/TianHao65/ATOM/commit/b27a7fecfd66385605bbfbb6e0b9bb2ca1b511b8
[dataset]: https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main
[history]: https://github.com/TianHao65/ATOM/blob/dsv41-gfx942-ballot-topk-report/README.md
[model]: https://huggingface.co/ginsongsong/DeepSeek-V4.1-Flash-1017-FP4PTPC/tree/97cc9b32c970864edce0f3fc186d3042b04e3a36
[parent]: https://github.com/ROCm/ATOM/commit/9a59c3c087bd62af576b2edef3be3667b70f88ca
[patch]: https://github.com/TianHao65/ATOM/blob/f44a67d075faa2d2f51b1c791d9e619757b2feb3/validation/aiter-e62e1a7e-csa.patch
[protocol]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/protocol/serving.json
[provider-branch]: https://github.com/TianHao65/aiter/tree/feat/gfx942-dsv41-hip-csa
[s4]: https://github.com/ROCm/ATOM/pull/4384
[s4-branch]: https://github.com/TianHao65/ATOM/tree/feat/dsv41-gfx942-prefill-indexer-row-split
[s4-check]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/long-indexer.json
[s4-gsm]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm.json
[s4-gsm-ptl]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm-ptl.jsonl.gz
[s4-gsm8k-per-question]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm8k-per-question.csv.gz
[s4-gsm8k-protocol]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/gsm8k-protocol.json
[s4-op]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/perfetto/operator-comparison.json
[s4-path]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/validation/gsm8k-target-layers.json
[s4-repeat]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/repeat/ete.json
[s4-review]: https://github.com/TianHao65/ATOM/commit/9f73faba9e1b80a2d097b27f747ea4f984f60b6e
[s4-run]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/s4/serving/ete.json
[s4-sha]: https://github.com/TianHao65/ATOM/commit/5650ff551a1a908820fb9f002b0f3f72cae996d8
[woa]: https://github.com/ROCm/ATOM/pull/4385
[woa-branch]: https://github.com/TianHao65/ATOM/tree/perf/dsv41-gfx942-decode-woa-fp8
[woa-check]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/validation/checkpoint-op.json
[woa-gsm]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/gsm.json
[woa-gsm-ptl]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/gsm-ptl.jsonl.gz
[woa-gsm8k-per-question]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/gsm8k-per-question.csv.gz
[woa-gsm8k-protocol]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/gsm8k-protocol.json
[woa-id]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/validation/production-identity.json
[woa-op]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/perfetto/operator-comparison.json
[woa-path]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/validation/gsm8k-dispatch.json
[woa-repeat]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/repeat/ete.json
[woa-review]: https://github.com/TianHao65/ATOM/commit/5ce882694d5ea5ea29660c0657ae8fc3d8fb2f04
[woa-run]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/ete.json
[woa-sha]: https://github.com/TianHao65/ATOM/commit/fdec29b7bf9d18ccd25611edac1ab40e73d20cc6
[woa-src]: https://github.com/TianHao65/ATOM/blob/fdec29b7bf9d18ccd25611edac1ab40e73d20cc6/atom/model_ops/deepseek_v41/woa_m1.py
[woa-timeptl]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/serving/ete-ptl.jsonl.gz
[woa-traces]: https://github.com/TianHao65/ATOM/tree/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/woa/perfetto
[wqb]: https://github.com/ROCm/ATOM/pull/4386
[wqb-branch]: https://github.com/TianHao65/ATOM/tree/perf/dsv41-gfx942-decode-q-kv-window
[wqb-check]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/validation/wqb.json
[wqb-gsm]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/serving/gsm.json
[wqb-gsm-ptl]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/serving/gsm-ptl.jsonl.gz
[wqb-gsm8k-per-question]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/serving/gsm8k-per-question.csv.gz
[wqb-gsm8k-protocol]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/serving/gsm8k-protocol.json
[wqb-op]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/perfetto/operator-comparison.json
[wqb-path]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/validation/gsm8k-dispatch.json
[wqb-repeat]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/repeat/ete.json
[wqb-run]: https://github.com/TianHao65/ATOM/blob/bd6ef09f999ce0f48abb3aa5557cef1b52626e65/wqb/serving/ete.json
[wqb-sha]: https://github.com/TianHao65/ATOM/commit/ba4ac34fdba3d5a435059e7e0f522662eeba272b
