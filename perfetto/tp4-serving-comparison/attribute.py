"""Compare original Kineto GPU events linked to matching model forward annotations.

Read both full four-rank trace directories. Report per-rank GPU work in ms,
input/output shapes, actual signatures, and original representative event IDs.
"""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def end(e):
    return e["ts"] + e["dur"]


def ns(v):
    return int(v * 1000)


def locate(e):
    a = e["args"]
    return dict(
        name=e["name"],
        ts_ns=ns(e["ts"]),
        dur_ns=ns(e["dur"]),
        pid=e["pid"],
        tid=e["tid"],
        correlation=a.get("correlation"),
        grid=a.get("grid"),
        block=a.get("block"),
    )


def forwards(events):
    kernels, launches, scopes = defaultdict(list), [], []
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat")
        corr = e.get("args", {}).get("correlation")
        if cat == "kernel" and corr is not None:
            kernels[corr].append(e)
        elif cat in ("cuda_runtime", "hip_runtime", "cuda_driver") and corr is not None:
            launches.append(e)
        elif cat == "user_annotation" and e["name"].startswith(
            ("prefill[bs=1 ", "decode[bs=1 ")
        ):
            scopes.append(e)
    seen = set()
    for s in sorted(scopes, key=lambda a: a["ts"]):
        decode = s["name"].startswith("decode")
        ids = [
            l["args"]["correlation"]
            for l in launches
            if (l["pid"], l["tid"]) == (s["pid"], s["tid"])
            and s["ts"] <= l["ts"] < end(s)
            and (not decode or l["name"] == "hipGraphLaunch")
            and l["args"]["correlation"] in kernels
        ]
        check(
            len(ids) > 0 and len(ids) == len(set(ids)) and not (seen & set(ids)),
            s["name"],
        )
        check(not decode or len(ids) == 1, ("decode graph count", s["name"], len(ids)))
        seen.update(ids)
        yield s, sorted((e for c in ids for e in kernels[c]), key=lambda z: z["ts"])


def coll(name):
    return any(
        x in name.lower()
        for x in (
            "nccldevkernel",
            "cross_device_reduce",
            "lamportallreduce",
            "allgather_kernel",
            "allreduce_kernel",
        )
    )


def radix(name):
    return any(
        x in name
        for x in (
            "radix_topk_one_block",
            "topk_per_row_decode",
            "topk_ballot",
            "topk_one_block",
        )
    )


def is_route(name):
    return "topk_gating_kernel" in name or "_fused_route_kernel" in name


def score(name):
    return "paged_mqa_logits" in name or "fp8_mqa_logits" in name


def csa_groups(kernels):
    groups = []
    partial = []
    for e in kernels:
        n = e["name"]
        if "sparse_attn_v4" in n:
            partial.append(e)
        if (
            ("combine_32wg_kernel" in n or "unsplit_4w_kernel" in n)
            and "sparse_attn_v4" in n
            or "_inverse_rope_gptj_kernel" in n
        ):
            if "inverse_rope" in n:
                partial.append(e)
            check(
                bool(partial) and len(partial) in (1, 2, 3),
                ("attention chain", [x["name"] for x in partial]),
            )
            groups.append(partial)
            partial = []
    check(not partial, ("unfinished attention", partial))
    return groups


def inspect(scope, ks, phase, arm):
    decode = phase == "decode"
    groups = csa_groups(ks)
    expected_layers = 20 if phase == "prefill_8192" else 40
    check(len(groups) == expected_layers, ("attention layers", phase, len(groups)))
    stream = groups[0][0]["tid"]
    main = [e for e in ks if e["tid"] == stream]
    names = [e["name"] for e in main]
    pos = {id(e): i for i, e in enumerate(main)}
    chains = defaultdict(list)
    samples = {}

    def add(family, layer, ev):
        check(bool(ev), (family, layer))
        chains[family].append((layer, ev))

    for layer, g in enumerate(groups):
        add("csa_inverse_rope", layer, g)
        i = pos[id(g[-1])] + 1
        if i < len(main) and names[i] == "_swa_write_kernel":
            i += 1
        if decode or layer < 20:
            # wo_b GEMM and attention TP collective bound the wo_a + quant chain.
            j = next(k for k in range(i, min(i + 10, len(main))) if coll(names[k]))
            check("gemm" in names[j - 1].lower(), ("wo_b", layer, main[i:j]))
            w = main[i : j - 1]
            check(
                any(
                    term in w[0]["name"]
                    for term in (
                        "Cijk_",
                        "_batched_gemm_bf16",
                        "_woa_m1_gemv",
                        "wv_splitk",
                        "rocblas",
                    )
                )
                and ("quant" in w[-1]["name"] or "_woa_m1_combine" in w[-1]["name"]),
                ("wo_a", phase, layer, [x["name"] for x in w]),
            )
            add("wo_a_fp8", layer, w)
            if layer == 0:
                samples["wo_a_fp8"] = w
        if not decode and layer in (2, 8, 14):
            left = pos[id(groups[layer - 1][-1])] + 1
            right = pos[id(g[0])]
            scorers = [k for k in range(left, right) if score(names[k])]
            check(len(scorers) >= 1, ("indexer missing", phase, layer))
            sel = [k for k in range(scorers[0], right) if radix(names[k])]
            check(
                len(sel) == len(scorers),
                (
                    "indexer band counts",
                    phase,
                    layer,
                    len(scorers),
                    len(sel),
                    names[scorers[0] : right],
                ),
            )
            endidx = sel[-1]
            if endidx + 1 < right and coll(names[endidx + 1]):
                endidx += 1
            selection = main[scorers[0] : endidx + 1]
            check(
                all(
                    score(e["name"]) or radix(e["name"]) or coll(e["name"])
                    for e in selection
                ),
                ("unknown indexer event", phase, layer, [e["name"] for e in selection]),
            )
            check(
                sum(coll(e["name"]) for e in selection) == (1 if arm == "s8" else 0),
                ("gather", arm, layer),
            )
            add("prefill_indexer_score_select_gather", layer, selection)
            if layer == 2:
                samples["prefill_indexer"] = selection
    if decode:
        selected_indices = [
            i for i, n in enumerate(names) if radix(n) and "k2048" not in n
        ]
        check(
            len(selected_indices) == 8,
            ("decode K512", [(i, names[i]) for i in selected_indices]),
        )
        reset_count = 0
        for i in selected_indices:
            layer = next(j for j, g in enumerate(groups) if pos[id(g[0])] > i)
            selection = [main[i]]
            if "topk_ballot_split_kernel" in names[i]:
                check(
                    "FillFunctor<unsigned char>" in names[i - 1]
                    and "2048" in names[i - 2],
                    ("split reset", layer, names[i - 2 : i + 1]),
                )
                selection.insert(0, main[i - 1])
                reset_count += 1
            else:
                check(
                    "FillFunctor" not in names[i - 1],
                    ("unexpected selector reset", layer, names[i - 1 : i + 1]),
                )
            add("decode_indexer_k512", layer, selection)
        check(reset_count == (1 if arm == "s8" else 0), ("split resets", reset_count))
        # Identify wqkv_a backwards from the dual Q/K normalization that consumes it.
        qnorm = [
            i for i, n in enumerate(names) if "fused_qk_rmsnorm_group_quant_kernel" in n
        ]
        check(len(qnorm) == 40, ("dual Q/K norm", len(qnorm)))
        for layer, i in enumerate(qnorm):
            j = i - 1
            check("gemm" in names[j].lower(), ("wqkv_a", layer, names[i - 5 : i + 1]))
            ev = [main[j]]
            if "dynamic_per_token_scaled_quant" in names[j - 1]:
                j -= 1
                ev.insert(0, main[j])
            boundary = (
                0 if layer == 0 else max(t for t in range(0, j) if is_route(names[t]))
            )
            reduce_at = next(
                (
                    t
                    for t in range(j - 1, boundary - 1, -1)
                    if "mhc_fused_post_pre_delayed_rmsnorm_reduce" in names[t]
                ),
                None,
            )
            if reduce_at is not None:
                check(
                    "mhc_fused_post_pre_delayed_rmsnorm_main" in names[reduce_at - 1],
                    ("mhc", names[reduce_at - 2 : reduce_at + 1]),
                )
                ev = main[reduce_at - 1 : reduce_at + 1] + ev
            else:
                asm = [t for t in range(boundary, j) if "mhc_seam_gates" in names[t]]
                check(
                    len(asm) == 1, ("unknown mHC", layer, names[max(0, j - 12) : i + 1])
                )
                t = asm[0]
                check(
                    "mhc_seam_v" in names[t - 1] and "rms" in names[t + 1].lower(),
                    ("ASM seam / RMSNorm", layer, names[t - 1 : t + 3]),
                )
                ev = main[t - 1 : t + 2] + ev
            add("decode_mhc_rms_quant_wqkv_a", layer, ev)
            if layer == 0:
                samples["qkv"] = ev
    gates = [i for i, n in enumerate(names) if is_route(n)]
    check(len(gates) == expected_layers, ("routing", phase, len(gates)))
    for layer, i in enumerate(gates):
        start = i + 1
        stop = i + 1
        # Source order once the router emits IDs/weights: expert work then TP output.
        # On S8 Decode, the Down kernel also performs the reduction.
        while (
            stop < len(main)
            and not coll(names[stop])
            and "a8w4_down_decode_mixed_tp" not in names[stop]
        ):
            stop += 1
        check(
            stop < len(main) and stop - start < 25,
            ("expert end", phase, layer, names[start : stop + 1]),
        )
        selected = main[start : stop + 1]
        allowed = (
            "a8w4_",
            "kernel_gemm_0",
            "row_quant_fp8",
            "moe",
            "sorted_sum",
            "dynamic_per_token_scaled_quant",
            "quant_kernel",
            "fill",
            "quant_",
            "swiglu",
            "silu",
            "ck_tile",
        )
        check(
            all(any(t in e["name"].lower() for t in allowed) for e in selected[:-1]),
            ("expert unrelated", layer, [e["name"] for e in selected]),
        )
        # The graph's bounded-replay shared expert runs two GEMMs + SwiGLU on a
        # second stream, before the main route sum, for S8's 19 128-row layers.
        extra = [
            e
            for e in ks
            if e["tid"] != stream and end(main[i]) <= e["ts"] < end(main[stop])
        ]
        unexpected = [
            e
            for e in extra
            if "shared_mid_swiglu" not in e["name"] and e["name"] != "kernel_gemm_0"
        ]
        # Other streams can concurrently load embedding metadata. Only include
        # the three ordered shared-expert launches when its dedicated marker exists.
        if any("shared_mid_swiglu" in e["name"] for e in extra):
            check(
                len(extra) == 3
                and not unexpected
                and "shared_mid_swiglu" in extra[1]["name"],
                ("shared", phase, layer, [e["name"] for e in extra]),
            )
            selected = sorted(selected + extra, key=lambda e: e["ts"])
        add("routed_and_shared_experts_tp", layer, selected)
        if layer == 0:
            samples["expert_tp"] = selected
    covered_mhc = {
        id(e)
        for _, group in chains.get("decode_mhc_rms_quant_wqkv_a", [])
        for e in group
    }
    for i, n in enumerate(names):
        if "mhc_fused_post_pre_delayed_rmsnorm_reduce" in n:
            check(
                "mhc_fused_post_pre_delayed_rmsnorm_main" in names[i - 1],
                ("Triton seam", i),
            )
            seam = main[i - 1 : i + 1]
        elif "mhc_seam_gates" in n:
            check(
                "mhc_seam_v" in names[i - 1] and "rms" in names[i + 1].lower(),
                ("ASM seam and norm", i, names[i - 1 : i + 2]),
            )
            seam = main[i - 1 : i + 2]
        else:
            continue
        if id(main[i]) not in covered_mhc:
            add(
                "other_mhc_seam_and_rmsnorm",
                len(chains["other_mhc_seam_and_rmsnorm"]),
                seam,
            )
    used = set()
    families = {}
    for f, lv in chains.items():
        items = [e for _, group in lv for e in group]
        ids = {id(e) for e in items}
        check(len(ids) == len(items) and not ids & used, ("overlapping attribution", f))
        used |= ids
        families[f] = {
            "calls": len(lv),
            "kernels": len(items),
            "gpu_work_ns": sum(ns(e["dur"]) for e in items),
            "signatures": dict(Counter(e["name"] for e in items)),
        }
        if f == "decode_indexer_k512":
            reset = sum(ns(e["dur"]) for e in items if "FillFunctor" in e["name"])
            families[f]["workspace_reset_ns"] = reset
            families[f]["selectors_only_ns"] = families[f]["gpu_work_ns"] - reset
        if decode and f == "routed_and_shared_experts_tp":
            for layer, g in lv:
                check(
                    len(g) == (2 if arm == "s8" else 3)
                    and "gateup" in g[0]["name"]
                    and "down" in g[1]["name"],
                    ("decode expert signature", arm, layer, [e["name"] for e in g]),
                )
            gate = sum(ns(g[0]["dur"]) for _, g in lv)
            families[f]["gateup_ns"] = gate
            families[f]["down_and_tp_ns"] = families[f]["gpu_work_ns"] - gate
        if f in ("routed_and_shared_experts_tp", "csa_inverse_rope"):
            families[f]["layers_0_19_ns"] = sum(
                ns(e["dur"]) for l, g in lv if l < 20 for e in g
            )
            families[f]["layers_20_39_ns"] = sum(
                ns(e["dur"]) for l, g in lv if l >= 20 for e in g
            )
    other = [e for e in ks if id(e) not in used]
    families["other_kernel_work"] = {
        "calls": None,
        "kernels": len(other),
        "gpu_work_ns": sum(ns(e["dur"]) for e in other),
    }
    return {
        "annotation": scope["name"],
        "gpu_kernel_span_ns": ns(max(end(e) for e in ks) - ks[0]["ts"]),
        "all_kernel_work_ns": sum(ns(e["dur"]) for e in ks),
        "families": families,
    }, samples


def sample(side, phase, scope, ev, source, sha):
    start = min(ns(e["ts"]) for e in ev)
    stop = max(ns(end(e)) for e in ev)
    return {
        "side": side,
        "phase": phase,
        "source": str(source.resolve()),
        "source_sha256": sha,
        "rank": 0,
        "scope": scope,
        "sample_layer": 0,
        "sample_decode_replay": 13 if phase == "decode" else None,
        "area_start_ns": start,
        "area_end_ns": stop,
        "area_ns": stop - start,
        "window_start_ns": start - (300000 if phase == "prefill" else 15000),
        "window_end_ns": start
        - (300000 if phase == "prefill" else 15000)
        + (2300000 if phase == "prefill" else 90000),
        "anchor": locate(ev[0]),
        "selected": [locate(e) for e in ev],
        "area_events": [locate(e) for e in ev],
    }


def per_rank(path, arm):
    blob = path.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    doc = json.loads(gzip.decompress(blob), parse_float=Decimal)
    rank = int(path.parent.name.split("_")[-1])
    check(
        (doc["distributedInfo"]["rank"], doc["distributedInfo"]["world_size"])
        == (rank, 4),
        path,
    )
    rows = []
    samples = []
    for index, (scope, ks) in enumerate(forwards(doc["traceEvents"])):
        ph = ["prefill_8192", "prefill_2048"][index] if index < 2 else "decode"
        check(
            (
                "tok=8192 "
                if index == 0
                else "tok=1952/2048 "
                if index == 1
                else "decode[bs=1 tok=1 d=1]"
            )
            in scope["name"],
            scope["name"],
        )
        row, examples = inspect(scope, ks, ph, arm)
        rows.append(row)
        if rank == 0 and index in (0, 14):
            eg = examples["wo_a_fp8" if index == 0 else "expert_tp"]
            samples.append(
                sample(
                    "before" if arm == "bobo" else "after",
                    "prefill" if index == 0 else "decode",
                    scope["name"],
                    eg,
                    path,
                    sha,
                )
            )
    check(len(rows) == 26, ("forward count", len(rows)))
    return {
        "rank": rank,
        "file": path.name,
        "sha256": sha,
        "bytes": len(blob),
        "forwards": rows,
    }, samples


def assemble(trace, arm):
    paths = sorted(trace.glob("rank_*/*.pt.trace.json.gz"))
    check(len(paths) == 4, ("four rank files", paths))
    manifest = json.loads((trace / "TRACE_CAPTURE.json").read_bytes())
    entries = manifest["ranks"] if "ranks" in manifest else manifest["traces"]
    checksums = {e.get("file", e.get("path")): e["sha256"] for e in entries}
    request = manifest["request"]
    check(
        manifest["passed"]
        and tuple(
            request[k] for k in ("input_tokens", "output_tokens", "cached_tokens")
        )
        == (100000, 24, 89984),
        ("capture request", request),
    )
    ranks = []
    samples = []
    for path in paths:
        r, s = per_rank(path, arm)
        check(
            checksums[str(path.relative_to(trace))] == r["sha256"],
            ("capture hash", path),
        )
        ranks.append(r)
        samples += s
    return {
        "arm": arm,
        "ranks": ranks,
        "request": {
            k: request.get(k)
            for k in (
                "input_ids_sha256",
                "output_sha256",
                "output_bytes",
                "suffix_seed",
                "input_tokens",
                "output_tokens",
                "cached_tokens",
                "finish_reason",
            )
        },
    }, samples


def compact(a):
    result = []
    for r in a["ranks"]:
        phases = {}
        for name, rows in (
            ("prefill_8192", r["forwards"][:1]),
            ("prefill_2048", r["forwards"][1:2]),
            ("both_prefills", r["forwards"][:2]),
            ("decode_p50", r["forwards"][2:]),
        ):
            op = median if name == "decode_p50" else sum
            families = {}
            for f in rows[0]["families"]:
                blocks = [row["families"][f] for row in rows]
                counts = {v["kernels"] for v in blocks}
                calls = {v["calls"] for v in blocks}
                families[f] = {
                    "gpu_work_ms": op(v["gpu_work_ns"] for v in blocks) / 1e6,
                    "kernel_launches": sorted(counts)
                    if name == "decode_p50"
                    else sum(v["kernels"] for v in blocks),
                    "operator_calls": (
                        sorted(calls)
                        if name == "decode_p50"
                        else sum(v["calls"] for v in blocks)
                    )
                    if None not in calls
                    else None,
                }
                for key in (
                    "layers_0_19_ns",
                    "layers_20_39_ns",
                    "workspace_reset_ns",
                    "selectors_only_ns",
                    "gateup_ns",
                    "down_and_tp_ns",
                ):
                    if key in blocks[0]:
                        families[f][key.replace("_ns", "_ms")] = (
                            op(v[key] for v in blocks) / 1e6
                        )
            phases[name] = {
                "families": families,
                "gpu_span_ms": op(row["gpu_kernel_span_ns"] for row in rows) / 1e6,
                "total_kernel_work_ms": op(row["all_kernel_work_ns"] for row in rows)
                / 1e6,
            }
        result.append(
            {
                "rank": r["rank"],
                "sha256": r["sha256"],
                "file": r["file"],
                "bytes": r["bytes"],
                "phases": phases,
            }
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("bobo", "s8"), required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data, views = assemble(args.trace, args.arm)
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, obj in (
        (args.arm + "-all.json", data),
        (args.arm + "-summary.json", compact(data)),
        (args.arm + "-views.json", views),
    ):
        (args.out / filename).write_text(json.dumps(obj, indent=2) + "\n")
