"""Attribute the CSA + inverse RoPE boundary in each full rank trace."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median


def forwards(events):
    by_correlation = defaultdict(list)
    launches, scopes = [], []
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat")
        correlation = e.get("args", {}).get("correlation")
        if cat == "kernel" and correlation is not None:
            by_correlation[correlation].append(e)
        elif cat in ("cuda_runtime", "hip_runtime", "cuda_driver") and correlation is not None:
            launches.append(e)
        elif cat == "user_annotation" and e["name"].startswith(("decode[bs=1 ", "prefill[bs=1 ")):
            scopes.append(e)
    seen = set()
    for s in sorted(scopes, key=lambda e: e["ts"]):
        ids = [e["args"]["correlation"] for e in launches if
               (s["pid"], s["tid"]) == (e["pid"], e["tid"]) and
               s["ts"] <= e["ts"] < s["ts"] + s["dur"] and
               (s["name"].startswith("prefill") or e["name"] == "hipGraphLaunch") and
               e["args"]["correlation"] in by_correlation]
        assert ids and not seen.intersection(ids) and len(ids) == len(set(ids))
        assert s["name"].startswith("prefill") or len(ids) == 1
        seen.update(ids)
        yield s, sorted((e for i in ids for e in by_correlation[i]), key=lambda e: e["ts"])


def groups(events, enabled):
    result, chain = [], []
    for event in events:
        name = event["name"]
        if "sparse_attn_v4" in name or "_inverse_rope_gptj_kernel" in name:
            chain.append(event)
            if enabled:
                assert "_inverse_rope_gptj_kernel" not in name, name
                complete = "unsplit_4w_kernel" in name or "combine_32wg_kernel" in name
            else:
                complete = "_inverse_rope_gptj_kernel" in name
            if complete:
                assert 1 <= len(chain) <= 3 and len({e["tid"] for e in chain}) == 1
                result.append(chain)
                chain = []
    assert not chain, [e["name"] for e in chain]
    return result


def event_record(e):
    fields = {k: e[k] for k in ("name", "pid", "tid")}
    fields.update(ts_ns=int(e["ts"] * 1000), dur_ns=int(e["dur"] * 1000))
    fields.update({k: e["args"].get(k) for k in ("correlation", "grid", "block")})
    return fields


def inspect(path, side):
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    data = json.loads(gzip.decompress(blob), parse_float=Decimal)
    rank = data["distributedInfo"]["rank"]
    assert data["distributedInfo"]["world_size"] == 4
    records, views = [], []
    for i, (s, events) in enumerate(forwards(data["traceEvents"])):
        chain = groups(events, side == "after")
        assert len(chain) == (20 if i == 0 else 40), (rank, i, len(chain))
        assert (i < 2) == s["name"].startswith("prefill")
        selected = [e for g in chain for e in g]
        records.append(dict(scope=s["name"], count=len(chain), launches=len(selected),
                            kernel_names=dict(Counter(e["name"] for e in selected)),
                            gpu_work_ns=sum(int(e["dur"] * 1000) for e in selected)))
        if rank == 0 and i in (0, 14):
            # First compressed-KV layer, as opposed to layers 0/1 (window-only).
            ev = [event_record(e) for e in chain[2]]
            start, stop = ev[0]["ts_ns"], ev[-1]["ts_ns"] + ev[-1]["dur_ns"]
            stream_events = [event_record(e) for e in events
                             if (e["pid"], e["tid"]) == (ev[0]["pid"], ev[0]["tid"])
                             and int(e["ts"] * 1000) < stop
                             and int((e["ts"] + e["dur"]) * 1000) > start]
            assert stream_events[0] == ev[0] and stream_events[-1] == ev[-1]
            width = 12_000_000 if i == 0 else 120_000
            assert width > stop - start
            left = start - (width - (stop - start)) // 2
            views.append(dict(side=side, phase="prefill" if i == 0 else "decode", source=str(path.resolve()),
                              source_sha256=digest, rank=rank, scope=s["name"], sample_layer=2,
                              sample_decode_replay=13 if i else None, area_start_ns=start, area_end_ns=stop,
                              area_ns=stop-start, window_start_ns=left, window_end_ns=left+width,
                              anchor=ev[0], selected=ev, area_events=ev,
                              area_gpu_slices=stream_events,
                              selected_gpu_work_ns=sum(e["dur_ns"] for e in ev)))
    assert len(records) == 26, len(records)
    summary = dict(prefill_ms=sum(r["gpu_work_ns"] for r in records[:2]) / 1e6,
                   decode_p50_us=median(r["gpu_work_ns"] for r in records[2:]) / 1e3,
                   prefill_launches=sum(r["launches"] for r in records[:2]),
                   decode_launches=sorted({r["launches"] for r in records[2:]}))
    return dict(rank=rank, sha256=digest, summary=summary, forwards=records), views


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("side", choices=("before", "after"))
    p.add_argument("dir", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows, views = [], []
    for f in sorted(a.dir.glob("rank_*/*.trace.json.gz")) + sorted(a.dir.glob("rank_*/*.pt.trace.json.gz")):
        if f in [v[0] for v in rows]:
            continue
        r, v = inspect(f, a.side)
        rows.append((f,r))
        views.extend(v)
    assert sorted(r["rank"] for _,r in rows) == [0,1,2,3] and len(views) == 2
    a.out.mkdir(exist_ok=True, parents=True)
    (a.out/"selection.json").write_text(json.dumps(views, indent=2)+"\n")
    (a.out/"operators.json").write_text(json.dumps([r for _,r in rows], indent=2)+"\n")
    print(json.dumps([r["summary"] for _,r in rows]))
