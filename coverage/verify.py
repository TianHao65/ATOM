"""Check kernel dispatch against the full profiles and optional lm_eval samples."""

import argparse
from collections import Counter
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
from runpy import run_path

here = Path(__file__).resolve().parent
forwards = run_path(str(here.parent / "perfetto/profile.py"))["forwards"]
receipt = json.loads((here / "coverage.json").read_bytes())
audited = json.loads(gzip.decompress((here / "gpu-dispatch.json.gz").read_bytes()))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_profiler_output():
    for meta in receipt["ranks"]:
        blob = (here / meta["source"]).read_bytes()
        assert sha(blob) == meta["sha256"]
        raw = json.loads(gzip.decompress(blob), parse_float=Decimal)
        assert raw["distributedInfo"]["rank"] == meta["rank"]
        observed = list(forwards(raw["traceEvents"]))
        expected = audited[meta["rank"]]["scopes"]
        assert len(expected) == len(observed) == 1 + meta["decode_scopes"]
        for (forward, kernels), entry in zip(observed, expected, strict=True):
            assert forward["name"] == entry["name"]
            names = Counter(k["name"] for k in kernels if "sparse_attn_v4" in k["name"]
                            or "_inverse_rope_gptj_kernel" in k["name"])
            assert dict(names) == entry["gpu_kernels"]
            assert sum(v for n, v in names.items() if "unsplit_4w_kernel<true," in n
                       or "combine_32wg_kernel<true," in n) == 40
            assert not any("_inverse_rope_gptj_kernel" in name for name in names)
        print(f"Rank {meta['rank']} verified {len(observed)} forward scopes")


def compare_sample(path):
    raw = path.read_bytes()
    records = [r for line in raw.splitlines() if (r := json.loads(line))["doc_id"] == receipt["doc_id"]]
    assert {r["filter"] for r in records} == {"strict-match", "flexible-extract"}
    assert len(records) == 2
    first = records[0]
    for row in records:
        gen = row["arguments"]["gen_args_0"]
        assert sha(gen["arg_0"].encode()) == row["prompt_hash"] == receipt["prompt_sha256"]
        assert gen["arg_1"] == receipt["request_protocol"]
        assert row["resps"] == first["resps"]
    raw_response = first["resps"][0][0]
    response_sha = sha(raw_response.encode())
    return dict(
        samples_sha256=sha(raw),
        doc_id=first["doc_id"],
        prompt_sha256=first["prompt_hash"],
        completion_sha256=response_sha,
        matches_profile_completion=response_sha == receipt["completion_sha256"],
        scores={r["filter"]: dict(extracted=r["filtered_resps"][0],correct=bool(r["exact_match"])) for r in records},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    example = json.loads((here / "replay-example.json").read_bytes())
    assert sha(example["request"]["prompt"].encode()) == receipt["prompt_sha256"]
    assert sha(example["completion"].encode()) == receipt["completion_sha256"]
    verify_profiler_output()
    for path in args.samples:
        print(json.dumps(compare_sample(path), indent=2))
