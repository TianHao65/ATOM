"""Single-rank 2-source BF16 attention plus inverse RoPE on exact shipping geometry."""
import hashlib
import json
import statistics
import time
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/bench-fixture")
from bench_atom_sparse_attention import (RotaryEmbedding, event_us, graph_replay,
                                        make_inputs, sparse_attn_v4_paged_2src)
import aiter.ops.sparse_attn_v4_gfx942 as provider


def main():
    properties = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and properties.multi_processor_count == 80
    config = json.loads(Path("/config.json").read_text())["text_config"]
    scaling = config["rope_scaling"]
    ropes = {
        False: RotaryEmbedding(64, 102400, base=config["rope_theta"]).cuda(),
        True: RotaryEmbedding(64, 102400, base=config["compress_rope_theta"],
                              original_length=scaling["original_max_position_embeddings"],
                              factor=scaling["factor"], beta_fast=scaling["beta_fast"],
                              beta_slow=scaling["beta_slow"]).cuda(),
    }
    output = {"aiter":"e91b7ada79204da24d50079cca7f8156d14d02af",
              "atom_baseline":"9abc75ea907781493783e756a1513373bac7ed64",
              "input_geometry":"FP4PTPC 97cc9b32, per-rank TP4, 16 local heads x D512, SWA 128, CSA K512, RoPE64",
              "config_sha256":hashlib.sha256(Path("/config.json").read_bytes()).hexdigest(),
              "inputs":"synthetic BF16 KV/Q with paged CSR, exact model geometry",
              "tolerance_max_abs":0.02, "rounds":8, "cases":[]}
    for phase,start,live,padded,ratio in [
        ("decode",99999,1,1,0), ("decode",99999,1,1,2), ("decode",99999,1,1,1),
        ("encoder",89856,8192,8192,2), ("encoder",98048,1952,2048,2)]:
        rope = ropes[bool(ratio)]
        *operands, positions = make_inputs(config, phase, ratio, start, live, padded, 20261209)
        scale = 512**-0.5
        baseline_out = torch.empty_like(operands[0])

        def baseline():
            sparse_attn_v4_paged_2src(*operands, scale, out=baseline_out)
            return rope(baseline_out.unsqueeze(0), positions, inverse=True).squeeze(0)

        def candidate():
            return provider.sparse_attn_v4_gfx942(
                *operands, scale, cos=rope.cos_cache, sin=rope.sin_cache,
                positions=positions, decode=phase=="decode")

        before = baseline()
        after = candidate()
        samples = (after[:live].float() - before[:live].float()).abs()
        max_abs = samples.max().item()
        assert max_abs <= .02, (phase,live,ratio,max_abs)
        del samples, before, after
        calls = {"off":baseline,"on":candidate}
        iterations = 150 if phase=="decode" else 12
        if phase=="decode":
            calls = {name:graph_replay(fn) for name,fn in calls.items()}
        for fn in calls.values():
            for _ in range(3): fn()
        torch.cuda.synchronize()
        begin_unix = time.time()
        timings = {key:[] for key in calls}
        for i in range(8):
            for key in (("off","on") if i % 2 == 0 else ("on","off")):
                timings[key].append(event_us(calls[key],iterations))
        us = {key:statistics.median(times) for key,times in timings.items()}
        high = {key:max(times) for key,times in timings.items()}
        low = {key:min(times) for key,times in timings.items()}
        item = dict(timing_begin_unix=begin_unix,timing_end_unix=time.time(),phase=phase,live=live,padded=padded,ratio=ratio,context_start=start,
                    mode="graph_replay" if phase=="decode" else "eager",iterations=iterations,
                    us=us,range_us=[low,high],rounds_us=timings,max_abs=max_abs,
                    latency_percent=100*(us["on"]/us["off"]-1))
        print(json.dumps(item),flush=True)
        output["cases"].append(item)
        Path("/results/metrics.json").write_text(json.dumps(output,indent=2)+"\n")
        del calls
    jit=Path("/results/jit/module_sparse_attn_v4_gfx942.so")
    output["jit_so_sha256"]=hashlib.sha256(jit.read_bytes()).hexdigest()
    Path("/results/metrics.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__ == "__main__":
    main()
