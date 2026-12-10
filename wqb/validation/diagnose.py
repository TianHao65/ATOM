"""Isolate BF16 projection boundary on the randomized graph and test the AITER K order."""
import json, math, statistics
from types import SimpleNamespace
from pathlib import Path
import torch
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle
from aiter.ops.shuffle import shuffle_weight
from atom.model_ops.attentions.pool_layout.v4_pool_geometry import WindowParams
from atom.model_ops.deepseek_v41.rope_window import rope_quant_window
from atom.model_ops.deepseek_v41.decode_query_window import decode_query_window
from wq_legacy_k import _decode_query_window as legacy
from lane_fly import fused as fly
def summary(actual, expect):
    ac,ex=actual.float(),expect.float()
    bits1=actual.view(torch.int16).int();bits2=expect.view(torch.int16).int()
    # monotonic sign-magnitude encoding, so adjacent BF16 values differ by 1 across zero.
    key=lambda b: torch.where(b<0,-(b & 32767),b)
    dist=(key(bits1)-key(bits2)).abs()
    return dict(different_bits=int((bits1!=bits2).sum()),max_bf16_ulp=int(dist.max()),
                max_abs=float((ac-ex).abs().max()),rmse=float((ac-ex).square().mean().sqrt()))
def generate(seed):
    rng=torch.Generator(device='cuda').manual_seed(seed)
    rand=lambda shape:torch.randn(shape,device='cuda',generator=rng)
    w=(rand((8192,1280))*16).to(torch.float8_e4m3fnuz)
    wq=shuffle_weight(w);q=(rand((1,1280))*16).to(torch.float8_e4m3fnuz)
    qs=torch.full((1,1),0.02,device='cuda');ws=rand((8192,1)).abs()+0.01
    angle=rand((512,32));cos,sin=angle.cos().bfloat16(),angle.sin().bfloat16()
    kv=rand((1,512)).bfloat16();pos=torch.zeros(1,device='cuda',dtype=torch.int64)
    step=SimpleNamespace(batch_ids=torch.zeros(1,device='cuda',dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0,1],device='cuda',dtype=torch.int32),
        slots=torch.zeros(1,device='cuda',dtype=torch.int32))
    win=WindowParams(ring_start=19,slot_rows=192,ring_slots=128,ring_stride=128,run_rows=128)
    # FNUZ values are exact binary fractions. For these inputs 1,280 products and
    # their sum fit in FP64 exactly; do explicit elementwise reduction to avoid GEMM modes.
    exact=torch.sum(w.double()*q.double(),dim=1)
    scaled=(exact.float()*qs.flatten()[0]*ws.flatten())
    gold=scaled.bfloat16().reshape(1,16,512)
    before=gemm_a8w8_bpreshuffle(q,wq,qs,ws,dtype=torch.bfloat16).reshape(1,16,512)
    def newpool():return torch.full((384,512),9,device='cuda',dtype=torch.bfloat16)
    pools={name:newpool() for name in ['reference','current','legacy','fly']}
    def run(name):
        pool=pools[name]
        if name=='reference':
            out=gemm_a8w8_bpreshuffle(q,wq,qs,ws,dtype=torch.bfloat16).reshape(1,16,512)
            rope_quant_window(out,kv,cos,sin,pos,rope_dim=64,ring=(pool,step,win))
            return out
        args=(q,wq,qs,ws,cos,sin,pos,kv,pool,step.batch_ids,step.cu_seqlens_q,step.slots)
        if name=='current':return decode_query_window(*args,win.ring_start,win.slot_rows)
        if name=='fly':return fly(*args,win.ring_start,win.slot_rows)
        out=torch.empty((1,16,512),device='cuda',dtype=torch.bfloat16)
        legacy[(129,)](*args,out,win.ring_start,win.slot_rows,BLOCK_N=64,BLOCK_K=64,
                        num_warps=2,matrix_instr_nonkdim=16,waves_per_eu=4)
        return out
    graphs={};errors={}
    for name in pools:
        try:
            run(name); torch.cuda.synchronize()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): out=run(name)
            graphs[name]=g,out
        except Exception as error:
            if name!='fly': raise
            errors[name]=str(error);print('fallback error',repr(error),flush=True)
    assert 'reference' in graphs
    cases=[]
    for position,slot,batch in [(0,0,0),(127,1,0),(128,1,0),(139,0,-1)]:
        pos.fill_(position);step.batch_ids.fill_(batch);step.slots.fill_(slot)
        for pool in pools.values(): pool.fill_(9)
        for graph,out in graphs.values():graph.replay()
        torch.cuda.synchronize()
        ref=graphs['reference'][1]
        cases.append(dict(position=position,slot=slot,batch=batch,variants={
            name:{'q_vs_official':summary(out,ref),'ring_vs_official':summary(pools[name],pools['reference']),
                  'q_nope_vs_fp64_rounded':summary(out[:,:,:448].contiguous(),gold[:,:,:448].contiguous())}
            for name,(g,out) in graphs.items()}))
    n=639; vals={name:float(out.view(-1)[n]) for name,(g,out) in graphs.items()}
    detail={'linear_channel':n,'head_channel':[1,127],'exact_dot_fp64':float(exact[n]),
        'x_scale':float(qs.flatten()[0]),'weight_scale':float(ws.flatten()[n]),'scaled_fp32':float(scaled[n]),
        'fp64_rounded_to_bf16':float(gold.view(-1)[n]),'official_before_rotation':float(before.view(-1)[n]),'variants':vals}
    return dict(seed=seed,variants=list(graphs),errors=errors,cases=cases,probe_channel=detail)
result=[]
for seed in [942,943,944,945,946,31415]:
    r=generate(seed);result.append(r)
    print('done',seed,{k:v['q_vs_official'] for k,v in r['cases'][0]['variants'].items()},r['probe_channel'],flush=True)
    Path('/results/q-projection-diagnosis.json').write_text(json.dumps(result,indent=2)+'\n')
