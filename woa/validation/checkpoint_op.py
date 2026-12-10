"""Compare the literal official BF16 bmm + AITER quant and the PR's wo_a epilogue."""
from pathlib import Path
import hashlib
import json
from statistics import median
import struct

import torch
from aiter.ops.quant import dynamic_per_token_scaled_quant
from atom.model_ops.blockscale import dequantize_fp8_weight
from atom.model_ops.deepseek_v41.woa_m1 import woa_m1_fp8, woa_m1_supported_device

MODEL = Path('/models/DeepSeek-V4.1-Flash-1017-FP4PTPC')
G, N, K = 2, 1024, 4096
SEED=20485
REPLAYS=64
ROUNDS=7


def shard(path, key, rank, rows, cols, tag, dtype):
    with path.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        spec=json.loads(f.read(n))[key]
        assert spec['shape']==[4*rows,cols] and spec['dtype']==tag
        f.seek(8+n+spec['data_offsets'][0]+rank*rows*cols)
        data=bytearray(f.read(rows*cols))
    assert len(data)==rows*cols
    return torch.frombuffer(data,dtype=torch.uint8).view(dtype).reshape(rows,cols).cuda()


def get_weight(index,i,rank):
    stem=f'layers.{i}.attn.wo_a'
    w,s=stem+'.weight',stem+'.scale'
    data=shard(MODEL/index[w],w,rank,G*N,K,'F8_E4M3',torch.float8_e4m3fn)
    scales=shard(MODEL/index[s],s,rank,G*N//32,K//32,'F8_E8M0',torch.float8_e8m0fnu)
    return dequantize_fp8_weight(data,scales).view(G,N,K)


def original(x,w):
    y=torch.empty((1,G,N),dtype=torch.bfloat16,device=x.device)
    torch.bmm(x.transpose(0,1),w.transpose(1,2),out=y.transpose(0,1))
    q=torch.empty((1,G*N),dtype=torch.float8_e4m3fnuz,device=x.device)
    s=torch.empty((1,1),dtype=torch.float32,device=x.device)
    dynamic_per_token_scaled_quant(q,y.reshape(1,-1),s)
    return q,s


def graph(fn,inputs,weights):
    result=torch.cuda.CUDAGraph()
    with torch.cuda.graph(result):
        for x,w in zip(inputs,weights):
            fn(x,w)
    return result


def timed(g):
    a=torch.cuda.Event(enable_timing=True)
    b=torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(REPLAYS):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*1000/(REPLAYS*40)


def main():
    assert woa_m1_supported_device()
    indexfile=MODEL/'model.safetensors.index.json'
    index=json.loads(indexfile.read_text())['weight_map']
    rng=torch.Generator(device='cpu').manual_seed(SEED)
    inputs=[torch.randn(1,G,K,generator=rng).bfloat16().cuda() for _ in range(40)]
    weights=[get_weight(index,i,0) for i in range(40)]
    comparisons=[]
    for i,(x,w) in enumerate(zip(inputs,weights)):
        q0,s0=original(x,w)
        q1,s1=woa_m1_fp8(x,w)
        r0=q0.float()*s0
        r1=q1.float()*s1
        row=dict(layer=i,compared=G*N,differing_fp8_bytes=int((q0.view(torch.uint8)!=q1.view(torch.uint8)).sum()),
                 relative_l2=float((r0-r1).norm()/r0.norm().clamp_min(1e-12)), relative_scale_error=float(((s0-s1).abs()/s0.abs().clamp_min(1e-12)).max()))
        comparisons.append(row)
    variants=[graph(f,inputs,weights) for f in (original,woa_m1_fp8)]
    for g in variants:
        g.replay()
    torch.cuda.synchronize()
    times=[[],[]]
    for i in range(ROUNDS):
        for j in (i%2,1-i%2):
            times[j].append(timed(variants[j]))
    result=dict(checkpoint=MODEL.name,index_sha256=hashlib.sha256(indexfile.read_bytes()).hexdigest(),rank_slice=0,layer_count=40,
                seed=SEED,tensor_shape=[1,G,N,K],fp8_format='E4M3FNUZ',activation='seeded BF16',weight='40 real TP4 rank-0 checkpoint slices',
                unit='microseconds per grouped projection including dynamic per-token FP8 quant',rounds=ROUNDS,replays_per_round=REPLAYS,
                layers_per_graph=40,arm_order='alternate AB/BA',original_rounds_us=times[0],optimized_rounds_us=times[1],
                original_median_us=median(times[0]),optimized_median_us=median(times[1]),max_relative_l2=max(r['relative_l2'] for r in comparisons),
                max_relative_scale_error=max(r['relative_scale_error'] for r in comparisons),per_layer=comparisons)
    Path('/results/checkpoint-op.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='per_layer'}),flush=True)
    assert result['max_relative_l2']<0.025 and result['max_relative_scale_error']<0.01


if __name__=='__main__':
    main()
