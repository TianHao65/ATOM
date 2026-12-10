"""Measure the official one-row projection/window chain with rank-0 checkpoint layers."""
import json
from pathlib import Path
from statistics import median
import sys
import torch
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle
from atom.model_ops.deepseek_v41.decode_query_window import decode_query_window, _decode_query_window
from atom.model_ops.deepseek_v41.rope_window import rope_quant_window
from fixture import layer_states, allocate
import fixture

fixture.MODEL_ROOT = next(Path('/models').glob('DeepSeek-V4.1*'))
config=json.loads((fixture.MODEL_ROOT/'config.json').read_text())['text_config']
states=layer_states(config,0,40)
def capture(name, tune=None):
    inputs=[]
    for s in states:
        s.step.slots=s.step.slots.to(torch.int32)
        _,cache=allocate(s)
        inputs.append((s,cache))
    def kernel():
        outputs=[]
        for s,pool in inputs:
            if name=='main':
                q=gemm_a8w8_bpreshuffle(s.query,s.weight,s.query_scale.reshape(1,1),s.weight_scale,dtype=torch.bfloat16).view(1,16,512)
                rope_quant_window(q,s.kv,s.cos,s.sin,s.position,rope_dim=64,ring=(pool,s.step,s.geometry))
            elif tune is None:
                q=decode_query_window(s.query,s.weight,s.query_scale,s.weight_scale,s.cos,s.sin,s.position,
                    s.kv,pool,s.step.batch_ids,s.step.cu_seqlens_q,s.step.slots,s.geometry.ring_start,s.geometry.slot_rows)
            else:
                block_k,warps=tune
                q=torch.empty((1,16,512),device=s.query.device,dtype=torch.bfloat16)
                _decode_query_window[(129,)](s.query,s.weight,s.query_scale,s.weight_scale,
                    s.cos,s.sin,s.position,s.kv,pool,s.step.batch_ids,s.step.cu_seqlens_q,s.step.slots,
                    q,s.geometry.ring_start,s.geometry.slot_rows,BLOCK_N=64,BLOCK_K=block_k,
                    num_warps=warps,matrix_instr_nonkdim=16,waves_per_eu=4)
            outputs.append((q,pool))
        return outputs
    kernel()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph): out=kernel()
    return graph,out
graphs={n:capture(n) for n in ('main','fused')}
differences=[]
for pos in (0,127,128,99999,100000):
    for s in states:s.position.fill_(pos)
    for g,v in graphs.values():g.replay()
    torch.cuda.synchronize()
    entry={'pos':pos,'q_mismatches':0,'kv_mismatches':0,'max_q_abs':0}
    for (a,b),(x,y) in zip(graphs['main'][1],graphs['fused'][1]):
        entry['q_mismatches']+=(a.view(torch.int16)!=x.view(torch.int16)).sum().item()
        entry['kv_mismatches']+=(b.view(torch.int16)!=y.view(torch.int16)).sum().item()
        entry['max_q_abs']=max(entry['max_q_abs'],(a.float()-x.float()).abs().max().item())
    differences.append(entry)
times=fixture.measure(graphs,40,7,64)
# A ring row beyond 2^32 bytes must not alias row 19 in the same storage.
s=states[0]
s.position.zero_()
s.step.batch_ids.zero_();s.step.slots.zero_()
offset=(2**32)//(512*2)+19
far=torch.empty((offset+2,512),device='cuda',dtype=torch.bfloat16)
far[19].fill_(9); far[offset].fill_(9); far[offset+1].fill_(9)
small_window=type(s.geometry)(ring_start=0,slot_rows=192,ring_slots=128,ring_stride=128,run_rows=128)
ref=torch.full((128,512),9,device='cuda',dtype=torch.bfloat16)
rope_quant_window(s.dummy_query,s.kv,s.cos,s.sin,s.position,rope_dim=64,ring=(ref,s.step,small_window))
decode_query_window(s.query,s.weight,s.query_scale,s.weight_scale,s.cos,s.sin,s.position,s.kv,far,s.step.batch_ids,s.step.cu_seqlens_q,s.step.slots,offset,192)
large={'byte_offset':offset*512*2,'target_equal':torch.equal(far[offset],ref[0]),'low_and_next_untouched':bool((far[19]==9).all() and (far[offset+1]==9).all())}
assert large['target_equal'] and large['low_and_next_untouched'],large
s.step.batch_ids.fill_(-1); far[offset].fill_(9)
decode_query_window(s.query,s.weight,s.query_scale,s.weight_scale,s.cos,s.sin,s.position,s.kv,far,s.step.batch_ids,s.step.cu_seqlens_q,s.step.slots,offset,192)
large['padding_untouched']=bool((far[offset]==9).all());assert large['padding_untouched']
result={'shape':[1,8192,1280], 'num_layers':40, 'numerics':differences, 'timing':times,'large_ring':large}
print(json.dumps(result),flush=True)
Path('/results/wqb.json').write_text(json.dumps(result,indent=2)+'\n')
if times['fused']['p50_us_per_layer']>0.90*times['main']['p50_us_per_layer']:
    # Test only after recording identical production entry points. These launches
    # explore the same kernel, not the version used for the serving measurements.
    s=states[0]; s.step.batch_ids.fill_(0)
    tuned={}
    for tile in [(64,1),(64,2),(128,2),(128,4),(256,1),(256,2)]:
        alt=capture('fused',tile)
        tg={'main':graphs['main'][0:2],'variant':alt}
        candidate=fixture.measure(tg,40,5,32)
        tuned[str(tile)]={k:v['p50_us_per_layer'] for k,v in candidate.items()}
        print('TUNE',str(tile),tuned[str(tile)],flush=True)
        del tg,alt
    result['tuning']=tuned
    Path('/results/wqb.json').write_text(json.dumps(result,indent=2)+'\n')
assert not any(r['q_mismatches'] or r['kv_mismatches'] for r in differences),differences
