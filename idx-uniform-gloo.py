import datetime
import os
import sys
from types import SimpleNamespace as Ns
from unittest.mock import patch
import torch
import torch.distributed as dist
sys.path.insert(0,"/app/ATOM/tests")
from aiter_stub import atom_under_stubs

def run(rank):
    dist.init_process_group("gloo", init_method="file:///tmp/idx_uniform_store", rank=rank, world_size=4, timeout=datetime.timedelta(seconds=15))
    tp=Ns(device_group=dist.group.WORLD, world_size=4, rank_in_group=rank)
    cfg=Ns(sequence_parallel_size=1,enable_dp_attention=False,enable_tbo=False,prefill_context_parallel_size=1,decode_context_parallel_size=1,kv_transfer_config=None,index_cache_dtype="fp8")
    call_order=[]
    collective=dist.all_gather_into_tensor
    def gather(out,slot,*,group):
        assert slot.data_ptr()==out[rank * slot.shape[0]].data_ptr()
        call_order.append(tuple(out.shape))
        return collective(out,slot,group=group)
    with atom_under_stubs() as load:
        attn=load("atom.models.deepseek_v41.attention")
        score=load("atom.model_ops.indexer.score")
        attn.get_tp_group=score.get_tp_group=lambda:tp
        attn.get_current_atom_config=lambda:cfg
        with patch.object(dist,"all_gather_into_tensor",gather),patch.object(torch.cuda,"current_device",lambda:"cpu"):
            for flag,cu,dtype,expect in [(0,80,"fp8",False),(1,304 if rank==1 else 80,"fp8",False),(1,80,"fp4" if rank==3 else "fp8",False),(1,80,"fp8",True)]:
                os.environ["ATOM_DSV41_PREFILL_INDEXER_TP"]=str(flag)
                cfg.index_cache_dtype=dtype
                idx=Ns(heads=32,head_dim=128,topk=512,spec=Ns(ratio=2,candidate_owner=None),prefill_tp_rank=None)
                with patch.object(torch.cuda,"get_device_properties",lambda _:Ns(gcnArchName="gfx942",multi_processor_count=cu)):
                    attn.bind_prefill_indexer_tp([Ns(attn=Ns(indexer=idx))])
                assert idx.prefill_tp_rank==(rank if expect else None)
                if idx.prefill_tp_rank is not None:
                    split=load("atom.model_ops.indexer.rows").RowSplit.of(2048,rank,4,group="tp")
                    out=torch.full((2048,512),rank,dtype=torch.int32)
                    score._gather_split(out,split)
                    assert torch.equal(out[:,0],torch.arange(4).repeat_interleave(512))
    assert call_order==[(4,),(4,),(4,),(2048,512)]
    print(f"rank {rank} sequence {call_order} OK",flush=True)
    dist.destroy_process_group()
if __name__=='__main__':
    torch.multiprocessing.start_processes(run,nprocs=4,start_method="fork")
