import os, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import torch, torch_npu
import torch.distributed as dist
from test_core import tiny_config, make_synthetic_state_dict, step
from patches.qwen4_ascend.core import Qwen4ForCausalLM, TPContext
from patches.qwen4_ascend.graph_decode import GraphDecodeRunner

def main():
    rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    print(f"rank{rank} start world={world}", flush=True)
    dist.init_process_group("hccl", init_method="env://", rank=rank, world_size=world)
    print(f"rank{rank} dist ready", flush=True)
    torch.npu.set_device(local)
    dev = torch.device(f"npu:{local}")
    def ar(x):
        dist.all_reduce(x)
        return x
    cfg = tiny_config()
    model = Qwen4ForCausalLM(cfg, tp=TPContext(world, rank, all_reduce_fn=ar), dtype=torch.float16, device=dev, init=False)
    model.load_full_state_dict(make_synthetic_state_dict(cfg, seed=0), verbose=False)
    print(f"rank{rank} model loaded", flush=True)
    model.eval()
    for l in model.model.layers:
        if l.self_attn is not None:
            l.self_attn.decode_kv_pad = 64
    tokens=[5,17,33,9,42,7,11,23]
    with torch.no_grad():
        print(f"rank{rank} prefill1 start", flush=True)
        model.reset_state(); step(model, tokens[:4], [0,4], [0], [0,1,2,3], dev); torch.npu.synchronize()
        print(f"rank{rank} prefill1 done", flush=True)
        base=[]
        for k in range(4, len(tokens)):
            o=step(model, [tokens[k]], [0,1], [k], [k], dev); base.append(o.float().clone()); torch.npu.synchronize()
        print(f"rank{rank} eager done", flush=True)
        print(f"rank{rank} prefill2 start", flush=True)
        model.reset_state(); step(model, tokens[:4], [0,4], [0], [0,1,2,3], dev); torch.npu.synchronize()
        print(f"rank{rank} prefill2 done", flush=True)
        r = GraphDecodeRunner(model, dev, decode_kv_pad=64)
        print(f"rank{rank} runner created", flush=True)
        gouts=[]
        for k in range(4, len(tokens)):
            o = r.replay(tokens[k], k, k)
            torch.npu.synchronize(); gouts.append(o.float().clone())
        diffs=[(g-b).abs().max().item() for g,b in zip(gouts, base)]
        print(f"rank{rank} graph diffs {diffs}", flush=True)
        r.close()
    dist.barrier()
    if rank == 1:
        pass
    if rank == 0:
        assert max(diffs) < 1e-2, diffs
        print("TP GRAPH PASS", flush=True)
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
