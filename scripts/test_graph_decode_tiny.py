import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
import torch, torch_npu
from test_core import tiny_config, make_synthetic_state_dict, step
from patches.qwen4_ascend.core import Qwen4ForCausalLM, TPContext
from patches.qwen4_ascend.graph_decode import GraphDecodeRunner

torch.npu.set_device(0); dev = torch.device("npu:0")
print("config", flush=True)
cfg = tiny_config(); dtype = torch.float16
model = Qwen4ForCausalLM(cfg, tp=TPContext(), dtype=dtype, device=dev, init=False)
print("model built", flush=True)
model.load_full_state_dict(make_synthetic_state_dict(cfg, seed=0), verbose=False)
print("weights loaded", flush=True)
model.eval()
tokens = [5, 17, 33, 9, 42, 7, 11, 23]
# baseline eager incremental
with torch.no_grad():
    model.reset_state()
    t0 = time.perf_counter()
    print("prefill start", flush=True)
    h = step(model, tokens[:4], [0, 4], [0], [0, 1, 2, 3], dev); torch.npu.synchronize()
    print("prefill done", flush=True)
    prefill_t = time.perf_counter() - t0
    eager_outs = []; eager_times = []
    for k in range(4, len(tokens)):
        torch.npu.synchronize(); ts = time.perf_counter()
        o = step(model, [tokens[k]], [0, 1], [k], [k], dev)
        torch.npu.synchronize(); eager_times.append(time.perf_counter() - ts)
        eager_outs.append(o.clone())
    eager_logits = model.compute_logits(eager_outs[-1])
print(f"eager prefill={prefill_t*1e3:.1f}ms dec_avg={sum(eager_times)/len(eager_times)*1e3:.2f}ms", flush=True)

# prefill again, then graph decode
with torch.no_grad():
    model.reset_state()
    step(model, tokens[:4], [0, 4], [0], [0, 1, 2, 3], dev); torch.npu.synchronize()
    runner = GraphDecodeRunner(model, dev, decode_kv_pad=64)
    graph_outs = []; graph_times = []
    for k in range(4, len(tokens)):
        torch.npu.synchronize(); ts = time.perf_counter()
        o = runner.replay(tokens[k], k, k)
        torch.npu.synchronize(); graph_times.append(time.perf_counter() - ts)
        graph_outs.append(o.clone())
    graph_logits = model.compute_logits(graph_outs[-1])
print(f"graph dec_avg={sum(graph_times)/len(graph_times)*1e3:.2f}ms first={graph_times[0]*1e3:.1f}ms rest={[round(t*1e3,2) for t in graph_times]}", flush=True)
for idx, (a, b) in enumerate(zip(eager_outs, graph_outs)):
    d = (a.float() - b.float()).abs().max().item()
    print(f"dec{4+idx} max_diff={d:.3e} finite={torch.isfinite(b).all().item()}")
print(f"logits max_diff={(eager_logits.float()-graph_logits.float()).abs().max().item():.3e}")
runner.close()
print("DONE", flush=True)
