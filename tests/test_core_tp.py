#!/usr/bin/env python3
"""Simulate tensor parallelism on CPU using threads and a barrier all-reduce.

Validates that the per-rank weight sharding and TP collectives of the Qwen4
core reproduce the TP=1 outputs before running on eight 910A cards.
"""
from __future__ import annotations

import os
import sys
import threading

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from test_core import make_synthetic_state_dict, tiny_config  # noqa: E402
from patches.qwen4_ascend.core import Qwen4ForCausalLM, TPContext  # noqa: E402


class SimulatedTP(TPContext):
    def __init__(self, size: int, rank: int, barrier: threading.Barrier, slots):
        super().__init__(size=size, rank=rank)
        self.barrier = barrier
        self.slots = slots

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        self.slots[self.rank] = x.detach().clone()
        self.barrier.wait()
        # Sum in a fixed rank order so all ranks get identical values.
        total = self.slots[0].clone()
        for r in range(1, self.size):
            total = total + self.slots[r]
        self.barrier.wait()
        return total


def run_tp(cfg, sd, tp_size, tokens, qsl, computed, positions, split_steps=None):
    barrier = threading.Barrier(tp_size)
    slots = [None] * tp_size
    models = []
    for rank in range(tp_size):
        tp = SimulatedTP(tp_size, rank, barrier, slots)
        m = Qwen4ForCausalLM(cfg, tp=tp, dtype=torch.float32, device=torch.device("cpu"), init=False)
        m.load_full_state_dict(sd, verbose=False)
        m.eval()
        models.append(m)
    outs = [None] * tp_size
    errors = []

    def worker(rank):
        try:
            m = models[rank]
            ids = torch.tensor(tokens, dtype=torch.long)
            pos = torch.tensor(positions, dtype=torch.long)
            with torch.no_grad():
                out = m(input_ids=ids, positions=pos, qsl_cpu=list(qsl), computed_cpu=list(computed))
            outs[rank] = out
        except Exception as e:  # noqa: BLE001
            errors.append((rank, repr(e)))
            try:
                barrier.abort()
            except Exception:
                pass

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"TP worker errors: {errors}")
    return outs


def main():
    torch.set_num_threads(1)
    cfg = tiny_config()
    sd = make_synthetic_state_dict(cfg, seed=0)
    tokens = [5, 17, 33, 9, 42, 7, 11, 23]
    T = len(tokens)

    # TP=1 reference
    tp1 = Qwen4ForCausalLM(cfg, tp=TPContext(), dtype=torch.float32, device=torch.device("cpu"), init=False)
    tp1.load_full_state_dict(sd, verbose=False)
    tp1.eval()
    with torch.no_grad():
        ref = tp1(
            input_ids=torch.tensor(tokens),
            positions=torch.arange(T),
            qsl_cpu=[0, T],
            computed_cpu=[0],
        )
    print("TP1 reference:", tuple(ref.shape), flush=True)

    for tp_size in (2, 4):
        print(f"=== TP={tp_size} ===", flush=True)
        outs = run_tp(
            cfg, sd, tp_size, tokens, [0, T], [0], list(range(T))
        )
        diffs = [(outs[r] - ref).abs().max().item() for r in range(tp_size)]
        rank_spread = max(
            (outs[r] - outs[0]).abs().max().item() for r in range(1, tp_size)
        )
        print(
            f"TP{tp_size} prefill max_diff_vs_TP1={max(diffs):.3e} "
            f"rank_spread={rank_spread:.3e}",
            flush=True,
        )

        # incremental: prefill 4 then two single-token decodes
        prefill_outs = run_tp(
            cfg, sd, tp_size, tokens[:4], [0, 4], [0], [0, 1, 2, 3]
        )
        assert all(o is not None for o in prefill_outs)

        # Keep state across calls: we need the same model objects, so run a
        # combined thread session instead of run_tp per step.
        barrier = threading.Barrier(tp_size)
        slots = [None] * tp_size
        models = []
        for rank in range(tp_size):
            tp = SimulatedTP(tp_size, rank, barrier, slots)
            m = Qwen4ForCausalLM(
                cfg, tp=tp, dtype=torch.float32, device=torch.device("cpu"), init=False
            )
            m.load_full_state_dict(sd, verbose=False)
            m.eval()
            models.append(m)

        def session(rank):
            m = models[rank]
            with torch.no_grad():
                m.reset_state()
                m(
                    input_ids=torch.tensor(tokens[:4]),
                    positions=torch.arange(4),
                    qsl_cpu=[0, 4],
                    computed_cpu=[0],
                )
                out1 = m(
                    input_ids=torch.tensor([tokens[4]]),
                    positions=torch.tensor([4]),
                    qsl_cpu=[0, 1],
                    computed_cpu=[4],
                )
                out2 = m(
                    input_ids=torch.tensor([tokens[5]]),
                    positions=torch.tensor([5]),
                    qsl_cpu=[0, 1],
                    computed_cpu=[5],
                )
            outs[rank] = torch.cat([out1, out2], dim=0)

        outs = [None] * tp_size
        threads = [threading.Thread(target=session, args=(r,)) for r in range(tp_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        dec_diffs = [(outs[r] - ref[4:6]).abs().max().item() for r in range(tp_size)]
        print(
            f"TP{tp_size} incremental decode max_diff_vs_TP1={max(dec_diffs):.3e}",
            flush=True,
        )
        tol = 5e-4
        assert max(diffs) < tol, (tp_size, max(diffs))
        assert max(dec_diffs) < tol, (tp_size, max(dec_diffs))
        print(f"TP{tp_size} PASS", flush=True)
    print("ALL TP TESTS PASS", flush=True)


if __name__ == "__main__":
    main()
