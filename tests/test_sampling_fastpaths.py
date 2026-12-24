#!/usr/bin/env python3
"""CPU unit checks for the 910A runtime fallback fast paths."""
from __future__ import annotations

import os
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from patches.qwen4_ascend import sampling_fallback as sf  # noqa: E402


def test_prepare_pos_seq_lens():
    idx = torch.tensor([0], dtype=torch.int32)
    qsl = torch.tensor([0, 1], dtype=torch.int32)
    comp = torch.tensor([5, 0], dtype=torch.int32)
    pos = torch.tensor([9, 9, 9, 9], dtype=torch.int32)
    seq = torch.zeros(2, dtype=torch.int32)
    sf.prepare_pos_seq_lens_torch(idx, qsl, comp, pos, seq)
    assert pos.tolist() == [5, 9, 9, 9], pos.tolist()
    assert seq.tolist() == [6, 0], seq.tolist()

    qsl = torch.tensor([0, 3], dtype=torch.int32)
    comp = torch.tensor([0, 0], dtype=torch.int32)
    pos = torch.full((4,), 9, dtype=torch.int32)
    seq = torch.zeros(2, dtype=torch.int32)
    sf.prepare_pos_seq_lens_torch(idx, qsl, comp, pos, seq)
    assert pos.tolist() == [0, 1, 2, 9], pos.tolist()
    assert seq.tolist() == [3, 0], seq.tolist()


def test_combine():
    idx = torch.tensor([0], dtype=torch.int32)
    last = torch.tensor([42], dtype=torch.int32)
    qsl = torch.tensor([0, 1], dtype=torch.int32)
    seq = torch.tensor([6], dtype=torch.int32)
    pf = torch.tensor([5], dtype=torch.int32)
    draft = torch.zeros(1, 2, dtype=torch.int32)
    cu = torch.tensor([0, 1], dtype=torch.int32)
    ids = torch.zeros(4, dtype=torch.int32)
    out = sf.combine_sampled_and_draft_tokens_torch(
        ids, idx, last, qsl, seq, pf, draft, cu, 1
    )
    assert out.tolist() == [0], out.tolist()
    assert ids.tolist() == [42, 0, 0, 0], ids.tolist()

    # prefill: seq == prefill, no token copy
    ids = torch.zeros(4, dtype=torch.int32)
    seq = torch.tensor([5], dtype=torch.int32)
    qsl = torch.tensor([0, 5], dtype=torch.int32)
    out = sf.combine_sampled_and_draft_tokens_torch(
        ids, idx, last, qsl, seq, pf, draft, cu, 1
    )
    assert out.tolist() == [4], out.tolist()
    assert ids.tolist() == [0, 0, 0, 0], ids.tolist()


def test_post_update():
    idx = torch.tensor([0], dtype=torch.int32)
    comp = torch.tensor([5], dtype=torch.int32)
    last = torch.tensor([0], dtype=torch.int32)
    sampled = torch.tensor([[42]], dtype=torch.int32)
    ns = torch.tensor([1], dtype=torch.int32)
    nr = torch.tensor([0], dtype=torch.int32)
    qsl = torch.tensor([0, 1], dtype=torch.int32)
    all_ids = torch.zeros(1, 8, dtype=torch.int32)
    total = torch.tensor([5], dtype=torch.int32)
    sf.post_update_torch(
        idx, comp, last, None, sampled, ns, nr, qsl, all_ids, total
    )
    assert last.tolist() == [42], last.tolist()
    assert all_ids[0, 5].item() == 42
    assert total.tolist() == [6], total.tolist()
    assert comp.tolist() == [6], comp.tolist()

    # prefill: query_len=5, ns=1, nr=0 -> computed +5
    comp = torch.tensor([0], dtype=torch.int32)
    last = torch.tensor([0], dtype=torch.int32)
    all_ids = torch.zeros(1, 8, dtype=torch.int32)
    total = torch.tensor([0], dtype=torch.int32)
    qsl = torch.tensor([0, 5], dtype=torch.int32)
    sf.post_update_torch(
        idx, comp, last, None, sampled, ns, nr, qsl, all_ids, total
    )
    assert comp.tolist() == [5], comp.tolist()
    assert total.tolist() == [1], total.tolist()
    assert all_ids[0, 0].item() == 42


def test_post_update_num_computed():
    idx = torch.tensor([0], dtype=torch.int32)
    comp = torch.tensor([5], dtype=torch.int32)
    qsl = torch.tensor([0, 1], dtype=torch.int32)
    sf.post_update_num_computed_tokens_torch(idx, comp, qsl)
    assert comp.tolist() == [6], comp.tolist()


def test_block_tables():
    fake = types.SimpleNamespace()
    fake.num_kv_cache_groups = 1
    fake.block_tables = [
        types.SimpleNamespace(gpu=torch.tensor([[1, 2, 3, 0]], dtype=torch.int32))
    ]
    fake.num_blocks = types.SimpleNamespace(
        gpu=[torch.tensor([2], dtype=torch.int32)]
    )
    out = [torch.zeros(1, 4, dtype=torch.int32)]
    fake.input_block_tables = out
    idx = torch.tensor([0], dtype=torch.int32)
    res = sf.gather_block_tables_torch(fake, idx, 1, out=out)
    assert res[0].tolist() == [[1, 2, 0, 0]], res[0].tolist()
    idx = torch.tensor([-1], dtype=torch.int32)
    out = [torch.full((1, 4), 9, dtype=torch.int32)]
    res = sf.gather_block_tables_torch(fake, idx, 1, out=out)
    assert res[0].tolist() == [[0, 0, 0, 0]], res[0].tolist()

    fake.cp_size = 1
    fake._slot_mapping_enabled = [True]
    fake.kernel_block_sizes = [128]
    fake.block_tables = [
        types.SimpleNamespace(gpu=torch.tensor([[2, 7]], dtype=torch.int32))
    ]
    slots = torch.zeros(1, 4, dtype=torch.int32)
    fake.slot_mappings = slots
    idx = torch.tensor([0], dtype=torch.int32)
    qsl = torch.tensor([0, 2], dtype=torch.int32)
    pos = torch.tensor([0, 1, 9, 9], dtype=torch.int32)
    res = sf.compute_slot_mappings_torch(fake, idx, qsl, pos, 2)
    assert res.tolist() == [[256, 257]], res.tolist()
    slots = torch.zeros(1, 4, dtype=torch.int32)
    fake.slot_mappings = slots
    res = sf.compute_slot_mappings_torch(fake, idx, qsl, pos, 4)
    assert res.tolist() == [[256, 257, -1, -1]], res.tolist()


def test_gumbel_deterministic():
    gen = torch.Generator().manual_seed(3)
    logits = torch.randn(1, 512, generator=gen)
    idx = torch.tensor([0], dtype=torch.int32)
    temp = torch.tensor([1.0])
    seed = torch.tensor([1234], dtype=torch.int64)
    pos = torch.tensor([7], dtype=torch.int64)
    a = sf.gumbel_sample_torch(logits, idx, temp, seed, pos)
    b = sf.gumbel_sample_torch(logits, idx, temp, seed, pos)
    assert a.tolist() == b.tolist(), (a.tolist(), b.tolist())
    pos2 = torch.tensor([8], dtype=torch.int64)
    c = sf.gumbel_sample_torch(logits, idx, temp, seed, pos2)
    assert c.numel() == 1


def test_apply_temperature():
    logits = torch.ones(2, 4, dtype=torch.float32)
    idx = torch.tensor([0, 1], dtype=torch.int32)
    temp = torch.tensor([2.0, 0.0], dtype=torch.float32)
    sf.apply_temperature_torch(logits, idx, temp)
    assert torch.allclose(logits[0], torch.full((4,), 0.5)), logits
    assert torch.allclose(logits[1], torch.ones(4)), logits


def main():
    test_prepare_pos_seq_lens()
    test_combine()
    test_post_update()
    test_post_update_num_computed()
    test_block_tables()
    test_gumbel_deterministic()
    test_apply_temperature()
    print("SAMPLING FASTPATH TEST PASS")


if __name__ == "__main__":
    main()
