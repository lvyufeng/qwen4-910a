# SPDX-License-Identifier: Apache-2.0
"""Host-side accepted-token history for PLE n-gram contexts.

The vLLM V2 model runner keeps ``all_token_ids`` in UVA memory and updates it
from device-side kernels.  Reading that buffer back through an extra NPU
indexing kernel in ``model_state.prepare_inputs`` was observed to race with a
just-issued device update on 910A, producing a stale n-gram context after
multi-token speculative steps.  The rejection sampler already computes the
accepted token row on the host, so keep a tiny per-request history here and
rebuild the PLE context from it with no device round trip.
"""

from __future__ import annotations

from typing import Sequence

_HISTORY: dict[int, list[int]] = {}
_LAST_CTX: list[list[int]] | None = None


def set_history(req_state_idx: int, tokens: Sequence[int]) -> None:
    _HISTORY[int(req_state_idx)] = [int(t) for t in tokens]


def get_history(req_state_idx: int) -> list[int] | None:
    hist = _HISTORY.get(int(req_state_idx))
    return None if hist is None else list(hist)


def clear_history(req_state_idx: int | None = None) -> None:
    if req_state_idx is None:
        _HISTORY.clear()
    else:
        _HISTORY.pop(int(req_state_idx), None)


def set_last_ctx(rows: Sequence[Sequence[int]]) -> None:
    global _LAST_CTX
    _LAST_CTX = [[int(v) for v in row] for row in rows]


def get_last_ctx() -> list[list[int]] | None:
    return _LAST_CTX


def update_from_step(
    req_state_idx: int,
    base_pos: int,
    emitted: Sequence[int],
    num_emitted: int,
    row0_token: int,
) -> bool:
    """Record one verification step.

    ``base_pos`` is the position of the first target row (the last committed
    token), ``row0_token`` is that token, and ``emitted[:num_emitted]`` are the
    newly accepted tokens for positions ``base_pos + 1 ..``.
    """
    hist = _HISTORY.get(int(req_state_idx))
    if hist is None or len(hist) < int(base_pos):
        return False
    del hist[int(base_pos) :]
    hist.append(int(row0_token))
    if num_emitted > 0:
        hist.extend(int(t) for t in emitted[:num_emitted])
    return True


__all__ = [
    "set_history",
    "get_history",
    "clear_history",
    "set_last_ctx",
    "get_last_ctx",
    "update_from_step",
]
