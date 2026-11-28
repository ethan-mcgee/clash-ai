"""The network run on rows grouped by how many units they hold.

Attention costs grow with the number of unit tokens, and a batch padded to its fullest row pays
the fullest row's cost on every row: most decisions see 16 units or fewer, a few see up to 80.
Grouping the rows by unit count and encoding each group at its own width gives the same output
(padded tokens are masked out either way) for a fraction of the work. The imitation trainer groups
its chunks this way; these helpers do it for batches of observations (PPO's rollouts and updates).

- :func:`seat_groups` splits ``(B, seat_ints)`` observations into groups on the CPU, where the
  unit counts are already known, so finding the groups needs nothing from the GPU
- :func:`encode_groups` runs the trunk on each group and :func:`join_encodings` puts the rows
  back in order for :meth:`PolicyNet.heads`
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

WIDTHS = (16, 32, 80)
"""The groups' widths in unit tokens, narrowest first: a row goes to the narrowest that holds it."""


def seat_groups(obs: np.ndarray, spec, max_entities: int, device, widths=WIDTHS):
    """``(B, seat_ints)`` observations as (header (B, header_ints), groups, inverse), on
    ``device``. Each group is (rows (b,), entities (b, w, entity_ints), valid (b, w)) for the rows
    of up to w units; ``inverse`` (B,) is each row's place in the groups laid end to end. Rows are
    cut to ``max_entities`` units, as the network sees them."""
    hi, ei = spec.header_ints, spec.entity_ints
    counts = np.minimum(obs[:, spec.header["entity_count"][0]], max_entities)
    widths = sorted({min(w, max_entities) for w in widths} | {max_entities})
    header = torch.from_numpy(np.ascontiguousarray(obs[:, :hi])).to(device)
    groups, order = [], []
    low = -1
    for w in widths:
        rows = np.flatnonzero((counts > low) & (counts <= w))
        low = w
        if not len(rows):
            continue
        ents = obs[rows, hi:hi + w * ei].reshape(len(rows), w, ei)
        valid = np.arange(w)[None, :] < counts[rows, None]
        groups.append((torch.from_numpy(rows).to(device),
                       torch.from_numpy(np.ascontiguousarray(ents)).to(device),
                       torch.from_numpy(valid).to(device)))
        order.append(rows)
    inverse = np.empty(len(obs), np.int64)
    inverse[np.concatenate(order)] = np.arange(len(obs))
    return header, groups, torch.from_numpy(inverse).to(device)


def join_encodings(parts: list[dict], inverse: torch.Tensor) -> dict:
    """Groups' :meth:`PolicyNet.encode` outputs as one, its rows put back by ``inverse`` (each
    row's place in the groups laid end to end), every group padded to the widest one's tokens."""
    fixed = parts[0]["fixed"]
    width = max(p["trunk"].shape[1] for p in parts)

    def gather(key, value=0):
        xs = []
        for p in parts:
            x = p[key]
            pad = width - x.shape[1] if key == "trunk" else width - fixed - x.shape[1]
            if pad:
                x = F.pad(x, (0, 0, 0, pad) if x.dim() == 3 else (0, pad), value=value)
            xs.append(x)
        return torch.cat(xs)[inverse]

    return {"trunk": gather("trunk"), "fixed": fixed, "valid": gather("valid", False),
            "entity_tile": gather("entity_tile")}


def encode_groups(net, header: torch.Tensor, groups: list, inverse: torch.Tensor,
                  encode=None) -> dict:
    """:meth:`PolicyNet.encode` run on each group, joined (see :func:`join_encodings`).
    ``encode`` replaces ``net.encode``: a compiled copy of it is told each group's size changes
    from call to call, so a group of a new size is not compiled anew."""
    parts = []
    for rows, units, valid in groups:
        h = header[rows]
        if encode is not None and len(rows) > 1:  # sizes 0 and 1 are always compiled apart
            for t in (h, units, valid):
                torch._dynamo.mark_dynamic(t, 0)
        parts.append((encode or net.encode)(h, units, valid))
    return join_encodings(parts, inverse)
