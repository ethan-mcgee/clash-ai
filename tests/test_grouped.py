"""The network on rows grouped by unit count gives what it gives on the batch padded to its
fullest row."""

import numpy as np
import pytest
import torch

from clashai import paths
from clashai.model.grouped import encode_groups, seat_groups

ROWS = paths.data_root() / "rows" / "piggies_eq-screen-team0-v0-t0-standard-w0.25"
pytestmark = pytest.mark.skipif(not (ROWS / "rows.json").exists(),
                                reason="training rows not built (python -m clashai.train.rows)")


@pytest.fixture(scope="module")
def batch():
    """Observations as PPO sees them, (B, seat_ints), from rows of every unit-count group, in an
    order that mixes the groups."""
    from clashai.model.spec import Spec
    from clashai.train.rows import Rows

    rows = Rows(ROWS)
    spec = Spec.from_metadata(rows.metadata)
    rng = np.random.default_rng(0)
    pool = rng.choice(rows.n, 20000, replace=False)
    b = rows.gather(np.sort(pool), 80)
    counts = b["header"][:, spec.header["entity_count"][0]]
    pick = np.concatenate([rng.choice(np.flatnonzero(sel), 8, replace=False) for sel in
                           (counts <= 16, (counts > 16) & (counts <= 32), counts > 32)])
    pick = rng.permutation(pick)
    # The engine's observations hold all 80 unit places; the rows keep only as many as the fullest.
    ents = np.zeros((len(pick), 80, spec.entity_ints), b["entities"].dtype)
    ents[:, :b["entities"].shape[1]] = b["entities"][pick]
    obs = np.concatenate([b["header"][pick], ents.reshape(len(pick), -1)], 1)
    return spec, obs, counts[pick]


def _net(spec, lstm):
    from clashai.model.net import Config, PolicyNet

    torch.manual_seed(0)
    return PolicyNet(spec, Config(d=64, layers=2, heads=4, grid_channels=16, lstm=lstm,
                                  prev_action=bool(lstm))).eval()


@pytest.mark.parametrize("lstm", [0, 32])
def test_grouped_rows_give_the_padded_batchs_output(batch, lstm):
    spec, obs, counts = batch
    assert counts.max() > 32 and counts.min() <= 16
    net = _net(spec, lstm)
    hi, ei, n = spec.header_ints, spec.entity_ints, len(obs)
    header = torch.from_numpy(obs[:, :hi])
    entities = torch.from_numpy(obs[:, hi:hi + 80 * ei].reshape(n, 80, ei))
    valid = torch.arange(80)[None, :] < torch.from_numpy(counts)[:, None]
    memory = None
    if lstm:
        g = torch.Generator().manual_seed(1)
        memory = {"lanes": n, "first": torch.rand(n, generator=g) < 0.5,
                  "state": tuple(torch.randn(1, n, lstm, generator=g) for _ in range(2)),
                  "prev_action": torch.randint(0, spec.actions, (n,), generator=g),
                  "prev_card": torch.randint(0, 8, (n,), generator=g),
                  "since": torch.randint(0, 30, (n,), generator=g)}
    with torch.no_grad():
        padded = net(header, entities, valid, memory)
        h, groups, inverse = seat_groups(obs, spec, 80, "cpu")
        assert [u.shape[1] for _, u, _ in groups] == [16, 32, 80]
        assert torch.equal(h, header)
        grouped = net.heads(encode_groups(net, h, groups, inverse), memory)
    # Padding tokens' values differ and are read by nothing: compare the units', and the tile
    # scores made from them.
    on = padded["valid"]
    assert torch.equal(grouped["valid"], on)
    torch.testing.assert_close(grouped["entities"][on], padded["entities"][on], rtol=1e-4,
                               atol=1e-5)
    rows = torch.arange(n)
    slot = torch.arange(n) % spec.hand_slots
    with torch.no_grad():
        torch.testing.assert_close(net.tile_logits(grouped, rows, slot),
                                   net.tile_logits(padded, rows, slot), rtol=1e-4, atol=1e-4)
    for key, value in padded.items():
        if key == "entities":
            continue
        if key == "state" and value is not None:
            for x, y in zip(value, grouped[key], strict=True):
                torch.testing.assert_close(y, x, rtol=1e-4, atol=1e-5)
        elif torch.is_tensor(value) and value.is_floating_point():
            torch.testing.assert_close(grouped[key], value, rtol=1e-4, atol=1e-5, msg=key)
