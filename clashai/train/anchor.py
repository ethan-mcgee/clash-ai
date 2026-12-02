"""Keeping PPO's learner human-like with more than one KL number (``docs/RESEARCH.md``, "Ideas from
outside Clash Royale"):

- :func:`exact_kl`: the exact divergence between the learner and the reference over a decision's
  choices, used apart for the decision's *type* (wait, which card, an ability: where timing lives)
  and for the *tile* of a card played;
- :class:`Limits`: the behaviours the exit test checks (plays and abilities a minute, the share of
  decisions at full elixir, the first play's time, each card's share of plays), each held inside
  a band around the human range by a proportional-integral controller (Stooke et al. 2020) that
  turns each such action into a small cost or reward while the behaviour is outside its band;
- :class:`HumanReplays`: an imitation loss on human battles during PPO (Wołczyk et al. 2024), so
  the model stays human-like where humans go, not only where the learner goes.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..eval.behaviour import FULL_ELIXIR, MEASURES, TICKS_PER_SECOND

NEG = -1e9


def exact_kl(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """``KL(p || ref)`` per row, from log-probabilities over the same choices ``(B, C)``; a choice
    closed to both (about -1e9 in each) counts nothing. Both are floored at -1e4 first, so a
    closed choice has no infinite part to leak a NaN into the gradient."""
    logp, ref_logp = logp.float().clamp(min=-1e4), ref_logp.float().clamp(min=-1e4)
    return (logp.exp() * (logp - ref_logp)).sum(-1)


# -- behaviour limits -------------------------------------------------------------------------------

RATE_EVENTS = {"plays_per_min": "play", "abilities_per_min": "ability",
               "full_elixir_share": "full", "first_play_s": "before_first"}
"""Each measure and the decision that counts toward it: a card played, an ability used, a decision
at full elixir, a decision of a game before its first play."""


def narrowed(lo: float, hi: float, share: float = 0.1) -> tuple[float, float]:
    """The band ``lo``–``hi`` with ``share`` of its width taken off each side."""
    return lo + share * (hi - lo), hi - share * (hi - lo)


class Limits:
    """Behaviours held inside bands, each by a proportional-integral controller.

    :meth:`set_bands` fixes the bands once the warm-up has measured the starting model: the human
    10th–90th percentiles (each card: half to twice its human share), narrowed by 10% each side,
    and scaled by how the starting model's level in training differs from its level in its exit
    test (training samples at temperature 1 and counts all its games).

    :meth:`update` takes the latest measures and returns each one's multiplier: 0 inside the band,
    above 0 while above it (its actions then cost), below 0 while below it (they then earn). The
    error is the distance outside the band in band widths; the integral leaks back toward 0 while
    the measure is inside. :meth:`reward` is the reward of one counted action: the multiplier
    times half a win spread over the actions of a typical game, so a multiplier of 1 moves a game
    by about half a win.
    """

    def __init__(self, kp: float = 0.5, ki: float = 0.05, cap: float = 2.0, leak: float = 0.9):
        self.kp, self.ki, self.cap, self.leak = kp, ki, cap, leak
        self.bands: dict[str, tuple[float, float]] = {}
        self.per_game: dict[str, float] = {}  # counted actions of a typical game, for the reward
        self.integral: dict[str, float] = {}
        self.multiplier: dict[str, float] = {}

    @property
    def ready(self) -> bool:
        return bool(self.bands)

    def set_bands(self, human: dict, start_exit: dict, start_train: dict, cards: list[str],
                  game_minutes: float, decisions_per_minute: float) -> None:
        """``human`` and ``start_exit`` as :func:`clashai.eval.behaviour.summarize` gives them (the
        human reference and the starting model's exit-test games), ``start_train`` the measures
        of the starting model's training games (:func:`measures`)."""
        def ratio(train, exit_):
            return train / exit_ if train and exit_ else 1.0

        for m in MEASURES:
            lo, hi = narrowed(human[m]["p10"], human[m]["p90"])
            r = ratio(start_train.get(m), start_exit[m]["p50"])
            self.bands[m] = (lo * r, hi * r)
        plays = start_train.get("plays_per_min") or human["plays_per_min"]["p50"]
        self.per_game = {
            "plays_per_min": plays * game_minutes,
            "abilities_per_min": max(0.5, (start_train.get("abilities_per_min") or 1.0)
                                     * game_minutes),
            "full_elixir_share": max(1.0, (start_train.get("full_elixir_share") or 0.03)
                                     * decisions_per_minute * game_minutes),
            "first_play_s": max(1.0, (start_train.get("first_play_s") or 10.0)
                                * decisions_per_minute / 60),
        }
        for card in cards:
            h = human["card_share"].get(card)
            if not h:
                continue
            lo, hi = narrowed(0.5 * h, 2 * h)
            r = ratio(start_train.get("card_share", {}).get(card),
                      start_exit.get("card_share", {}).get(card))
            name = f"card:{card}"
            self.bands[name] = (lo * r, hi * r)
            share = start_train.get("card_share", {}).get(card) or h
            self.per_game[name] = max(0.5, share * plays * game_minutes)
        self.integral = dict.fromkeys(self.bands, 0.0)
        self.multiplier = dict.fromkeys(self.bands, 0.0)

    def error(self, name: str, x: float | None) -> float:
        lo, hi = self.bands[name]
        if x is None:
            return 0.0
        width = max(hi - lo, 1e-9)
        return (x - hi) / width if x > hi else (x - lo) / width if x < lo else 0.0

    def update(self, measured: dict) -> dict[str, float]:
        """Moves each multiplier on from the latest measures (``measured[name]``, None when not
        known yet); returns them."""
        for name in self.bands:
            x = measured.get(name)
            err = self.error(name, x)
            if x is None:
                continue
            i = self.integral[name]
            self.integral[name] = i + err if err else i * self.leak
            self.multiplier[name] = float(np.clip(self.kp * err + self.ki * self.integral[name],
                                                  -self.cap, self.cap))
        return dict(self.multiplier)

    def reward(self, name: str) -> float:
        """The reward of one action counted toward ``name``."""
        return -self.multiplier.get(name, 0.0) * 0.5 / self.per_game.get(name, 1.0)

    def state_dict(self) -> dict:
        return {"bands": self.bands, "per_game": self.per_game, "integral": self.integral,
                "multiplier": self.multiplier}

    def load_state_dict(self, state: dict) -> None:
        self.bands = {k: tuple(v) for k, v in state["bands"].items()}
        self.per_game, self.integral = dict(state["per_game"]), dict(state["integral"])
        self.multiplier = dict(state["multiplier"])


def measures(games: list[dict]) -> dict:
    """The measures of a window of games (:meth:`clashai.eval.behaviour.Behaviour.game`), as the
    exit test reads them: each measure's median over games, each card's share of all plays (as
    ``card_share`` and as ``card:<name>``)."""
    out: dict = {}
    for m in MEASURES:
        x = [g[m] for g in games if g.get(m) is not None]
        out[m] = float(np.median(x)) if x else None
    cards: dict[str, int] = {}
    for g in games:
        for c, k in g.get("cards", {}).items():
            cards[c] = cards.get(c, 0) + k
    total = sum(cards.values())
    out["card_share"] = {c: k / total for c, k in cards.items()} if total else {}
    out.update({f"card:{c}": s for c, s in out["card_share"].items()})
    return out


class GameWindow:
    """The last ``size`` finished games' measures."""

    def __init__(self, size: int = 200):
        self.games: deque = deque(maxlen=size)

    def add(self, game: dict) -> None:
        self.games.append(game)

    def measures(self) -> dict:
        return measures(list(self.games))

    def state_dict(self) -> list:
        return list(self.games)

    def load_state_dict(self, games: list) -> None:
        self.games.extend(games)


def limit_rewards(limits: Limits, header: np.ndarray, actions: np.ndarray, played_before: np.ndarray,
                  hand_cols: np.ndarray, elixir_col: int, vocabulary: list[str], tiles: int,
                  first_ability: int) -> np.ndarray:
    """Each decision's reward from the limits ``(k,)``: the decisions' header ints ``(k, H)``, the
    actions taken, and whether each game had played a card before this decision."""
    r = np.zeros(len(actions), np.float32)
    if not limits.ready:
        return r
    play = (actions > 0) & (actions < first_ability)
    r += play * limits.reward("plays_per_min")
    r += (actions >= first_ability) * limits.reward("abilities_per_min")
    r += (header[:, elixir_col] >= FULL_ELIXIR) * limits.reward("full_elixir_share")
    r += (~played_before & ~play) * limits.reward("first_play_s")
    if play.any():
        rows = np.flatnonzero(play)
        card = header[rows, hand_cols[(actions[rows] - 1) // tiles]]
        for j, c in zip(rows, card, strict=True):
            if 0 <= c < len(vocabulary):
                r[j] += limits.reward(f"card:{vocabulary[c]}")
    return r


# -- imitation on human battles ---------------------------------------------------------------------

class HumanReplays:
    """Chunks of human battles (``lanes`` battle-seats × ``chunk`` decisions, in order, mirrored at
    random) from a labelled dataset, and the imitation loss of the policy's type and tile on them.
    The recurrent state carries from one chunk to the next, as in :mod:`clashai.train.seq`."""

    def __init__(self, folder: Path, lanes: int, chunk: int, seed: int, device):
        from .seq import Battles, Loader, Stream

        self.battles = Battles(folder)
        self.lanes, self.device = lanes, torch.device(device)
        self.stream = Stream(self.battles, self.battles.items(val=False), lanes, chunk, seed,
                             mirror=0.5, drop_prev=0.0)
        # On the GPU a background thread prepares chunks in pinned memory; on the CPU (a trial)
        # they are made when asked, as pinning needs a GPU.
        self.loader = Loader(self.stream) if self.device.type == "cuda" else None
        self.state = None

    def _next(self) -> dict:
        from .seq import PASSTHROUGH, to

        if self.loader is not None:
            return to(self.loader.next(), self.device)
        b = self.stream.next()
        return {k: [tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in g) for g in v]
                if k == "groups" else v if k in PASSTHROUGH
                else torch.from_numpy(np.ascontiguousarray(v)) for k, v in b.items()}

    def loss(self, net) -> tuple[torch.Tensor, dict]:
        """The imitation loss of the next chunk: the type's and the tile's negative
        log-likelihood, each per decision, and their sum."""
        from .seq import run

        spec = net.spec
        b = self._next()
        out, mask, actions, _ = run(net, b, self.lanes, self.state)
        self.state = tuple(s.detach() for s in out["state"]) if out.get("state") is not None \
            else None
        kind, tile = spec.decode(actions)
        type_mask = spec.type_mask(mask).scatter_(1, kind[:, None], True)
        type_logits = out["type_logits"].float().masked_fill(~type_mask, NEG)
        nll_type = F.cross_entropy(type_logits, kind, reduction="none")
        rows = torch.nonzero((kind >= 1) & (kind <= spec.hand_slots)).squeeze(1)
        nll_tile = torch.zeros_like(nll_type)
        if rows.numel():
            slot = kind[rows] - 1
            tile_mask = spec.tile_mask(mask[rows], slot).scatter_(1, tile[rows, None], True)
            tile_logits = net.tile_logits(out, rows, slot).float().masked_fill(~tile_mask, NEG)
            nll_tile = nll_tile.index_add(0, rows, F.cross_entropy(tile_logits, tile[rows],
                                                                   reduction="none"))
        w = b["weight"].float()
        total = w.sum().clamp(min=1e-6)
        t, p = (w * nll_type).sum() / total, (w * nll_tile).sum() / total
        return t + p, {"bc_type_nll": t.detach(), "bc_tile_nll": p.detach()}

    def close(self) -> None:
        if self.loader is not None:
            self.loader.close()


def decisions_per_minute(decision_ticks: int) -> float:
    return 60 * TICKS_PER_SECOND / decision_ticks
