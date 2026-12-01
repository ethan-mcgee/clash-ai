"""PPO for the Piggies EQ seat, against a league of opponent decks, anchored to imitation.

    python -m clashai.train.ppo --name ppo2 --hours 3
    python -m clashai.train.ppo --name ppo2 --resume --hours 8      # carries on a stopped run

The learner starts from an imitation checkpoint (``--init``, the generalist) and plays Piggies EQ
from a random seat in ``--envs`` battles at once. Every game draws its opponent:

- a deck from :class:`clashai.train.league.League` (the decks Piggies EQ meets in the replays,
  never a held-out one, weighted toward those it loses to), piloted by a frozen network: the
  reference (``--reference``, by default ``--init``), or one of ``--pilots`` drawn by its weight.
  Each pilot keeps its own record of the decks the learner loses to. A single pilot gets
  exploited: FirstLight_CR's run against one frozen opponent won 80% largely through games where
  it barely played, and ppo4 and ppo5 gained two to three times more against their pilot than
  against an unseen one;
- or, with probability ``--mirror-share``, Piggies EQ piloted by one of the learner's own
  snapshots, so it also plays against what it is becoming;
- or, with probability ``--self-play-share``, self-play across decks: the learner plays Piggies EQ
  (with probability ``--self-play-focus``) or a deck drawn from the replays, against a snapshot of
  itself piloting another drawn deck. The learner then also learns other decks, so its snapshots
  are an opponent that keeps improving across the metagame (FirstLight_CR's General agent trained
  on about half self-play). These games stay out of the league's matchup counts.

With ``--extra-deck NAME[:SHARE]`` (a deck of :data:`clashai.decks.EXTRA_DECKS`), that share of
the league's games (default 0.2) is instead against the named deck, piloted as the league's decks
are. Its games stay out of the league's matchup counts and of the iteration's league score, and
are logged on their own; the in-run scorecard reports it beside the reference decks, not in the
score.

The snapshots are the last ``--pool``, drawn evenly, or with ``--snapshot-history pfsp``, ``--pool``
drawn from the start and every snapshot of the run by :func:`pfsp_weight` (most often those the
learner loses to or is level with), redrawn each time a snapshot is added, so it keeps beating its
older selves.

Each decision's reward is the game's result at its end (+1, -1, 0 for a draw) plus potential-based
shaping, ``gamma * phi(next) - phi(now)`` with ``phi = --shaping * (own tower share - enemy tower
share)`` and ``phi = 0`` at the end, which changes no optimal policy.

The critic is a network of its own (``--critic-init``), so its errors never reach the policy's
features; it values every decision of a rollout in one pass after it. The first
``--critic-warmup`` iterations train the critic alone, the policy frozen, so it learns the value of
the learner's own games before it steers anything. The policy's loss is PPO's clipped surrogate, a
small entropy bonus, and a weight times the KL divergence to the reference network on the
learner's own decisions, which keeps its play near human play; the weight is adjusted each
iteration to hold that divergence near ``--kl-target``.

Every ``--eval-every`` iterations after the warm-up, the snapshot plays a short scorecard
(``--eval-seeds`` seeds against each reference deck, piloted by each league pilot, the pilots'
scores weighted as the league draws them), and the best is copied to ``best.pt``: the training
score drifts with the league's draws, the scorecard does not. The start's scorecard counts: it is
``best.pt`` until a snapshot beats it, and the mark to beat. With ``--patience``, the run stops
after that many scorecards in a row without beating the best by ``--min-gain``. ``--hours``
counts the whole run, across resumes.

A recurrent network (the learner, the reference, a snapshot or the critic) keeps its core's state
and the seat's own history per battle while the games are played (:class:`clashai.train.recurrent.Seats`),
restarted with each game. The reference keeps two: the opponent's seat where it pilots, and the
learner's seat, which it reads along with the learner to score the learner's actions. The update
then trains on sequences of ``--seq`` consecutive decisions of one battle, each from the state the
rollout had at its start, rather than on single decisions; the restart steps inside them carry no
weight. A recurrent critic values the rollout in order, its state carried from one rollout to the
next. Without any recurrent network nothing changes.

Each iteration also logs the learner's plays and abilities a minute with Piggies EQ (the exit
test's behaviour check measures the same), and with several pilots, each pilot's score and how
often the pilot itself plays.

A run writes ``<runs>/ppo/<name>/``: ``last.pt`` (with the optimiser and the leagues, to resume),
``pool/iter_NNNNN.pt`` every ``--snapshot-every`` iterations (playable by the scorecard),
``best.pt``, ``metrics.jsonl`` (one line an iteration) and ``evals.jsonl`` (one per scorecard);
with ``--tensorboard``, the same numbers in ``tensorboard/`` for ``tensorboard --logdir <runs>/ppo``.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .. import paths
from ..decks import EXTRA_DECKS, PIGGIES_EQ, is_held_out
from ..model.grouped import encode_groups, seat_groups
from ..model.policy import load_net
from ..model.spec import unpack_masks
from ..sim.env import make_vector
from .anchor import (
    GameWindow,
    HumanReplays,
    Limits,
    decisions_per_minute,
    exact_kl,
    limit_rewards,
)
from .hidden import HIDDEN_INTS, HiddenCorrection, corrected_value, hidden_ints
from .league import League, opponent_decks
from .longrun import keep_awake
from .recurrent import Seats, batch_memory, join, sequence_rows, split_state

NEG = -1e9
DEFAULT_INIT = "bc/generalist/best.pt"
EVAL_SEEDS = (1_000_000, 1_999_999)
"""Scorecards play seeds from 1,000,000 up; training battles start above this range."""
TOWERS = ("king", "left", "right")


# -- the network on observations --------------------------------------------------------------


LEAGUE, MIRROR, SELF_PLAY, EXPLOIT = 0, 1, 2, 3  # a game's opponent: see the module notes

def _type_logits(net, out, mask):
    type_mask = net.spec.type_mask(mask)
    type_mask[:, 0] |= ~type_mask.any(1)  # a closed row (a finished battle) may wait
    return out["type_logits"].float().masked_fill(~type_mask, NEG)


def _tile_logits(net, out, mask, rows, slot):
    logits = net.tile_logits(out, rows, slot).float()
    return logits.masked_fill(~net.spec.tile_mask(mask[rows], slot), NEG)


@torch.no_grad()
def sample(net, out, mask, generator=None):
    """Actions sampled from the network's output under ``mask``, with their log-probabilities."""
    spec = net.spec
    type_logits = _type_logits(net, out, mask)
    kind = torch.multinomial(torch.softmax(type_logits, -1), 1, generator=generator).squeeze(1)
    logp = torch.log_softmax(type_logits, -1).gather(1, kind[:, None]).squeeze(1)
    tile = torch.zeros_like(kind)
    rows = torch.nonzero((kind >= 1) & (kind <= spec.hand_slots)).squeeze(1)
    if rows.numel():
        tl = _tile_logits(net, out, mask, rows, kind[rows] - 1)
        t = torch.multinomial(torch.softmax(tl, -1), 1, generator=generator).squeeze(1)
        tile[rows] = t
        logp[rows] += torch.log_softmax(tl, -1).gather(1, t[:, None]).squeeze(1)
    return spec.encode(kind, tile), logp


def evaluate_actions(net, out, mask, actions, parts: bool = False):
    """Log-probabilities of ``actions`` and the policy's entropy (the type's, plus the tile's
    where a card is played). With ``parts``, also the log-probabilities over each decision's types
    ``(B, T)``, the rows that play a card, and over that card's tiles on them ``(P, tiles)``."""
    spec = net.spec
    kind, tile = spec.decode(actions)
    type_logp = torch.log_softmax(_type_logits(net, out, mask), -1)
    logp = type_logp.gather(1, kind[:, None]).squeeze(1)
    entropy = -(type_logp.exp() * type_logp).sum(1)
    rows = torch.nonzero((kind >= 1) & (kind <= spec.hand_slots)).squeeze(1)
    tile_logp = type_logp.new_zeros((0, spec.tiles))
    if rows.numel():
        tile_logp = torch.log_softmax(_tile_logits(net, out, mask, rows, kind[rows] - 1), -1)
        logp = logp.index_add(0, rows, tile_logp.gather(1, tile[rows, None]).squeeze(1))
        entropy = entropy.index_add(0, rows, -(tile_logp.exp() * tile_logp).sum(1))
    if parts:
        return logp, entropy, (type_logp, rows, tile_logp)
    return logp, entropy


def critic(net, out, trunk_grad: float) -> torch.Tensor:
    """The value head's estimate, -1 to 1, the same number as ``out["value"]``. Its gradient
    reaches the shared trunk scaled by ``trunk_grad``, so the critic, wrong at first, cannot pull
    the policy's features far from imitation's."""
    match = out["match"]
    match = match.detach() + trunk_grad * (match - match.detach())
    return torch.tanh(net.value_head(match).squeeze(-1).float())


def _rows(out: dict, rows: slice) -> dict:
    """A network output cut to some of its rows."""
    return {key: val[rows] if torch.is_tensor(val) else val for key, val in out.items()}


# -- returns --------------------------------------------------------------------------------


def tower_potential(header: np.ndarray, spec, scale: float) -> np.ndarray:
    """``scale`` times the seat's share of its towers' hit points left less the enemy's."""
    def share(side):
        hp = sum(header[:, spec.header[f"{side}_{t}_hp"][0]].astype(np.float64) for t in TOWERS)
        top = sum(header[:, spec.header[f"{side}_{t}_max_hp"][0]].astype(np.float64)
                  for t in TOWERS)
        return np.where(top > 0, hp / np.maximum(top, 1), 0.0)

    return (scale * (share("own") - share("enemy"))).astype(np.float32)


def gae(rewards, values, dones, live, last_values, gamma: float, lam: float):
    """Generalised advantage estimates and returns over ``(T, N)`` arrays. A row not ``live``
    (the step that restarts a finished battle) has no advantage and cuts nothing: the row before
    it always ends its episode."""
    steps = len(rewards)
    adv = np.zeros_like(rewards)
    last = np.zeros(rewards.shape[1], np.float32)
    next_value = last_values.astype(np.float32)
    for t in range(steps - 1, -1, -1):
        go_on = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * go_on - values[t]
        last = np.where(live[t], delta + gamma * lam * go_on * last, 0.0)
        adv[t] = last
        next_value = np.where(live[t], values[t], next_value)
    return adv, adv + values


# -- the run ----------------------------------------------------------------------------------


class Pilots:
    """Frozen networks by checkpoint path, the most recent ``keep`` kept on the GPU."""

    def __init__(self, device, keep: int):
        self.device, self.keep, self.nets = device, keep, {}

    def get(self, path: str):
        if path not in self.nets:
            if len(self.nets) >= self.keep:
                self.nets.pop(next(iter(self.nets)))
            net, _ = load_net(path, self.device)
            self.nets[path] = net.eval()
        return self.nets[path]


def parse_pilot(spec: str) -> tuple[str, float]:
    """``PATH[:WEIGHT]`` as (path, weight). The weight is read after the last colon only when it
    is a number, so a Windows path with its drive letter (``D:\\runs\\best.pt``) keeps it."""
    head, sep, tail = spec.rpartition(":")
    if sep and len(head) > 1:
        try:
            weight = float(tail)
        except ValueError:
            pass
        else:
            if not weight > 0:
                raise ValueError(f"a pilot's weight must be above 0: {spec}")
            return head, weight
    return spec, 1.0


def pilot_name(path: str, taken: set[str]) -> str:
    """A short name for a pilot in the logs: its run's folder (``ppo5``), made unique."""
    name = Path(path).parent.name or Path(path).stem
    base, k = name, 2
    while name in taken:
        name, k = f"{base}-{k}", k + 1
    return name


def pfsp_weight(score: float, games: int) -> float:
    """How often self-play draws a past snapshot: most when the learner loses to it, a lot when
    they are level, a little when it wins easily, never nothing. ``score`` is the learner's total
    score against it over ``games`` (a draw counting half); 0.5 before any game. The shape is
    FirstLight_CR's (prioritised fictitious self-play)."""
    p = score / games if games else 0.5
    return 0.05 + 0.7 * p * (1 - p) + 0.3 * (1 - p) ** 2


def draw_without_replacement(rng: np.random.Generator, weights: np.ndarray, k: int) -> np.ndarray:
    """``k`` indices drawn by ``weights`` without replacement (all of them when there are fewer)."""
    k = min(k, len(weights))
    return rng.choice(len(weights), k, replace=False, p=weights / weights.sum())


def parse_extra_decks(specs: list[str]) -> list[tuple[str, float]]:
    """``--extra-deck``'s ``NAME[:SHARE]`` as ``[(name, share of the league's games)]``: each a
    deck of EXTRA_DECKS, none held out, the shares adding up to at most 1."""
    out = []
    for spec_text in specs:
        name, _, share = spec_text.partition(":")
        if name not in EXTRA_DECKS:
            raise SystemExit(f"--extra-deck: no deck {name!r} in clashai.decks.EXTRA_DECKS "
                             f"({', '.join(EXTRA_DECKS)})")
        if is_held_out(EXTRA_DECKS[name]):
            raise SystemExit(f"--extra-deck: {name} is a held-out deck; training on it would "
                             "spoil the exit test")
        w = float(share) if share else 0.2
        if not 0 < w <= 1:
            raise SystemExit(f"--extra-deck: {name}'s share {w} is not in (0, 1]")
        if any(name == n for n, _ in out):
            raise SystemExit(f"--extra-deck names {name} twice")
        out.append((name, w))
    if sum(w for _, w in out) > 1:
        raise SystemExit("--extra-deck: the shares add up to more than 1")
    return out


TB_SECTIONS = {
    "score": ("score", "score_by_frequency", "games", "mirror_score", "mirror_games",
              "self_play_score", "self_play_games", "self_play_piggies_games", "game_seconds"),
    "behaviour": ("plays_per_minute", "piggies_plays_per_minute", "piggies_abilities_per_minute"),
    "critic": ("explained_variance", "result_sign_acc", "result_mse", "value_loss",
               "explained_variance_plain", "explained_variance_hidden", "value_loss_hidden"),
    "policy": ("kl_ref", "kl_coef", "approx_kl", "clip_frac", "entropy", "policy_loss",
               "kl_type", "kl_tile", "kl_type_plays", "kl_type_waits", "kl_coef_type",
               "kl_coef_tile"),
    "human": ("bc_type_nll", "bc_tile_nll", "limit_games"),
    "speed": ("rollout_s", "update_s", "minutes", "decisions"),
}
"""TensorBoard's sections for the metrics of an iteration; any other number goes under "other"."""


def tensorboard_scalars(row: dict) -> dict[str, float]:
    """An iteration's metrics as TensorBoard tags (``section/name``): each pilot's under
    ``pilot/<name>/``, and only numbers."""
    section = {key: sec for sec, keys in TB_SECTIONS.items() for key in keys}
    out = {}
    for key, val in row.items():
        if key in ("by_pilot", "limits", "extra"):
            prefix = {"by_pilot": "pilot", "limits": "limits", "extra": "extra"}[key]
            for name, x in val.items():
                out.update({f"{prefix}/{name.replace(':', '_')}/{k}": float(v)
                            for k, v in x.items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)})
        elif isinstance(val, (int, float)) and not isinstance(val, bool) and key != "iteration":
            out[f"{section.get(key, 'other')}/{key}"] = float(val)
    return out


def adapt_kl(coef: float, kl: float, target: float, low: float = 1e-3, high: float = 10.0) -> float:
    """The KL weight for the next iteration: raised by half when the drift ``kl`` is past 1.5
    times ``target``, lowered by a third when it is under half of it. A target of 0 keeps it."""
    if target <= 0:
        return coef
    if kl > 1.5 * target:
        coef *= 1.5
    elif kl < 0.5 * target:
        coef /= 1.5
    return float(min(max(coef, low), high))


def game_outcomes(dones: np.ndarray, results: np.ndarray) -> np.ndarray:
    """Each row's game result, read back from the step its game ended (``results`` holds the
    result on ``dones`` rows); NaN for a game still going at the end of the rollout."""
    out = np.full(dones.shape, np.nan, np.float32)
    carry = np.full(dones.shape[1], np.nan, np.float32)
    for t in range(len(dones) - 1, -1, -1):
        carry = np.where(dones[t] > 0, results[t], carry)
        out[t] = carry
    return out


class Evaluator:
    """A short scorecard: Piggies EQ, piloted by a checkpoint, against every reference deck
    piloted by each league pilot, on fixed seeds, 2 games each (both seats). The score is the
    pilots' scores weighted as the league draws them; with one pilot, the plain mean over decks.

    ``pilots`` is ``[(path, weight, name)]``. With ``exploit``, the sides swap: the checkpoint
    pilots each reference deck against the one pilot (the exploited target) playing Piggies EQ,
    and the score is the checkpoint's."""

    def __init__(self, pilots: list[tuple[str, float, str]], seeds: int, threads: int | None,
                 exploit: bool = False, extra: tuple[str, ...] = ()):
        from ..model.policy import NetPolicy

        self.opponents = [(NetPolicy(path, name=name), weight, name)
                          for path, weight, name in pilots]
        self.seeds = list(range(EVAL_SEEDS[0], EVAL_SEEDS[0] + seeds))
        self.threads = threads
        self.exploit = exploit
        self.extra = extra  # EXTRA_DECKS names, scored on their own beside the reference decks

    def __call__(self, checkpoint: str) -> dict:
        from ..decks import REFERENCE_DECKS
        from ..eval.arena import Side, play_matches
        from ..model.policy import NetPolicy

        policy = NetPolicy(checkpoint, name="learner")
        # Every deck against every pilot side by side in one vector.
        matches = [(Side(policy, d), Side(opponent, PIGGIES_EQ)) if self.exploit
                   else (Side(policy, PIGGIES_EQ), Side(opponent, d))
                   for opponent, _, _ in self.opponents for d in REFERENCE_DECKS.values()]
        n_ref = len(matches)
        matches += [(Side(policy, PIGGIES_EQ), Side(opponent, EXTRA_DECKS[name]))
                    for opponent, _, _ in self.opponents for name in self.extra]
        played = play_matches(matches, self.seeds, threads=self.threads)
        extra_played, played = played[n_ref:], played[:n_ref]
        total = sum(weight for _, weight, _ in self.opponents)
        by_pilot, by_deck = {}, dict.fromkeys(REFERENCE_DECKS, 0.0)
        for j, (_, weight, name) in enumerate(self.opponents):
            games = played[j * len(REFERENCE_DECKS):(j + 1) * len(REFERENCE_DECKS)]
            scores = {deck: float(np.mean([g.score for g in gs]))
                      for deck, gs in zip(REFERENCE_DECKS, games, strict=True)}
            by_pilot[name] = float(np.mean(list(scores.values())))
            for deck, x in scores.items():
                by_deck[deck] += weight / total * x
        del policy
        torch.cuda.empty_cache()
        score = sum(weight / total * by_pilot[name] for _, weight, name in self.opponents)
        extra = {}
        for k, name in enumerate(self.extra):  # weighted by pilot, as the score is
            extra[name] = float(sum(
                weight / total * np.mean([g.score for g in extra_played[j * len(self.extra) + k]])
                for j, (_, weight, _) in enumerate(self.opponents)))
        return {"score": float(score), "by_deck": by_deck, "by_pilot": by_pilot,
                "games": n_ref * 2 * len(self.seeds), **({"extra": extra} if extra else {})}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="PPO for Piggies EQ against a league")
    p.add_argument("--name", required=True)
    p.add_argument("--init", help=f"checkpoint to start from (default <runs>/{DEFAULT_INIT})")
    p.add_argument("--critic-init",
                   help="checkpoint the critic starts from (default: --init's), such as one whose "
                        "value head was fitted with bc --value-only")
    p.add_argument("--reference", help="the frozen pilot and KL anchor (default: --init's)")
    p.add_argument("--pilots", nargs="+", metavar="PATH[:WEIGHT]",
                   help="the networks that pilot the league's decks, each drawn by its weight "
                        "(default: the reference alone); each keeps its own record of the decks "
                        "the learner loses to")
    p.add_argument("--extra-deck", nargs="+", metavar="NAME[:SHARE]", default=[],
                   help="decks of clashai.decks.EXTRA_DECKS to train against on purpose, each in "
                        "its share of the league's games (default 0.2), piloted as the league's "
                        "decks are; scored on their own")
    p.add_argument("--snapshot-history", choices=("recent", "pfsp"), default="recent",
                   help="the snapshots mirror and self-play games draw on: the last --pool, "
                        "evenly (recent), or --pool drawn from the start and every snapshot, "
                        "most often those the learner does worst against (pfsp), redrawn as "
                        "each snapshot is added")
    p.add_argument("--kl-exact", action="store_true",
                   help="hold the exact divergence to the reference, in two parts with targets of "
                        "their own: the decision's type (wait, which card, an ability) and the "
                        "tile of a card played, in place of --kl-target's single sampled number")
    p.add_argument("--kl-target-type", type=float, default=0.01,
                   help="with --kl-exact: the type part's target, per decision")
    p.add_argument("--kl-target-tile", type=float, default=0.05,
                   help="with --kl-exact: the tile part's target, per card played")
    p.add_argument("--behaviour-limits", metavar="EXIT_JSON",
                   help="hold the learner's Piggies EQ behaviour inside the human bands: the exit "
                        "test's JSON report whose candidate is --init gives the starting model's "
                        "exit-test levels (see clashai.train.anchor.Limits)")
    p.add_argument("--bc-coef", type=float, default=0.0,
                   help="weight of an imitation loss on human battles in the policy update "
                        "(every --bc-every minibatches; 0: none)")
    p.add_argument("--bc-every", type=int, default=4)
    p.add_argument("--bc-dataset", default="dataset/all-screen-team0-v0-t0-prefix",
                   help="the labelled human battles for --bc-coef, under <data>")
    p.add_argument("--critic-hidden", action="store_true",
                   help="a correction to the critic from the opponent's hand, next card and "
                        "elixir (training only); used after the warm-up if it explains the "
                        "returns at least as well as the plain critic")
    p.add_argument("--exploit", metavar="TARGET",
                   help="exploit mode: the learner pilots the replays' decks against TARGET "
                        "(frozen) playing Piggies EQ, every game; give --init TARGET and "
                        "--kl-coef 0 --kl-target 0. Its scorecard is its win rate against TARGET")
    p.add_argument("--resume", action="store_true", help="carry on from the run's last.pt")
    p.add_argument("--tensorboard", action="store_true",
                   help="also write every iteration's metrics and every scorecard to "
                        "<run>/tensorboard, for `tensorboard --logdir <runs>/ppo`")
    p.add_argument("--iters", type=int, default=100000)
    p.add_argument("--hours", type=float, default=0, help="stop after this long (0: never)")
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--steps", type=int, default=128, help="decisions per battle an iteration")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--minibatch", type=int, default=1024)
    p.add_argument("--seq", type=int, default=0,
                   help="decisions per training sequence (0: 16 when the learner or the critic is "
                        "recurrent, single decisions otherwise)")
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--critic-lr", type=float, default=3e-5)
    p.add_argument("--gamma", type=float, default=0.998)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.001)
    p.add_argument("--kl-coef", type=float, default=0.1, help="the KL weight's starting value")
    p.add_argument("--kl-target", type=float, default=0.01,
                   help="the drift from the reference the KL weight is adjusted to hold (0: fixed)")
    p.add_argument("--kl-min", type=float, default=0.02,
                   help="the KL weight's floor: the learner starts equal to the reference, so its "
                        "drift reads 0 at first, and an unbounded weight would fall far meanwhile")
    p.add_argument("--shaping", type=float, default=0.5)
    p.add_argument("--critic-warmup", type=int, default=30,
                   help="iterations at the start that train the critic alone, the policy frozen")
    p.add_argument("--mirror-share", type=float, default=0.1)
    p.add_argument("--self-play-share", type=float, default=0.0,
                   help="share of games against the learner's own snapshots across decks")
    p.add_argument("--self-play-focus", type=float, default=0.3,
                   help="share of the self-play games in which the learner plays Piggies EQ (the "
                        "rest, a deck drawn as often as Piggies EQ meets it in the replays)")
    p.add_argument("--patience", type=int, default=0,
                   help="stop after this many in-run scorecards without a new best (0: never)")
    p.add_argument("--min-gain", type=float, default=0.01,
                   help="how far a scorecard must beat the best to count as one for --patience")
    p.add_argument("--hard-share", type=float, default=0.5,
                   help="share of games drawn toward lost matchups (the rest by replay frequency)")
    p.add_argument("--snapshot-every", type=int, default=20)
    p.add_argument("--eval-seeds", type=int, default=20,
                   help="seeds per reference deck for the in-run scorecard (0: none)")
    p.add_argument("--eval-every", type=int, default=40,
                   help="iterations between in-run scorecards, a multiple of --snapshot-every "
                        "(each takes about 8-10 minutes at 20 seeds)")
    p.add_argument("--pool", type=int, default=5, help="recent snapshots the mirror games draw on")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compile", action="store_true",
                   help="compile the trunk of the learner, the critic and the reference with "
                        "torch.compile (needs Triton; the first iteration then takes minutes)")
    p.add_argument("--device", default="cuda", help="cpu for a small trial without the GPU")
    args = p.parse_args(argv)
    if args.mirror_share + args.self_play_share > 1:
        raise SystemExit("--mirror-share and --self-play-share add up to more than 1")
    if args.patience and not args.eval_seeds:
        raise SystemExit("--patience needs the in-run scorecard (--eval-seeds)")
    if args.eval_seeds and args.eval_every % args.snapshot_every:
        raise SystemExit("--eval-every must be a multiple of --snapshot-every: it scores snapshots")
    if args.exploit:
        if args.mirror_share or args.self_play_share or args.pilots:
            raise SystemExit("--exploit plays every game against its target: no --mirror-share, "
                             "--self-play-share or --pilots")
        if args.kl_coef or args.kl_target or args.kl_exact or args.behaviour_limits \
                or args.bc_coef:
            raise SystemExit("--exploit trains without any human limit: give --kl-coef 0 "
                             "--kl-target 0, and no --kl-exact, --behaviour-limits or --bc-coef")
        args.reference = args.exploit
    args.extras = parse_extra_decks(args.extra_deck)
    if args.extras and args.exploit:
        raise SystemExit("--extra-deck trains the Piggies EQ seat against a deck: not with --exploit")

    keep_awake()  # a run of hours; Windows would otherwise sleep under it
    out_dir = paths.runs_dir() / "ppo" / args.name
    (out_dir / "pool").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    on_gpu = device.type == "cuda"
    if on_gpu:
        torch.cuda.set_per_process_memory_fraction(0.8)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    resume = torch.load(out_dir / "last.pt", map_location=device, weights_only=False) \
        if args.resume else None
    if resume and "critic" not in resume:
        raise SystemExit("this run was made before the separate critic; start a new --name")
    init = Path(args.init) if args.init else paths.runs_dir() / DEFAULT_INIT
    reference_path = str(args.reference or (resume["reference"] if resume else init))
    net, init_ckpt = load_net(init, device)
    metadata = init_ckpt.get("metadata")
    net.set_dropout(0.0)  # rollout and update must see the same policy
    critic_net, _ = load_net(Path(args.critic_init) if args.critic_init else init, device)
    critic_net.set_dropout(0.0)
    if resume:
        net.load_state_dict(resume["model"])
        critic_net.load_state_dict(resume["critic"])
    net.train()
    critic_net.train()
    spec, k = net.spec, net.config.max_entities
    # Snapshots, loaded as games need them. With --snapshot-history pfsp, games still going when
    # the candidates are redrawn keep their snapshot, so two draws' worth are kept.
    pilots = Pilots(device, (2 if args.snapshot_history == "pfsp" else 1) * args.pool + 1)
    reference, _ = load_net(reference_path, device)
    reference.eval()

    def same_file(a, b) -> bool:
        return Path(a).resolve() == Path(b).resolve()

    # The league's pilots, loaded once and kept: (path, weight, name). The reference keeps its own
    # path string, so its rows go through the one pass that also scores the learner's actions.
    league_pilots: list[tuple[str, float, str]] = []
    for spec_text in args.pilots or [reference_path]:
        path, w = parse_pilot(spec_text)
        if same_file(path, reference_path):
            path = reference_path
        if any(same_file(path, q) for q, _, _ in league_pilots):
            raise SystemExit(f"--pilots names {path} twice")
        league_pilots.append((path, w, pilot_name(path, {nm for _, _, nm in league_pilots})))
    league_nets = {path: reference if path == reference_path else load_net(path, device)[0].eval()
                   for path, _, _ in league_pilots}
    pilot_paths = [path for path, _, _ in league_pilots]
    pilot_weights = np.array([w for _, w, _ in league_pilots], np.float64)
    pilot_weights /= pilot_weights.sum()
    seq = args.seq or (16 if net.config.lstm or critic_net.config.lstm else 0)
    if seq and (args.steps % seq or args.minibatch % seq):
        raise SystemExit("--steps and --minibatch must be multiples of --seq")

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-5,
                            weight_decay=0.0)
    critic_opt = torch.optim.AdamW(critic_net.parameters(), lr=args.critic_lr,
                                   betas=(0.9, 0.999), eps=1e-5, weight_decay=0.0)
    decks, held = opponent_decks()
    # One league per pilot: the decks the learner loses to depend on who pilots them.
    leagues = {path: League(decks, uniform=1 - args.hard_share) for path in pilot_paths}
    league = leagues[pilot_paths[0]]  # the first pilot's, for the deck pool's frequencies
    # Each snapshot's record against the learner, for --snapshot-history pfsp: [score, games].
    snapshot_record: dict[str, list[float]] = {}
    start_iter = 0
    kl_coef = args.kl_coef
    best_eval = -1.0
    best_mark, stale = -1.0, 0  # for --patience: the best by --min-gain, and scorecards since
    elapsed = 0.0
    # --kl-exact: the two parts' weights.
    kl_coefs = {"type": args.kl_coef, "tile": args.kl_coef}
    # --behaviour-limits: the limits, and the learner's last Piggies EQ games measured.
    limits, window = Limits(), GameWindow()
    limit_exit = None
    if args.behaviour_limits:
        with open(args.behaviour_limits, encoding="utf-8") as f:
            report = json.load(f)
        limit_exit = {"human": report["human"], "start": report["candidate_behaviour"]}
    # --critic-hidden: the correction, and whether the run uses it (decided after the warm-up).
    correction = correction_opt = None
    hidden_state = {"use": False, "decided": False}
    if args.critic_hidden:
        correction = HiddenCorrection(spec.vocab, critic_net.config.d).to(device)
        correction_opt = torch.optim.AdamW(correction.parameters(), lr=args.critic_lr,
                                           betas=(0.9, 0.999), eps=1e-5, weight_decay=0.0)
    if resume:
        opt.load_state_dict(resume["optimizer"])
        critic_opt.load_state_dict(resume["critic_optimizer"])
        kl_coefs.update(resume.get("kl_coefs", {}))
        if resume.get("limits"):
            limits.load_state_dict(resume["limits"])
        window.load_state_dict(resume.get("window", []))
        if correction is not None and resume.get("correction"):
            correction.load_state_dict(resume["correction"])
            correction_opt.load_state_dict(resume["correction_optimizer"])
            hidden_state.update(resume["hidden_state"])
        saved = resume.get("leagues") or [[reference_path, resume["league"]]]  # older runs: one
        for path, state in saved:
            for p in pilot_paths:
                if same_file(p, path):
                    leagues[p].load_state_dict(state)
        snapshot_record = {path: list(rec) for path, rec in
                           resume.get("snapshot_record", {}).items()}
        start_iter = resume["iteration"] + 1
        kl_coef = resume["kl_coef"]
        best_eval = resume.get("best_eval", -1.0)
        best_mark, stale = resume.get("best_mark", best_eval), resume.get("stale", 0)
        elapsed = resume.get("elapsed_s", 0.0)
    pool = sorted(str(f) for f in (out_dir / "pool").glob("iter_*.pt"))
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=1))
    print(f"{len(decks)} opponent decks ({sum(d.met for d in decks):,} games in the replays; "
          f"{held} against held-out decks left out); reference {reference_path}", flush=True)
    if len(league_pilots) > 1 or args.pilots:
        print("league pilots: " + ", ".join(f"{name} {w:.0%} ({path})" for (path, _, name), w
                                             in zip(league_pilots, pilot_weights, strict=True)),
              flush=True)

    n, steps = args.envs, args.steps
    value_scale = 1.0 + args.shaping  # returns reach past +-1 when the towers and the result differ
    v = make_vector(n, args.threads)
    s = v.schema
    v.set_autoreset_seeds(EVAL_SEEDS[1] + 1, 2**31 - 1)
    slot_evo = s.slot_evolution
    piggies_slots = PIGGIES_EQ.slots(slot_evo)
    evaluator = Evaluator(league_pilots, args.eval_seeds, args.threads,
                          exploit=bool(args.exploit),
                          extra=tuple(name for name, _ in args.extras)) if args.eval_seeds else None
    # --extra-deck: decks past the league's, at index len(decks) + k, drawn in their share of the
    # league's games.
    n_rep = len(decks)
    extra_decks = [EXTRA_DECKS[name] for name, _ in args.extras]
    extra_p = np.array([w for _, w in args.extras])
    extra_total = float(extra_p.sum()) if len(extra_p) else 0.0

    # Each battle's current game: the learner's seat, its opponent and how it was drawn.
    seat = rng.integers(0, 2, n)
    deck = np.full(n, -1)          # the opponent's deck in the league, -1 for Piggies EQ
    own_deck = np.full(n, -1)      # the learner's deck in the league, -1 for Piggies EQ
    kind = np.zeros(n, np.int64)   # LEAGUE, MIRROR or SELF_PLAY
    pilot = [reference_path] * n
    weight = np.ones(n)            # replay frequency / draw probability, for the weighted score
    replay_freq = league.met / league.met.sum()

    # The snapshots mirror and self-play games draw on, with their draw weights.
    snapshot_choice: list = [[], None]

    def choose_snapshots():
        """With --snapshot-history pfsp, --pool candidates from the start and every snapshot,
        drawn by pfsp_weight; called at the start and each time a snapshot is added."""
        candidates = [str(init), *pool]
        if args.snapshot_history == "recent":
            snapshot_choice[:] = [pool[-args.pool:] or [str(init)], None]
            return
        w = np.array([pfsp_weight(*snapshot_record.get(c, (0.0, 0))) for c in candidates])
        picked = draw_without_replacement(rng, w, args.pool)
        snapshot_choice[:] = [[candidates[j] for j in picked], w[picked] / w[picked].sum()]

    def draw(i):
        """The next game of battle ``i``: (seat, opponent deck, pilot, weight, learner's deck,
        kind)."""
        u = rng.random()
        seat_i = int(rng.integers(0, 2))
        if args.exploit:  # the learner on a replay deck, the target on Piggies EQ
            mine = int(rng.choice(len(decks), p=replay_freq))
            return seat_i, -1, reference_path, 1.0, mine, EXPLOIT
        if u < args.mirror_share + args.self_play_share:
            snapshots, snap_p = snapshot_choice
            snap = snapshots[rng.integers(len(snapshots))] if snap_p is None else \
                snapshots[rng.choice(len(snapshots), p=snap_p)]
            if u < args.mirror_share:
                return seat_i, -1, snap, 0.0, -1, MIRROR
            mine = -1 if rng.random() < args.self_play_focus else \
                int(rng.choice(len(decks), p=replay_freq))
            return seat_i, int(rng.choice(len(decks), p=replay_freq)), snap, 0.0, mine, SELF_PLAY
        j = 0 if len(pilot_paths) == 1 else int(rng.choice(len(pilot_paths), p=pilot_weights))
        if extra_total and rng.random() < extra_total:  # weight 0: out of the frequency score
            k = int(rng.choice(len(extra_decks), p=extra_p / extra_total))
            return seat_i, n_rep + k, pilot_paths[j], 0.0, -1, LEAGUE
        probs = league_probs[j]
        d = int(rng.choice(len(decks), p=probs))
        return seat_i, d, pilot_paths[j], replay_freq[d] / probs[d], -1, LEAGUE

    def deck_of(d):
        if d >= n_rep:
            extra = extra_decks[d - n_rep]
            return list(extra.cards), extra.slots(slot_evo)
        return (list(PIGGIES_EQ.cards), piggies_slots) if d < 0 else \
            (list(decks[d].cards), list(decks[d].slots))

    def decks_for(i, seat_i, d, mine=-1):
        opp, me = deck_of(d), deck_of(mine)
        return (me, opp) if seat_i == 0 else (opp, me)

    league_probs = [leagues[path].probabilities() for path in pilot_paths]  # refreshed each iteration
    choose_snapshots()
    games = [draw(i) for i in range(n)]
    seat = np.array([g[0] for g in games])
    deck = np.array([g[1] for g in games])
    pilot = [g[2] for g in games]
    weight = np.array([g[3] for g in games])
    own_deck = np.array([g[4] for g in games])
    kind = np.array([g[5] for g in games])
    sides = [decks_for(i, seat[i], deck[i], own_deck[i]) for i in range(n)]
    v.reset(rng.integers(EVAL_SEEDS[1] + 1, 2**31 - 1, n).tolist(),
            [sd[0][0] for sd in sides], [sd[1][0] for sd in sides],
            [sd[0][1] for sd in sides], [sd[1][1] for sd in sides])
    pending: dict[int, tuple] = {}  # battle -> its next game, taking effect after the restart step
    restarting = np.zeros(n, bool)

    def pilot_index(path: str, kind_i: int) -> int:
        """Which league pilot plays a game: its index in --pilots, -1 for a snapshot's game."""
        return pilot_paths.index(path) if kind_i in (LEAGUE, EXPLOIT) else -1

    pid = np.array([pilot_index(pilot[i], kind[i]) for i in range(n)])

    hi, ei = spec.header_ints, spec.entity_ints
    width_ints = k * ei
    buf = {
        "header": np.zeros((steps, n, hi), np.int32),
        "entities": np.zeros((steps, n, width_ints), np.int32),
        "masks": np.zeros((steps, n, (spec.actions + 7) // 8), np.uint8),
        "actions": np.zeros((steps, n), np.int64),
        "logp": np.zeros((steps, n), np.float32),
        "ref_logp": np.zeros((steps, n), np.float32),
        "values": np.zeros((steps, n), np.float32),
        "rewards": np.zeros((steps, n), np.float32),
        "results": np.zeros((steps, n), np.float32),
        "phi": np.zeros((steps, n), np.float32),
        "dones": np.zeros((steps, n), np.float32),
        "live": np.zeros((steps, n), bool),
        # The learner's seat before each decision: whether its game starts there, and its history.
        "first": np.zeros((steps, n), bool),
        "prev_action": np.zeros((steps, n), np.int64),
        "prev_card": np.zeros((steps, n), np.int64),
        "since": np.zeros((steps, n), np.int64),
    }
    types = 1 + spec.hand_slots + (spec.actions - spec.first_ability)
    if args.kl_exact:
        # The reference's log-probabilities over each decision's type; its tiles' for the card the
        # learner played are kept per step, only on the rows that played one.
        buf["ref_type"] = np.zeros((steps, n, types), np.float32)
    ref_tiles: list = []  # per step: (rows, (P, tiles) float32)
    if args.critic_hidden:
        buf["hidden"] = np.zeros((steps, n, HIDDEN_INTS), np.int32)
        buf["values_plain"] = np.zeros((steps, n), np.float32)
    # --behaviour-limits: each battle's Piggies EQ game as the exit test measures it.
    tracker = None
    if args.behaviour_limits:
        from ..eval.behaviour import Behaviour
        from ..sim.env import DECISION_TICKS

        tracker = Behaviour(spec.header, v.vocabulary, spec.hand_slots, spec.tiles,
                            spec.first_ability, DECISION_TICKS, n)
        hand_cols = np.asarray(spec.header["hand_card"][:spec.hand_slots])
        elixir_col = spec.header["elixir"][0]
        limit_cards = sorted(PIGGIES_EQ.cards)
    human = HumanReplays(paths.data_root() / args.bc_dataset, 32, 16, args.seed + start_iter,
                         device) if args.bc_coef else None
    hidden_evs: list = []  # --critic-hidden: (plain, corrected) explained variance an iteration
    # Memory per battle: the learner's seat as the learner reads it and as the reference reads
    # it, and the opponent's seat as its pilot (the reference or a snapshot) reads it.
    seats_own = Seats(n, net.config.lstm, spec, device)
    seats_shadow = Seats(n, reference.config.lstm, spec, device)
    seats_opp = Seats(n, max(net.config.lstm, *(m.config.lstm for m in league_nets.values())),
                      spec, device)
    # The cores' states before each sequence's first decision, for the update; and the critic's
    # running state, carried from one rollout to the next.
    blocks = steps // seq if seq else 0
    own_state = [np.zeros((blocks, n, max(1, net.config.lstm)), np.float32) for _ in range(2)]
    crit_state = [np.zeros((blocks, n, max(1, critic_net.config.lstm)), np.float32)
                  for _ in range(2)]
    crit = [torch.zeros(n, max(1, critic_net.config.lstm), device=device) for _ in range(2)]
    log = open(out_dir / "metrics.jsonl", "a", encoding="utf-8")
    evals = open(out_dir / "evals.jsonl", "a", encoding="utf-8")
    tb = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        # A resumed run drops what it had logged past its last.pt, as metrics.jsonl keeps going.
        tb = SummaryWriter(str(out_dir / "tensorboard"), purge_step=start_iter or None)
    t_start = time.time() - elapsed  # --hours counts the whole run
    arange = np.arange(n)

    encoders: dict = {}

    def encoder(model):
        """The model's trunk, compiled with --compile for the learner, the critic and the
        reference (snapshots, a few games each, run uncompiled rather than each compiled anew)."""
        if not args.compile or not any(model is m for m in (net, critic_net, reference)):
            return model.encode
        if id(model) not in encoders:
            # One compiled version per model, unit-count width and train or eval mode (dropout):
            # about 15, past dynamo's default limit of 8 a function, beyond which it silently
            # runs the rest uncompiled.
            torch._dynamo.config.recompile_limit = max(64, torch._dynamo.config.recompile_limit)
            # Only the batch is variable (marked in encode_groups); each width is compiled apart.
            # Left on, dynamo makes the width variable too after its second one, and the kernels
            # it builds then mishandle widths (PyTorch 2.10: a stride assertion, then a crash).
            torch._dynamo.config.automatic_dynamic_shapes = False
            encoders[id(model)] = torch.compile(model.encode)
        return encoders[id(model)]

    def run(model, header, groups, inverse, memory=None):
        """The network's output on observations split by seat_groups (see clashai.model.grouped:
        the same output as on the batch padded to its fullest row, for less work)."""
        encode = encoder(model)
        compiled = None if encode == model.encode else encode
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=on_gpu):
            return model.heads(encode_groups(model, header, groups, inverse, compiled), memory)

    def release_gpu_cache():
        """Hand the GPU memory PyTorch keeps cached back between the rollout and the update.
        Windows counts a process's GPU memory against its commit limit (RAM + page file), so a
        cache holding each phase's peak at once can starve the engine of memory: it then stalls
        on page faults (measured: the engine's share of an iteration from 3 s to 25-50 s)."""
        if on_gpu:
            torch.cuda.empty_cache()

    def forward(model, obs, memory=None):
        """The network's output on observations, and the header it saw."""
        header, groups, inverse = seat_groups(obs, spec, k, device)
        return run(model, header, groups, inverse, memory), header

    def critic_out(o: dict, hidden: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
        """The plain value of the critic's output, and with --critic-hidden the corrected one."""
        plain = (o["value"].float() * value_scale).cpu().numpy()
        if correction is None or hidden is None:
            return plain, None
        h = torch.from_numpy(hidden).to(device)
        return plain, (corrected_value(critic_net, o, correction, h) * value_scale).cpu().numpy()

    @torch.no_grad()
    def values_of(obs: np.ndarray, hidden: np.ndarray | None = None):
        """The critic's values of ``(B, seat_ints)`` observations, in batches: the plain values,
        and the corrected ones (None without --critic-hidden)."""
        out = np.zeros(len(obs), np.float32)
        out_h = np.zeros(len(obs), np.float32) if correction is not None else None
        for a in range(0, len(obs), 4096):
            o, _ = forward(critic_net, obs[a:a + 4096])
            p, h = critic_out(o, None if hidden is None else hidden[a:a + 4096])
            out[a:a + 4096] = p
            if out_h is not None:
                out_h[a:a + 4096] = h
        return out, out_h

    @torch.no_grad()
    def values_in_order(obs_flat: np.ndarray, flat: dict):
        """A recurrent critic's values of a rollout, ``(steps, n)``: sequence by sequence in
        order, its state carried on from the rollout before and kept at each sequence's start
        for the update. The plain values, and the corrected ones (None without --critic-hidden)."""
        out = np.zeros(steps * n, np.float32)
        out_h = np.zeros(steps * n, np.float32) if correction is not None else None
        per = max(1, 4096 // seq)
        for j in range(blocks):
            crit_state[0][j], crit_state[1][j] = crit[0].cpu().numpy(), crit[1].cpu().numpy()
            for a in range(0, n, per):
                lanes = np.arange(a, min(a + per, n))
                rows = sequence_rows(j * n + lanes, seq, n)
                memory = batch_memory(flat, rows, len(lanes),
                                      (crit[0][a:a + per], crit[1][a:a + per]), device)
                o, _ = forward(critic_net, obs_flat[rows], memory)
                p, h = critic_out(o, flat["hidden"][rows] if out_h is not None else None)
                out[rows] = p
                if out_h is not None:
                    out_h[rows] = h
                crit[0][a:a + per] = o["state"][0][0].float()
                crit[1][a:a + per] = o["state"][1][0].float()
        return out.reshape(steps, n), None if out_h is None else out_h.reshape(steps, n)

    @torch.no_grad()
    def values_next(obs: np.ndarray, hidden: np.ndarray | None = None):
        """The critic's values of the decisions the rollout stopped before (its state is not
        moved on: the next rollout values them again as its first rows): plain, and corrected."""
        if not critic_net.config.lstm:
            return values_of(obs, hidden)
        memory = {"lanes": n, "first": seats_own.fresh.clone(),
                  "state": (crit[0][None], crit[1][None]), **seats_own.hist}
        o, _ = forward(critic_net, obs, memory)
        return critic_out(o, hidden)

    def run_eval(label: str, checkpoint: str, it: int) -> float:
        t = time.time()
        r = evaluator(checkpoint)
        evals.write(json.dumps({"iteration": it, "checkpoint": label, **r}) + "\n")
        evals.flush()
        if tb:  # at the snapshot's iteration count: 0 for the start
            tb.add_scalar("scorecard/score", r["score"], it + 1)
            for name, x in r["by_pilot"].items():
                tb.add_scalar(f"scorecard/vs_{name}", x, it + 1)
            for deck, x in r["by_deck"].items():
                tb.add_scalar(f"scorecard_deck/{deck}", x, it + 1)
            for deck, x in r.get("extra", {}).items():
                tb.add_scalar(f"scorecard_extra/{deck}", x, it + 1)
            tb.flush()
        worst = sorted(r["by_deck"].items(), key=lambda kv: kv[1])[:3]
        each = "" if len(r["by_pilot"]) < 2 else " (" + ", ".join(
            f"vs {name} {x:.3f}" for name, x in r["by_pilot"].items()) + ")"
        print(f"  scorecard {label}: {r['score']:.3f}{each} over {r['games']} games "
              f"(weakest: {', '.join(f'{d} {x:.0%}' for d, x in worst)})"
              + ("; extra decks, not in the score: " + ", ".join(
                  f"{d} {x:.0%}" for d, x in r["extra"].items()) if r.get("extra") else "")
              + f" [{time.time() - t:.0f} s]", flush=True)
        return r["score"]

    try:
        if evaluator and start_iter == 0:
            # The start is the best until a snapshot beats it, and --patience counts from it: a
            # run whose first snapshots dip below where it began must not crown the dip (ppo7's
            # iteration 80 became best.pt at 0.647, below a start of 0.698).
            best_eval = best_mark = run_eval("start", str(init), -1)
            shutil.copyfile(init, out_dir / "best.pt")
            print("  best so far: the start -> best.pt", flush=True)
        for it in range(start_iter, args.iters):
            t0 = time.time()
            warm = it < args.critic_warmup
            league_probs[:] = [leagues[path].probabilities() for path in pilot_paths]
            net.eval()
            finished = []  # (score, deck, weight, ticks, pilot) of the league games
            extra_scores = [[] for _ in extra_decks]  # --extra-deck's games: each deck's scores
            mirror_scores = []
            self_play = []  # (score, the learner played Piggies EQ) of the self-play games
            plays = 0
            # The learner's decisions, plays and abilities with Piggies EQ, and each league
            # pilot's decisions and plays: a pilot that stops playing makes wins cheap.
            piggies = np.zeros(3, np.int64)
            pilot_acts = np.zeros((len(pilot_paths), 2), np.int64)
            ref_tiles.clear()
            for t in range(steps):
                obs_all = v.observations
                masks_all = v.masks
                own = obs_all[arange, seat]
                own_mask = masks_all[arange, seat].astype(bool)
                opp = obs_all[arange, 1 - seat]
                opp_mask = masks_all[arange, 1 - seat].astype(bool)
                with torch.no_grad():
                    buf["first"][t] = seats_own.fresh.cpu().numpy()
                    for name, val in seats_own.hist.items():
                        buf[name][t] = val.cpu().numpy()
                    if seq and t % seq == 0:
                        own_state[0][t // seq] = seats_own.h.cpu().numpy()
                        own_state[1][t // seq] = seats_own.c.cpu().numpy()
                    out, own_header = forward(net, own, seats_own.memory(net))
                    m = torch.from_numpy(own_mask).to(device)
                    actions, logp = sample(net, out, m, gen)
                    seats_own.update(out["state"], own_header, actions)
                    # The reference pilots its opponents and scores the learner's actions in one
                    # forward pass.
                    ref_rows = np.flatnonzero([pl == reference_path for pl in pilot])
                    both = np.concatenate([opp[ref_rows], own])
                    both_mask = torch.from_numpy(np.concatenate([opp_mask[ref_rows], own_mask])
                                                 ).to(device)
                    rout, both_header = forward(
                        reference, both, join(seats_opp.memory(reference, ref_rows),
                                              seats_shadow.memory(reference)))
                    r = len(ref_rows)
                    opp_state, shadow_state = split_state(rout["state"], r)
                    opp_actions = np.zeros(n, np.int64)
                    if r:
                        a, _ = sample(reference, _rows(rout, slice(0, r)), both_mask[:r], gen)
                        opp_actions[ref_rows] = a.cpu().numpy()
                        seats_opp.update(opp_state, both_header[:r], a, ref_rows)
                    ref_logp, _, (ref_type, ref_play, ref_tile) = evaluate_actions(
                        reference, _rows(rout, slice(r, None)), both_mask[r:], actions,
                        parts=True)
                    if args.kl_exact:  # closed choices kept finite (-1e4)
                        buf["ref_type"][t] = ref_type.clamp(min=-1e4).cpu().numpy()
                        ref_tiles.append((ref_play.cpu().numpy(),
                                          ref_tile.clamp(min=-1e4).float().cpu().numpy()))
                    # The reference follows the learner's seat through the learner's actions.
                    seats_shadow.update(shadow_state, both_header[r:], actions)
                    for path in sorted({pl for pl in pilot if pl != reference_path}):
                        rows = np.flatnonzero([pl == path for pl in pilot])
                        snap = league_nets.get(path) or pilots.get(path)
                        sout, snap_header = forward(snap, opp[rows], seats_opp.memory(snap, rows))
                        a, _ = sample(snap, sout, torch.from_numpy(opp_mask[rows]).to(device),
                                      gen)
                        opp_actions[rows] = a.cpu().numpy()
                        seats_opp.update(sout["state"], snap_header, a, rows)
                acts = actions.cpu().numpy()
                buf["header"][t] = own[:, :hi]
                buf["entities"][t] = own[:, hi:hi + width_ints]
                buf["masks"][t] = np.packbits(own_mask, axis=1)
                buf["actions"][t] = acts
                buf["logp"][t] = logp.cpu().numpy()
                buf["ref_logp"][t] = ref_logp.float().cpu().numpy()
                buf["live"][t] = ~restarting
                if args.critic_hidden:
                    buf["hidden"][t] = hidden_ints(opp[:, :hi], spec)
                phi_now = tower_potential(own[:, :hi], spec, args.shaping)
                buf["phi"][t] = phi_now
                both_actions = np.zeros((n, 2), np.int32)
                both_actions[arange, seat] = acts
                both_actions[arange, 1 - seat] = opp_actions
                plays += int(((acts > 0) & ~restarting).sum())
                mine = (own_deck < 0) & ~restarting
                piggies += (int(mine.sum()),
                            int((mine & (acts > 0) & (acts < spec.first_ability)).sum()),
                            int((mine & (acts >= spec.first_ability)).sum()))
                limit_r = np.zeros(n, np.float32)
                if tracker is not None:
                    rows_p = np.flatnonzero(mine)
                    if len(rows_p):
                        played = tracker.first[rows_p] != np.iinfo(np.int64).max
                        limit_r[rows_p] = limit_rewards(
                            limits, own[rows_p, :hi], acts[rows_p], played, hand_cols,
                            elixir_col, v.vocabulary, spec.tiles, spec.first_ability)
                        tracker.add(rows_p, own[rows_p, :hi], acts[rows_p])
                for j in range(len(pilot_paths)):
                    theirs = (pid == j) & ~restarting
                    pilot_acts[j] += (int(theirs.sum()), int((theirs & (opp_actions > 0)
                                                              & (opp_actions < spec.first_ability)
                                                              ).sum()))
                v.actions[:] = both_actions
                v.step()

                dones = v.dones.astype(bool) & ~restarting
                reward = v.rewards[arange, seat].astype(np.float32)
                phi_next = np.where(dones, 0.0, tower_potential(
                    v.observations[arange, seat][:, :hi], spec, args.shaping))
                faulted = v.infos[:, s.info["fault"]] != 0
                shaped = reward + args.gamma * phi_next - phi_now + limit_r
                buf["rewards"][t] = np.where(restarting | (dones & faulted), 0.0, shaped)
                buf["results"][t] = np.where(dones & ~faulted, reward, 0.0)
                buf["dones"][t] = dones
                # Battles restarted by this step start the game drawn for them.
                for i in np.flatnonzero(restarting):
                    seat[i], deck[i], pilot[i], weight[i], own_deck[i], kind[i] = pending.pop(i)
                    pid[i] = pilot_index(pilot[i], kind[i])
                for seats in (seats_own, seats_shadow, seats_opp):  # their next row starts a game
                    seats.restart(np.flatnonzero(restarting))
                restarting[:] = False
                for i in np.flatnonzero(dones):
                    winner = int(v.infos[i, s.info["winner"]])
                    if tracker is not None:  # the learner's Piggies EQ game, as the exit test reads it
                        if own_deck[i] < 0 and not faulted[i]:
                            window.add(tracker.game(i))
                        tracker.clear(i)
                    if not faulted[i]:
                        score = 1.0 if winner == seat[i] else 0.0 if winner == 1 - seat[i] \
                            else 0.5 if winner == s.winner_draw else None
                        if score is not None:
                            if kind[i] == LEAGUE and deck[i] >= n_rep:
                                extra_scores[int(deck[i]) - n_rep].append(score)
                            elif kind[i] in (LEAGUE, EXPLOIT):
                                if kind[i] == LEAGUE:
                                    leagues[pilot[i]].record(int(deck[i]), score)
                                finished.append((score, int(deck[i]), weight[i],
                                                 int(v.infos[i, s.info["tick"]]), int(pid[i])))
                            else:
                                record = snapshot_record.setdefault(pilot[i], [0.0, 0])
                                record[0] += score
                                record[1] += 1
                                if kind[i] == MIRROR:
                                    mirror_scores.append(score)
                                else:
                                    self_play.append((score, bool(own_deck[i] < 0)))
                    nxt = draw(i)
                    (d0, s0), (d1, s1) = decks_for(i, nxt[0], nxt[1], nxt[4])
                    v.set_decks(i, d0, d1, s0, s1)
                    pending[i] = nxt
                    restarting[i] = True
            rollout_s = time.time() - t0
            release_gpu_cache()

            # The critic values every row in one pass, and the battles as the rollout leaves them.
            flat = {key: val.reshape(steps * n, *val.shape[2:]) for key, val in buf.items()}
            obs_flat = np.concatenate([flat["header"], flat["entities"]], 1)
            if critic_net.config.lstm:
                plain_v, hidden_v = values_in_order(obs_flat, flat)
            else:
                plain_v, hidden_v = values_of(obs_flat, flat.get("hidden"))
                plain_v = plain_v.reshape(steps, n)
                hidden_v = None if hidden_v is None else hidden_v.reshape(steps, n)
            end_obs = v.observations
            last_plain, last_hidden = values_next(
                end_obs[arange, seat],
                hidden_ints(end_obs[arange, 1 - seat][:, :hi], spec) if correction is not None
                else None)
            use_hidden = correction is not None and hidden_state["use"]
            buf["values"][:] = hidden_v if use_hidden else plain_v
            if correction is not None:
                buf["values_plain"][:] = plain_v
            last_values = last_hidden if use_hidden else last_plain
            adv, ret = gae(buf["rewards"], buf["values"], buf["dones"], buf["live"],
                           last_values, args.gamma, args.lam)
            # --kl-exact: where each played row's reference tiles are, by flat row.
            if args.kl_exact:
                tile_pos = np.full(steps * n, -1, np.int64)
                tile_rows = np.concatenate([t * n + rows for t, (rows, _) in enumerate(ref_tiles)])
                tile_pos[tile_rows] = np.arange(len(tile_rows))
                tile_ref = np.concatenate([x for _, x in ref_tiles]) if len(tile_rows) \
                    else np.zeros((0, spec.tiles), np.float32)
            # --behaviour-limits: the bands from the warm-up's games, then the multipliers.
            measured = window.measures() if tracker is not None else {}
            if tracker is not None and not warm:
                if not limits.ready:
                    games = list(window.games)
                    minutes = float(np.mean([g["minutes"] for g in games])) if games else 3.5
                    limits.set_bands(limit_exit["human"], limit_exit["start"], measured,
                                     limit_cards, minutes, decisions_per_minute(DECISION_TICKS))
                    print("behaviour limits (training's units, from "
                          f"{len(games)} warm-up games): " + ", ".join(
                              f"{m} {lo:.3g}-{hi:.3g}" for m, (lo, hi) in limits.bands.items())
                          + ("; WARNING: under 50 games, so the translation from the exit test "
                             "is rough" if len(games) < 50 else ""), flush=True)
                limits.update(measured)

            # How well the critic foresees the result: its value less the shaping still to come
            # (the potential, which the returns pay back) is its estimate of the result.
            outcome = game_outcomes(buf["dones"], buf["results"])
            known = buf["live"] & ~np.isnan(outcome)
            win_pred = (buf["values"] + buf["phi"])[known]
            result_known = outcome[known]
            decided = result_known != 0
            win_sign = float(((win_pred > 0) == (result_known > 0))[decided].mean()) \
                if decided.any() else None
            win_mse = float(((win_pred - result_known) ** 2).mean()) if known.any() else None

            # -- update --
            t1 = time.time()
            net.train()
            live_f = buf["live"].ravel()
            adv_f, ret_f = adv.ravel(), ret.ravel()
            stats: dict = {}
            bc_stats: dict = {}  # --bc-coef: the human replays' loss, every --bc-every minibatches
            bc_steps = [0]
            # A minibatch is whole sequences (restart steps inside them weigh nothing), or single
            # live decisions when nothing is recurrent.
            units = np.arange(blocks * n) if seq else np.flatnonzero(live_f)
            per_batch = args.minibatch // seq if seq else args.minibatch
            for _ in range(args.epochs):
                order = rng.permutation(units)
                for start in range(0, len(order), per_batch):
                    pick = np.sort(order[start:start + per_batch])
                    if len(pick) < per_batch // 4:
                        continue
                    idx = sequence_rows(pick, seq, n) if seq else pick
                    w = torch.from_numpy(live_f[idx]).to(device).float()
                    total = w.sum().clamp(min=1)

                    def mean(x, w=w, total=total):
                        return (w * x).sum() / total

                    def memory_of(model, states, pick=pick, idx=idx, flat=flat):
                        if not model.config.lstm:
                            return None
                        j, i = np.divmod(pick, n)
                        return batch_memory(flat, idx, len(pick),
                                            (states[0][j, i], states[1][j, i]), device)

                    grouped = seat_groups(obs_flat[idx], spec, k, device)
                    target = torch.from_numpy(ret_f[idx]).to(device)
                    out_c = run(critic_net, *grouped, memory_of(critic_net, crit_state))
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=on_gpu):
                        value = critic(critic_net, out_c, 1.0) * value_scale
                    v_loss = mean((value - target) ** 2)
                    critic_opt.zero_grad(set_to_none=True)
                    v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_net.parameters(), 0.5)
                    critic_opt.step()
                    batch_stats = {"value_loss": v_loss}
                    if correction is not None:  # on the critic's features, detached
                        hid = torch.from_numpy(flat["hidden"][idx]).to(device)
                        value_h = corrected_value(critic_net, out_c, correction, hid) * value_scale
                        h_loss = mean((value_h - target) ** 2)
                        correction_opt.zero_grad(set_to_none=True)
                        h_loss.backward()
                        torch.nn.utils.clip_grad_norm_(correction.parameters(), 0.5)
                        correction_opt.step()
                        batch_stats["value_loss_hidden"] = h_loss
                    if not warm:
                        mask = unpack_masks(torch.from_numpy(flat["masks"][idx]).to(device),
                                            spec.actions)
                        acts_t = torch.from_numpy(flat["actions"][idx]).to(device)
                        old = torch.from_numpy(flat["logp"][idx]).to(device)
                        ref = torch.from_numpy(flat["ref_logp"][idx]).to(device)
                        a = torch.from_numpy(adv_f[idx]).to(device)
                        centre = mean(a)
                        spread = torch.sqrt((w * (a - centre) ** 2).sum()
                                            / (total - 1).clamp(min=1))
                        a = (a - centre) / (spread + 1e-8)
                        out_p = run(net, *grouped, memory_of(net, own_state))
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=on_gpu):
                            logp, entropy, (type_lp, play_rows, tile_lp) = evaluate_actions(
                                net, out_p, mask, acts_t, parts=True)
                        logp = torch.where(w > 0, logp, old)  # a restart step: ratio 1, no part
                        ratio = torch.exp(logp - old)
                        pg = -mean(torch.min(ratio * a,
                                             ratio.clamp(1 - args.clip, 1 + args.clip) * a))
                        d = torch.where(w > 0, ref - logp, torch.zeros_like(logp))
                        kl_ref = mean(torch.exp(d) - d - 1)
                        ent = mean(entropy)
                        if args.kl_exact:
                            # The exact divergence: over the type on every decision, over the
                            # tiles of the card played on the decisions that play one.
                            kl_rows = exact_kl(type_lp, torch.from_numpy(
                                flat["ref_type"][idx]).to(device))
                            kl_type = mean(kl_rows)
                            pr = play_rows.cpu().numpy()
                            pos = tile_pos[idx[pr]]
                            wp = w[play_rows] * torch.from_numpy(pos >= 0).to(device).float()
                            ref_t = torch.from_numpy(tile_ref[np.maximum(pos, 0)]).to(device)
                            kl_tile = (wp * exact_kl(tile_lp, ref_t.float())).sum() \
                                / wp.sum().clamp(min=1)
                            played = torch.zeros_like(w).index_fill_(0, play_rows, 1.0)
                            loss = pg - args.ent_coef * ent + kl_coefs["type"] * kl_type \
                                + kl_coefs["tile"] * kl_tile
                            batch_stats.update({
                                "kl_type": kl_type, "kl_tile": kl_tile,
                                "kl_type_plays": (w * played * kl_rows).sum()
                                / (w * played).sum().clamp(min=1),
                                "kl_type_waits": (w * (1 - played) * kl_rows).sum()
                                / (w * (1 - played)).sum().clamp(min=1)})
                        else:
                            loss = pg - args.ent_coef * ent + kl_coef * kl_ref
                        if human is not None and bc_steps[0] % args.bc_every == 0:
                            bc_loss, bc = human.loss(net)
                            loss = loss + args.bc_coef * bc_loss
                            for key, val in bc.items():
                                bc_stats[key] = bc_stats.get(key, 0.0) + float(val)
                            bc_stats["_n"] = bc_stats.get("_n", 0) + 1
                        bc_steps[0] += 1
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                        opt.step()
                        batch_stats.update({
                            "policy_loss": pg, "entropy": ent, "kl_ref": kl_ref,
                            "approx_kl": mean(old - logp),
                            "clip_frac": mean(((ratio - 1).abs() > args.clip).float())})
                    with torch.no_grad():
                        for key, val in batch_stats.items():
                            stats[key] = stats.get(key, 0.0) + float(val)
                        stats["_n"] = stats.get("_n", 0) + 1
            update_s = time.time() - t1
            release_gpu_cache()
            # What survives an iteration (the networks, compiled code and its guards) is frozen out
            # of Python's garbage collection: JPype runs a full collection whenever the JVM
            # collects, which is often while the engine steps, and each one scans every object.
            # With compiled code's objects that was about 1 s a collection, 22 of the engine's 25 s
            # an iteration; frozen, a collection scans only what came since.
            gc.collect()
            gc.freeze()
            nb = max(1, stats.pop("_n", 1))
            stats = {key: val / nb for key, val in stats.items()}
            nbc = bc_stats.pop("_n", 0)
            stats.update({key: val / nbc for key, val in bc_stats.items()} if nbc else {})
            used_kl_coef, used_kl_coefs = kl_coef, dict(kl_coefs)
            if not warm:
                if args.kl_exact:
                    kl_coefs["type"] = adapt_kl(kl_coefs["type"], stats["kl_type"],
                                                args.kl_target_type, low=args.kl_min)
                    kl_coefs["tile"] = adapt_kl(kl_coefs["tile"], stats["kl_tile"],
                                                args.kl_target_tile, low=args.kl_min)
                else:
                    kl_coef = adapt_kl(kl_coef, stats["kl_ref"], args.kl_target, low=args.kl_min)
            live = buf["live"]
            var = float(np.var(ret[live]))

            def explained(values, ret=ret, live=live, var=var):
                return 1 - float(np.var(ret[live] - values[live])) / var if var > 0 else 0.0

            ev = explained(buf["values"])
            hidden_row = {}
            if correction is not None:
                ev_plain, ev_hidden = explained(buf["values_plain"]), explained(hidden_v)
                hidden_evs.append((ev_plain, ev_hidden))
                if it >= args.critic_warmup - 1 and not hidden_state["decided"]:
                    # The warm-up's last 10 iterations decide whether the correction is used.
                    recent = hidden_evs[-10:]
                    better = np.mean([h for _, h in recent]) >= np.mean([p for p, _ in recent])
                    hidden_state.update(use=bool(better), decided=True)
                    print(f"  critic correction from the opponent's hand: "
                          f"{'used' if better else 'not used (the plain critic is better)'} "
                          f"(explained variance over the warm-up's last {len(recent)} iterations: "
                          f"plain {np.mean([p for p, _ in recent]):.3f}, corrected "
                          f"{np.mean([h for _, h in recent]):.3f})", flush=True)
                hidden_row = {"explained_variance_plain": ev_plain,
                              "explained_variance_hidden": ev_hidden,
                              "critic_hidden_used": hidden_state["use"]}

            scores = np.array([f[0] for f in finished])
            w = np.array([f[2] for f in finished])
            row = {
                "iteration": it, "minutes": round((time.time() - t_start) / 60, 1),
                "decisions": int(live.sum()), "games": len(finished),
                "score": float(scores.mean()) if len(scores) else None,
                "score_by_frequency": float((scores * w).sum() / w.sum()) if len(scores) else None,
                "mirror_games": len(mirror_scores),
                "mirror_score": float(np.mean(mirror_scores)) if mirror_scores else None,
                "self_play_games": len(self_play),
                "self_play_piggies_games": int(sum(p for _, p in self_play)),
                "self_play_score": float(np.mean([x for x, _ in self_play])) if self_play else None,
                "game_seconds": float(np.mean([f[3] for f in finished]) / 20) if finished else None,
                "plays_per_minute": plays / max(1, int(live.sum())) * 240,
                "piggies_plays_per_minute": piggies[1] / max(1, piggies[0]) * 240,
                "piggies_abilities_per_minute": piggies[2] / max(1, piggies[0]) * 240,
                "explained_variance": ev, "result_sign_acc": win_sign, "result_mse": win_mse,
                "kl_coef": used_kl_coef, "warmup": warm,
                "rollout_s": round(rollout_s, 1), "update_s": round(update_s, 1), **stats,
                **hidden_row,
            }
            if args.kl_exact:
                row.update(kl_coef_type=used_kl_coefs["type"], kl_coef_tile=used_kl_coefs["tile"])
            if tracker is not None:
                row["limits"] = {
                    name: {"measure": measured.get(name), "lo": lo, "hi": hi,
                           "multiplier": limits.multiplier.get(name, 0.0)}
                    for name, (lo, hi) in limits.bands.items()} if limits.ready else {}
                row["limit_games"] = len(window.games)
            if len(pilot_paths) > 1:
                row["by_pilot"] = {}
                for j, (_, _, name) in enumerate(league_pilots):
                    theirs = [f[0] for f in finished if f[4] == j]
                    row["by_pilot"][name] = {
                        "games": len(theirs),
                        "score": float(np.mean(theirs)) if theirs else None,
                        "plays_per_minute": pilot_acts[j, 1] / max(1, pilot_acts[j, 0]) * 240}
            if extra_decks:
                row["extra"] = {d.name: {"games": len(x),
                                         "score": float(np.mean(x)) if x else None}
                                for d, x in zip(extra_decks, extra_scores, strict=True)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if tb:
                for tag, val in tensorboard_scalars(row).items():
                    tb.add_scalar(tag, val, it)
                tb.flush()
            fmt = lambda x, f="{:.3f}": "-" if x is None else f.format(x)
            print(f"iter {it}: {len(finished)} games, score {fmt(row['score'])} "
                  f"(by frequency {fmt(row['score_by_frequency'])}), mirror "
                  f"{fmt(row['mirror_score'])} of {len(mirror_scores)}"
                  + (f", self-play {fmt(row['self_play_score'])} of {len(self_play)}"
                     if args.self_play_share else "")
                  + "; critic: value loss "
                  f"{stats.get('value_loss', 0):.4f}, ev {ev:.2f}, result sign "
                  f"{fmt(win_sign, '{:.0%}')}, result mse {fmt(win_mse)}"
                  + (f" (plain {hidden_row['explained_variance_plain']:.2f}, with the "
                     f"opponent's hand {hidden_row['explained_variance_hidden']:.2f}"
                     f"{', used' if hidden_row['critic_hidden_used'] else ''})"
                     if hidden_row else "")
                  + (" [critic warm-up]" if warm else
                     f"; policy: kl_ref {stats['kl_ref']:.4f} (weight {used_kl_coef:.3g}), "
                     f"approx_kl {stats['approx_kl']:.4f}, clip {stats['clip_frac']:.3f}, "
                     f"entropy {stats['entropy']:.3f}")
                  + (f"; exact KL type {stats['kl_type']:.4f} (weight "
                     f"{used_kl_coefs['type']:.3g}), tile {stats['kl_tile']:.4f} (weight "
                     f"{used_kl_coefs['tile']:.3g})" if args.kl_exact and not warm else "")
                  + (f"; human replays: type {stats['bc_type_nll']:.3f}, tile "
                     f"{stats['bc_tile_nll']:.3f}" if "bc_type_nll" in stats else "")
                  + ("; limits active: " + (", ".join(
                      f"{m} {fmt(x['measure'], '{:.3g}')} ({x['multiplier']:+.2f})"
                      for m, x in row["limits"].items() if x["multiplier"]) or "none")
                     if row.get("limits") else "")
                  + f"; Piggies abilities/min {row['piggies_abilities_per_minute']:.2f}"
                  + "".join(f"; vs {name} {fmt(x['score'])} of {x['games']} "
                            f"(it plays {x['plays_per_minute']:.1f}/min)"
                            for name, x in row.get("by_pilot", {}).items())
                  + "".join(f"; vs {name} (extra deck) {fmt(x['score'])} of {x['games']}"
                            for name, x in row.get("extra", {}).items())
                  + f" [{rollout_s:.0f}+{update_s:.0f} s, {row['minutes']} min]", flush=True)

            state = {"model": net.state_dict(), "description": net.describe(), "step": it,
                     "metadata": metadata, "optimizer": opt.state_dict(),
                     "critic": critic_net.state_dict(), "critic_optimizer": critic_opt.state_dict(),
                     "kl_coef": kl_coef, "best_eval": best_eval, "best_mark": best_mark,
                     "stale": stale, "elapsed_s": time.time() - t_start,
                     "league": league.state_dict(),
                     "leagues": [[path, leagues[path].state_dict()] for path in pilot_paths],
                     "snapshot_record": snapshot_record,
                     "kl_coefs": kl_coefs, "limits": limits.state_dict() if limits.ready else None,
                     "window": window.state_dict(),
                     "iteration": it, "reference": reference_path, "args": vars(args)}
            if correction is not None:
                state.update(correction=correction.state_dict(),
                             correction_optimizer=correction_opt.state_dict(),
                             hidden_state=dict(hidden_state))
            torch.save(state, out_dir / "last.pt")
            if (it + 1) % args.snapshot_every == 0:
                snap = out_dir / "pool" / f"iter_{it + 1:05d}.pt"
                torch.save({k2: state[k2] for k2 in ("model", "description", "step", "metadata")},
                           snap)
                pool.append(str(snap))
                choose_snapshots()
                for path, _, name in league_pilots:
                    hard = ", ".join(f"{'/'.join(d.cards[:2])} {rate:.0%}"
                                     for d, rate, _ in leagues[path].hardest(5))
                    print(f"  snapshot {snap.name}; hardest matchups drawn more"
                          + (f" against {name}" if len(league_pilots) > 1 else "")
                          + f": {hard}", flush=True)
                if args.snapshot_history == "pfsp":
                    chosen = ", ".join(f"{Path(c).stem} {snapshot_record.get(c, (0, 0))[1]} games"
                                       for c in snapshot_choice[0])
                    print(f"  self-play draws on: {chosen}", flush=True)
                if evaluator and not warm and (it + 1) % args.eval_every == 0:
                    score = run_eval(snap.name, str(snap), it)
                    if score > best_eval:
                        best_eval = score
                        shutil.copyfile(snap, out_dir / "best.pt")
                        print(f"  best so far: {snap.name} -> best.pt", flush=True)
                    if score > best_mark + args.min_gain:
                        best_mark, stale = score, 0
                    else:
                        stale += 1
                    torch.save({**state, "best_eval": best_eval, "best_mark": best_mark,
                                "stale": stale}, out_dir / "last.pt")
                    if args.patience and stale >= args.patience:
                        print(f"stopping: {stale} scorecards without beating {best_mark:.3f} by "
                              f"{args.min_gain}; the best is best.pt ({best_eval:.3f})",
                              flush=True)
                        break
            if args.hours and time.time() - t_start > args.hours * 3600:
                print(f"stopping: {args.hours} h reached", flush=True)
                break
    finally:
        log.close()
        evals.close()
        if tb:
            tb.close()
        v.close()
    print(f"done; checkpoints in {out_dir}")


if __name__ == "__main__":
    main()
