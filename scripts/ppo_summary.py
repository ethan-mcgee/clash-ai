"""One line on a PPO run's progress, from its metrics.jsonl and evals.jsonl.

    python scripts/ppo_summary.py ppo5

The run's iteration, hours and seconds an iteration; its league score (and weighted by replay
frequency), self-play score, drift from the reference, update size, entropy, critic quality and
plays per minute, each averaged over its last 20 policy iterations, and where the run logs them, its
Piggies EQ plays and abilities a minute and its score against each league pilot (with how often the
pilot itself plays); and its in-run scorecards: the latest (by pilot), the best and the latest's
three weakest decks.
"""

from __future__ import annotations

import json
import math
import sys

from clashai import paths


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None


def fmt(x, form="{:.3f}"):
    return "-" if x is None else form.format(x)


def read(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def summary(name: str) -> str:
    run = paths.runs_dir() / "ppo" / name
    rows, evals = read(run / "metrics.jsonl"), read(run / "evals.jsonl")
    if not rows:
        return f"{name}: no iterations logged yet"
    last = rows[-1]
    policy = [r for r in rows if not r.get("warmup")]
    recent = policy[-20:] or rows[-20:]
    secs = mean([r["rollout_s"] + r["update_s"] for r in rows[-10:]])

    def avg(key, form="{:.3f}"):
        return fmt(mean([r.get(key) for r in recent]), form)

    parts = [
        (f"{name} at iteration {last['iteration']} ({last['minutes'] / 60:.1f} h, "
         f"{fmt(secs, '{:.0f}')} s an iteration)"),
        (f"league {avg('score')} on {sum(r['games'] for r in recent)} games "
         f"(by frequency {avg('score_by_frequency')}), self-play {avg('self_play_score')}"),
    ]
    if last.get("warmup"):
        parts.append("critic warm-up")
    else:
        parts.append(f"kl_ref {avg('kl_ref', '{:.4f}')}, clip {avg('clip_frac')}, "
                     f"entropy {avg('entropy')}")
    if any("kl_type" in r for r in recent):  # --kl-exact
        parts.append(f"exact KL: type {avg('kl_type', '{:.4f}')} (weight "
                     f"{avg('kl_coef_type', '{:.3g}')}; on plays {avg('kl_type_plays', '{:.4f}')}, "
                     f"on waits {avg('kl_type_waits', '{:.4f}')}), tile {avg('kl_tile', '{:.4f}')} "
                     f"(weight {avg('kl_coef_tile', '{:.3g}')})")
    if any("bc_type_nll" in r for r in recent):  # --bc-coef
        parts.append(f"human replays: type nll {avg('bc_type_nll')}, tile nll "
                     f"{avg('bc_tile_nll')}")
    parts.append(f"critic ev {avg('explained_variance', '{:.2f}')}, "
                 f"plays/min {avg('plays_per_minute', '{:.1f}')}")
    if "explained_variance_hidden" in last:  # --critic-hidden
        parts.append(f"critic ev plain {avg('explained_variance_plain', '{:.2f}')}, with the "
                     f"opponent's hand {avg('explained_variance_hidden', '{:.2f}')} "
                     f"({'used' if last.get('critic_hidden_used') else 'not used'})")
    if last.get("limits"):  # --behaviour-limits
        active = [f"{m} {fmt(x['measure'], '{:.3g}')} outside {x['lo']:.3g}-{x['hi']:.3g} "
                  f"({x['multiplier']:+.2f})" for m, x in last["limits"].items() if x["multiplier"]]
        parts.append("limits active: " + (", ".join(active) or "none")
                     + f" (over the last {last.get('limit_games', 0)} games)")
    if any("piggies_abilities_per_minute" in r for r in recent):
        parts.append(f"Piggies EQ: plays/min {avg('piggies_plays_per_minute', '{:.1f}')}, "
                     f"abilities/min {avg('piggies_abilities_per_minute', '{:.2f}')}")
    pilots = [r["by_pilot"] for r in recent if r.get("by_pilot")]
    if pilots:
        parts.append("by pilot: " + ", ".join(
            f"{name} {fmt(mean([p[name]['score'] for p in pilots]))} "
            f"(it plays {fmt(mean([p[name]['plays_per_minute'] for p in pilots]), '{:.1f}')}/min)"
            for name in pilots[-1]))
    if evals:
        best, latest = max(evals, key=lambda e: e["score"]), evals[-1]
        worst = sorted(latest["by_deck"].items(), key=lambda kv: kv[1])[:3]
        each = latest.get("by_pilot", {})
        each = "" if len(each) < 2 else " (" + ", ".join(
            f"vs {name} {x:.3f}" for name, x in each.items()) + ")"
        parts.append(f"scorecards: latest {latest['checkpoint']} {latest['score']:.3f}{each}, best "
                     f"{best['checkpoint']} {best['score']:.3f} (weakest now: "
                     f"{', '.join(f'{d} {x:.0%}' for d, x in worst)})")
    return "; ".join(parts)


if __name__ == "__main__":
    print(summary(sys.argv[1] if len(sys.argv) > 1 else "ppo4"))
