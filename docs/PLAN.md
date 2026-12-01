# Piggies EQ specialist on crforge, with our own training stack

## Context

Goal: train one agent to play **one deck, Piggies EQ, extremely well**, on one desktop: an RTX 3090 Ti, 64 GB RAM and a 12-core / 24-thread Ryzen 9 7900X. Offline only; it never plays real people.

The first plan built on FirstLight_CR. That route is dead: Null's server now forces game version 16, and the content FirstLight needs can't be downloaded any more.

Decision: **train on crforge only** (voonhous/crforge, Apache-2.0, Java 21). It is a separate simulator from RoyaleSim, and the more accurate one:
- 20,763 of 20,763 recorded real battles match on every tick, on the current game data (16.635.8).
- All 1,137 targeted test battles match, including Evo Royal Hogs, Evo Cannon and Archer Queen's ability.
- About 127,000 steps a second per CPU thread.

The model, data pipeline, league and evaluation are written in this repo.

Deck: Evo Royal Hogs, Archer Queen, Evo Cannon, Skeletons, Ice Spirit, The Log, Earthquake, Royal Delivery.

## What crforge already gives us

Read from its docs before any of it had run here; M0 verifies each item.

| Need | crforge feature |
|---|---|
| Many battles at once | `VectorBattle(count, threads)`: battles step on JVM threads inside one Python process (via JPype); observations are numpy arrays that share memory with the engine |
| Fair observations | Schema v4 shows a seat only what a player sees; `require_fair` rejects any model input that reads a hidden field |
| Opponent elixir | Included in the observation "as a player counts it" |
| Legal moves | A per-decision action mask; plays run 20 ticks after they're given, as in the game |
| Levels and tower troops | `SideSetup` per side |
| Search | `fork_from` copies a battle and re-deals the opponent's unseen cards from a belief we supply |
| Baselines | `ScriptedBot` and `evaluate()` |
| Demo | Its desktop visualizer can play a human against a model exported to ONNX |

What it does **not** give us: it can't read our replay dataset directly. Its replay labeller needs the game's own replay files (with the random seed). Our data is RoyaleAPI's format: plays with card, coordinates and tick, but no seed and no opening hand. We write that conversion (M1).

## Lessons carried over from the projects we studied

| Lesson | Source | Where it lands |
|---|---|---|
| Imitation first, then PPO anchored to the human policy | FirstLight, Daybreak, RoyaleFish, ClashAI | M2–M3 |
| Specialists beat generalists | FirstLight 88%, RoyaleFish 66–68% | One fixed deck |
| Drop replays the simulator can't reproduce | Daybreak | Consistency filter, M1 |
| Paired seeds and confidence intervals | ClashAI | Evaluation harness, M0 |
| Lookahead search, distilled back | itzik | M4 |
| Train against the matchups you lose | RoyaleFish | League, M3 |

| Failure seen elsewhere | Our guard |
|---|---|
| Scored against opponents from the training pool | Held-out decks and pilots, fixed before training |
| Trained with a 1-tick card delay; 68% fell to 36% with the real one | crforge enforces the 20-tick delay; a test confirms it |
| Dozens of hand-tuned reward bonuses | Win/loss plus potential-based tower shaping only |
| Imitation from won games only | Lost games included, outcome-weighted; lane mirroring |
| Opponent's hand ignored | Hand-belief head, used by the policy and by search |
| Live ladder play | Offline only, stated in the README |

## Approach

### Environment
- crforge's `VectorBattle`, decisions every 5 ticks (0.25 s), levels and tower troops per side.
- Model input is crforge's v4 observation and mask, so the trained model can be exported to ONNX for the visualizer.
- Action: crforge's own action integer (wait, play slot × tile, ability press), masked.

### Model
- Entity transformer over the observation's rows, about 10–13M parameters, bf16 on the GPU. No recurrent state; recent plays are already in the observation.
- Heads: action (card, then cell given the card), value.
- Auxiliary heads: the opponent's unseen cards and next play. Targets come from crforge's hidden fields during training; the policy input never reads them.

### Data: RoyaleAPI replays into crforge
- Dataset: `A1A2CV3/IL_Replay_1115`, 156,160 top-ladder replays from Nov 4–15, 2026. That is the 16.635.8 period crforge supports.
- Our own Parquet parser (schema already mapped: decks, forms, levels, tower troops, plays with coordinates and 20 Hz tick, final tower HP).
- **Opening-hand solver:** find a starting hand and draw order under which every recorded play was possible.
- **Converter:** set up the battle, feed both sides' recorded plays at their ticks through the normal environment, and save (observation, mask, action) at every decision.
- **Consistency filter:** compare final tower HP and crowns with the recorded result; keep samples up to the first refused play. The pass rate is reported.
- Three things to settle by experiment in M1:
  - how to force a chosen opening hand through crforge's Python API;
  - whether RoyaleAPI's tick is when a play was sent or when it landed;
  - how much the unknown random seed makes battles drift.

### Training
1. **Generalist by imitation** on a broad slice of the replays (start near 30k games). It pilots every opponent deck.
2. **Specialist by imitation:** all Piggies EQ games, wins and losses, outcome-weighted, lanes mirrored.
3. **PPO league:**
   - Rewards: win/loss plus potential-based tower-HP shaping. Nothing deck-specific.
   - KL penalty toward the imitation specialist.
   - Opponent decks drawn at the rate Piggies EQ meets them in the replays, weighted toward its worst matchups.
   - Pilots: the generalist, past versions picked by how often we lose to them, and one exploiter trained only to beat the specialist.
   - Promotion only at 55% or better against the current champion on paired seeds.
4. **Search:** fork the battle, deal the opponent's unseen cards from the belief head, roll out the top candidate plays, pick the best; distil into the network.

### Evaluation, built before any training
- Held-out opponent decks and pilots, fixed in M0.
- Paired seeds, alternating sides, Wilson 95% intervals, per-archetype scorecard.
- Behaviour metrics against human Piggies EQ players: time to first play, elixir wasted at 10, ability presses per game, Earthquake targets.

## Setup

**1. Secure the game data first (time-sensitive)**
- Install JDK 21 (`winget install EclipseAdoptium.Temurin.21.JDK`).
- Add crforge as a pinned submodule at `third_party/crforge` (since vendored with `git subtree`; see `docs/CRFORGE.md`).
- Build its engine and the 16.635.8 tables: `gradlew :env:installDist :tables:dataVersionTables -Pcrforge.assetSource=cdn -Pcrforge.cache=D:\ml-data\clash-ai\crforge-cache`.
  - This downloads the game's data files from Supercell's asset server to your machine. They are never committed.
  - Supercell's server reportedly stops serving old data versions after an update, so this comes first, with a backup copy of the cache on D:.
- If the build fails on native Windows, fall back to WSL2.

**2. Python environment**
- New Python 3.12 venv at `D:\ml-data\clash-ai\venv`: PyTorch 2.5.1 CUDA 12.4, `crforge-env` (from `third_party/crforge/python`), `pyarrow`, `pytest`.
- Run crforge's own Python tests and benchmark.

## Milestones

**M0. Foundations**
- Package skeleton, environment wrapper, model-input adapter, evaluation harness, held-out deck split.
- Tests: plays land 20 ticks after they're given; `require_fair` passes; same seeds give identical results; every unmasked action is accepted; mirroring round-trips.
- A Piggies EQ smoke match: every card, both evolutions and the Archer Queen ability play without a "not modelled" refusal.
- Throughput at 1, 6, 12 and 24 threads (24 measured after the BIOS change re-enabled all 12 cores).
- Exit: tests pass; a games-per-hour number; a scripted-bot scorecard with intervals.

**M1. Data**
- Download and audit: Piggies EQ count by variant, win rate, opponent-deck frequencies.
- Parser, opening-hand solver, converter, consistency filter.
- Exit: the audit table, the consistency pass rate, a converted Piggies EQ set. If the exact deck has under about 1,500 games, add one-card-swap variants.

**M2. Imitation**
- Generalist, then specialist.
- Exit: held-out card and cell accuracy reported (RoyaleFish's 63.5% and 31.5% as a rough yardstick); the specialist beats the generalist piloting Piggies EQ.
- Result (`docs/IMITATION.md`): card 70.1% and tile 34.7% on Piggies EQ validation, above the yardstick. The specialist does not beat the generalist in games (41.3% against 42.6%, intervals overlapping), so that criterion is not met; M3 starts from the generalist.

**M3. PPO league**
- Built (`clashai/train/ppo.py`, `clashai/train/league.py`):
  - The learner starts from the generalist and plays Piggies EQ from a random seat in 512 battles at once.
  - Opponents: the decks Piggies EQ meets in the replays (1,524 distinct, held-out decks excluded), drawn half by replay frequency and half weighted toward the decks it loses to. A deck's loss rate is pooled over the decks sharing 6 of its 8 cards. The frozen generalist pilots them. 10% of games are the mirror against one of the learner's last 5 snapshots.
  - Reward: the result (+1, -1, 0) plus potential-based tower shaping (0.5 x own tower share less the enemy's).
  - Loss: PPO's clipped surrogate, a value loss whose gradient reaches the shared trunk at 0.1, entropy 0.001, and KL 0.05 to the generalist on the learner's own decisions. The first 5 iterations train the critic alone.
  - crforge gained `set_decks`, so a battle can play a new opponent deck after every game (`docs/CRFORGE.md`).
  - Speed: an iteration is 512 battles x 128 decisions in about 50 s, about 4,000 games an hour.
- Still to do: the exploiter pilot and promotion gates.
- Exit: on held-out decks and pilots, the PPO specialist beats the imitation specialist with an interval clear of 50%, and behaviour metrics stay near human ranges.
- Exit test (`python -m clashai.eval.exit_test`, designed 2026-11-26, checks fixed before any result):
  - Candidate: the PPO run's `best.pt`. Baseline: the strongest imitation model, generalist-v2. The M2 specialist never beat the generalist.
  - Every model samples at card 0.7, tile 0.3, the best setting of the temperature sweep for all three models.
  - Held-out decks: the 20 most played held-out decks in the November replays, with their recorded slot flags (`clashai/eval/deck_sets.py`, `<data>/eval/exit-decks.json`). The league never draws a held-out deck.
  - Held-out pilot: the old generalist, which no ppo2 game used. Training pilot: the run's reference (generalist-v2), reported but not required.
  - Seeds from 1,500,000, clear of the in-run scorecards and the sweep. 50 seeds × 2 seats per deck (2,000 games a scorecard); the mirror 200 seeds (400 games).
  - A (required): candidate minus baseline against the held-out decks and pilot, paired game by game, 95% interval above 0.
  - B (reported): the same against the training pilot.
  - C (required): the candidate beats the baseline in the Piggies EQ mirror, 95% interval above 50%.
  - D (required): behaviour (`clashai/eval/behaviour.py`). The candidate's median game is inside the 10th–90th percentile of 2,405 human Piggies EQ games for plays per minute, abilities per minute, share of decisions at full elixir and time of the first play. Each card is played at between half and twice its human share.
  - Placement (reported, never required; added 2026-12-01): each card's split of its plays over eight zones of the arena (four depths, centre or lane), as a distance from the human split (0 the same, 1 no overlap), the candidate's beside the baseline's.
    - Reviewed with the user on 2026-12-01: D's ranges stay as they are (10th–90th percentile; cards 0.5–2×). Past medians sit well inside them, and D has only failed once (ppo4's abilities); the drift penalty, not D, is what stops each run.
    - Why placement isn't a check: no single limit was sound. In 320-game samples even the imitation model (generalist-v3) is 0.04–0.15 from the human split, ppo3 up to 0.18, ppo5 0.23 (Ice Spirits), ppo4 0.34. Most of that isn't training: the exit test samples tiles sharply (temperature 0.3), and its held-out decks aren't the decks the human games met. Human placement itself shifts up to 0.19 (Archer Queen) between games against tank decks and the rest, against 0.085 between winners and losers, and under 0.03 between two random halves of the human games. The baseline beside the candidate is the fair comparison: same decks, same sampling.
  - Report and numbers under `<data>/runs/exit`.
- Changes since the first build (branch `ppo/compile`):
  - The networks run on rows grouped by unit count, with the trunk compiled (`--compile`). What survives an iteration is frozen out of Python's garbage collection.
  - 1,024 battles at once. Half of all games are self-play across decks: the learner plays Piggies EQ in 30% of them, and otherwise a deck drawn by replay frequency.
  - The league's decks are piloted by `--reference` (default: `--init`), which the KL penalty also anchors to. The penalty's weight adapts to keep the drift near `--kl-target`; `--kl-coef 0 --kl-target 0` turns it off.
  - Early stopping after `--patience` in-run scorecards (every 40 iterations, 520 games against the reference's decks) without a gain of `--min-gain` over the best.
  - About 69 s an iteration once the snapshot pool is full: about 38 s of games and 31 s of update.
  - `scripts/ppo-run.ps1` starts a run hidden, resumes it after a crash, and can wait for the previous run. `scripts/ppo_summary.py` summarises a run in one line.
  - crforge updated to upstream `1f4243c` (`docs/CRFORGE.md`). Its faster adapters don't touch our path, since our models read the engine's own observation. Its rule fixes change none of the 8,400 exit-test games of ppo5 against ppo4: every game plays out the same.
- Runs (2026-11-28 to 2026-11-30; shared settings: 128 decisions a battle, 1 epoch, minibatch 1,024, critic learning rate 3e-5, γ 0.998, λ 0.95, clip 0.2, entropy 0.001, shaping 0.5, critic warm-up 30 iterations, hard share 0.5, patience 8, minimum gain 0.01):

  | Run | Starts from, and piloted by | Learning rate | KL target | Length | In-run scorecard: start → best |
  |---|---|---:|---:|---|---|
  | ppo3 | generalist-v3 | 3e-6 | 0.01 | 13.6 h, 639 iterations, early stop | 0.481 → 0.819 (iteration 400) |
  | ppo4 | ppo3's best | 3e-6 | off | 19.9 h, 920 iterations, stopped by hand | 0.496 → 0.852 (iteration 720) |
  | ppo5 | ppo3's best | 1e-5 | 0.02 | 10.3 h, 497 iterations, stopped by hand | 0.496 → 0.756 (iteration 280) |

- Exit tests (held-out pilot: the first generalist):

  | Candidate against baseline | A | B | C | D | Result |
  |---|---|---|---|---|---|
  | ppo3 against generalist-v3 | +28.5 points (+26.0 to +31.0) | +36.2 | 85.5% | pass | **pass** |
  | ppo4 against ppo3 | +10.4 points (+8.6 to +12.2) | +28.1 | 81.5% | fail: 2.22 Archer Queen abilities a minute (humans 0.64–1.69) | fail |
  | ppo5 against ppo3 | +8.6 points (+6.8 to +10.5) | +18.1 | 80.2% | pass | **pass** |
  | ppo5 against ppo4 | −1.8 points (−3.2 to −0.3) | −10.0 | 44.0% | pass (ppo4's own fails) | fail |

  - Scores on the same 2,000 held-out games: generalist-v3 56.1%, ppo3 84.6%, ppo5 93.2%, ppo4 95.0%.
  - With the KL penalty off, ppo4 got stronger, but more than half of its in-run gain was learning ppo3's habits (+28 points with ppo3 as the pilot, +10 with the held-out one), and it drifted to using the Archer Queen's ability almost twice as often as humans.
  - ppo5 kept most of that gain (8.6 of 10.4 points) with every behaviour measure inside the human range: 1.30 abilities a minute all run, checked on 200 held-out games at iterations 80, 240 and 400. It used up its room at the 0.02 target by about iteration 280: after that the controller raised the KL weight from 0.045 to 0.101, and the in-run scorecard stayed between 0.72 and 0.76.
  - ppo5's best is the current M3 model. Next: each run starts from the last model that passed and re-anchors to it, so it gets its own 0.02 of room, with lower patience (4) since ppo5 stopped improving about 5 hours before early stopping would have ended it.
- **ppo6** (set up 2026-11-30; one run with four changes, so it can't say which one helped):
  - **Re-anchored to ppo5's best:** `--init` and the KL anchor, with a fresh 0.02 of room; learning rate 1e-5 kept; patience 5, `--hours 24`.
  - **Three practices from FirstLight_CR** (its `docs/training_history.md` and `native_runner/training/v4/`, Apache-2.0; ideas only, no code copied):

    | Change | FirstLight_CR | Ours until ppo5 | Why |
    |---|---|---|---|
    | Longer horizon: γ 0.9997, λ 0.98, critic warm-up 60 | γ 0.9997, λ 0.98 | γ 0.998, λ 0.95 | With γ 0.998 the result counts 0.16 at the first decision of a mean game (228 s); with 0.9997, 0.76. PPO mostly sharpened the ends of games |
    | Opponent mix: `--pilots ppo5:0.5 ppo3:0.25 generalist-v3:0.25`, a league per pilot | Fixed opponents of different styles, hard decks per opponent | One frozen pilot | Their run against one frozen opponent reached 80% by exploiting it (296 of 306 wins against a pilot that barely played). ppo4 and ppo5 gained 2–3 times more against ppo3 than against the held-out pilot |
    | Snapshot history: `--snapshot-history pfsp` | Self-play opponents from the whole history, weighted `0.05 + 0.7p(1−p) + 0.3(1−p)²` | The last 5, drawn evenly | The learner keeps beating its older selves |

  - **Watched in training:** the learner's Piggies EQ plays and abilities a minute, and each pilot's own plays a minute, since a pilot that stops playing makes wins cheap. The in-run scorecard plays every reference deck against all three pilots (1,560 games), weighted as the league draws them.
  - **Check S** (reported) in the exit test: candidate minus baseline on the held-out decks piloted by ppo4's best (`--strong-pilot`), which no ppo5 or ppo6 game trains against. The held-out pilot is near its ceiling (ppo5 93.2%). ppo4 descends from ppo3, as ppo5 and ppo6 do.
  - **Decision rule, fixed before the run** (ppo6's best against ppo5's best, `--strong-pilot ppo4`):

    | Result | Meaning |
    |---|---|
    | A, C and D pass | ppo6's best is the new M3 model |
    | D fails | Rejected, whatever its strength |
    | A fails, D passes, S clearly above 0 | Not a pass under today's rule; discuss making S the required check |
    | A and S both flat or negative | No gain. The next run is the control: the re-anchor alone, then one change at a time |
- **ppo7** (planned 2026-11-30, from the research in `docs/RESEARCH.md`, "Ideas from outside Clash Royale"):
  - **Why:** PPO isn't the limit; the human-likeness penalty is. Updates are tiny (approximate KL 0.001, under 1% clipped), and every run stalls once its drift reaches the target. The penalty is also blunt: one sampled number per decision.
  - **A smarter human limit:**
    - the exact divergence to the reference, split into timing and card choice (*type*) and placement (*tile*), each with its own target (`--kl-exact`);
    - limits on the behaviours the exit test checks (plays, abilities, full elixir, first play) and on each card's rate, each held inside the human 10th–90th percentile band by a proportional-integral controller (`--behaviour-limits`). With these, the type target can loosen; the tile target stays, since placement is only reported in the exit test, never limited (the user's choice, 2026-12-01);
    - an imitation loss on human replays during PPO (`--bc-coef`).
  - **The critic sees the opponent's hand, next card and elixir** during training (`--critic-hidden`), as a correction on top of the plain critic; if it isn't at least as good after the warm-up, the run falls back to the plain one. The playing model never sees them.
  - **An exploiter** (`--exploit`): a 6-hour run with no human limit, trained only to beat the current model. It joins ppo7's pilots at 20%, and the same 6-hour exploiter against ppo7's best measures how exploitable it is, a measure that can't hit a ceiling.
  - **Order:** ppo6's exit test, then `exploit6` against the model that passed, then ppo7 (starting from it, pilots: it 40%, `exploit6` 20%, ppo3 20%, generalist-v3 20%), then `exploit7`.
  - **Base model: ppo6** (the user's choice, 2026-12-01). By the rule ppo5 is still the M3 model (ppo6 failed A and C), but ppo6 is ahead against the strong and training pilots (S +2.9, B +3.5) and in the mirror (54.5%, not significant), so `exploit6` and ppo7 build on it. ppo7 starts from ppo6's best and keeps ppo6's changes (three-pilot league, γ 0.9997 and λ 0.98, snapshot history by `pfsp`) under ppo7's own; its pilots become ppo6 40%, `exploit6` 20%, ppo3 20%, generalist-v3 20%, and its exit test's baseline is ppo6.
  - **exploit6** (started 2026-12-01, in WSL): trains against ppo6's best.
    - `--exploit ppo6 --init ppo6`: a copy of ppo6 pilots the replays' decks (half by replay frequency, half toward the decks it loses with) against frozen ppo6 on Piggies EQ, every game. No human limit: `--kl-coef 0 --kl-target 0`, no mirror or self-play games.
    - 6 hours (`--hours 6`), no early stopping. Learning rate 3e-5, three times ppo5's and ppo6's: an exploiter should find weaknesses fast, and those runs' updates were tiny (approximate KL about 0.001). Otherwise as ppo6: γ 0.9997, λ 0.98, critic warm-up 60, 1,024 battles × 128 decisions, compiled.
    - Its in-run scorecard is its win rate against ppo6 over the reference decks (20 seeds × 2 seats each, every 40 iterations). The best snapshot becomes ppo7's 20% pilot; the final win rate is the exploitability baseline `exploit7` is compared with.
    - **Result** (2026-12-01, 01:04–07:05, 360 iterations, ended at its 6 hours): win rate against ppo6 by scorecard

      | Start | 80 | 120 | 160 | 200 | 240 | 280 | 320 | 360 |
      |---:|---:|---:|---:|---:|---:|---:|---:|---:|
      | 0.398 | 0.277 | 0.360 | 0.298 | 0.375 | 0.404 | 0.446 | 0.383 | **0.465** |

      - Best: iteration 360, 0.465 over 520 games, 6.7 points above its start (about 2 standard errors). It is ppo7's exploiter pilot, and **0.465 is ppo6's exploitability baseline** for `exploit7`.
      - The first 100 iterations of learning made it worse: it drifted fast (0.05 to 0.17 from ppo6, about 13 times ppo6's own drift from ppo5) with no gain, and a restart at 1e-5 was considered at iteration 160. From iteration 200 it climbed; its training win rate in the last iterations was 0.43–0.53. Six hours was barely enough at this learning rate.
      - Hog 2.6 stayed at 0–2% against ppo6 throughout: whatever the exploiter found, it was not with that deck. Miner Control and Royal Giant rose from 10–20% to 28–38%.
  - **One run with everything** (the user's choice): it can't say which mechanism helped; each logs its own numbers.
  - **Decision rule, fixed before the run:** as ppo6's, plus `exploit7` winning less than `exploit6` reported as "harder to exploit"; if A and S are flat or negative, the next step is one mechanism at a time.
  - **ppo7's settings** (fixed 2026-12-01; queued to start when `exploit6`'s launcher finishes cleanly, `ppo-run.sh --after exploit6`):
    - **Start and anchor:** ppo6's best (`--init`; the reference defaults to it). Learning rate 1e-5, critic 3e-5, γ 0.9997, λ 0.98, critic warm-up 60, 1,024 battles × 128 decisions, compiled; half of all games self-play (30% of them on Piggies EQ), snapshots by `pfsp`; patience 5 scorecards, minimum gain 0.01, at most 24 hours.
    - **Pilots:** ppo6 40%, `exploit6`'s best 20%, ppo3 20%, generalist-v3 20%.
    - **Drift targets, measured first.** ppo6's best (iteration 80) against ppo5, over whole games with ppo6's own opponents: sampled drift 0.013, exact type 0.009 a decision, exact tile 0.075 a card played (in the opening 128 s: 0.007, 0.006, 0.062). Later in its run ppo6 drifted to 0.026–0.029 without getting stronger. So `--kl-exact --kl-target-type 0.02 --kl-target-tile 0.075`: the type target loosened to about twice what ppo6 used at its best (the behaviour limits now hold the behaviours the exit test checks), the tile target the same room ppo6 used.
    - **Behaviour limits:** `--behaviour-limits` from ppo6's exit test (`runs/exit/20261201-004038-ppo6-ct0.7-tt0.3-vs-ppo5-ct0.7-tt0.3.json`): bands narrowed 10% inside the human 10th–90th percentiles for plays, abilities, full elixir, first play and each card's rate.
    - **Imitation on human battles:** `--bc-coef 0.1` (every 4th minibatch) on `dataset/all-screen-team0-v0-t0-prefix`. In the smoke test ppo6's loss there was 0.24 a decision for the type and 0.06–0.09 for the tile, so this is a light pull.
    - **Critic:** `--critic-hidden`, falling back to the plain critic if the correction explains the returns less well after the warm-up.
    - **Checked before queuing:** a smoke test with every mechanism on (four pilots, `pfsp`, both KL parts adapting, limits, the hidden critic, the imitation loss, a scorecard). The WSL copy of the prefix dataset was incomplete (71,986 of 125,612 battles) and was synced from D: first.
    - **Run** (2026-12-01 07:07 to 2026-12-02 04:30, 800 iterations, 21.2 hours; stopped by patience: five scorecards without beating 0.772 by 0.01). In-run scorecard, 2,080 games each, against ppo6 / `exploit6` / ppo3 / generalist-v3:

      | Snapshot | Score | ppo6 | `exploit6` | ppo3 | generalist-v3 |
      |---|---:|---:|---:|---:|---:|
      | start (ppo6's best) | 0.698 | 0.632 | 0.481 | 0.800 | 0.944 |
      | 80 | 0.647 | 0.523 | 0.481 | 0.775 | 0.933 |
      | 120 | 0.707 | 0.612 | 0.535 | 0.827 | 0.952 |
      | 200 | 0.726 | 0.637 | 0.573 | 0.837 | 0.946 |
      | 280 | 0.703 | 0.585 | 0.567 | 0.837 | 0.944 |
      | 320 | 0.739 | 0.662 | 0.587 | 0.813 | 0.971 |
      | 440 | 0.755 | 0.685 | 0.587 | 0.848 | 0.971 |
      | 480 | 0.763 | 0.684 | 0.637 | 0.856 | 0.954 |
      | 520 | 0.734 | 0.617 | 0.598 | 0.867 | 0.969 |
      | 600 | 0.772 | 0.685 | 0.639 | 0.887 | 0.963 |
      | 720 | 0.774 | 0.713 | 0.633 | 0.852 | 0.960 |
      | **800 (best)** | **0.778** | **0.713** | **0.638** | 0.856 | **0.973** |

      - Best: iteration 800, 0.778, 8 points above its start; against the exploiter 15.7 points (0.481 to 0.638). Its weakest decks went from LavaLoon 49%, Golem 52%, Mega Knight 58% to Golem 63%, Mega Knight 63%, LavaLoon 64%.
      - The first trained scorecard dipped (0.647 at 80) and the run recovered by 120. The start did not count as the best to beat, so the dip became `best.pt` until 120 and patience counted from it; fixed for ppo8.
      - Against ppo6 it swung twice (0.585 at 280, 0.617 at 520) and recovered each time: a cycle between the opponents, not a lasting trade.
      - Drift: timing and card choice rose from 0.009 to 0.022 a decision, reaching its target 0.02 only after iteration 260; its weight left the floor late (0.03 at the end). Placement used 0.045 of its 0.075. Update size stayed tiny all run: approximate KL 0.0006-0.0007 an iteration, 0.7-0.8% clipped.
      - Behaviour limits: only full elixir share ever engaged (the model sat at full elixir less than the human 10th percentile), with a multiplier of at most 0.02; every other measure stayed inside its band. Piggies EQ: 11.4 plays and 1.4 abilities a minute in training's units.
      - Human replays (imitation loss): 0.24 to 0.17 a decision for the type, 0.11 for the tile. The critic with the opponent's hand was kept (explained variance 0.95, plain 0.94).
      - Speed: about 80 s an iteration after the warm-up (55 s during it); the first ten iterations after each snapshot ran 6-12 s slower from about iteration 280, as battles moved from the old self-play opponents to the newly drawn ones.
    - **Exit test:** ppo7's best against ppo6's best, training pilot ppo6, strong pilot ppo4, under ppo6's rule; then `exploit7` against ppo7's best with `exploit6`'s settings.
      - **Result** (2026-12-02, `runs/exit/20261202-082619-ppo7-ct0.7-tt0.3-vs-ppo6-ct0.7-tt0.3.md`; 12,400 games, 39 min):

        | Check | ppo7 against ppo6 | |
        |---|---|---|
        | A: held-out decks, held-out pilot | +2.5 points (+1.2 to +3.8) | pass |
        | B: held-out decks, training pilot (ppo6) | +8.9 points (+6.1 to +11.8) | reported |
        | C: mirror | 71.2% (66.6% to 75.5%), 400 games | pass |
        | D: behaviour | every measure and card inside the human range; plays 9.44 a minute, abilities 1.30 | pass |
        | S: held-out decks, strong pilot (ppo4) | +11.6 points (+8.7 to +14.4) | reported |

      - Scores on the same 2,000 held-out games: against the held-out pilot ppo7 96.3%, ppo6 93.8%; against ppo6 piloting 66.0% and 57.0%; against ppo4 60.9% and 49.4%.
      - **Result: pass.** A, C and D pass, so under ppo6's rule ppo7's best is the new M3 model. It was tested against ppo6, not against ppo5 directly; ppo6 was level with ppo5 on A (+0.5) and ahead on S.
      - The gain is broad: against ppo4, ppo7 is ahead of ppo6 on 19 of the 20 held-out decks and level on the other (held_20, 53%). A is near its ceiling, so B and S show the size of the gain. Its weakest held-out decks against ppo4 are held_12 (35%), held_03 (37%) and held_02 (38%).
      - Placement (reported): every card within 0.031 of ppo6's distance from the human split except Ice Spirits (0.302 against 0.247), which ppo7 plays less often in the front lane (14%, ppo6 18%, humans 25%).
      - `exploit7` has not run yet.
  - **The next run trains against the user's deck** (the user's choice, 2026-12-01): Evo Mega Knight, Hero Balloon, Evo Lumberjack, Electro Wizard, Tesla, Arrows, Skeleton Army, Dart Goblin (`mk_hero_balloon` in `clashai.decks.EXTRA_DECKS`; crforge's names RageBarbarian and BlowdartGoblin). Piggies EQ never meets it in the replays, nor any deck sharing six of its cards, and it is not held out. `--extra-deck mk_hero_balloon` puts it in 20% of the league's games, piloted by the league's pilots; its games stay out of the league's counts and score and are logged and scorecarded on their own.
    - Before training on it (50 games a cell, Piggies EQ against the deck piloted by each pilot, sampling as the scorecard): ppo6 0.76 against ppo6 piloting it, 0.50 against `exploit6`, 0.86 against ppo3, 0.92 against generalist-v3; ppo7's iteration 200 0.80, 0.38, 0.78, 0.92. No pilot has played this deck, so they may pilot it below a human: the user's own games with it in the visualizer are the better measure.
- **ppo8** (planned 2026-12-01, the user's choice: a higher learning rate, and the user's deck):
  - **Why:** ppo7's limit was not its drift. Its drift weights sat at their floor almost the whole run; timing and card drift reached its target only after iteration 260, placement used about half its room; and the drift kept growing (0.016 to 0.022) while the scorecard stayed at 0.70-0.71, as ppo6's did. What stands out is how little each update moves the policy: approximate KL about 0.0006 an iteration, 0.7% of decisions clipped, at learning rate 1e-5 and one epoch, where PPO commonly moves 10-30 times more. `exploit6`, with no human limit at three times the rate, drifted ten times as far and still gained only 6.7 points in 6 hours, so loosening the drift limit is not the next test; the update size is.
  - **The change:** learning rate **3e-5** (three times ppo7's; the critic's stays 3e-5). The approximate KL an update should rise to roughly 0.003-0.006, still under PPO's usual range. `exploit6` ran at this rate: it fell below its start for its first 100 iterations of learning and then climbed, so an early dip is expected and is not a reason to stop before iteration 200.
  - **Also:** `--extra-deck mk_hero_balloon` (20% of the league's games, so about 10% of all games, with half of them self-play), the user's deck; its games and scorecard line stay out of the score.
  - **Fixed first:** the start's scorecard now counts as the best to beat and as `best.pt` until a snapshot beats it, with `--patience` counted from it. In ppo7 the dip at iteration 80 (0.647 against a start of 0.698) became `best.pt`; at a higher learning rate an early dip is likelier.
  - **Start:** ppo7's best, unless ppo7's exit test finds it worse than ppo6 on A (its interval below 0); then ppo6's best. The pilots follow ppo7's rule: the start 40%, its exploiter 20% (`exploit7`, run as part of ppo7's exit test), ppo3 20%, generalist-v3 20%.
  - **Otherwise ppo7's settings:** `--kl-exact` with targets 0.02 (type) and 0.075 (tile), `--behaviour-limits` from the start's exit test, `--bc-coef 0.1`, `--critic-hidden`, γ 0.9997, λ 0.98, critic warm-up 60, 1,024 battles × 128 decisions, half self-play (30% on Piggies EQ), snapshots by `pfsp`, patience 5 scorecards with minimum gain 0.01, at most 24 hours.
  - **Two changes, not one:** the learning rate is the test. The deck takes about 10% of games from the rest of the league, a small shift, logged on its own. The exploiter pilot changes as the procedure says, as it did from ppo6 to ppo7.
  - **What it measures:**
    - the update size: approximate KL and clip share against ppo7's 0.0006 and 0.7%;
    - how fast it gains: scorecard points an hour against ppo7's (+0.009 at 120 iterations, +0.028 at its best);
    - whether the drift weights leave their floor: if gains then stall with the drift at its targets, the drift limit becomes the next thing to loosen;
    - the user's deck: its scorecard line at the start and at the best.
  - **Decision rule, fixed before the run:** as ppo7's (exit test against its start; `exploit8` against `exploit7`). If the scorecard is still below the start at iteration 200 and the next two scorecards, stop and drop to 2e-5. If the update size does not rise at least threefold, the learning rate is not what holds updates small, and the next thing to examine is the clipping and the loss weights.
  - **Order:** ppo7 ends; its exit test; `exploit7`, 6 hours; then ppo8.

  - **Run** (WSL, 2026-11-30): stopped by hand at iteration 174 (3.7 h, 69 s an iteration). The in-run scorecard (1,560 games against the reference decks, all three pilots, weighted as the league draws them) went from 0.677 at the start (ppo5 itself) to its best, 0.767, at iteration 80, then 0.756 and 0.762 at 120 and 160. Against ppo5 it rose from 0.512 to 0.665 at iteration 80 and fell back to 0.627; against ppo3 it kept rising (0.794 to 0.842). The drift to ppo5 sat at 0.026–0.029 against the 0.02 target from about iteration 100, with the controller holding it there: the same stall as ppo5's. Abilities 1.30–1.40 a minute throughout. Weakest decks at every scorecard: Golem (48–59%), Lavaloon, Mega Knight.
  - **Exit test** (2026-12-01, `runs/exit/20261201-004038-ppo6-ct0.7-tt0.3-vs-ppo5-ct0.7-tt0.3.md`; 12,400 games, 41 min):

    | Check | ppo6 against ppo5 | |
    |---|---|---|
    | A: held-out decks, held-out pilot | +0.5 points (−0.9 to +2.0) | fail |
    | B: held-out decks, training pilot (ppo5) | +3.5 points (+0.6 to +6.4) | reported |
    | C: mirror | 54.5% (49.6% to 59.3%), 400 games | fail |
    | D: behaviour | every measure and card inside the human range; plays 9.57 a minute, abilities 1.30 | pass |
    | S: held-out decks, strong pilot (ppo4) | +2.9 points (+0.1 to +5.8) | reported |

    - Scores on the same 2,000 held-out games: against the held-out pilot ppo6 93.8%, ppo5 93.2% (A is at its ceiling, as expected); against ppo4 49.4% and 46.4%.
    - **Result: not a pass.** Under the rule: A fails, D passes, and S is above 0, but only just (its interval starts at +0.1). So ppo5 stays the M3 model, and whether S should replace A as the required check is for the user to decide. ppo6's gain is small and real against the strong and training pilots (+3 to +3.5 points), and the mirror leans its way without reaching significance.

**M3b. generalist-v3: a recurrent model** (the choices and why: `docs/MODEL-IDEAS.md`)
- Built in five stacked PRs:
  1. the trunk and heads split, fp32 scores and argmax card and tile;
  2. distance and relation attention bias;
  3. an LSTM core with the previous own action;
  4. the whole-battle trainer `clashai/train/seq.py`;
  5. stateful play in the arena.
- The run trains from scratch on every decision of the 125,612 battles of the `prefix` filter (`docs/DATA.md`), battle-seats × 32 decisions a step.
  - Model: 17.5M parameters, d 384, 6 layers, LSTM 512.
  - Every play and a seeded 10% of the waits train the trunk, the waits' gradient scaled ×10; the core and heads learn from every decision. Peak GPU memory fell from 14.6 GB to 3.5 GB at 64 lanes (6.5 GB at 128), and a chunk that still runs out is skipped.
  - Each step has about 120 ms of fixed overhead (many small GPU launches), so wider steps run faster: 6,200 rows/s at 64 lanes, 9,300 at 128 (both measured while labelling shared the CPU). On a clean machine at 128 lanes: 9,100 rows/s, 6.6 GB peak.
  - 208.2M training decisions; 3 passes is about 152,500 steps: about 19 hours of training plus about 1 hour of validation.
  - 128 lanes × 32 decisions (4,096 rows, about 158 plays) a step; AdamW 3e-4 (square-root scaled from 2e-4 at 64 lanes), warm-up 1,500 steps, EMA 0.999 (the same window in rows as 0.9995 at 64 lanes), validation every 4,000 steps (about 95 s each).
  - Started hidden, it checkpoints every 15 minutes, and the same command resumes it after a stop or a reboot.
- Baseline on the same whole-battle validator, the prefix set's 600 validation battle-seats (300 battles, 43 of them cut): generalist-v2 scores 0.2374 (gate 0.1201, card 0.0273, tile 0.0899, calibration 1.084), 0.0034 above its best on the row validator (0.2340).
- Go/no-go at the validation nearest 4 hours. Continue only if all hold:
  - the policy loss is no worse than generalist-v2's at the same number of play examples trained on (`plays_seen` in the metrics), plus the 0.0034 validator offset. At 4 hours (about step 32,000, 5M plays) that is 0.2508 + 0.0034 ≈ 0.254. generalist-v2 trained on 456 plays a step; its row-validator loss by plays seen:

    | Plays seen | 2.5M | 5M | 10M | 20M | 30M | 40M |
    |---|---:|---:|---:|---:|---:|---:|
    | generalist-v2 | 0.2637 | 0.2508 | 0.2429 | 0.2371 | 0.2350 | 0.2339 |

  - play-rate calibration no further from 1 than generalist-v2's (0.916–1.084);
  - zeroing the memory costs at least 0.002;
  - a 10-seed scorecard's median plays per minute within 20% of generalist-v2's at the same sampling.
- Otherwise stop, and diagnose from the gate, card and tile split and the previous-action-hidden cost.
- v3 counts as better only if a paired scorecard against generalist-v2 has its 95% interval above 0. Then recurrent PPO is written and run from it.

**M4. Search**
- Exit: measured win-rate gain and decision latency.
- Deferred (2026-11-30): decided after ppo7. If built, the human-regularised form: only when the model has chosen to play, its own top card-and-tile choices are tried in forked battles with both sides playing, opponent hands dealt from the belief head, and chosen by value blended with the policy's probability (piKL). crforge's cheap lookahead, where both sides wait, ignores the opponent's reply.

**M5. Ablations, demo and write-up**
- Remove one idea at a time: lost-game data, hand belief, matchup weighting, KL anchor, search.
- Export to ONNX and play against the agent in crforge's visualizer.
- Scorecard, curves, a recorded match, and a limits section.

## Layout

```
clash-ai/
  pyproject.toml  NOTICE  README.md
  third_party/crforge/          vendored crforge (git subtree)
  configs/piggies_eq.yaml
  clashai/
    sim/     env.py  adapter.py  mirror.py
    data/    download.py  replay.py  hand_solver.py  convert.py  audit.py  dataset.py
    model/   net.py  heads.py
    train/   bc.py  ppo.py  league.py
    eval/    arena.py  stats.py  scorecard.py  behaviour.py
    search/  lookahead.py
    export/  onnx.py
  tests/
  docs/      PLAN.md  RESEARCH.md  SETUP.md
```

Data, the crforge cache, checkpoints and runs live under `D:\ml-data\clash-ai`, never in the repo.

## Risks

- **Unproven on this PC.** crforge's docs target macOS and Linux. JPype and Gradle both support Windows, but nobody has shown this stack running there. WSL2 is the fallback.
- **Replay conversion is the hard part.** No project has published RoyaleAPI-to-crforge conversion. If the consistency pass rate is low, imitation data shrinks; the fallbacks are looser filtering and more self-play.
- **Game data provenance.** crforge's tables are built from Supercell's files, and the replays come from RoyaleAPI. The write-up says so plainly; the repo ships neither.
- **Game updates.** Supercell will move past 16.635.8. We pin crforge's commit and keep our cached tables, so the project stays reproducible on the November data.
- **Piggies EQ sample size** is unknown until the audit.
- **Throughput** is likely limited by GPU inference, not the engine. The estimate is tens of thousands of games an hour; M0 measures it.
- **Scope.** M0–M3 are the project. M4 and M5's demo can be cut without losing a complete result.

## Verification

- `pytest` green on every commit, including the delay, fairness, determinism and mask tests.
- First steps: crforge's own test suite and benchmark pass; the tables' data version reads 16.635.8.
- M0: the arena gives identical results from the same seeds.
- M1: audit counts spot-checked against the Hugging Face viewer; one replay hand-checked play by play.
- M2: validation split grouped by `replay_tag`, so both sides of a battle stay together.
- M3–M5: every claimed gain is a paired-seed comparison of at least 400 games with a 95% interval, on held-out decks and pilots only.
