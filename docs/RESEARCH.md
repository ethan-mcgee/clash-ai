# Research: open Clash Royale AI projects (November 2026)

What existing projects do, where they fall short, and what this project takes from them. Everything here was read from public repositories, papers and datasets between 2026-11-24 and the start of M0. Numbers are as each project reports them, not independently verified unless stated.

## Engines

| Engine | Licence | What it is | Accuracy | Status |
|---|---|---|---|---|
| [crforge](https://github.com/voonhous/crforge) | Apache-2.0 | Java battle core built from the game's own data tables; Python vector environment via JPype | 20,763 of 20,763 recorded real battles match on every tick (data version 16.635.8); all 1,137 targeted reference battles match | Active, daily commits |
| [RoyaleSim](https://github.com/RoyaleGym/RoyaleSim) | MIT | Rust engine, `pip install royalesim`, Windows wheels | 743 of 744 recorded unit routes; 56.5% of unit positions within tolerance | Active, daily releases |
| [ClashRoyaleAi](https://github.com/itzik123/ClashRoyaleAi) | MIT | C++17 simulator with pybind11, about 10 ms per match | Movement calibrated on 8 recorded matches; known stat errors (spell damage to crown towers, level-9 towers) | Active |
| [FirstLight_CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR) | Apache-2.0 | The game's own engine, hooked inside a Null's Royale 15.535.13 client in an emulator | Exact by construction | **Broken since Null's forced v16**: the 15.535.86 content it needs is gone |

Why crforge: this deck has two evolutions and a champion, which is where the engines differ most. crforge has targeted reference battles for Evo Royal Hogs, Evo Cannon and the Archer Queen ability, all matching. An agent trained on a less exact engine can learn that engine's quirks rather than the game.

Why not FirstLight: the server-side content it pins can no longer be downloaded. Porting to v16 means re-deriving about 150 addresses and struct offsets in a stripped binary (upstream issue #9), and Null's updates every 3–4 months.

## Training projects

| Project | Approach | Reported result | Licence |
|---|---|---|---|
| [KataCR](https://github.com/wty-yy/katacr) ([paper](https://arxiv.org/abs/2504.04783)) | Screen reading with YOLOv8, offline RL (StARformer) on 105 games | 0–10% against the game's built-in bot | MIT |
| [cochon123/clash-royale-ai](https://github.com/cochon123/clash-royale-ai) | Behaviour cloning on scraped replays, no simulator | 56% next-card, 12.8% card+cell accuracy | not stated |
| [ClashRoyaleAi](https://github.com/itzik123/ClashRoyaleAi) | Recurrent PPO, 1-move lookahead search, expert iteration, PFSP league | Search lifts 62.5% to 94.4% against a heuristic bot; "doesn't beat competent human players" | MIT |
| [FirstLight_CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR) | Imitation on 252k replays, PPO league on 8 GPUs, deck specialists | Hog 2.6 specialist beats its generalist 88% | Apache-2.0 |
| [Daybreak CR](https://github.com/Jason-XII/daybreak-cr) | Imitation on 176k replays filtered by exact tower-HP replay, PPO with promotion gates | Small self-reported live samples | **none** |
| [RoyaleFish](https://github.com/fabiospalla9-tech/RoyaleFish) | RoyaleSim plus FirstLight's framework; exact-deck imitation, league with strategy-guide rewards | Specialists 66–68% against its generalist (400 games); 40 h from scratch | Apache-2.0 |
| [vegetableleaf/ClashAI](https://github.com/vegetableleaf/ClashAI) | RoyaleSim, public-only observations, paired evaluation, bridge to crforge | 33–48% on live Ranked | **none** |

## What works

- **Imitation first, then self-play anchored to the human policy.** Every project that got far converged on it. KataCR (offline RL on 105 games) and pure-PPO attempts did not get far.
- **Specialists.** One deck, trained against a field of others, consistently beats a generalist on that deck.
- **Filtering replays the engine can't reproduce** (Daybreak: keep a game only if every tower ends at its recorded HP; 95.6% pass).
- **Fair observations** (ClashAI): the opponent's hand and elixir are never inputs; elixir is estimated from visible plays.
- **Paired evaluation with confidence intervals** (ClashAI), and **promotion gates** (Daybreak: 55% against the champion).
- **Lookahead search and distillation** (itzik).
- **Exact-deck data selection and matchup-weighted opponents** (RoyaleFish).

## Where they fall short

1. **Evaluation.** Most report win rates against opponents in their own training pool, which RoyaleFish's README admits can overstate strength. Live claims are small, self-reported samples.
2. **Training conditions that drift from the game.** RoyaleFish trained with cards landing after 1 tick instead of 20; with the real delay one specialist fell from 68% to 36%. FirstLight documents passive openings; RoyaleFish needed a forced-first-play rule.
3. **Hand-written reward rules.** RoyaleFish pays dozens of capped, deck-specific bonuses that need constant re-tuning, and its known weaknesses are mostly reward-tuning debt.
4. **Narrow imitation data.** Won games only, 3–5k per deck; exact-cell accuracy around 31%; no use of the arena's left-right symmetry.
5. **Little planning at decision time**, despite both engines supporting cheap state copies.
6. **Hidden information mostly ignored.** For a cycle deck, knowing when the opponent's counters are out of cycle is the game.
7. **Reproducibility and ethics.** Private engines, missing licences, a dead dependency, and two projects that played the live ladder against real people.

## What this project does differently

| Shortfall | This project |
|---|---|
| Evaluation on the training pool | Held-out decks and pilots fixed before training; paired seeds; Wilson intervals; per-archetype scorecard |
| Conditions drift | crforge enforces the 20-tick play delay; tests for delay, fairness and determinism |
| Reward rules | Win/loss plus potential-based tower shaping; KL anchor to human play |
| Narrow data | Wins and losses, outcome-weighted; lane mirroring; a generalist pretrained on all replays |
| No hand model | A belief head over the opponent's unseen cards, used by the policy and by search |
| No search | Planned: forked rollouts with opponent hands dealt from the belief (deferred until after ppo7; see below) |
| Live play | Offline only |

## Data

| Dataset | Contents | Use here |
|---|---|---|
| [A1A2CV3/IL_Replay_1115](https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115) | 156,160 top-ladder replays, Nov 4–15 2026, on 16.635; decks, levels, tower troops, every play with tile and 20 Hz tick; Apache-2.0 for the dataset's own contributions | Imitation data (matches crforge's data version) |
| [VanguardX101/IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay) | 252,238 replays, mid-2026, older game version, no licence stated | Not used: wrong data version for crforge |

Both are anonymised scrapes of RoyaleAPI replays. Neither is redistributed by this repository.

## Ideas from outside Clash Royale (2026-11-30)

After ppo5, three searches looked past Clash Royale projects for ways to improve the model, the data and the training: game-AI systems and human-like play, RL training methods (including RL fine-tuning of language models), and imitation data and models. About 80 sources were opened. Each idea was then checked against this project's code and data.

**The main finding.** PPO isn't what limits a run here: updates are tiny (approximate KL 0.001 per update, under 1% of actions clipped). The human-likeness penalty is. Each run stops improving once its drift from the reference reaches the target. That penalty is also a blunt version: one number per decision, estimated from the action taken alone.

### Taken up in ppo7

| Idea | Evidence | Source |
|---|---|---|
| Limit the specific behaviours that drift (plays, abilities, elixir, first play, each card's rate) rather than everything, then loosen the blanket penalty | AlphaStar: human-statistic targets on top of a KL penalty, test Elo 1400 → 1540. Gran Turismo Sophy: small penalties closed etiquette loopholes; too large made it timid | [AlphaStar, Nature 2019](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf); [Sony AI](https://ai.sony/blog/dont-cross-that-line-how-our-ai-agent-learned-sportsmanship) |
| Hold each limit with a proportional-integral controller, not a plain multiplier | Plain multipliers oscillate and overshoot; PI control widened the return-cost frontier on Safety Gym | [Stooke et al. 2020](https://arxiv.org/abs/2007.03964) |
| The exact divergence to the reference, split into timing and card choice versus tile | Single-sample KL estimates used as a loss are noisy or biased | [Rethinking KL regularization in RLHF, 2025](https://arxiv.org/abs/2510.01555) |
| Keep an imitation loss on human replays during RL | NetHack: kickstarting and replayed imitation roughly doubled the best neural score, by stopping forgetting; EWC did poorly | [Wołczyk et al., ICML 2024](https://arxiv.org/abs/2402.02868) |
| The critic sees the opponent's hidden hand during training | AlphaStar ablation: 82% win rate with opponent information in the value function, 22% without | AlphaStar, Methods |
| Exploiters: an agent trained only to beat the current one, as an opponent and as a measure | AlphaStar: test Elo 1540 → 1693 → 1824 as main and league exploiters were added. ByteRL (Hearthstone-like) and approximate exploitability expose strong-looking agents | AlphaStar; [ByteRL](https://arxiv.org/html/2404.16689v1); [Timbers et al.](https://arxiv.org/abs/2004.09677) (abstract) |

### Kept for later

| Idea | Why later |
|---|---|
| Human-regularised search at play time: the policy's own top choices, tried in forked battles with both sides playing, chosen by value blended with the policy (piKL) | The only method shown to raise strength and human-likeness together ([piKL](https://arxiv.org/abs/2112.07544), [Diplodocus](https://arxiv.org/abs/2210.05492), [Allie](https://arxiv.org/abs/2410.03893)), and AlphaStar Unplugged's best agent used it at inference. But a large build, slow to evaluate, and it doesn't improve the network. Decided after ppo7. crforge's cheap lookahead (both sides wait) is a weak judge: it ignores replies |
| Distilling search into the network (expert iteration) | Only if search helps. [Gumbel MuZero](https://openreview.net/forum?id=bERaNdoegnO) targets learn with few simulations; MCTS during training collapsed AlphaStar Unplugged's policy |
| Averaged weights for the kept model | +32–65 Elo in [a 2026 Generals.io study](https://arxiv.org/html/2606.23348); small, one source |
| Timing as "wait N ticks" (a delay head) | Timing is half of the imitation loss, and AlphaStar predicts delays. A rebuild of the action space and of imitation |
| Offline actor-critic on the replays | [AlphaStar Unplugged](https://arxiv.org/abs/2308.03526): behaviour cloning Elo 1380, offline actor-critic 1548. A week or more of work |
| A scaling curve for imitation (3 sizes × 3 data fractions) | Whether more replays or a bigger model would help ([NetHack scaling laws](https://arxiv.org/abs/2307.09423)) |
| Policy conditioned on the penalty's strength | [Diplodocus](https://arxiv.org/abs/2210.05492): one run gives a strength–humanness curve |

### Ranked low

- **Conditioning on player skill** ([Maia-2](https://arxiv.org/abs/2409.20553)): the replays are 77% Ultimate Champion and 23% Royal Champion, anonymised, with no ratings.
- **Fine-tuning on top players' wins or on the deck's own games** (AlphaStar Unplugged): the replays are already top-ladder, and an imitation specialist was already tried.
- **Learned world models** (MuZero, DreamerV3): crforge is an exact, forkable simulator.
- **Return-conditioned imitation** (Decision Transformer): learns from luck in stochastic games ([Paster et al.](https://arxiv.org/abs/2205.15967)).
- **Bigger PPO steps, more critic epochs, LLM-RL tweaks** (DAPO, GRPO): the anchor is the limit, the critic already explains 0.93–0.96 of the variance, and removing KL is what made ppo4 drift.
- **CFR, ReBeL, PSRO, full population training:** tuned PPO matched them in [a large 2026 comparison](https://arxiv.org/abs/2502.08938), and one GPU can't run a population.

Some sources were read only as abstracts (piKL, Allie, approximate exploitability) or through a lab's blog (Gran Turismo Sophy's Nature paper is paywalled).
