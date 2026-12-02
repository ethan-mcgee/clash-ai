<p align="center">
  <img src="docs/assets/logo.svg" width="200" alt="clash-ai logo: a top-down arena with a planned route across the bridge">
</p>
<h1 align="center">clash-ai</h1>
<p align="center"><strong>One deck. 156,000 replays. One GPU.</strong></p>
<p align="center">A Clash Royale agent that plays Piggies EQ, trained by imitation and PPO self-play on a tick-exact simulator, entirely offline.</p>
<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB.svg" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.5_%7C_2.10-EE4C2C.svg" alt="PyTorch">
  <a href="https://github.com/voonhous/crforge"><img src="https://img.shields.io/badge/Engine-crforge_(Java_21)-6DB33F.svg" alt="crforge on Java 21"></a>
  <img src="https://img.shields.io/badge/Learning-IL_%2B_PPO-8A2BE2.svg" alt="IL and PPO">
  <a href="https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115"><img src="https://img.shields.io/badge/🤗_Dataset-156K_replays-FFD21E.svg" alt="156K replays on Hugging Face"></a>
</p>
<p align="center">
  <a href="docs/SETUP.md">Setup</a> ·
  <a href="docs/PLAN.md">Plan and results</a> ·
  <a href="docs/DATA.md">Data</a> ·
  <a href="docs/IMITATION.md">Imitation</a> ·
  <a href="docs/MODEL-IDEAS.md">Model design</a> ·
  <a href="docs/RESEARCH.md">Research</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-dark.svg">
    <img src="docs/assets/results-light.svg" width="880" alt="Piggies EQ's score on 20 held-out decks: generalist-v3 56.1%, ppo3 84.6%, ppo5 93.2%, ppo6 93.8%, ppo7 96.3% against the held-out pilot; ppo5 46.4%, ppo6 49.4%, ppo7 60.9% against the strong pilot ppo4">
  </picture>
</p>

> **Deck: Piggies EQ.** Evo Royal Hogs, Archer Queen, Evo Cannon, Skeletons, Ice Spirit, The Log, Earthquake, Royal Delivery.
>
> Most Clash Royale agents try to play every deck passably. This one plays one deck, as well as one desktop can train it to.

## Current model

**ppo7** is the current model. It passed its exit test on 2026-12-02. Every model is judged by the same exit test, with its checks fixed before any results came in. The test plays the 20 most-played decks that training never sees, piloted by models that training never meets, on paired seeds with 95% intervals.

| Model | What changed | Held-out pilot | Strong pilot (ppo4) | Exit test |
|---|---|---:|---:|---|
| generalist-v3 | Recurrent imitation model, 17.5M parameters, trained on 125,612 human battles | 56.1% | | baseline |
| ppo3 | PPO from generalist-v3, anchored to it by a KL penalty | 84.6% | | pass |
| ppo5 | From ppo3: a higher learning rate and twice the KL room | 93.2% | 46.4% | pass |
| ppo6 | Three-pilot league, longer horizon, snapshot opponents by PFSP | 93.8% | 49.4% | not a pass |
| **ppo7** | Exact two-part KL, behaviour limits, human-replay loss, an exploiter among the pilots | **96.3%** | **60.9%** | **pass** |

ppo7 against ppo6, paired game by game:
- **Held-out pilot:** +2.5 points (+1.2 to +3.8).
- **Strong pilot:** +11.6 points (+8.7 to +14.4).
- **Mirror match:** 71.2% (66.6% to 75.5%).
- **Human-likeness:** checked against 2,405 human Piggies EQ games. Plays and abilities per minute, time at full elixir and time of the first play are all inside the human 10th–90th percentile, and every card is played at between half and twice its human share.

ppo4 scored 95.0% but was rejected: it used Archer Queen's ability almost twice as often as any human. It now serves as the strong pilot. The full record of every run, including the failures, is in [docs/PLAN.md](docs/PLAN.md).

Checkpoints and data stay outside the repo. `scripts/play.ps1` plays any exported model in crforge's visualizer.

## Features

- **A tick-exact simulator.** [crforge](https://github.com/voonhous/crforge) reproduces 20,763 of 20,763 recorded real battles on every tick, including both evolutions and the champion this deck relies on. It is vendored in `third_party/crforge`, and every change made here is marked and listed in [docs/CRFORGE.md](docs/CRFORGE.md).
- **Replays converted into simulated battles.** RoyaleAPI replays have no random seed and no deck order. A solver recovers each side's deck order from its plays, then a port of crforge's shuffle deals exactly that order. 93.7% of plays land on their recorded point, and a consistency filter keeps the battles whose result reproduces.
- **Imitation learning.** An entity transformer with an LSTM core, distance and relation attention bias, and a whole-battle trainer. It learns from wins and losses, with both lanes mirrored.
- **A PPO league.** Opponent decks are drawn by how often Piggies EQ meets them, weighted toward its losing matchups. Several frozen pilots play them, including an exploiter trained only to beat the current model. Past snapshots are picked by PFSP.
- **Anchored to human play.** An exact KL to the imitation model, split into timing and card choice versus placement, each with its own target. Behaviour limits use proportional-integral controllers. An imitation loss on human replays runs during PPO. The critic sees the opponent's hand in training; the policy never does.
- **Evaluation first.** Held-out decks and pilots fixed before training, paired seeds, Wilson intervals, behaviour checks against human games, and a decision rule written down before each run.
- **Play against it.** Models export to ONNX, recurrent state included, and play in crforge's desktop visualizer against you or a deck you choose.

**156,160 replays · 125,612 training battles · 208M imitation decisions · 1 RTX 3090 Ti**

## Training flow

```mermaid
flowchart LR
    R[156k RoyaleAPI replays] --> C[Deck-order solver<br/>and conversion]
    C --> F[Consistency filter]
    F --> D[Labelled decisions]
    D --> IL[Imitation:<br/>generalist-v3]
    IL --> PPO[PPO league<br/>on Piggies EQ]
    A[Human anchor:<br/>KL and behaviour limits] --> PPO
    P[Pilots: past models<br/>and an exploiter] --> PPO
    PPO --> X[Exit test on<br/>held-out decks and pilots]
    X --> M[Current model]
    M --> P
    M --> V[ONNX in crforge's<br/>visualizer]
```

## Quick start

[docs/SETUP.md](docs/SETUP.md) records the exact machine, versions and fixes. The steps below are a summary.

**Requirements:** Windows 11 or Linux, Python 3.12, JDK 21 (`JAVA_HOME` set to it for Gradle), and an NVIDIA GPU for training. This project trains on one RTX 3090 Ti with 64 GB of RAM. Data, checkpoints and runs live outside the repo, under `CLASHAI_DATA`.

```powershell
git clone https://github.com/ethan-mcgee/clash-ai
cd clash-ai
$env:CLASHAI_DATA = "D:\ml-data\clash-ai"

# crforge's engine and the 16.635.8 game tables
cd third_party\crforge
.\gradlew.bat --no-daemon :env:installDist :tables:dataVersionTables "-Pcrforge.assetSource=cdn" "-Pcrforge.cache=$env:CLASHAI_DATA/crforge-cache"
cd ..\..

# Python
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -e third_party\crforge\python -e ".[dev,export]"

# Check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m clashai.eval.scorecard --policy scripted --opponent scripted --seeds 50
```

The table build downloads about 13 MB of the game's data files from Supercell's asset server to your machine. They are never committed, and the server may stop serving this version after a game update.

## Train and evaluate

**Data.** Download and audit the replays, then convert them into crforge battles and label every decision. [docs/DATA.md](docs/DATA.md) covers each step and what it measured.

```powershell
python -m clashai.data.download
python -m clashai.data.audit
python -m clashai.data.convert --deck all
python -m clashai.data.label --run all-screen-team0-v0-t0
python -m clashai.data.dataset --run all-screen-team0-v0-t0-standard
```

**Imitation.** `clashai.train.seq` trains the recurrent model on whole battles, checkpoints every 15 minutes and resumes after a stop:

```powershell
python -m clashai.train.seq --name generalist-v3 --resume
```

**PPO.** ppo7's settings, as it ran:

```powershell
python -m clashai.train.ppo --name ppo7 --init <ppo6>/best.pt `
  --pilots <ppo6>/best.pt:0.4 <exploit6>/best.pt:0.2 <ppo3>/best.pt:0.2 <generalist-v3>/best.pt:0.2 `
  --snapshot-history pfsp --kl-exact --kl-target-type 0.02 --kl-target-tile 0.075 `
  --behaviour-limits <ppo6's exit test>.json --bc-coef 0.1 --critic-hidden `
  --gamma 0.9997 --lam 0.98 --critic-warmup 60 --patience 5 --hours 24 --compile --tensorboard
```

Long runs go through `scripts/ppo-run.ps1`, or `scripts/ppo-run.sh` in WSL. Both resume after a crash and can wait for the run before. [docs/SETUP.md](docs/SETUP.md) has the details.

**Exit test.** The candidate against its baseline, on held-out decks with the held-out, training and strong pilots:

```powershell
python -m clashai.eval.exit_test --candidate <ppo7>/best.pt --baseline <ppo6>/best.pt `
  --training-pilot <ppo6>/best.pt --strong-pilot <ppo4>/best.pt
```

**Play against it.** Export to ONNX, then open crforge's visualizer. You play the bottom side:

```powershell
python -m clashai.export.onnx --checkpoint <ppo7>/best.pt --check-battle
scripts\play.ps1 -Run ppo7                       # Piggies EQ mirror
scripts\play.ps1 -Run ppo7 -MyDeck hog_26        # or bring your own deck
```

## Documentation

| Guide | Contents |
| --- | --- |
| [Setup](docs/SETUP.md) | Hardware, versions, building crforge, the CPU cap, WSL, ONNX export and playing |
| [Plan and results](docs/PLAN.md) | Milestones, every run's settings and results, the exit test and its decision rules |
| [Data](docs/DATA.md) | The replay audit, how replays become crforge battles, and what the conversion reproduces |
| [Imitation](docs/IMITATION.md) | The first imitation models, their accuracy, and why the generalist beat the specialist |
| [Model design](docs/MODEL-IDEAS.md) | The recurrent model's design choices and the evidence behind them |
| [Research](docs/RESEARCH.md) | Other Clash Royale AI projects, what works, where they fall short, and ideas from outside the game |
| [crforge changes](docs/CRFORGE.md) | Every change made to the vendored simulator, and why |

## Scope and ground rules

- **Offline research only.** The agent never plays ranked, ladder or any live match against real people. That would break Supercell's terms of service and be unfair to the other player.
- **No game files in this repo.** crforge builds its data tables on your machine from the game's own files, and replays are downloaded separately. Neither is ever committed.

## Acknowledgements

- [crforge](https://github.com/voonhous/crforge) (Apache-2.0), the simulator everything here runs on.
- [IL_Replay_1115](https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115), the November 2026 top-ladder replays.
- [FirstLight_CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR), [RoyaleFish](https://github.com/fabiospalla9-tech/RoyaleFish), [ClashRoyaleAi](https://github.com/itzik123/ClashRoyaleAi) and the other projects in [docs/RESEARCH.md](docs/RESEARCH.md), whose results shaped this plan. Only ideas were taken from them, no code.

## License

MIT for the code in this repo. crforge is Apache-2.0 and keeps its own licence; see [NOTICE](NOTICE). Not affiliated with or endorsed by Supercell. Clash Royale is a trademark of Supercell.
