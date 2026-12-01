# Machine setup

How this project's Windows 11 machine runs crforge and trains on it. crforge's own docs are in [third_party/crforge/docs](../third_party/crforge/docs); this file records the choices, commands and fixes specific to this setup.

## Hardware

- GPU: RTX 3090 Ti, 24 GB, NVIDIA driver 621.14
- CPU: Ryzen 9 7900X, 12 cores / 24 threads, all enabled since 2026-11-24 (BIOS 4005; before that Windows saw 6 / 12). Code sizes thread counts from the machine, never a hard-coded number.
- CPU cap: importing `clashai` confines the process to **16 logical processors (8 cores)** with a CPU affinity mask, so the rest of the machine stays free (`clashai.paths.apply_cpu_cap`). Everything it starts inherits the cap: crforge's JVM (told the same count with `-XX:ActiveProcessorCount` at its start, through crforge's `jvm_args`), worker processes, Gradle builds, PyTorch and NumPy (8 threads each). Engine-only work (conversion, labelling) uses all 16; the engine beside training uses 8. Set `CLASHAI_MAX_THREADS` to another number, or to `all`, to change it. Replay conversion runs as fast under the cap as on all 24 threads (61 s per 512 replays). crforge's own tools (`crforge-env-bench`, Gradle run directly) are not capped.
- RAM: 64 GB
- Disks: C: is nearly full, so everything large goes on **D:**

## Layout

| What | Where |
|---|---|
| This repo | OneDrive Desktop (small, synced) |
| crforge | `third_party/crforge`, vendored with `git subtree` from `c56c196` (2026-11-22); see [CRFORGE.md](CRFORGE.md) |
| Python venv | `D:\ml-data\clash-ai\venv` |
| Gradle home | `D:\ml-data\clash-ai\gradle-home` (about 220 MB of build tools) |
| Game data cache and tables | `D:\ml-data\clash-ai\crforge-cache` (`tables\16.635.8`) |
| Cache backup | `D:\ml-data\clash-ai\backups\crforge-cache-16.635.8-2026-11-24.zip` |
| Datasets, checkpoints, runs | `D:\ml-data\clash-ai\{datasets,checkpoints,runs}` |

None of the D: folders are in the repo.

## Tools

| Tool | Version | Notes |
|---|---|---|
| Python | 3.12.6 | `C:\Python312` |
| PyTorch | 2.5.1, CUDA 12.4 build | From `https://download.pytorch.org/whl/cu124`; the PyPI wheel on Windows is CPU-only |
| JDK | Temurin 21.0.13.1 | `winget install --id EclipseAdoptium.Temurin.21.JDK -e`. Your user-level `JAVA_HOME` points at Java 25, so set `JAVA_HOME` to JDK 21 in every shell that runs crforge (below) |
| crforge-env | 0.1.0, editable from `third_party/crforge/python` | JPype 1.7.1, NumPy 2.5.5 |

## Build crforge and its game tables

```powershell
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-21.0.13.10002-hotspot"
$env:GRADLE_USER_HOME = "D:\ml-data\clash-ai\gradle-home"
cd third_party\crforge
.\gradlew.bat --no-daemon :env:installDist :tables:dataVersionTables "-Pcrforge.assetSource=cdn" "-Pcrforge.cache=D:/ml-data/clash-ai/crforge-cache"
```

- Builds natively on Windows in about 2.5 minutes; no WSL needed.
- `-Pcrforge.assetSource=cdn` downloads about 13 MB of the game's data files from Supercell's asset server, for client 16.635.13 / data version 16.635.8, and decodes them into 30 JSON tables. They stay on D: and are never committed.
- The asset server may stop serving this version after a game update, so the cache is backed up (zip SHA-256 `d4afae817da0439a628b74d9c5be66a717ef049dc8052112bc4686414f6a7714`). To restore, unzip it into `D:\ml-data\clash-ai\crforge-cache`.

## Python environment

```powershell
C:\Python312\python.exe -m venv D:\ml-data\clash-ai\venv
$py = "D:\ml-data\clash-ai\venv\Scripts\python.exe"
& $py -m pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -e "third_party\crforge\python[dev]" pyarrow pyyaml
```

## Running crforge from Python

- crforge starts Java through JPype, which reads `JAVA_HOME`. Set it to JDK 21 first.
- Every entry point takes the installed engine folder, `third_party\crforge\env\build\install\env`, and the tables folder.
- On Windows, the JVM triggers access violations on purpose during start-up and handles them itself. Python's fault handler (on in pytest) prints them as "Windows fatal exception: access violation" with a stack dump. They're harmless; `-p no:faulthandler` silences them.
- pytest can't use the system temp folder on this machine: pass `-p no:cacheprovider --basetemp=D:/ml-data/clash-ai/tmp/pytest`.

## Verified (2026-11-24)

- `torch.cuda.is_available()` is true on the 3090 Ti.
- crforge's Python suite, with the real 16.635.8 tables: **283 passed**.

```powershell
cd third_party\crforge\python
& $py -m pytest -q -p no:cacheprovider -p no:faulthandler --basetemp=D:/ml-data/clash-ai/tmp/pytest-crforge "--install=..\env\build\install\env" "--tables=D:\ml-data\clash-ai\crforge-cache\tables\16.635.8"
```

- Throughput, `crforge-env-bench --engine ladder --decision-ticks 5` (random play, no neural network; one env step is one decision of one battle):

| threads | 64 battles | 256 battles | 512 battles |
|---:|---:|---:|---:|
| 1 | 11,308 steps/s | 12,164 steps/s | |
| 6 | 21,802 | 39,449 | 42,783 |
| 12 | 28,517 | 57,114 | 64,818 |
| 24 | 30,458 | 63,217 | 83,169 |

  Measured 2026-11-24 with all 12 cores / 24 threads enabled (the 1-thread row is from the earlier 6-core setup; runs vary by about 20%). At about 800 decisions a game, 83k steps/s is about 370,000 games an hour from the engine alone. Before the BIOS change, Windows saw 6 cores and gains stopped near 6 threads at about 40k steps/s. Hyperthreads now help at large batches (+28% from 12 to 24 threads at 512 battles), while `clashai` defaults to one thread per physical core (12) to leave room for the Python and GPU side.

- GPU (2026-11-24): RTX 3090 Ti on PCIe 4.0 x16. 8192 x 8192 matmul at 76.6 TFLOPs in bf16 and 29.2 in fp32; 26.8 GB/s pinned host to GPU; 806 GB/s device copy; it holds the 450 W limit at about 60 C with clocks near 1.8 GHz.

## This project's package

```powershell
& $py -m pip install -e ".[dev,export]"
& $py -m pytest -q --basetemp=D:/ml-data/clash-ai/tmp/pytest
& $py -m clashai.eval.scorecard --policy scripted --opponent scripted --seeds 50
```

- `clashai` sets `JAVA_HOME` to JDK 21 itself (`clashai/paths.py`), so no shell setup is needed. Every location can be overridden with `CLASHAI_DATA`, `CLASHAI_CRFORGE_INSTALL`, `CLASHAI_TABLES` and `CLASHAI_JAVA_HOME`.
- Tests marked `engine` need the built engine and tables; without them they're skipped, not failed.
- Scorecards are written to `D:\ml-data\clash-ai\runs\scorecards`.

## Exporting a model and playing against it

`python -m clashai.export.onnx --checkpoint <run>\best.pt --verify <rows folder> --bench` writes `D:\ml-data\clash-ai\runs\onnx\<run>.onnx` in crforge's model format (export format 1; see `clashai/export/onnx.py`): inputs `observations` and `masks` exactly as the environment writes them, outputs `first_logp`, `tile_logp` and `value`, and metadata naming the schema, vocabulary, deck and levels. `--verify` compares ONNX Runtime with PyTorch on real rows; `--bench` times both. Checkpoints from before 2026-11-24 need `--metadata <rows folder>\metadata.json`.

- ONNX Runtime must be `onnxruntime-gpu==1.24.4`. Newer builds are built for CUDA 13; with PyTorch's CUDA 12.4 libraries they fall back to the CPU silently. `clashai.export.onnx.session` refuses that fallback.
- First export, the 600-step trial (2026-11-24): ONNX Runtime matched PyTorch to 4e-6 on the CPU and 5e-3 on the GPU over 512 real rows, with the same most likely choice on every row. crforge's `ModelOpponentTest` (6 tests) passed, playing a whole battle: 1,200 decisions, 76 plays, 0 refused, 18.6 ms a decision on the CPU with the battle.
- **Recurrent models** (generalist-v3 and every PPO model from ppo3 on) export in format 2: one decision of one seat, with the seat's memory in (`state_h`, `state_c`, `prev_action`, `prev_card`, `since`) and out (`state_h_out`, `state_c_out`, and `hand_cards`, from which the caller advances its history). Our visualizer change carries that memory from one decision to the next (`docs/CRFORGE.md`). `--check-battle` plays a Piggies EQ mirror in PyTorch and steps the graph through all of it; `--decisions-out <file>` also writes one seat's decisions for crforge's `ModelPolicyTest` (`-Pcrforge.modelDecisions=<file>` with `-Pcrforge.modelFile`).
  - ppo5 (2026-11-30): 4,208 decisions over 2 battles, largest first-choice difference 1.4e-5, same most likely choice on every one. Java, carrying the memory itself: 864 decisions, 8.6e-6. A headless battle: 737 decisions, 31 plays, 0 refused, 20 ms a decision.
- Inference speed at batch 1,024 is about 4,300 observations a second through ONNX Runtime fp32 and 6,500 through PyTorch bf16. Half of that time is the tile head run for all four hand slots, which this format asks for. Self-play only needs the played slot's tiles (1.7 ms for 64 rows instead of 90 ms) and batches grouped by unit count (46 ms instead of 78), roughly 3 to 4 times faster.

Play against it in crforge's visualizer:

```powershell
scripts\play.ps1 -Run <run>                    # Piggies EQ mirror
scripts\play.ps1 -Run <run> -MyDeck hog_26     # your deck: a clashai.decks name, or 8 card row names (-MySlots)
```

You play the bottom (blue) side. The model samples as the exit test does: card 0.7 with its chance to play at all kept (`--model-temperature 0.7 --model-temperature-mode inner`), tile 0.3 (`--model-tile-temperature 0.3`, our addition). `R` starts the next battle, `J` shows the model's odds and value, `K` its tile heatmap. `-DryRun` prints the Gradle command. Gradle must run on JDK 21 (`JAVA_HOME`; the script sets it): on JDK 25 crforge's Spotless step fails. A headless check of a model file: `.\gradlew.bat --no-daemon :desktop:test --tests "*ModelOpponentTest*" "-Pcrforge.modelFile=<file.onnx>"` with the same properties.

## Linux (WSL)

The project also runs in a WSL 2 instance of its own, `clash-ai` (Ubuntu 24.04), whose disk is on D: (`D:\wsl\clash-ai`). It exists for `torch.compile`, which PyTorch supports on Linux and not on native Windows. The Windows setup above stays the reference; D: holds the master copy of all data.

| What | Where in the instance |
|---|---|
| This repo | `~/clash-ai`, on the instance's own disk (not under `/mnt/c`, which is slow and synced by OneDrive) |
| Data root | `/data/clash-ai` (`CLASHAI_DATA`), with the same layout as `D:\ml-data\clash-ai` |
| Python venv | `/data/clash-ai/venv-compile`: the same versions as the Windows `venv-compile` (PyTorch 2.10.0 CUDA 12.8 with Triton 3.6, NumPy 2.5.5, JPype 1.7.1, TensorBoard 2.21). The older `/data/clash-ai/venv` (PyTorch 2.5.1) is kept but no longer on `PATH` |
| JDK | `openjdk-21-jdk-headless`; `clashai` finds it under `/usr/lib/jvm` |
| Environment | `~/.clashai-env`, read by login shells: `CLASHAI_DATA`, `CLASHAI_JAVA_HOME`, the compile caches under `/data/clash-ai/cache` and `venv-compile` on `PATH` |

Set-up, from Windows:

```powershell
wsl --install Ubuntu-24.04 --name clash-ai --location D:\wsl\clash-ai --no-launch
```

then, inside the instance: `apt-get install openjdk-21-jdk-headless python3.12-venv python3-pip git rsync build-essential tmux`, the venv, `pip install -e . -e third_party/crforge/python`, and `rsync` of the data it needs from `/mnt/d/ml-data/clash-ai` (the game tables, the Gradle home, checkpoints and the training dataset; the replay conversion and labelling intermediates stay on Windows).

- **The GPU needs nothing installed.** WSL passes the Windows NVIDIA driver through, and the PyTorch wheel brings its own CUDA libraries.
- **Read data from the instance's disk.** Windows drives are reached through a bridge (`/mnt/d`) that is slow for the dataset's 125,000 small files.
- **The engine plays the same games.** 208 seeded games (scripted and random pilots against scripted, 13 decks) end with the same scores, crowns and tick counts on Windows and in WSL. Models on the GPU are not bit-identical across systems, so a paired comparison runs wholly on one of them.
- **Long jobs start from Windows**, because a process in WSL cannot stop Windows from sleeping. `scripts\wsl-run.ps1` holds the wake lock on the Windows side while the job runs:

  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\wsl-run.ps1 -Name my-run -Command "python -m clashai.train.bc --name my-run --resume"
  wsl -d clash-ai -- tail -f /data/clash-ai/runs/wsl-my-run.log
  powershell -ExecutionPolicy Bypass -File scripts\wsl-run.ps1 -Name my-run -Stop
  ```

### PPO runs in WSL (from ppo6)

PPO runs in WSL from ppo6 on. On 2026-11-30, a 30-iteration benchmark of ppo6's settings with the same packages on both systems measured:

| | Windows (triton-windows) | WSL |
|---|---:|---:|
| Iteration with the policy update | 63.0 s | 58.0 s |
| Warm-up iteration (games and critic) | 44.6 s | 40.6 s |
| In-run scorecard, 1,560 games | 334 s | 289 s |

The scorecard's games were identical on both. The first compile in WSL took about 11 minutes, once; its kernels are kept under `/data/clash-ai/cache`.

`scripts/ppo-run.sh` is `ppo-run.ps1`'s twin: it resumes after a crash, honours a STOP file in the run's folder, can wait for a previous run (`--after`), and with `--copy-to` copies the run (without its snapshot pool) back to D: after each attempt. Start it from Windows through `wsl-run.ps1`, which keeps the PC awake:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\wsl-run.ps1 -Name ppo6 -Command "bash scripts/ppo-run.sh --copy-to /mnt/d/ml-data/clash-ai/runs/ppo ppo6 --init /data/clash-ai/runs/ppo/ppo5/best.pt ..."
wsl -d clash-ai -- tail -f /data/clash-ai/runs/ppo/ppo6/console.log
```

- **Code:** the WSL checkout `~/clash-ai` runs whatever it has checked out. Changes are made on Windows, pushed, and pulled there (`git -C ~/clash-ai pull`) before a run starts, never while one is going.
- **Checkpoints a run needs** (its `--init` and pilots) are copied into `/data/clash-ai/runs` first.
- **TensorBoard** runs in WSL and opens in the Windows browser at http://localhost:6006:
  `wsl -d clash-ai -- bash -lc "tensorboard --logdir /data/clash-ai/runs/ppo"`
- **Stopping:** `wsl-run.ps1 -Name <run> -Stop` ends the attempt in progress; a STOP file only prevents the next one.
