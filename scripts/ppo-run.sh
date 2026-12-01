#!/usr/bin/env bash
# Runs a PPO training run to its end (its --hours, or early stopping) in Linux or WSL, resuming
# from last.pt after a crash: the twin of ppo-run.ps1.
#
#   scripts/ppo-run.sh [--after RUN] [--restarts N] [--copy-to DIR] NAME [clashai.train.ppo options]
#
# The options after NAME go to clashai.train.ppo unchanged. The first attempt starts fresh unless the
# run already has a last.pt; later ones add --resume. Output goes to
# $CLASHAI_DATA/runs/ppo/NAME/console.log, with the launcher's own lines marked "launcher:".
#
# --after RUN first waits for that run's launcher to finish, and starts only if its last attempt
# ended cleanly (exit code 0) and left a best.pt.
#
# --copy-to DIR copies the run's folder, without its snapshot pool, to DIR/NAME after each attempt
# (for WSL: /mnt/d/ml-data/clash-ai/runs/ppo, so Windows keeps the master copy).
#
# To stop it, create an empty file named STOP in the run's folder: no further attempt starts. To
# stop the attempt in progress too, end its python process as well. From Windows, start it through
# scripts/wsl-run.ps1, which keeps the PC awake and whose -Stop ends both.
#
# CLASHAI_PYTHON picks the interpreter (default: python on PATH). TORCHINDUCTOR_CACHE_DIR and
# TRITON_CACHE_DIR default to folders under $CLASHAI_DATA/cache, so --compile's kernels are kept.
set -u
after="" restarts=6 copy_to=""
while [ $# -gt 0 ]; do
    case "$1" in
        --after) after="$2"; shift 2 ;;
        --restarts) restarts="$2"; shift 2 ;;
        --copy-to) copy_to="$2"; shift 2 ;;
        *) break ;;
    esac
done
[ $# -ge 1 ] || { echo "usage: $0 [--after RUN] [--restarts N] [--copy-to DIR] NAME [options]" >&2; exit 2; }
name="$1"; shift
data="${CLASHAI_DATA:-/data/clash-ai}"
runs="$data/runs/ppo"
run="$runs/$name"
mkdir -p "$run"
log="$run/console.log"
line() { echo "$(date +%Y-%m-%dT%H:%M:%S) launcher: $*" >> "$log"; }

if [ -n "$after" ]; then
    prev="$runs/$after/console.log"
    line "waiting for $after to finish"
    until [ -f "$prev" ] && tail -n 3 "$prev" | grep -q "launcher: finished"; do sleep 60; done
    code=$(grep -oE "launcher: attempt [0-9]+ ended with exit code -?[0-9]+" "$prev" | tail -n 1 \
           | grep -oE -- "-?[0-9]+$")
    if [ "${code:-none}" != "0" ]; then
        line "$after's last attempt ended with exit code ${code:-none}; not starting"; line finished; exit 1
    fi
    if [ ! -f "$runs/$after/best.pt" ]; then
        line "$after left no best.pt; not starting"; line finished; exit 1
    fi
    sleep 120  # let the previous run's GPU and JVM memory go
fi

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$data/cache/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$data/cache/triton}"
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."
python="${CLASHAI_PYTHON:-python}"

copy_back() {
    [ -n "$copy_to" ] || return 0
    mkdir -p "$copy_to/$name" && rsync -a --exclude pool/ "$run/" "$copy_to/$name/" \
        && line "copied to $copy_to/$name" || line "copy to $copy_to/$name failed"
}

for attempt in $(seq 1 $((restarts + 1))); do
    if [ -f "$run/STOP" ]; then line "STOP file found, not starting"; break; fi
    resume=()
    [ -f "$run/last.pt" ] && resume=(--resume)
    line "attempt $attempt ${resume[*]}"
    "$python" -m clashai.train.ppo --name "$name" "$@" "${resume[@]}" >> "$log" 2>&1
    code=$?
    line "attempt $attempt ended with exit code $code"
    copy_back
    [ $code -eq 0 ] && break
    sleep 60  # let the GPU's and the JVM's memory go before the next attempt
done
line finished
