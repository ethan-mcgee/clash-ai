"""A trained policy as an ONNX file, in the format crforge's visualizer plays (export format 1,
or 2 for a recurrent model).

    python -m clashai.export.onnx --checkpoint <run>/best.pt [--metadata <rows>/metadata.json]
        [--deck piggies_eq] [--verify <rows folder>] [--bench] [--check-battle]

A recurrent model (``lstm`` > 0) is exported in format 2 (:class:`OnnxRecurrentPolicy`): one
decision of one seat, with the seat's memory from its previous decision in and the state after
this one out. ``--check-battle`` plays a battle with the checkpoint in PyTorch and steps the graph
through every decision of it, carrying the memory as the visualizer does.

The graph takes what crforge's environment writes, nothing prepared in Python:

- ``observations`` ``(batch, 7024)`` int32, one seat's v4 observation
- ``masks`` ``(batch, 2307)`` bool, its legal actions

and gives:

- ``first_logp`` ``(batch, 7)``: log-probabilities of the wait, each hand slot, each ability
- ``tile_logp`` ``(batch, 4, 576)``: each hand slot's tile log-probabilities
- ``value`` ``(batch,)``: the seat's expected result, -1 to 1

A closed choice's log-probability is -1e9 (crforge reads anything below -1e8 as closed). The
entity rows in use are counted inside the graph, so any batch and any number of units run.

The file's metadata carries ``crforge.export_format`` and ``crforge.metadata`` (the observation
schema and vocabulary the model was trained on, which the visualizer checks before it plays), and
the deck and levels it plays at. Model files stay out of the repository (``.gitignore``).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import paths
from ..decks import REFERENCE_DECKS
from ..model import memory as mem
from ..model.policy import load_net

EXPORT_FORMAT = 1
RECURRENT_FORMAT = 2
CLOSED = -1e9
OUTPUTS = ("first_logp", "tile_logp", "value")
STATE_INPUTS = ("state_h", "state_c", "prev_action", "prev_card", "since")
RECURRENT_OUTPUTS = (*OUTPUTS, "state_h_out", "state_c_out", "hand_cards")


def start_memory(width: int) -> tuple[np.ndarray, ...]:
    """A recurrent graph's memory inputs before a battle's first decision (batch 1)."""
    return (np.zeros((1, width), np.float32), np.zeros((1, width), np.float32),
            np.full(1, mem.NO_ACTION, np.int64), np.full(1, -1, np.int64),
            np.full(1, mem.NEVER, np.int64))


def advance_memory(memory: tuple, h: np.ndarray, c: np.ndarray, hand_cards: np.ndarray,
                   action: int, first_ability: int, tiles: int) -> tuple[np.ndarray, ...]:
    """The memory after a decision that picked ``action``: what a format 2 caller does
    (:func:`clashai.model.memory.advance` with :func:`clashai.model.memory.played_cards`)."""
    play = 0 < action < first_ability
    card = int(hand_cards[0, (action - 1) // tiles]) if play else -1
    since = 1 if action != 0 else min(int(memory[4][0]) + 1, mem.NEVER)
    return (h, c, np.full(1, action, np.int64), np.full(1, card, np.int64),
            np.full(1, since, np.int64))


class OnnxPolicy(nn.Module):
    """The network between crforge's raw observation and mask and the exported outputs."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, observations: torch.Tensor, masks: torch.Tensor):
        header, entities, valid = self._inputs(observations)
        return self._outputs(self.net(header, entities, valid), masks)

    def _inputs(self, observations: torch.Tensor):
        net, spec = self.net, self.net.spec
        hi, ei, k = spec.header_ints, spec.entity_ints, net.config.max_entities
        header = observations[:, :hi]
        table = observations[:, hi:hi + k * ei].reshape(observations.shape[0], k, ei)
        count = header[:, spec.header["entity_count"][0]].clamp(0, k)
        place = torch.arange(k, device=observations.device)
        # Only as many entity rows as the fullest observation uses: a data-dependent width the
        # exported graph keeps (NonZero), so a quiet arena costs little.
        keep = torch.nonzero(place < count.max().clamp(min=1)).squeeze(1)
        entities = table.index_select(1, keep)
        valid = keep.unsqueeze(0) < count.unsqueeze(1)
        return header, entities, valid

    def _outputs(self, out: dict, masks: torch.Tensor):
        net, spec = self.net, self.net.spec
        masks = masks.bool()
        closed = torch.tensor(CLOSED, device=masks.device)
        type_mask = spec.type_mask(masks)
        first = torch.log_softmax(out["type_logits"].float().masked_fill(~type_mask, CLOSED), -1)
        first = torch.where(type_mask, first, closed)
        tile_mask = masks[:, 1:spec.first_ability].reshape(-1, spec.hand_slots, spec.tiles)
        tiles = net.tile_logits_all(out).float().masked_fill(~tile_mask, CLOSED)
        tiles = torch.where(tile_mask, torch.log_softmax(tiles, -1), closed)
        return first, tiles, out["value"].float()


class OnnxRecurrentPolicy(OnnxPolicy):
    """A recurrent network (``lstm`` > 0) for one seat's next decision (export format 2).

    Besides the observation and mask it takes the seat's memory from its previous decision: the
    core's state and its own history (:mod:`clashai.model.memory`). It gives the state after this
    decision and the vocabulary ids of the hand's cards, from which the caller advances the
    history once it has picked the action, as :func:`clashai.model.memory.advance` does:

    - ``prev_action``: the action picked; ``prev_card``: ``hand_cards[slot]`` for a card play,
      else -1; ``since``: 1 after any action but the wait, else ``min(since + 1, NEVER)``.
    - Before a battle's first decision the state is zeros, ``prev_action`` NO_ACTION (-1),
      ``prev_card`` -1 and ``since`` NEVER, as :func:`clashai.model.memory.start`.

    The graph runs one decision of one seat: its batch is 1.
    """

    def forward(self, observations: torch.Tensor, masks: torch.Tensor, state_h: torch.Tensor,
                state_c: torch.Tensor, prev_action: torch.Tensor, prev_card: torch.Tensor,
                since: torch.Tensor):
        header, entities, valid = self._inputs(observations)
        memory = {"lanes": 1, "first": torch.zeros(1, dtype=torch.bool, device=masks.device),
                  "state": (state_h[None], state_c[None]), "prev_action": prev_action,
                  "prev_card": prev_card, "since": since}
        out = self.net(header, entities, valid, memory)
        first, tiles, value = self._outputs(out, masks)
        h, c = out["state"]
        hand = header[:, self.net.spec.header["hand_card"]].long()
        return first, tiles, value, h[0].float(), c[0].float(), hand


def full_observations(batch: dict, spec) -> np.ndarray:
    """v4 observations rebuilt from a :class:`clashai.train.rows.Rows` batch (padding is zero)."""
    hi, ei = spec.header_ints, spec.entity_ints
    b, width, _ = batch["entities"].shape
    obs = np.zeros((b, 7024), np.int32)
    obs[:, :hi] = batch["header"]
    ents = np.where(batch["valid"][..., None], batch["entities"], 0)
    obs[:, hi:hi + width * ei] = ents.reshape(b, -1)
    return obs


def export(checkpoint: Path, out: Path, metadata: dict | None = None, deck: str = "piggies_eq",
           level: int = 16, example: tuple[np.ndarray, np.ndarray] | None = None) -> Path:
    import onnx

    net, ckpt = load_net(checkpoint, "cpu")
    recurrent = bool(net.config.lstm)
    metadata = metadata or ckpt.get("metadata")
    if metadata is None:
        raise SystemExit(f"{checkpoint} holds no schema metadata: pass --metadata <rows>/metadata.json")
    if metadata["vocabulary"].get("hash") != net.spec.vocab_hash:
        raise SystemExit("the metadata's vocabulary is not the one the model was trained on")
    net = net.float().eval()
    if example is None:
        obs = np.zeros((2, 7024), np.int32)
        obs[:, net.spec.header["entity_count"][0]] = [3, 1]
        masks = np.ones((2, net.spec.actions), bool)
    else:
        obs, masks = example
    if recurrent:
        # One decision of one seat, the core run step by step (plain operations, no cuDNN LSTM).
        net.core_steps = True
        model = OnnxRecurrentPolicy(net)
        inputs = (torch.from_numpy(obs[:1]), torch.from_numpy(masks[:1]),
                  *(torch.from_numpy(a) for a in start_memory(net.config.lstm)))
        input_names, output_names = ["observations", "masks", *STATE_INPUTS], list(RECURRENT_OUTPUTS)
        dynamic_axes = None
    else:
        model = OnnxPolicy(net)
        inputs = (torch.from_numpy(obs), torch.from_numpy(masks))
        input_names, output_names = ["observations", "masks"], list(OUTPUTS)
        dynamic_axes = {n: {0: "batch"} for n in (*input_names, *output_names)}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.backends.mha.set_fastpath_enabled(False)  # the fused kernel has no ONNX form
    try:
        with torch.no_grad():
            torch.onnx.export(model, inputs, str(out), input_names=input_names,
                              output_names=output_names, dynamic_axes=dynamic_axes,
                              opset_version=17, dynamo=False)
    finally:
        torch.backends.mha.set_fastpath_enabled(True)
    proto = onnx.load(str(out))
    d = REFERENCE_DECKS[deck]
    props = {
        "crforge.export_format": str(RECURRENT_FORMAT if recurrent else EXPORT_FORMAT),
        "crforge.metadata": json.dumps(metadata),
        "crforge.name": out.stem,
        "crforge.deck": ",".join(d.cards),
        "crforge.deck_slots": ",".join(str(f) for f in d.slots(1)),
        "crforge.level": str(level),
        "crforge.tower_level": str(level),
        "clashai.checkpoint": str(checkpoint),
        "clashai.step": str(ckpt.get("step")),
    }
    del proto.metadata_props[:]
    for k, v in props.items():
        proto.metadata_props.add(key=k, value=v)
    onnx.checker.check_model(proto)
    onnx.save(proto, str(out))
    return out


def session(path: Path, device: str = "cuda"):
    import onnxruntime as ort  # after torch, whose CUDA libraries ONNX Runtime then finds

    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda"
                 else ["CPUExecutionProvider"])
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = max(1, paths.cpu_budget() // 2)  # within the CPU cap
    s = ort.InferenceSession(str(path), options, providers=providers)
    if device == "cuda" and "CUDAExecutionProvider" not in s.get_providers():
        # ONNX Runtime falls back to the CPU silently when its CUDA libraries do not load: 1.24.4
        # is built for the CUDA 12 libraries PyTorch 2.5.1 ships; newer builds need CUDA 13.
        raise RuntimeError("ONNX Runtime could not start CUDA: install onnxruntime-gpu==1.24.4")
    return s


def compare(path: Path, checkpoint: Path, obs: np.ndarray, masks: np.ndarray,
            device: str = "cuda") -> dict:
    """Largest differences between ONNX Runtime and PyTorch (fp32) on the same rows, over open
    choices (closed ones are -1e9 in both)."""
    net, _ = load_net(checkpoint, device)
    model = OnnxPolicy(net.float().eval())
    with torch.no_grad():
        want = [t.cpu().numpy() for t in model(torch.from_numpy(obs).to(device),
                                               torch.from_numpy(masks).to(device))]
    got = session(path, device).run(None, {"observations": obs, "masks": masks})
    diff = {}
    for name, w, g in zip(OUTPUTS, want, got, strict=True):
        open_ = w > CLOSED / 10
        assert np.array_equal(open_, g > CLOSED / 10), f"{name}: open choices differ"
        diff[name] = float(np.abs(w[open_] - g[open_]).max())
    first_w, first_g = want[0], got[0]
    diff["same_first_choice"] = float(np.mean(first_w.argmax(1) == first_g.argmax(1)))
    return diff


def verify_recurrent(path: Path, checkpoint: Path, seed: int = 1_900_000,
                     dump: Path | None = None) -> dict:
    """Plays one Piggies EQ mirror battle (both seats) with the checkpoint in PyTorch (fp32, CPU,
    the exit test's sampling), recording each seat's observations, masks, actions and network
    outputs; then steps the ONNX graph through each seat's decisions with the memory advanced as
    a format 2 caller does (:func:`advance_memory`), and returns the largest differences.

    ``dump`` writes the first seat's decisions with PyTorch's outputs for crforge's
    ``ModelPolicyTest`` (``-Pcrforge.modelDecisions``), little-endian: int32 decisions, then for
    each the observation (int32), the mask (uint8), the action taken (int32), the first choice's
    log-probabilities (float32, closed choices at -1e9) and the value (float32)."""
    from ..eval.arena import Side, play
    from ..model.policy import NetPolicy

    policy = NetPolicy(checkpoint, "cpu", card_temperature=0.7, tile_temperature=0.3)
    forward = policy.net.forward
    seen: dict = {}
    record: dict[tuple[int, int], list] = {}

    def capture(*args, **kwargs):
        seen["out"] = out = forward(*args, **kwargs)
        return out

    policy.net.forward = capture
    act = policy.act

    def recording(observations, masks, rng, keys=None):
        actions = act(observations, masks, rng, keys)
        out = seen["out"]
        for i, key in enumerate(np.asarray(keys)):
            record.setdefault((seen["battle"], int(key)), []).append(
                (np.array(observations[i]), np.array(masks[i]), int(actions[i]),
                 out["type_logits"][i].float().numpy(), float(out["value"][i])))
        return actions

    reset = policy.reset

    def new_battle(n):
        seen["battle"] = seen.get("battle", -1) + 1
        reset(n)

    policy.act, policy.reset = recording, new_battle
    deck = REFERENCE_DECKS["piggies_eq"]
    play(Side(policy, deck), Side(policy, deck), [seed], batch=1, threads=2)
    policy.net.forward = forward
    spec = policy.net.spec
    sess = session(path, "cpu")
    worst = {"first_logp": 0.0, "value": 0.0}
    same = total = 0
    if dump is not None:
        _dump(dump, next(iter(record.values())), spec)
    for key, steps in record.items():
        memory = start_memory(policy.net.config.lstm)
        for obs, mask, action, logits, value in steps:
            got = sess.run(None, {"observations": obs[None].astype(np.int32),
                                  "masks": mask[None].astype(bool),
                                  **dict(zip(STATE_INPUTS, memory))})
            first, _, v, h, c, hand = got
            want = _expected_first(logits, mask, spec)
            open_ = want > CLOSED / 10
            worst["first_logp"] = max(worst["first_logp"],
                                      float(np.abs(want[open_] - first[0][open_]).max()))
            worst["value"] = max(worst["value"], abs(value - float(v[0])))
            same += int(want.argmax() == first[0].argmax())
            total += 1
            memory = advance_memory(memory, h, c, hand, action, spec.first_ability, spec.tiles)
    worst["same_first_choice"] = same / max(total, 1)
    worst["decisions"] = total
    worst["seats"] = len(record)
    return worst


def _expected_first(logits: np.ndarray, mask: np.ndarray, spec) -> np.ndarray:
    type_mask = spec.type_mask(torch.from_numpy(mask[None].astype(bool)))[0]
    logp = torch.log_softmax(torch.from_numpy(logits).masked_fill(~type_mask, CLOSED), -1)
    return torch.where(type_mask, logp, torch.tensor(CLOSED)).numpy()


def _dump(path: Path, steps: list, spec) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(np.int32(len(steps)).tobytes())
        for obs, mask, action, logits, value in steps:
            f.write(obs.astype("<i4").tobytes())
            f.write(mask.astype(np.uint8).tobytes())
            f.write(np.int32(action).astype("<i4").tobytes())
            f.write(_expected_first(logits, mask, spec).astype("<f4").tobytes())
            f.write(np.float32(value).astype("<f4").tobytes())


def bench(path: Path, checkpoint: Path, obs: np.ndarray, masks: np.ndarray,
          batches=(64, 256, 1024), repeats: int = 20) -> list[tuple]:
    """Observations a second from numpy in to numpy out: ONNX Runtime (CUDA, fp32), PyTorch fp32,
    and PyTorch bf16 autocast (as the arena's NetPolicy runs)."""
    net, _ = load_net(checkpoint, "cuda")
    model = OnnxPolicy(net.float().eval())
    sess = session(path, "cuda")
    rows = []
    for b in batches:
        o, m = obs[:b], masks[:b]
        if len(o) < b:
            reps = -(-b // len(o))
            o, m = np.tile(o, (reps, 1))[:b], np.tile(m, (reps, 1))[:b]

        def ort_run():
            sess.run(None, {"observations": o, "masks": m})

        def torch_run(bf16):
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=bf16):
                [t.cpu().numpy() for t in model(torch.from_numpy(o).cuda(),
                                                torch.from_numpy(m).cuda())]

        result = [b]
        for fn in (ort_run, lambda: torch_run(False), lambda: torch_run(True)):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(repeats):
                fn()
            torch.cuda.synchronize()
            result.append(b * repeats / (time.perf_counter() - t))
        rows.append(tuple(result))
    return rows


def sample_rows(rows_folder: Path, n: int, seed: int = 0):
    from ..model.spec import Spec
    from ..train.rows import Rows

    rows = Rows(rows_folder)
    spec = Spec.from_metadata(rows.metadata)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(rows.n, n, replace=False))
    b = rows.gather(idx, 80)
    masks = np.unpackbits(b["masks"], axis=1, count=spec.actions).astype(bool)
    return full_observations(b, spec), masks


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Export a checkpoint to ONNX for crforge")
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--metadata", type=Path, help="metadata.json, for checkpoints without it")
    p.add_argument("--out", type=Path)
    p.add_argument("--deck", default="piggies_eq", choices=sorted(REFERENCE_DECKS))
    p.add_argument("--verify", help="a rows folder under <data>/rows to compare outputs on")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--check-battle", action="store_true",
                   help="a recurrent model: play a battle in PyTorch and step the graph through it")
    p.add_argument("--decisions-out", type=Path,
                   help="with --check-battle: write a seat's decisions for crforge's ModelPolicyTest")
    args = p.parse_args(argv)
    out = args.out or paths.runs_dir() / "onnx" / f"{args.checkpoint.parent.name}.onnx"
    metadata = json.loads(args.metadata.read_text()) if args.metadata else None
    example = sample_rows(paths.data_root() / "rows" / args.verify, 2048) if args.verify else None
    export(args.checkpoint, out, metadata, args.deck,
           example=(example[0][:8], example[1][:8]) if example else None)
    print(f"exported {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if args.check_battle:
        d = verify_recurrent(out, args.checkpoint, dump=args.decisions_out)
        print(f"one battle, {d['seats']} seats, {d['decisions']} decisions: largest difference "
              f"first_logp {d['first_logp']:.2e}, value {d['value']:.2e}; same most likely "
              f"first choice {d['same_first_choice']:.1%}")
        return
    if example and load_net(args.checkpoint, "cpu")[0].config.lstm:
        raise SystemExit("--verify compares rows without memory; use --check-battle for a "
                         "recurrent model")
    if example:
        obs, masks = example
        for device in ("cpu", "cuda"):
            d = compare(out, args.checkpoint, obs[:512], masks[:512], device)
            print(f"ONNX Runtime vs PyTorch on {device}, 512 real rows: largest difference "
                  + ", ".join(f"{k} {v:.2e}" for k, v in d.items() if k != "same_first_choice")
                  + f"; same most likely first choice {d['same_first_choice']:.1%}")
        if args.bench:
            print("observations a second, numpy in to numpy out:")
            print("| batch | ONNX Runtime CUDA fp32 | PyTorch fp32 | PyTorch bf16 |")
            print("|---:|---:|---:|---:|")
            for b, ort_rate, fp32, bf16 in bench(out, args.checkpoint, obs, masks):
                print(f"| {b} | {ort_rate:,.0f} | {fp32:,.0f} | {bf16:,.0f} |")


if __name__ == "__main__":
    main()
