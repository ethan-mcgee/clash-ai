"""Memory in PPO: what the rollout carries per battle is what the update rebuilds per sequence."""

from pathlib import Path

import numpy as np
import pytest
import torch

from clashai import paths
from clashai.model import memory as mem
from clashai.train.recurrent import (
    Seats,
    batch_memory,
    join,
    sequence_rows,
    split_state,
)

ROWS = paths.data_root() / "rows" / "piggies_eq-screen-team0-v0-t0-standard-w0.25"
needs_rows = pytest.mark.skipif(not (ROWS / "rows.json").exists(),
                                reason="training rows not built (python -m clashai.train.rows)")
N, STEPS, SEQ = 4, 16, 8


def test_sequence_rows_are_lane_major_rows_of_a_rollout_laid_out_step_by_step():
    # 3 battles, sequences of 4: sequence 5 is battle 2's steps 4 to 7; sequence 0 battle 0's 0-3.
    rows = sequence_rows(np.array([5, 0]), 4, 3)
    assert rows.tolist() == [4 * 3 + 2, 5 * 3 + 2, 6 * 3 + 2, 7 * 3 + 2, 0, 3, 6, 9]


@pytest.fixture(scope="module")
def data():
    from clashai.model.spec import Spec, unpack_masks
    from clashai.train.rows import Rows

    rows = Rows(ROWS)
    spec = Spec.from_metadata(rows.metadata)
    idx = np.sort(np.random.default_rng(0).choice(rows.n, N * STEPS, replace=False))
    b = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in rows.gather(idx, 80).items()}
    b["mask"] = unpack_masks(b["masks"], spec.actions)
    return spec, b


def _net(spec, lstm=32):
    from clashai.model.net import Config, PolicyNet

    torch.manual_seed(0)
    return PolicyNet(spec, Config(d=64, layers=2, heads=4, grid_channels=16, lstm=lstm,
                                  prev_action=bool(lstm))).eval()


@needs_rows
def test_the_update_recomputes_the_rollouts_log_probabilities_from_the_stored_states(data):
    """A rollout in miniature: 4 battles, 16 decisions, battle 2 restarting after its 7th and
    battle 0 after its 12th. Each sequence, rebuilt from the state stored at its start and the
    stored history, gives the log-probabilities the rollout sampled with."""
    from clashai.train.ppo import evaluate_actions, sample

    spec, b = data
    net = _net(spec)
    seats = Seats(N, 32, spec, "cpu")
    gen = torch.Generator().manual_seed(1)
    buf = {"first": np.zeros((STEPS, N), bool), "logp": np.zeros((STEPS, N), np.float32),
           "actions": np.zeros((STEPS, N), np.int64),
           **{k: np.zeros((STEPS, N), np.int64) for k in ("prev_action", "prev_card", "since")}}
    states = [np.zeros((STEPS // SEQ, N, 32), np.float32) for _ in range(2)]
    at = lambda t: torch.arange(N) * STEPS + t  # the data rows battle i sees at step t
    with torch.no_grad():
        for t in range(STEPS):
            buf["first"][t] = seats.fresh.numpy()
            for name, val in seats.hist.items():
                buf[name][t] = val.numpy()
            if t % SEQ == 0:
                states[0][t // SEQ], states[1][t // SEQ] = seats.h.numpy(), seats.c.numpy()
            r = at(t)
            out = net(b["header"][r], b["entities"][r], b["valid"][r], seats.memory(net))
            actions, logp = sample(net, out, b["mask"][r], gen)
            seats.update(out["state"], b["header"][r], actions)
            buf["actions"][t], buf["logp"][t] = actions.numpy(), logp.numpy()
            if t == 6:
                seats.restart([2])
            if t == 11:
                seats.restart(np.array([0]))
    assert buf["first"][0].all() and buf["first"][7, 2] and buf["first"][12, 0]
    assert buf["first"].sum() == N + 2
    assert buf["prev_action"][7, 2] == mem.NO_ACTION and buf["since"][12, 0] == mem.NEVER
    np.testing.assert_array_equal(buf["prev_action"][1:6], buf["actions"][:5])

    flat = {k: v.reshape(STEPS * N, *v.shape[2:]) for k, v in buf.items()}
    pick = np.array([1, 2, 4, 7])  # sequences of battles 1 and 2 (first half), 0 and 3 (second)
    idx = sequence_rows(pick, SEQ, N)
    j, i = np.divmod(pick, N)
    memory = batch_memory(flat, idx, len(pick), (states[0][j, i], states[1][j, i]), "cpu")
    steps, battles = np.divmod(idx, N)
    r = torch.from_numpy(battles * STEPS + steps)
    net.train()  # as in the update; dropout is 0
    out = net(b["header"][r], b["entities"][r], b["valid"][r], memory)
    logp, _ = evaluate_actions(net, out, b["mask"][r], torch.from_numpy(flat["actions"][idx]))
    torch.testing.assert_close(logp, torch.from_numpy(flat["logp"][idx]), rtol=1e-4, atol=1e-4)
    # And it matters: from a zero state the recurrent network scores them differently.
    blank = {**memory, "state": tuple(torch.zeros_like(s) for s in memory["state"])}
    other, _ = evaluate_actions(net, net(b["header"][r], b["entities"][r], b["valid"][r], blank),
                                b["mask"][r], torch.from_numpy(flat["actions"][idx]))
    assert not torch.allclose(other, logp, atol=1e-4)


@needs_rows
def test_one_joined_pass_equals_two_and_some_seats_update_alone(data):
    spec, b = data
    net = _net(spec)
    opp, shadow = Seats(N, 32, spec, "cpu"), Seats(N, 32, spec, "cpu")
    g = torch.Generator().manual_seed(2)
    for seats in (opp, shadow):
        seats.h, seats.c = torch.randn(N, 32, generator=g), torch.randn(N, 32, generator=g)
        seats.fresh[:] = False
    rows = np.array([1, 3])
    ra, rb = torch.tensor([5, 9]), torch.arange(N) + 20
    both = torch.cat([ra, rb])
    with torch.no_grad():
        joined = net(b["header"][both], b["entities"][both], b["valid"][both],
                     join(opp.memory(net, rows), shadow.memory(net)))
        first = net(b["header"][ra], b["entities"][ra], b["valid"][ra], opp.memory(net, rows))
        second = net(b["header"][rb], b["entities"][rb], b["valid"][rb], shadow.memory(net))
    torch.testing.assert_close(joined["type_logits"],
                               torch.cat([first["type_logits"], second["type_logits"]]),
                               rtol=1e-5, atol=1e-5)
    state_a, state_b = split_state(joined["state"], 2)
    torch.testing.assert_close(state_a[0], first["state"][0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(state_b[1], second["state"][1], rtol=1e-5, atol=1e-5)
    before = opp.h.clone()
    opp.update(state_a, b["header"][ra], torch.tensor([0, 7]), rows)
    assert torch.equal(opp.h[[0, 2]], before[[0, 2]])  # the other seats are untouched
    torch.testing.assert_close(opp.h[[1, 3]], first["state"][0][0], rtol=1e-5, atol=1e-5)
    assert opp.hist["prev_action"][[1, 3]].tolist() == [0, 7]
    assert opp.hist["prev_action"][0] == mem.NO_ACTION


@needs_rows
def test_a_network_without_a_core_has_no_memory_and_seats_still_keep_the_history(data):
    spec, b = data
    plain = _net(spec, lstm=0)
    seats = Seats(N, 0, spec, "cpu")
    assert seats.memory(plain) is None and join(None, None) is None
    assert split_state(None, 2) == (None, None)
    seats.update(None, b["header"][:N], torch.tensor([0, 5, 0, 0]))
    assert seats.hist["prev_action"].tolist() == [0, 5, 0, 0] and not seats.fresh.any()
    assert seats.hist["since"].tolist() == [mem.NEVER, 1, mem.NEVER, mem.NEVER]
    with pytest.raises(ValueError, match="core"):
        Seats(N, 16, spec, "cpu").memory(_net(spec))
    with pytest.raises(ValueError, match="both"):
        join(None, {"lanes": 1})


@needs_rows
@pytest.mark.engine
def test_ppo_with_a_recurrent_learner_reference_and_critic_plays_and_trains(tmp_path, monkeypatch):
    """The whole loop on the CPU with a small recurrent network, long enough for games to end
    and restart: the first policy update recomputes the rollout's log-probabilities (so its KL
    from the rollout's policy is about zero), every statistic is a number, and the run resumes."""
    import json

    from clashai.model.spec import Spec
    from clashai.train import ppo

    metadata = json.loads((ROWS / "metadata.json").read_text())
    net = _net(Spec.from_metadata(metadata))
    init = tmp_path / "init.pt"
    torch.save({"model": net.state_dict(), "description": net.describe(), "step": 0,
                "metadata": metadata}, init)
    monkeypatch.setattr(paths, "runs_dir", lambda: tmp_path)
    common = ["--name", "trial", "--init", str(init), "--device", "cpu", "--envs", "8",
              "--steps", "64", "--minibatch", "128", "--critic-warmup", "1", "--eval-seeds", "0",
              "--snapshot-every", "2", "--mirror-share", "0.5", "--threads", "2", "--lr", "1e-9"]
    ppo.main([*common, "--iters", "24"])
    rows = [json.loads(line) for line in open(tmp_path / "ppo" / "trial" / "metrics.jsonl")]
    assert len(rows) == 24
    assert sum(r["games"] + r["mirror_games"] for r in rows) >= 4  # games ended and restarted
    assert rows[0]["warmup"] and "approx_kl" not in rows[0]
    for r in rows[1:]:
        assert abs(r["approx_kl"]) < 2e-3, r["approx_kl"]
        assert r["clip_frac"] == 0
        assert all(np.isfinite(r[k]) for k in ("value_loss", "policy_loss", "entropy", "kl_ref"))
        assert r["kl_ref"] < 2e-3  # the reference is the learner's start, read with its own memory
    assert sorted(f.name for f in (tmp_path / "ppo" / "trial" / "pool").iterdir())[0] == "iter_00002.pt"
    ppo.main([*common, "--iters", "25", "--resume"])
    assert len(open(tmp_path / "ppo" / "trial" / "metrics.jsonl").readlines()) == 25


@needs_rows
def test_self_play_across_decks_plays_other_decks_against_snapshots(tmp_path, monkeypatch):
    """Every game self-play: the learner plays Piggies EQ in some and other replay decks in
    others, against its own snapshots; none reaches the league's counts; a resumed run's clock
    carries on from where it stopped."""
    import json

    from clashai.model.spec import Spec
    from clashai.train import ppo

    metadata = json.loads((ROWS / "metadata.json").read_text())
    net = _net(Spec.from_metadata(metadata))
    init = tmp_path / "init.pt"
    torch.save({"model": net.state_dict(), "description": net.describe(), "step": 0,
                "metadata": metadata}, init)
    monkeypatch.setattr(paths, "runs_dir", lambda: tmp_path)
    common = ["--name", "selfplay", "--init", str(init), "--device", "cpu", "--envs", "8",
              "--steps", "64", "--minibatch", "128", "--critic-warmup", "1", "--eval-seeds", "0",
              "--snapshot-every", "2", "--mirror-share", "0", "--self-play-share", "1",
              "--self-play-focus", "0.5", "--threads", "2", "--lr", "1e-9"]
    ppo.main([*common, "--iters", "20"])
    log = tmp_path / "ppo" / "selfplay" / "metrics.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert sum(r["games"] + r["mirror_games"] for r in rows) == 0
    played = sum(r["self_play_games"] for r in rows)
    piggies = sum(r["self_play_piggies_games"] for r in rows)
    assert played >= 4 and 0 < piggies < played, (played, piggies)
    last = torch.load(tmp_path / "ppo" / "selfplay" / "last.pt", weights_only=False)
    assert sum(last["league"]["games"]) == 0
    ppo.main([*common, "--iters", "21", "--resume"])
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 21 and rows[-1]["minutes"] >= rows[-2]["minutes"]


@needs_rows
@pytest.mark.engine
def test_several_pilots_and_the_snapshot_history_play_score_and_resume(tmp_path, monkeypatch):
    """Two league pilots (one of them the reference) and self-play drawing on the whole snapshot
    history: each pilot plays games and keeps its own league, the scorecard plays both, the
    learner's Piggies EQ behaviour is logged, every self-play result reaches its snapshot's record,
    and the run resumes from its own last.pt and from one saved before several pilots."""
    import json

    from clashai.model.spec import Spec
    from clashai.train import ppo

    metadata = json.loads((ROWS / "metadata.json").read_text())
    spec = Spec.from_metadata(metadata)
    paths_ = {}
    for name, seed in (("start", 0), ("other", 1)):
        net = _net(spec)
        torch.manual_seed(seed)
        for prm in net.parameters():
            prm.data += 0.01 * torch.randn_like(prm)
        (tmp_path / name).mkdir()
        paths_[name] = tmp_path / name / "best.pt"
        torch.save({"model": net.state_dict(), "description": net.describe(), "step": 0,
                    "metadata": metadata}, paths_[name])
    monkeypatch.setattr(paths, "runs_dir", lambda: tmp_path)
    common = ["--name", "pilots", "--init", str(paths_["start"]), "--device", "cpu",
              "--envs", "8", "--steps", "64", "--minibatch", "128", "--critic-warmup", "1",
              "--snapshot-every", "2", "--eval-seeds", "1", "--eval-every", "100",
              "--pilots", f"{paths_['start']}:0.5", f"{paths_['other']}:0.5",
              "--snapshot-history", "pfsp", "--pool", "2", "--mirror-share", "0",
              "--self-play-share", "0.5", "--threads", "2", "--lr", "1e-9", "--tensorboard"]
    ppo.main([*common, "--iters", "24"])
    run = tmp_path / "ppo" / "pilots"
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 24
    for r in rows:
        assert set(r["by_pilot"]) == {"start", "other"}
        assert r["piggies_plays_per_minute"] >= 0 and r["piggies_abilities_per_minute"] >= 0
        assert all(np.isfinite(p["plays_per_minute"]) for p in r["by_pilot"].values())
    for name in ("start", "other"):
        assert sum(r["by_pilot"][name]["games"] for r in rows) > 0, name
    assert sum(r["games"] for r in rows) == sum(
        p["games"] for r in rows for p in r["by_pilot"].values())
    start = json.loads((run / "evals.jsonl").read_text().splitlines()[0])
    assert set(start["by_pilot"]) == {"start", "other"} and start["games"] == 13 * 2 * 2

    last = torch.load(run / "last.pt", weights_only=False)
    leagues = {Path(p).parent.name: s for p, s in last["leagues"]}
    assert set(leagues) == {"start", "other"}
    assert sum(sum(s["games"]) for s in leagues.values()) == sum(r["games"] for r in rows)
    self_played = sum(r["self_play_games"] + r["mirror_games"] for r in rows)
    assert sum(rec[1] for rec in last["snapshot_record"].values()) == self_played

    ppo.main([*common, "--iters", "25", "--resume"])
    again = torch.load(run / "last.pt", weights_only=False)
    for p, s in again["leagues"]:
        assert sum(s["games"]) >= sum(leagues[Path(p).parent.name]["games"])
    # A last.pt from before several pilots: one league, no snapshot record.
    old = {k: v for k, v in again.items() if k not in ("leagues", "snapshot_record")}
    torch.save(old, run / "last.pt")
    ppo.main([*common, "--iters", "26", "--resume"])
    assert len((run / "metrics.jsonl").read_text().splitlines()) == 26

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    board = EventAccumulator(str(run / "tensorboard"))
    board.Reload()
    tags = board.Tags()["scalars"]
    assert {"score/score", "behaviour/piggies_abilities_per_minute", "pilot/other/score",
            "scorecard/score", "scorecard/vs_start"} <= set(tags)
    steps = [e.step for e in board.Scalars("speed/rollout_s")]
    assert sorted(set(steps)) == list(range(26))  # each iteration once, across the resumes
    assert [e.step for e in board.Scalars("scorecard/score")] == [0]


def _start_checkpoint(tmp_path, metadata, spec, name="start", seed=0):
    net = _net(spec)
    torch.manual_seed(seed)
    for prm in net.parameters():
        prm.data += 0.01 * torch.randn_like(prm)
    (tmp_path / name).mkdir()
    path = tmp_path / name / "best.pt"
    torch.save({"model": net.state_dict(), "description": net.describe(), "step": 0,
                "metadata": metadata}, path)
    return path


@needs_rows
@pytest.mark.engine
@pytest.mark.skipif(not (paths.data_root() / "dataset/all-screen-team0-v0-t0-prefix").exists(),
                    reason="the labelled human battles are not here")
def test_ppo7s_options_together_play_train_log_and_resume(tmp_path, monkeypatch):
    """The exact two-part penalty, behaviour limits narrow enough to act, imitation on human
    battles and the critic's correction, on together: each logs its numbers, the limits switch on
    after the warm-up, and all of it resumes from last.pt."""
    import json

    from clashai.model.spec import Spec
    from clashai.train import ppo

    metadata = json.loads((ROWS / "metadata.json").read_text())
    spec = Spec.from_metadata(metadata)
    start = _start_checkpoint(tmp_path, metadata, spec)
    # Bands no untrained network meets: abilities 5-6 a minute, the first play at 0.1-0.2 s.
    measure = {"plays_per_min": (8.0, 13.0), "abilities_per_min": (5.0, 6.0),
               "full_elixir_share": (0.0, 0.1), "first_play_s": (0.1, 0.2)}
    human = {m: {"p10": lo, "p50": (lo + hi) / 2, "p90": hi} for m, (lo, hi) in measure.items()}
    human["card_share"] = {"Log": 0.12}
    report = tmp_path / "exit.json"
    report.write_text(json.dumps({"human": human, "candidate_behaviour": human}))
    monkeypatch.setattr(paths, "runs_dir", lambda: tmp_path)
    common = ["--name", "ppo7", "--init", str(start), "--device", "cpu", "--envs", "8",
              "--steps", "64", "--minibatch", "128", "--critic-warmup", "2",
              "--snapshot-every", "2", "--eval-seeds", "0", "--mirror-share", "0",
              "--threads", "2", "--lr", "1e-9", "--tensorboard", "--kl-exact",
              "--behaviour-limits", str(report), "--bc-coef", "0.5", "--bc-every", "2",
              "--critic-hidden"]
    ppo.main([*common, "--iters", "16"])
    run = tmp_path / "ppo" / "ppo7"
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 16
    for r in rows:
        assert np.isfinite(r["explained_variance_plain"])
        assert np.isfinite(r["explained_variance_hidden"])
    policy = [r for r in rows if not r["warmup"]]
    for r in policy:
        assert r["kl_type"] >= -1e-6 and r["kl_tile"] >= -1e-6
        assert np.isfinite(r["kl_type_plays"]) and np.isfinite(r["kl_type_waits"])
        assert r["bc_type_nll"] > 0 and r["bc_tile_nll"] >= 0
        assert r["kl_coef_type"] > 0 and r["kl_coef_tile"] > 0
    assert all(not r["limits"] for r in rows if r["warmup"])
    assert set(policy[0]["limits"]) >= {"abilities_per_min", "first_play_s", "card:Log"}
    games = sum(r["limit_games"] > 0 for r in rows)
    if games:  # a limit acts once games have finished outside its band
        assert any(x["multiplier"] for r in policy for x in r["limits"].values())

    last = torch.load(run / "last.pt", weights_only=False)
    assert set(last["kl_coefs"]) == {"type", "tile"} and last["limits"]["bands"]
    assert last["hidden_state"]["decided"]
    ppo.main([*common, "--iters", "18", "--resume"])
    again = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(again) == 18
    assert again[16]["kl_coef_type"] == pytest.approx(last["kl_coefs"]["type"])
    assert set(again[16]["limits"]) == set(policy[0]["limits"])

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    board = EventAccumulator(str(run / "tensorboard"))
    board.Reload()
    tags = set(board.Tags()["scalars"])
    assert {"policy/kl_type", "policy/kl_tile", "human/bc_type_nll",
            "critic/explained_variance_hidden", "limits/abilities_per_min/multiplier",
            "limits/card_Log/hi"} <= tags


@needs_rows
@pytest.mark.engine
def test_an_exploiter_plays_the_replays_decks_against_its_frozen_target(tmp_path, monkeypatch):
    """Exploit mode: every game is the learner on a replay deck against the target on Piggies EQ,
    the scorecard reverses the sides, and the human limits are refused."""
    import json

    from clashai.model.spec import Spec
    from clashai.train import ppo

    metadata = json.loads((ROWS / "metadata.json").read_text())
    spec = Spec.from_metadata(metadata)
    target = _start_checkpoint(tmp_path, metadata, spec, "target")
    monkeypatch.setattr(paths, "runs_dir", lambda: tmp_path)
    common = ["--name", "exploit", "--init", str(target), "--exploit", str(target),
              "--device", "cpu", "--envs", "8", "--steps", "64", "--minibatch", "128",
              "--critic-warmup", "1", "--snapshot-every", "2", "--eval-seeds", "1",
              "--eval-every", "100", "--mirror-share", "0", "--threads", "2", "--lr", "1e-9",
              "--kl-coef", "0", "--kl-target", "0"]
    with pytest.raises(SystemExit):
        ppo.main([*common, "--iters", "1", "--kl-exact"])
    ppo.main([*common, "--iters", "12"])
    run = tmp_path / "ppo" / "exploit"
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert sum(r["games"] for r in rows) > 0
    assert all(r["piggies_plays_per_minute"] == 0 for r in rows)  # the learner never has Piggies
    assert all(r["mirror_games"] == 0 and r["self_play_games"] == 0 for r in rows)
    start = json.loads((run / "evals.jsonl").read_text().splitlines()[0])
    assert start["games"] == 13 * 2
