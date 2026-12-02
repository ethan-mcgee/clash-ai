"""PPO's pieces: returns, shaping, action log-probabilities, the league, and crforge's set_decks."""

import itertools

import numpy as np
import pytest
import torch

from clashai import paths
from clashai.decks import PIGGIES_EQ, REFERENCE_DECKS, is_held_out
from clashai.train.league import League, PoolDeck
from clashai.train.ppo import critic, evaluate_actions, gae, sample, tower_potential

ROWS = paths.data_root() / "rows" / "piggies_eq-screen-team0-v0-t0-standard-w0.25"
needs_rows = pytest.mark.skipif(not (ROWS / "rows.json").exists(), reason="training rows not built")


def test_gae_matches_a_hand_computation_and_cuts_at_episode_ends():
    gamma, lam = 0.9, 0.5
    # One battle: two steps of an episode that ends, the restart step (not live), then one step.
    rewards = np.array([[0.0], [1.0], [0.0], [0.5]], np.float32)
    values = np.array([[0.2], [0.4], [9.0], [0.1]], np.float32)
    dones = np.array([[0], [1], [0], [0]], np.float32)
    live = np.array([[True], [True], [False], [True]])
    adv, ret = gae(rewards, values, dones, live, np.array([0.3]), gamma, lam)
    d3 = 0.5 + gamma * 0.3 - 0.1
    d1 = 1.0 - 0.4  # ends: no bootstrap
    d0 = 0.0 + gamma * 0.4 - 0.2
    np.testing.assert_allclose(adv[:, 0], [d0 + gamma * lam * d1, d1, 0.0, d3], rtol=1e-6)
    np.testing.assert_allclose(ret, adv + values)


def test_the_kl_weight_rises_above_the_target_falls_below_it_and_holds_between():
    from clashai.train.ppo import adapt_kl

    assert adapt_kl(0.1, 0.03, 0.01) == pytest.approx(0.15)
    assert adapt_kl(0.1, 0.004, 0.01) == pytest.approx(0.1 / 1.5)
    assert adapt_kl(0.1, 0.012, 0.01) == 0.1
    assert adapt_kl(0.1, 0.5, 0.0) == 0.1  # no target: fixed
    assert adapt_kl(9.0, 1.0, 0.01) == 10.0 and adapt_kl(0.001, 0.0, 0.01) == 0.001


def test_a_pilot_reads_its_weight_after_the_last_colon_and_keeps_a_drive_letter():
    from clashai.train.ppo import parse_pilot, pilot_name

    assert parse_pilot(r"D:\runs\ppo\ppo5\best.pt:0.5") == (r"D:\runs\ppo\ppo5\best.pt", 0.5)
    assert parse_pilot(r"D:\runs\ppo\ppo5\best.pt") == (r"D:\runs\ppo\ppo5\best.pt", 1.0)
    assert parse_pilot("runs/ppo3/best.pt:2") == ("runs/ppo3/best.pt", 2.0)
    assert parse_pilot("best.pt") == ("best.pt", 1.0)
    with pytest.raises(ValueError):
        parse_pilot("runs/ppo3/best.pt:0")
    assert pilot_name(r"D:\runs\ppo\ppo5\best.pt", set()) == "ppo5"
    assert pilot_name(r"E:\copy\ppo5\best.pt", {"ppo5"}) == "ppo5-2"


def test_self_play_draws_most_the_snapshots_the_learner_loses_to_and_never_none():
    from clashai.train.ppo import draw_without_replacement, pfsp_weight

    losing, level, winning = pfsp_weight(1, 10), pfsp_weight(5, 10), pfsp_weight(10, 10)
    assert losing > level > winning == pytest.approx(0.05)
    assert pfsp_weight(0, 0) == pfsp_weight(5, 10)  # no games yet: as if level
    rng = np.random.default_rng(0)
    w = np.array([pfsp_weight(10, 10)] * 3 + [pfsp_weight(0, 10)])
    picks = [set(draw_without_replacement(rng, w, 2).tolist()) for _ in range(400)]
    assert all(len(p) == 2 for p in picks)  # without replacement
    assert sum(3 in p for p in picks) > 300  # the one it loses to is nearly always among them
    assert set(draw_without_replacement(rng, w[:1], 5).tolist()) == {0}  # fewer than asked: all


def test_tensorboard_gets_every_number_of_an_iteration_by_section_and_pilot():
    from clashai.train.ppo import tensorboard_scalars

    row = {"iteration": 7, "score": 0.6, "warmup": False, "entropy": 0.2, "new_thing": 3,
           "mirror_score": None, "piggies_abilities_per_minute": 1.3,
           "by_pilot": {"ppo5": {"games": 4, "score": 0.5, "plays_per_minute": 11.0},
                        "ppo3": {"games": 0, "score": None, "plays_per_minute": 9.0}}}
    assert tensorboard_scalars(row) == {
        "score/score": 0.6, "policy/entropy": 0.2, "other/new_thing": 3.0,
        "behaviour/piggies_abilities_per_minute": 1.3,
        "pilot/ppo5/games": 4.0, "pilot/ppo5/score": 0.5, "pilot/ppo5/plays_per_minute": 11.0,
        "pilot/ppo3/games": 0.0, "pilot/ppo3/plays_per_minute": 9.0}


def test_game_outcomes_reach_back_to_each_games_rows_and_leave_unfinished_games_unknown():
    from clashai.train.ppo import game_outcomes

    # Battle 0: a game lost at step 1, the restart at 2, then a game still going.
    # Battle 1: a game won at step 3.
    dones = np.array([[0, 0], [1, 0], [0, 0], [0, 1]], np.float32)
    results = np.array([[0, 0], [-1, 0], [0, 0], [0, 1]], np.float32)
    out = game_outcomes(dones, results)
    np.testing.assert_array_equal(out[:2, 0], [-1, -1])
    assert np.isnan(out[2:, 0]).all()
    np.testing.assert_array_equal(out[:, 1], [1, 1, 1, 1])


@pytest.fixture(scope="module")
def spec_and_batch():
    from clashai.model.spec import Spec
    from clashai.train.rows import Rows

    rows = Rows(ROWS)
    spec = Spec.from_metadata(rows.metadata)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(rows.n, 64, replace=False))
    return spec, rows.gather(idx, 80)


@needs_rows
def test_the_tower_potential_is_zero_when_even_and_signed_by_who_is_ahead(spec_and_batch):
    spec, _ = spec_and_batch
    h = np.zeros((3, spec.header_ints), np.int32)
    for side in ("own", "enemy"):
        for t in ("king", "left", "right"):
            h[:, spec.header[f"{side}_{t}_max_hp"][0]] = 1000
            h[:, spec.header[f"{side}_{t}_hp"][0]] = 1000
    h[1, spec.header["enemy_left_hp"][0]] = 0      # we took a princess tower
    h[2, spec.header["own_right_hp"][0]] = 400     # we are behind
    phi = tower_potential(h, spec, 0.5)
    np.testing.assert_allclose(phi, [0.0, 0.5 / 3, -0.5 * 600 / 3000], rtol=1e-6)


@needs_rows
def test_sampled_log_probabilities_equal_the_evaluated_ones_and_actions_are_legal(spec_and_batch):
    from clashai.model.net import Config, PolicyNet
    from clashai.model.spec import unpack_masks

    spec, b = spec_and_batch
    torch.manual_seed(0)
    net = PolicyNet(spec, Config(d=64, layers=2, heads=4, grid_channels=16)).eval()
    t = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in b.items()}
    mask = unpack_masks(t["masks"], spec.actions)
    with torch.no_grad():
        out = net(t["header"], t["entities"], t["valid"])
        actions, logp = sample(net, out, mask, torch.Generator().manual_seed(1))
        again, _ = evaluate_actions(net, out, mask, actions)
        value = critic(net, out, 0.1)
    assert mask[torch.arange(len(actions)), actions].all()
    torch.testing.assert_close(again, logp, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(value, out["value"].float(), rtol=1e-5, atol=1e-5)


def _deck(name, met=1):
    d = REFERENCE_DECKS[name]
    return PoolDeck(d.cards, tuple(d.slots(1)), met)


def test_the_league_draws_more_of_what_it_loses_to_and_of_its_neighbours():
    decks = [_deck("hog_26", 10), _deck("xbow", 10), _deck("golem", 10)]
    league = League(decks, uniform=0.5, share=6)
    np.testing.assert_allclose(league.probabilities(), [1 / 3] * 3)
    for _ in range(20):
        league.record(2, 0.0)  # loses to Golem
        league.record(0, 1.0)  # beats Hog 2.6
    p = league.probabilities()
    assert p[2] > p[1] > p[0] and abs(p.sum() - 1) < 1e-9
    again = League(decks, uniform=0.5)
    again.load_state_dict(league.state_dict())
    np.testing.assert_allclose(again.probabilities(), p)
    # Hog 2.6 and X-Bow share 6 of 8 cards in name only if they do: neighbours pool results.
    shared = len(set(decks[0].cards) & set(decks[1].cards))
    assert league.near[0, 1] == (shared >= 6)


@needs_rows
def test_the_opponent_pool_holds_no_held_out_deck():
    from clashai.train.league import opponent_decks

    decks, held = opponent_decks()
    assert decks and held > 0
    assert not any(is_held_out(d.cards) for d in decks)


def test_extra_decks_are_named_decks_never_held_out_with_shares_that_fit():
    from clashai.decks import EXTRA_DECKS
    from clashai.train.ppo import parse_extra_decks

    assert parse_extra_decks([]) == []
    assert parse_extra_decks(["mk_hero_balloon"]) == [("mk_hero_balloon", 0.2)]
    assert parse_extra_decks(["mk_hero_balloon:0.35"]) == [("mk_hero_balloon", 0.35)]
    for bad in (["no_such_deck"], ["mk_hero_balloon:0"], ["mk_hero_balloon:1.5"],
                ["mk_hero_balloon", "mk_hero_balloon"]):
        with pytest.raises(SystemExit):
            parse_extra_decks(bad)
    for deck in EXTRA_DECKS.values():
        assert not is_held_out(deck) and deck.name not in REFERENCE_DECKS
    # Evo Mega Knight, Hero Balloon, Evo Lumberjack: crforge's flags, evolution 1 and hero 2.
    assert EXTRA_DECKS["mk_hero_balloon"].slots(1) == [1, 2, 1, 0, 0, 0, 0, 0]


@pytest.mark.engine
def test_set_decks_changes_a_battles_next_game_only():
    from clashai.sim.env import make_vector

    hog, golem = REFERENCE_DECKS["hog_26"], REFERENCE_DECKS["golem"]
    with make_vector(2, 2) as v:
        s = v.schema
        names = list(v.vocabulary)
        deck = s.header["deck"]

        def seat1_deck(i):
            return sorted(names[int(x)] for x in v.observations[i, 1, deck])

        slots = PIGGIES_EQ.slots(s.slot_evolution)
        v.reset([1, 2], list(PIGGIES_EQ.cards), list(hog.cards), slots, hog.slots(s.slot_evolution))
        v.set_decks(0, list(PIGGIES_EQ.cards), list(golem.cards), slots,
                    golem.slots(s.slot_evolution))
        assert seat1_deck(0) == sorted(hog.cards)  # the game in play keeps its decks
        while not v.dones[0]:
            v.actions[:] = 0
            v.step()
        v.actions[:] = 0
        v.step()  # the restart
        assert v.infos[0, s.info["reset"]] == 1
        assert seat1_deck(0) == sorted(golem.cards) and seat1_deck(1) == sorted(hog.cards)
        with pytest.raises(ValueError):
            v.set_decks(0, ["Knight"] * 8, list(golem.cards))


# -- ppo7: the exact divergence, the behaviour limits, the critic's correction ---------------------

def test_exact_kl_matches_a_hand_computation_and_is_zero_for_the_same_policy():
    from clashai.train.anchor import NEG, exact_kl

    p = torch.tensor([[0.5, 0.25, 0.25, 0.0]])
    q = torch.tensor([[0.25, 0.25, 0.5, 0.0]])
    closed = torch.tensor([[False, False, False, True]])
    logp = torch.log(p).masked_fill(closed, NEG)
    logq = torch.log(q).masked_fill(closed, NEG)
    want = 0.5 * np.log(2) + 0.25 * np.log(0.5)
    assert exact_kl(logp, logq).item() == pytest.approx(want, abs=1e-6)
    assert exact_kl(logp, logp).item() == pytest.approx(0.0, abs=1e-7)
    # A closed choice adds nothing to the gradient either.
    logp = logp.clone().requires_grad_(True)
    exact_kl(logp, logq).backward()
    assert torch.isfinite(logp.grad).all()


def _limits():
    from clashai.train.anchor import Limits

    human = {"plays_per_min": {"p10": 8.0, "p50": 10.0, "p90": 12.0},
             "abilities_per_min": {"p10": 0.5, "p50": 1.0, "p90": 1.5},
             "full_elixir_share": {"p10": 0.0, "p50": 0.05, "p90": 0.1},
             "first_play_s": {"p10": 8.0, "p50": 10.0, "p90": 14.0},
             "card_share": {"Log": 0.1}}
    start = {m: {"p50": human[m]["p50"]} for m in human if m != "card_share"}
    start["card_share"] = {"Log": 0.1}
    limits = Limits()
    limits.set_bands(human, start, {}, ["Log"], 3.0, 240.0)
    return limits


def test_limits_bands_are_the_narrowed_human_range_scaled_by_training_against_the_exit_test():
    from clashai.train.anchor import Limits

    limits = _limits()
    assert limits.bands["plays_per_min"] == pytest.approx((8.4, 11.6))
    assert limits.bands["card:Log"] == pytest.approx((0.05 + 0.015, 0.2 - 0.015))
    # The starting model plays 20% faster in training than in its exit test: the band follows.
    human = {m: {"p10": 8.0, "p50": 10.0, "p90": 12.0} for m in
             ("plays_per_min", "abilities_per_min", "full_elixir_share", "first_play_s")}
    human["card_share"] = {}
    other = Limits()
    other.set_bands(human, {m: {"p50": 10.0} for m in human}, {"plays_per_min": 12.0}, [], 3.0,
                    240.0)
    assert other.bands["plays_per_min"] == pytest.approx((8.4 * 1.2, 11.6 * 1.2))


def test_a_limit_is_zero_inside_its_band_grows_outside_it_and_comes_back():
    limits = _limits()
    assert limits.update({"abilities_per_min": 1.0})["abilities_per_min"] == 0.0
    assert limits.reward("abilities_per_min") == 0.0
    seen = [limits.update({"abilities_per_min": 2.0})["abilities_per_min"] for _ in range(20)]
    assert seen[0] > 0 and all(b > a for a, b in itertools.pairwise(seen))
    assert limits.reward("abilities_per_min") < 0  # an ability now costs
    assert limits.update({"abilities_per_min": 0.1})["abilities_per_min"] < seen[-1]
    back = [limits.update({"abilities_per_min": 1.0})["abilities_per_min"] for _ in range(60)]
    assert abs(back[-1]) < 0.01  # the integral leaks away inside the band
    low = [limits.update({"plays_per_min": 5.0})["plays_per_min"] for _ in range(5)]
    assert low[-1] < 0 and limits.reward("plays_per_min") > 0  # too few plays: a play earns
    assert max(abs(x) for x in limits.update({"plays_per_min": -1e9}).values()) <= limits.cap
    restored = type(limits)()
    restored.load_state_dict(limits.state_dict())
    assert restored.multiplier == limits.multiplier and restored.bands == limits.bands


def test_limit_rewards_charge_each_counted_action():
    from clashai.train.anchor import limit_rewards

    limits = _limits()
    for _ in range(5):
        limits.update({"abilities_per_min": 3.0, "card:Log": 0.5, "first_play_s": 30.0})
    tiles, first_ability = 10, 41
    header = np.zeros((4, 3), np.int64)
    header[:, 0] = 7  # hand slot 0 holds card 7 ("Log" below)
    vocabulary = [f"c{i}" for i in range(10)]
    vocabulary[7] = "Log"
    actions = np.array([0, 1 + 3, first_ability, 0])  # wait, Log at tile 3, an ability, wait
    played = np.array([False, False, True, True])
    r = limit_rewards(limits, header, actions, played, np.array([0, 0, 0, 0]), 2, vocabulary,
                      tiles, first_ability)
    assert r[0] < 0  # a wait before the first play, while the first play is too late
    assert r[1] < 0  # a Log while Log is over its share
    assert r[2] < 0  # an ability while abilities are too many
    assert r[3] == 0


def test_the_critics_correction_starts_at_zero():
    from clashai.train.hidden import HiddenCorrection

    c = HiddenCorrection(vocab=20, d_match=8)
    hidden = torch.tensor([[1, 2, 3, 25, -1, 50_000]])
    assert c(torch.randn(1, 8), hidden).item() == 0.0
