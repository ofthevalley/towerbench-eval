"""Pure-Python checks (no engine): seeds, schedule and the rating fit."""

import numpy as np

from towerbench import rating as RT
from towerbench import schedule as SC
from towerbench import seeds as S


def test_uniform_and_seed():
    salt = bytes(range(32))
    assert S.game_seed(salt, "r", "x", "m") == S.game_seed(salt, "r", "x", "m")
    assert -(2**31) <= S.game_seed(salt, "r", "x", "m") < 2**31
    counts = np.bincount([S.uniform(salt, f"t/{i}", 7) for i in range(7000)], minlength=7)
    assert counts.min() > 850


def test_schedule_swap():
    games = SC.build("r", b"k" * 32, "x", ["b", "a", "c"], 200, matchups=3)
    assert len(games) == 3 * 3 * 2
    g0, g1 = games[0], games[1]
    assert g0.seed == g1.seed and g0.decks == g1.decks
    assert g0.seats == ("a", "b") and g1.seats == ("b", "a")
    # adding a bot leaves earlier pairs' games unchanged
    more = SC.build("r", b"k" * 32, "x", ["a", "b", "c", "d"], 200, matchups=3)
    assert [g for g in more if "d" not in g.pair] == games
    new = SC.build("r", b"k" * 32, "x", ["a", "b", "c", "d"], 200, matchups=3,
                   exclude_pairs={p for p in SC.pairs_of(["a", "b", "c"])})
    assert all("d" in g.pair for g in new) and len(new) == 3 * 3 * 2


def test_fit_recovers():
    rng = np.random.default_rng(1)
    true = {"a": 1200.0, "b": 1000.0, "c": 800.0}
    games = []
    for x in true:
        for y in true:
            if x < y:
                for _ in range(4000):
                    p = 1 / (1 + 10 ** ((true[y] - true[x]) / 400))
                    games.append((x, y, float(rng.random() < p)))
    r = RT.fit(games)
    assert abs(np.mean(list(r.values())) - 1000) < 1e-6
    for k in true:
        assert abs(r[k] - true[k]) < 20


def test_weighted_deck_draw():
    salt = b"\x01" * 32
    weights = [5, 3, 1, 1]
    counts = [0] * 4
    n = 20000
    for k in range(n):
        i = S.deck_index_weighted(salt, "t", "none", f"m{k}", "bot", weights)
        counts[i] += 1
    for c, w in zip(counts, weights):
        assert abs(c / n - w / 10) < 0.015
    # deterministic, and a separate stream from the v1 uniform draw
    assert S.deck_index_weighted(salt, "t", "none", "m0", "bot", weights) == \
        S.deck_index_weighted(salt, "t", "none", "m0", "bot", weights)


def test_schedule_v1_unchanged_and_v2_weighted():
    salt = b"\x02" * 32
    bots = ["a", "b", "c"]
    v1 = SC.build("r", salt, "none", bots, 4, matchups=3)
    again = SC.build("r", salt, "none", bots, 4, matchups=3, weights=None)
    assert [g.to_json() for g in v1] == [g.to_json() for g in again]
    v2 = SC.build("r", salt, "none", bots, 4, matchups=200, weights=[1, 1, 1, 997])
    share4 = sum(d == 4 for g in v2 for d in g.decks) / (2 * len(v2))
    assert share4 > 0.97
    for g0, g1 in zip(v2[::2], v2[1::2]):
        assert g0.decks == g1.decks and g0.seats == g1.seats[::-1]
