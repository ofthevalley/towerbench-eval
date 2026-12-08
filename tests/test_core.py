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


def test_plan_fixed_deck_follows_entry():
    plan = [("a", "spec", 2), ("b", "spec", 1), ("a", "b", 1)]
    games = SC.build_plan("r", b"k" * 32, "x", plan, 200, None, {"spec": "hog-2.6"})
    assert len(games) == 8
    for g in games:
        if "spec" in g.seats:
            assert g.decks[g.seats.index("spec")] == "hog-2.6"
        assert all(isinstance(d, int) for s, d in zip(g.seats, g.decks) if s != "spec")
    # the opponents' draws do not depend on how the entry's deck is named (runs before 6 Dec
    # 2026 named it by a pool id)
    old = SC.build_plan("r", b"k" * 32, "x", plan, 200, None, {"spec": 3})
    assert [g.seed for g in old] == [g.seed for g in games]
    assert [[d for s, d in zip(g.seats, g.decks) if s != "spec"] for g in old] ==         [[d for s, d in zip(g.seats, g.decks) if s != "spec"] for g in games]
    assert SC.GameSpec.from_json(games[0].to_json()) == games[0]
    # in a specialist pair game 1 swaps bots with their decks; the opponent keeps its draw
    g0, g1 = games[0], games[1]
    assert g0.seats == ("a", "spec") and g1.seats == ("spec", "a")
    assert g1.decks == (g0.decks[1], g0.decks[0]) and g0.seed == g1.seed
    # a pair without an entry keeps the decks on their seats, as in build
    h0, h1 = games[6], games[7]
    assert h0.decks == h1.decks and h1.seats == ("b", "a")
    # the plan's matchups of a plain pair are the round robin's
    rr = SC.build("r", b"k" * 32, "x", ["a", "b"], 200, matchups=1)
    assert [h0, h1] == rr


def test_plan_mirror_fixed_entries_meet():
    plan = [("a", "b", 2)]
    fixed = {"a": "hog-2.6", "b": "hog-alt"}
    try:
        SC.build_plan("r", b"k" * 32, "x", plan, 200, None, fixed)
        raise AssertionError("two fixed entries met outside a mirror run")
    except ValueError:
        pass
    games = SC.build_plan("r", b"k" * 32, "x", plan, 200, None, fixed, mirror=True)
    assert len(games) == 4
    for g in games:
        assert g.decks == tuple(fixed[s] for s in g.seats)
    assert games[1].seats == ("b", "a") and games[0].seed == games[1].seed


def test_plan_rejects_two_entries_and_order():
    import pytest
    with pytest.raises(ValueError):
        SC.build_plan("r", b"k" * 32, "x", [("s1", "s2", 1)], 200, None, {"s1": 1, "s2": 2})
    with pytest.raises(ValueError):
        SC.build_plan("r", b"k" * 32, "x", [("b", "a", 1)], 200)


def test_allocate_sums_and_spreads():
    alloc = SC.allocate(76, {"x": 0.25, "y": 0.24, "z": 0.10, "w": 0.01})
    assert sum(alloc.values()) == 76
    assert alloc["x"] >= alloc["y"] > alloc["z"] > alloc["w"] >= 0


def test_prior_makes_perfect_record_finite_and_small_effect():
    games = [("a", "b", 1.0)] * 10 + [("b", "c", 0.5)] * 40 + [("a", "c", 0.7)] * 0
    r = RT.fit(games, anchor=None)
    assert all(np.isfinite(list(r.values())))
    rng = np.random.default_rng(2)
    true = {"a": 1150.0, "b": 1000.0, "c": 850.0}
    many = []
    for x in true:
        for y in true:
            if x < y:
                for _ in range(150):
                    p = 1 / (1 + 10 ** ((true[y] - true[x]) / 400))
                    many.append((x, y, float(rng.random() < p)))
    plain = RT.fit(many, anchor=None, prior_sd=None, pair_cap=None)
    weak = RT.fit(many, anchor=None)
    assert max(abs(plain[k] - weak[k]) for k in true) < 3


def test_pair_cap_limits_heavy_pair():
    # a~b played 5000 times at 50%, c beat a 150 of 200: c's rating must not be dragged by the cap'd pair
    games = [("a", "b", 0.5)] * 5000 + [("c", "a", 1.0)] * 150 + [("c", "a", 0.0)] * 50 + \
            [("c", "b", 1.0)] * 150 + [("c", "b", 0.0)] * 50
    w = RT.pair_weights(games, 200)
    assert abs(w[:5000].sum() - 200) < 1e-9 and abs(w[5000:].sum() - 400) < 1e-9


def test_fit_fixed_recovers_and_freezes():
    rng = np.random.default_rng(3)
    frozen = {"g1": 1200.0, "g2": 1000.0, "g3": 800.0}
    true = 1100.0
    games = []
    for g, rg in frozen.items():
        for _ in range(3000):
            p = 1 / (1 + 10 ** ((rg - true) / 400))
            games.append(("spec", g, float(rng.random() < p)) if rng.random() < 0.5 else
                         (g, "spec", float(rng.random() >= p)))
    games += [("g1", "g2", 1.0)] * 10  # ignored: two frozen bots
    r = RT.fit_fixed(games, frozen, ["spec"], pair_cap=None)
    assert abs(r["spec"] - true) < 15


def test_specialist_decks_apart_from_pool():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    pool = SC.load_pool(root / "pool" / "decks.json")
    spec = SC.load_specialist_decks(root / "pool" / "specialist_decks.json", pool)
    assert spec and all(d["archetype"] for d in spec.values())
    decks = SC.Decks(pool, spec)
    assert decks[3] is pool[2]
    for name, d in spec.items():
        assert decks[name] is d
        if d.get("pool_deck") is not None:  # same cards as the pool deck it names
            assert decks[d["pool_deck"]]["crforge"] == d["crforge"]


def test_pool_archetypes_cover_pool_and_agree_with_specialist_decks():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    pool = SC.load_pool(root / "pool" / "decks.json")
    arch = json.loads((root / "pool" / "deck_archetypes.json").read_text(encoding="utf-8"))["archetypes"]
    assert sorted(map(int, arch)) == list(range(1, len(pool) + 1))
    assert all(a["archetype"] for a in arch.values())
    spec = SC.load_specialist_decks(root / "pool" / "specialist_decks.json", pool)
    for name, d in spec.items():
        if d.get("pool_deck") is not None:
            a = arch[str(d["pool_deck"])]
            assert (d["archetype"], d.get("subarchetype")) == (a["archetype"], a["subarchetype"]), name


def test_bootstrap_fixed_brackets_estimate():
    rng = np.random.default_rng(3)
    frozen = {"a": 900.0, "b": 1000.0, "c": 1100.0}
    true = 1050.0
    recs = []
    for o, ro in frozen.items():
        p = 1 / (1 + 10 ** ((ro - true) / 400))
        for k in range(40):
            for g in range(2):
                s = float(rng.random() < p)
                seats = ["spec", o] if g == 0 else [o, "spec"]
                recs.append({"seats": seats, "matchup": f"{o}#{k}", "score_seat0": s if g == 0 else 1 - s})
    est = RT.fit_fixed(RT.outcomes(recs), frozen, ["spec"])["spec"]
    lo, hi = RT.bootstrap_fixed(recs, frozen, ["spec"], iters=200)["spec"]
    assert lo < est < hi and hi - lo < 200
