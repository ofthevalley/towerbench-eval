"""Pure-Python checks of the cell rating, the joint top-P test and the planner (no engine)."""

import json
from pathlib import Path

import numpy as np

from towerbench import cellfit as CF
from towerbench import cells as CE
from towerbench import topp as TP

SET = Path(__file__).resolve().parent.parent / "pool" / "cells" / "season90.json"


def truth(N, D, w, rng):
    """Tables that satisfy the model's constraints."""
    L = CF.Layout(N, D, w)
    z = np.concatenate([rng.normal(0, s, sl.stop - sl.start) for sl, s in zip(L.zslices, (1.0, 0.6, 0.5, 0.3))])
    return L, L.unpack(L.Z @ z)


def all_games(N, D, t, n, rng):
    i, d, j, e = (x.ravel() for x in np.meshgrid(*(np.arange(k) for k in (N, D, N, D)), indexing="ij"))
    keep = i < j
    i, d, j, e = i[keep], d[keep], j[keep], e[keep]
    p = CF.predict(t, i, d, j, e)
    return i, d, j, e, rng.binomial(n, p).astype(float), np.full(len(i), float(n))


def test_constraints_and_antisymmetry():
    rng = np.random.default_rng(0)
    N, D = 5, 4
    w = np.array([4.0, 3.0, 2.0, 1.0])
    L, t = truth(N, D, w, rng)
    wn = w / w.sum()
    assert abs(t["a"].sum()) < 1e-9
    assert np.allclose(t["c"], -t["c"].T) and np.allclose(t["c"] @ wn, 0)
    assert np.allclose(t["v"] @ wn, 0) and np.allclose(t["v"].sum(0), 0)
    F = CF.field(t["theta"], t["c"], t["v"], w)
    P = F["P"]
    off = ~np.eye(N, dtype=bool)
    assert np.allclose((P + P.transpose(2, 3, 0, 1))[off[:, None, :, None].repeat(D, 1).repeat(D, 3)], 1)
    assert np.allclose(F["pbar"] + F["pbar"].T, 1)
    assert np.allclose(F["O"], F["W"] @ wn)


def test_fit_recovers_truth_and_board_scores():
    rng = np.random.default_rng(1)
    N, D = 5, 4
    w = np.array([4.0, 3.0, 2.0, 1.0])
    _, t = truth(N, D, w, rng)
    f = CF.fit(N, D, w, *all_games(N, D, t, 400, rng))
    assert np.abs(f["theta"] - t["theta"]).max() < 0.35
    assert np.abs(f["c"] - t["c"]).max() < 0.3
    W = CF.field(f["theta"], f["c"], f["v"], w)["W"]
    assert np.abs(W - CF.field(t["theta"], t["c"], t["v"], w)["W"]).max() < 0.03


def test_aggregate_orients_and_counts_draws():
    i, d, j, e, wins, n = CF.aggregate([0, 1, 0], [0, 1, 0], [1, 0, 1], [1, 0, 1], [1.0, 1.0, 0.5])
    assert (list(i), list(d), list(j), list(e)) == ([0], [0], [1], [1])
    assert wins[0] == 1.5 and n[0] == 3


def test_elo_display():
    assert CF.elo(0.5, 0.5) == 1200
    assert abs(CF.elo(10 / 11, 0.5) - 1600) < 1e-9


def test_joint_test_tolerance():
    rng = np.random.default_rng(2)
    m0 = np.array([0.80, 0.78, 0.60, 0.40])
    Sm = m0 + rng.normal(0, 0.01, (2000, 4))
    strict = TP.joint(Sm, m0, 3, 0.0)
    assert strict["entries"] == [0, 1, 2]
    assert 0.02 < strict["pi"] < 0.98          # places 1 and 2 swap in some draws
    assert TP.joint(Sm, m0, 3, 0.05)["pi"] > 0.99
    assert strict["short"].shape == (3, 2000)


def test_seed_pass_covers_every_cell():
    rng = np.random.default_rng(3)
    N, D = 4, 3
    cfg = {**TP.CFG, "G0": 6}
    plan = TP.seed_plan(N, D, np.ones(D), np.zeros((N, D)), rng, cfg)
    cnt = np.zeros((N, D))
    for i, d, j, h in plan:
        assert i != j
        cnt[i, d] += 2
        cnt[j, h] += 2
    assert cnt.min() >= 6
    assert TP.seed_plan(N, D, np.ones(D), cnt, rng, cfg) == []


def test_loop_settles_on_synthetic_truth():
    rng = np.random.default_rng(4)
    N, D = 5, 3
    w = np.array([3.0, 2.0, 1.0])
    _, t = truth(N, D, w, rng)
    P = CF.field(t["theta"], t["c"], t["v"], w)["P"]
    cfg = {**TP.CFG, "G0": 8, "S": 300, "eps": 0.10, "batch": 200}
    recs = TP.simulate(TP.seed_plan(N, D, w, np.zeros((N, D)), rng, cfg), P, rng)
    for _ in range(8):
        post = TP.posterior(N, D, w, list(zip(*recs)), cfg["S"], rng)
        tests = TP.test_all(post, w, cfg)
        plan, why = TP.adaptive_plan(N, D, w, post, tests, cfg["batch"] // 2, rng, cfg)
        if not plan:
            break
        assert len(plan) == cfg["batch"] // 2 and all(i != j for i, d, j, h in plan)
        recs += TP.simulate(plan, P, rng)
    true_O = CF.field(t["theta"], t["c"], t["v"], w)["O"]
    top = tests["overall"]["entries"]
    assert true_O[top[0]] >= np.sort(true_O)[-1] - 0.10


def test_set_file_and_step(tmp_path):
    S = CE.load_set(SET)
    N, D = len(S["ids"]), len(S["decks"])
    assert (N, D) == (13, 20) and np.allclose(S["w"], 1 / D)      # no shares in the repository: equal weights
    assert all("share" not in d for d in S["decks"])
    sh = tmp_path / "shares.json"
    sh.write_text(json.dumps({d["slug"]: k + 1 for k, d in enumerate(S["decks"])}), encoding="utf-8")
    w = CE.load_set(SET, sh)["w"]
    assert abs(w.sum() - 1) < 1e-12 and abs(w[1] / w[0] - 2) < 1e-12
    for d in S["decks"]:
        assert len(d["cards"]) == 8 and len(d["crforge"]["cards"]) == 8 and len(d["crforge"]["forms"]) == 8
    status, plan = CE.plan_step(S, [], 1, 400)
    assert status["kind"] == "seed" and len(plan) == 200
    ts = CE.tasks(S, plan, 1)
    assert sum(p[4] for t in ts for p in t["pairs"]) == 200
    games = CE.game_specs(ts[0]["pairs"], "r", ts[0]["tag"], ts[0]["seed"])
    g0, g1 = games[0], games[1]
    assert g0.seed == g1.seed and g0.seats == g1.seats[::-1] and g0.decks == g1.decks[::-1]
    # records written the runner's way are read back onto the same cells
    f = tmp_path / "g.jsonl"
    f.write_text("\n".join(json.dumps({"seats": list(g.seats), "decks": list(g.decks), "score_seat0": 1.0, "fault": None})
                           for g in games) + "\n", encoding="utf-8")
    recs, faults, total = CE.load_games(S, [str(f)])
    assert len(recs) == total == len(games) and faults == 0
    n, wins = CE.counts(S, recs)
    assert n.sum() == 2 * len(games) and wins.sum() == len(games)
