"""Joint top-P test, seed pass and adaptive batch planner on top of the cell fit.

A game record is ``(i, d, j, e, y)``: model ``i`` holding deck ``d`` on seat 0 against model ``j``
holding deck ``e``; ``y`` is the seat-0 score. A planned pair is ``(i, d, j, e)``: two games on one
seed with the seats swapped.

Boards: ``"overall"`` (win rate against the field, own deck drawn from the meta), ``"best"`` (each
model's best deck) and one per deck (the deck's index). Each board proposes its top ``P`` from the
fit and is settled when the whole list holds, up to a tolerance ``eps`` per place, in at least
``1 - delta`` of the posterior draws.
"""
from __future__ import annotations

import numpy as np

from .cellfit import aggregate, field, fit, sig

HYPER = {"tau": 1.2, "sc": 1.0, "sv": 0.3}
"""prior scales of the deck offset b, the deck matchup c and the facing-deck term v"""

CFG = {
    "P": 3,          # places tested on every board
    "eps": 0.05,     # tolerance per place, in win rate against the field
    "delta": 0.05,   # a board is settled when its list holds in 1 - delta of the draws
    "S": 1200,       # posterior draws used for the test and the planner
    "G0": 10,        # seed games per cell before adaptive batches start
    "lamO": 0.25,    # share of an adaptive batch aimed at the Overall board while it is open
    "lamC": 0.15,    # ... at the Best Deck board; the rest goes to deck boards by meta share
    "gamma": 0.5,    # chance that the focal model is the list's entry rather than its rival
    "eta": 0.05,     # share of an adaptive batch played as uniformly random check games
    "batch": 1200,   # games per adaptive batch
}


def posterior(N: int, D: int, w, games, S: int, rng, hyper=HYPER) -> dict:
    """Fit and ``S`` Laplace draws. ``games`` is ``(i, d, j, e, y)`` as five sequences.
    Returns the fit ``f``, the drawn tables ``th``, ``c``, ``v`` and the board scores ``W`` per draw
    (``[S, N, D]``) and at the fit (``W0``)."""
    i, d, j, e, y = (np.asarray(x) for x in games)
    f = fit(N, D, w, *aggregate(i, d, j, e, y), cov=True, **hyper)
    L = f["L"]
    zs = rng.multivariate_normal(f["z"], f["Sigma_z"], S)
    un = [L.unpack(L.Z @ z) for z in zs]
    th = np.array([u["theta"] for u in un])
    c = np.array([u["c"] for u in un])
    v = np.array([u["v"] for u in un])
    W = np.empty((S, N, D))
    for a in range(0, S, 100):
        W[a:a + 100] = field(th[a:a + 100], c[a:a + 100], v[a:a + 100], w)["W"]
    return {"f": f, "th": th, "c": c, "v": v, "W": W, "W0": field(f["theta"], f["c"], f["v"], w)["W"]}


def boards(post: dict, w) -> dict:
    """board -> (scores per draw ``[S, N]``, scores at the fit ``[N]``)."""
    w = np.asarray(w, float) / np.sum(w)
    W, W0 = post["W"], post["W0"]
    out = {"overall": (W @ w, W0 @ w), "best": (W.max(2), W0.max(1))}
    for d in range(W.shape[2]):
        out[d] = (W[:, :, d], W0[:, d])
    return out


def joint(Sm: np.ndarray, m0: np.ndarray, P: int, eps: float) -> dict:
    """The joint test of one board. The proposed list is the top ``P`` at the fit. In each draw,
    place k's shortfall is how far the best model not placed above it leads the proposed entry.
    The list holds in a draw when no place falls short by more than ``eps``; ``pi`` is the share
    of draws in which it holds.

    Returns ``entries``, ``short`` (``[places, S]``), and per place and draw the ``focal`` entry
    and its ``rival``."""
    P = min(P, Sm.shape[1])
    el = [int(k) for k in np.argsort(-m0)[:P]]
    act = list(range(Sm.shape[1]))
    short, rival = [], []
    for ek in el:
        A = np.array(act)
        short.append(Sm[:, A].max(1) - Sm[:, ek])
        rival.append(A[Sm[:, A].argmax(1)])
        act.remove(ek)
    short, rival = np.array(short), np.array(rival)
    focal = np.repeat(np.array(el)[:, None], Sm.shape[0], 1)
    return {"entries": el, "short": short, "rival": rival, "focal": focal,
            "pi": float(np.mean(short.max(0) <= eps))}


def test_all(post: dict, w, cfg=CFG) -> dict:
    return {k: joint(Sm, m0, cfg["P"], cfg["eps"]) for k, (Sm, m0) in boards(post, w).items()}


test_all.__test__ = False  # not a unit test


def seed_plan(N: int, D: int, w, counts: np.ndarray, rng, cfg=CFG, strength=None) -> list[tuple]:
    """Pairs that bring every cell to ``G0`` games. ``counts[i, d]`` is the games already recorded
    for the cell. A cell's opponents cycle through the other models (in order of ``strength`` when
    given), so its seed games are spread over them; opponent decks are drawn from the meta, leaning
    to opponent cells that still need games themselves."""
    w = np.asarray(w, float) / np.sum(w)
    cnt = counts.astype(float).copy()
    plan = []
    order = np.argsort(-(strength if strength is not None else np.zeros(N)))
    ptr = rng.integers(0, N, size=(N, D))
    cells = [(i, d) for i in range(N) for d in range(D)]
    while True:
        need = [(i, d) for i, d in cells if cnt[i, d] < cfg["G0"]]
        if not need:
            break
        rng.shuffle(need)
        for i, d in need:
            if cnt[i, d] >= cfg["G0"]:
                continue
            while True:
                j = int(order[ptr[i, d] % N])
                ptr[i, d] += 1
                if j != i:
                    break
            under = np.array([cnt[j, h] < cfg["G0"] for h in range(D)], float)
            p = w * (1 + 3 * under)
            h = int(rng.choice(D, p=p / p.sum()))
            plan.append((i, d, j, h))
            cnt[i, d] += 2
            cnt[j, h] += 2
    return plan


def adaptive_plan(N: int, D: int, w, post: dict, tests: dict, n_pairs: int, rng, cfg=CFG):
    """``n_pairs`` pairs for the open boards. Each pair: draw an open board (Overall and Best Deck
    by ``lamO`` and ``lamC``, deck boards by meta share), a posterior draw in which its list fails,
    a failing place, and the focal model (the entry or its rival). The opponent's deck comes from
    the meta; the focal model's deck and the opponent are drawn in proportion to
    ``Cov(F, p)^2 / (m (1 - m))``, the expected reduction in the variance of the disputed gap ``F``
    from one more game with win probability ``p`` (mean ``m``). A share ``eta`` of the pairs are
    uniformly random check games. Returns the pairs and how many went to each board."""
    w = np.asarray(w, float) / np.sum(w)
    S = post["W"].shape[0]
    B = boards(post, w)
    th, c, v = post["th"], post["c"], post["v"]
    open_b = [k for k, t in tests.items() if t["pi"] < 1 - cfg["delta"]]
    if not open_b:
        return [], {}
    bw = np.array([cfg["lamO"] if k == "overall" else cfg["lamC"] if k == "best"
                   else (1 - cfg["lamO"] - cfg["lamC"]) * w[k] for k in open_b])
    bw /= bw.sum()
    plan, why = [], {}
    for _ in range(n_pairs):
        if rng.random() < cfg["eta"]:
            i, j = rng.choice(N, 2, replace=False)
            plan.append((int(i), int(rng.integers(D)), int(j), int(rng.choice(D, p=w))))
            why["check"] = why.get("check", 0) + 1
            continue
        k = open_b[rng.choice(len(open_b), p=bw)]
        t = tests[k]
        Sm = B[k][0]
        fail = np.flatnonzero(t["short"].max(0) > cfg["eps"])
        s = int(rng.choice(fail))
        places = np.flatnonzero(t["short"][:, s] > cfg["eps"])
        pl = int(rng.choice(places))
        a, b = int(t["focal"][pl, s]), int(t["rival"][pl, s])
        i = a if rng.random() < cfg["gamma"] else b
        F = Sm[:, a] - Sm[:, b]
        Fc = F - F.mean()
        h = int(rng.choice(D, p=w))
        ds = [k] if isinstance(k, (int, np.integer)) else list(range(D))
        # p[s, d, j]: the focal model i holding d against model j holding h
        lg = (th[:, i, ds][:, :, None] - th[:, :, h][:, None, :] + c[:, ds, h][:, :, None]
              + v[:, i, h][:, None, None] - v[:, :, ds].transpose(0, 2, 1))
        p = sig(lg)
        m = p.mean(0)
        cov = np.einsum("s,sdj->dj", Fc, p - m) / S
        V = cov ** 2 / np.maximum(m * (1 - m), 1e-6)
        V[:, i] = 0
        if V.sum() <= 0:
            V = np.ones_like(V)
            V[:, i] = 0
        g = int(rng.choice(V.size, p=(V / V.sum()).ravel()))
        d, j = int(ds[g // N]), g % N
        plan.append((i, d, j, h))
        why[str(k)] = why.get(str(k), 0) + 1
    return plan, why


def simulate(plan, truth: np.ndarray, rng) -> list[tuple]:
    """Play planned pairs against a ground truth ``P[i, d, j, h]`` (for tests and dry runs)."""
    out = []
    for i, d, j, h in plan:
        out.append((i, d, j, h, float(rng.random() < truth[i, d, j, h])))
        out.append((j, h, i, d, float(rng.random() < truth[j, h, i, d])))
    return out
