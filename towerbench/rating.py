"""Bradley-Terry ratings: a maximum-likelihood fit over all games.

P(i beats j) = 1 / (1 + 10 ** ((R_j - R_i) / 400)); a draw counts as half a win for each side;
ratings are shifted so the anchor bot (rules.ANCHOR_BOT) sits at rules.ANCHOR_RATING, or so the mean
is 1000 when no anchor is given. Games with no result (cut short or faulted) are left out of the fit
and counted apart.

Since 5 Dec 2026 (rules.PRIOR_SD, rules.PAIR_CAP) the fit has
- a weak prior: each rating ~ N(mean, 400^2), worth under one game, so a bot that won or lost every
  game still gets a finite rating; and
- a pair cap: a pair with n games counts as min(n, 200) games (each game weighs min(n, 200) / n), so
  a pair played very often cannot dominate the fit and a newcomer's 200 placement games move it fully.
With ``prior_sd=None`` and ``pair_cap=None`` it is the plain fit of runs 1-4 (which then needs every
bot to have won and lost something).

``fit_fixed`` rates specialist entries against frozen ratings: each entry's rating is fitted from its
games against bots whose ratings are held fixed, so the entries never move the frozen board.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .rules import (ANCHOR_BOT, ANCHOR_RATING, ELO_MEAN, ELO_SCALE, MAX_LATE_SHARE, PAIR_CAP, PLACEMENT_GAMES,
                    PRIOR_SD)

K = math.log(10) / ELO_SCALE


def outcomes(records: list[dict]) -> list[tuple[str, str, float]]:
    """(seat-0 bot, seat-1 bot, seat-0 score) of every game with a result."""
    out = []
    for r in records:
        if r["score_seat0"] is None:
            continue
        out.append((r["seats"][0], r["seats"][1], float(r["score_seat0"])))
    return out


def pair_weights(games: list[tuple[str, str, float]], cap: float | None) -> np.ndarray:
    """Each game's weight under the pair cap: min(n, cap) / n for a pair with n games."""
    if cap is None:
        return np.ones(len(games))
    n = defaultdict(int)
    for g in games:
        n[tuple(sorted(g[:2]))] += 1
    return np.array([min(n[k], cap) / n[k] for k in (tuple(sorted(g[:2])) for g in games)], float)


def fit(games: list[tuple[str, str, float]], bots: list[str] | None = None,
        tol: float = 1e-12, max_iter: int = 200, anchor: str | None = ANCHOR_BOT,
        anchor_rating: float = ANCHOR_RATING, prior_sd: float | None = PRIOR_SD,
        pair_cap: float | None = PAIR_CAP) -> dict[str, float]:
    bots = sorted(bots or {b for g in games for b in g[:2]})
    idx = {b: i for i, b in enumerate(bots)}
    n = len(bots)
    a = np.array([idx[g[0]] for g in games])
    b = np.array([idx[g[1]] for g in games])
    s = np.array([g[2] for g in games])
    w = pair_weights(games, pair_cap)
    total = np.zeros(n)
    played = np.zeros(n)
    np.add.at(total, a, s)
    np.add.at(total, b, 1 - s)
    np.add.at(played, a, 1)
    np.add.at(played, b, 1)
    for i, bot in enumerate(bots):
        if played[i] == 0:
            raise ValueError(f"{bot} has no games with a result")
        if prior_sd is None and (total[i] == 0 or total[i] == played[i]):
            raise ValueError(f"{bot} scored {total[i]:g} of {played[i]:g}: no finite maximum")
    lam = 0.0 if prior_sd is None else 1.0 / (prior_sd * K) ** 2
    theta = np.zeros(n)

    def loglik(t):
        d = t[a] - t[b]
        return float(np.sum(w * (s * -np.logaddexp(0, -d) + (1 - s) * -np.logaddexp(0, d)))
                     - 0.5 * lam * np.sum(t * t))

    ll = loglik(theta)
    for _ in range(max_iter):
        d = theta[a] - theta[b]
        p = 1 / (1 + np.exp(-d))
        r = w * (s - p)
        grad = np.zeros(n)
        np.add.at(grad, a, r)
        np.add.at(grad, b, -r)
        grad -= lam * theta
        q = w * p * (1 - p)
        H = np.zeros((n, n))
        np.add.at(H, (a, a), -q)
        np.add.at(H, (b, b), -q)
        np.add.at(H, (a, b), q)
        np.add.at(H, (b, a), q)
        H -= lam * np.eye(n)
        if lam:
            step = np.linalg.solve(-H, grad)
        else:
            # Fix the gauge: the step is taken in the space of mean-zero ratings.
            step = np.linalg.lstsq(-H + np.ones((n, n)) / n, grad, rcond=None)[0]
            step -= step.mean()
        t = 1.0
        while True:
            new = theta + t * step
            new_ll = loglik(new)
            if new_ll >= ll - 1e-12 or t < 1e-6:
                break
            t /= 2
        theta, old = new, ll
        ll = new_ll
        if np.max(np.abs(t * step)) < tol or abs(ll - old) < tol:
            break
    if anchor is not None and anchor in idx:
        return {bot: float(anchor_rating + (theta[i] - theta[idx[anchor]]) / K) for i, bot in enumerate(bots)}
    theta -= theta.mean()
    return {bot: float(ELO_MEAN + theta[i] / K) for i, bot in enumerate(bots)}


def fit_fixed(games: list[tuple[str, str, float]], frozen: dict[str, float], entries: list[str] | None = None,
              prior_sd: float | None = PRIOR_SD, pair_cap: float | None = PAIR_CAP,
              prior_mean: float | None = None, tol: float = 1e-10, max_iter: int = 100) -> dict[str, float]:
    """Ratings of ``entries`` (default: every bot not in ``frozen``) from their games against frozen
    bots, whose ratings stay as given. Games between two entries or two frozen bots are ignored. The
    prior is centred on ``prior_mean`` (default: the mean frozen rating)."""
    mean = float(np.mean(list(frozen.values()))) if prior_mean is None else prior_mean
    entries = sorted(entries or {b for g in games for b in g[:2] if b not in frozen})
    out = {}
    lam = 0.0 if prior_sd is None else 1.0 / (prior_sd * K) ** 2
    for e in entries:
        opp_ids, opp, s = [], [], []
        for x, y, sc in games:
            if x == e and y in frozen:
                opp_ids.append(y), opp.append(frozen[y]), s.append(sc)
            elif y == e and x in frozen:
                opp_ids.append(x), opp.append(frozen[x]), s.append(1.0 - sc)
        if not s:
            raise ValueError(f"{e} has no games with a result against the frozen bots")
        o, s = K * np.array(opp), np.array(s)
        w = pair_weights([(e, y, 0.0) for y in opp_ids], pair_cap)
        if prior_sd is None and (s.sum() == 0 or s.sum() == len(s)):
            raise ValueError(f"{e} scored {s.sum():g} of {len(s)}: no finite maximum")
        m = K * mean
        x = m
        for _ in range(max_iter):
            p = 1 / (1 + np.exp(-(x - o)))
            grad = np.sum(w * (s - p)) - lam * (x - m)
            curv = np.sum(w * p * (1 - p)) + lam
            step = grad / curv
            x += step
            if abs(step) < tol:
                break
        out[e] = float(x / K)
    return out


def summary(records: list[dict], ratings: dict[str, float]) -> list[dict]:
    """Per-bot counts. ``late_share`` is the bot's late decisions over its decisions in games
    played with the deadline enforced (``None`` when it has none: records from before the deadline,
    or played with it off); ``over_late_limit`` marks a share above ``MAX_LATE_SHARE``, which keeps
    the bot off the published list."""
    rows = defaultdict(lambda: {"games": 0, "wins": 0, "draws": 0, "losses": 0, "no_result": 0,
                                "crowns_for": 0, "crowns_against": 0})
    timed = defaultdict(lambda: {"decisions": 0, "late": 0, "ms_sum": 0.0, "ms_max": None})
    for r in records:
        for seat in (0, 1):
            if r.get("deadline_ms") is not None and "decisions" in r:
                tm = timed[r["seats"][seat]]
                n = int(r["decisions"][seat])
                tm["decisions"] += n
                tm["late"] += int(r["late"][seat])
                lat = r["latency_ms"][seat]
                if n and lat["mean"] is not None:
                    tm["ms_sum"] += lat["mean"] * n
                    tm["ms_max"] = lat["max"] if tm["ms_max"] is None else max(tm["ms_max"], lat["max"])
            row = rows[r["seats"][seat]]
            row["games"] += 1
            row["crowns_for"] += r["crowns"][seat]
            row["crowns_against"] += r["crowns"][1 - seat]
            if r["result"] == "draw":
                row["draws"] += 1
            elif r["result"] == f"seat{seat}":
                row["wins"] += 1
            elif r["result"] == f"seat{1 - seat}":
                row["losses"] += 1
            else:
                row["no_result"] += 1
    out = []
    for bot, rating in sorted(ratings.items(), key=lambda kv: -kv[1]):
        row = dict(rows[bot])
        counted = row["wins"] + row["draws"] + row["losses"]
        row["score"] = round((row["wins"] + 0.5 * row["draws"]) / counted, 4) if counted else None
        tm = timed.get(bot)
        n = tm["decisions"] if tm else 0
        row["decisions_timed"] = n
        row["late"] = tm["late"] if tm else 0
        row["late_share"] = round(tm["late"] / n, 5) if n else None
        row["latency_ms_mean"] = round(tm["ms_sum"] / n, 2) if n else None
        row["latency_ms_max"] = tm["ms_max"] if n else None
        row["over_late_limit"] = bool(n and tm["late"] / n > MAX_LATE_SHARE)
        row["provisional"] = counted < PLACEMENT_GAMES
        out.append({"bot": bot, "rating": round(rating, 1), **row})
    return out


def head_to_head(records: list[dict]) -> dict[str, dict[str, list[float]]]:
    """For each bot and opponent: [score, games with a result]."""
    h: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    for a, b, s in outcomes(records):
        h[a][b][0] += s
        h[a][b][1] += 1
        h[b][a][0] += 1 - s
        h[b][a][1] += 1
    return {k: dict(v) for k, v in h.items()}


def bootstrap(records: list[dict], iters: int = 1000, seed: int = 0, anchor: str | None = ANCHOR_BOT,
              anchor_rating: float = ANCHOR_RATING, prior_sd: float | None = PRIOR_SD,
              pair_cap: float | None = PAIR_CAP) -> dict[str, list[float]]:
    """95% percentile intervals, resampling matchups (both games together) within each pair, fitted
    with the same model as the ratings (``prior_sd``, ``pair_cap``). A matchup is keyed by its run and id:
    every run numbers its matchups from 000."""
    by_pair: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_pair[tuple(sorted(r["seats"]))][(r.get("run"), r["matchup"])].append(r)
    rng = np.random.default_rng(seed)
    samples = defaultdict(list)
    for _ in range(iters):
        recs = []
        for matchups in by_pair.values():
            keys = list(matchups)
            for k in rng.integers(0, len(keys), len(keys)):
                recs.extend(matchups[keys[k]])
        try:
            r = fit(outcomes(recs), anchor=anchor, anchor_rating=anchor_rating, prior_sd=prior_sd,
                    pair_cap=pair_cap)
        except ValueError:
            continue
        for bot, x in r.items():
            samples[bot].append(x)
    return {bot: [round(float(np.percentile(x, 2.5)), 1), round(float(np.percentile(x, 97.5)), 1)]
            for bot, x in samples.items()}


def bootstrap_fixed(records: list[dict], frozen: dict[str, float], entries: list[str], iters: int = 1000,
                    seed: int = 0, prior_sd: float | None = PRIOR_SD,
                    pair_cap: float | None = PAIR_CAP) -> dict[str, list[float]]:
    """95% percentile intervals of specialist entries fitted against frozen ratings (``fit_fixed``),
    resampling matchups (both games together) within each pair. The frozen ratings are held fixed, so
    the interval covers the entry's own games only, not the uncertainty of the generalist board."""
    by_pair: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if set(r["seats"]) & set(entries):
            by_pair[tuple(sorted(r["seats"]))][(r.get("run"), r["matchup"])].append(r)
    rng = np.random.default_rng(seed)
    samples = defaultdict(list)
    for _ in range(iters):
        recs = []
        for matchups in by_pair.values():
            keys = list(matchups)
            for k in rng.integers(0, len(keys), len(keys)):
                recs.extend(matchups[keys[k]])
        r = fit_fixed(outcomes(recs), frozen, entries, prior_sd=prior_sd, pair_cap=pair_cap)
        for bot in entries:
            samples[bot].append(r[bot])
    return {bot: [round(float(np.percentile(x, 2.5)), 1), round(float(np.percentile(x, 97.5)), 1)]
            for bot, x in samples.items()}
