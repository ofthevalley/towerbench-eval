"""One Bradley–Terry parameter per observed (bot, deck). No cross-deck prior."""
from collections import defaultdict

import numpy as np

from . import local_fit as lf


def _solve(edges, size, sa, iters):
    """Damped Newton. Index size denotes a fixed endpoint with its logit in offset."""
    if not np.isfinite(sa) or sa <= 0:
        raise ValueError("Invalid BT prior scale")
    if not edges:
        return np.zeros(0), np.zeros((0, 0))
    a, b, offset, y = map(np.asarray, zip(*edges))
    prec = 1 / sa**2

    def logits(x):
        t = np.append(x, 0.)
        return t[a] - t[b] + offset

    def loss(x):
        z = logits(x)
        return (np.logaddexp(0., z) - y * z).sum() + .5 * prec * (x @ x)

    x = np.zeros(size)
    for _ in range(iters + 1):
        p = lf._sig(logits(x))
        v = p * (1 - p)
        h = np.zeros((size + 1, size + 1))
        np.add.at(h, (a, b), -v)
        h += h.T.copy()
        h[np.diag_indices_from(h)] += np.bincount(a, v, size+1) + np.bincount(b, v, size+1) + prec
        h = h[:size, :size]
        g = np.bincount(a, p-y, size+1)[:size] - np.bincount(b, p-y, size+1)[:size] + prec*x
        if np.max(np.abs(g)) < 1e-8:
            return x, np.linalg.inv(h)
        step = np.linalg.solve(h, g)
        current = loss(x)
        while loss(x - step) > current + 1e-10:
            step *= .5
        x -= step
    raise ArithmeticError("Independent BT did not converge")


def _summary(scores, key):
    out = {}
    for k, values in scores.items():
        n, wins = len(values), sum(values)
        out[k] = dict(games=n, wins=wins, ci95=list(lf.wilson_ci(wins, n)),
                      **{key: round(wins / n, 4)})
    return out


def _rating(value, variance):
    se = float(np.sqrt(max(0., variance)))
    return dict(elo=round(float(value), 1), elo_se=round(se, 1),
                elo_ci95=[round(float(value) + sign * lf.Z95 * se, 1) for sign in (-1, 1)])


def fit(records, ids, snapshot, mode, sa, iters, include_nc, tick, home):
    post = snapshot["posterior"]
    order = post["deck_order"]
    ix = {d: i for i, d in enumerate(order)}
    weights = dict(zip(order, lf._resolve_meta_weights(snapshot, order)))
    refs = post["ref_theta"]
    for row in refs.values():
        if len(row) != len(order) or not np.isfinite(row).all():
            raise ValueError("Invalid independent BT reference")
    origin = float(snapshot["calibration"]["anchor_A"])
    scale = lf.ELO_SCALE
    local = dict.fromkeys(ids)
    if local.keys() & refs.keys():
        raise ValueError("Local and reference IDs overlap")
    single = mode != "multi"
    nc = lf.summarize_no_contest(records, ids[0] if single else None,
                                 include_no_contest=include_nc, open_tick=tick)
    played = defaultdict(list)
    opponents = defaultdict(list)
    matrix = {}
    h2h = {}
    edges = []
    cells = {}
    links = defaultdict(set)
    direct = defaultdict(list)
    clean = 0
    for rec in records:
        game = lf._completed(rec)
        if not game or (not include_nc and lf.is_no_contest_record(rec, open_tick=tick)):
            continue
        (a, b), (d, e), y = game
        if a not in local and b not in local:
            continue
        clean += 1
        if a not in local:
            a, b, d, e, y = b, a, e, d, 1-y
        if single:
            opponents[b].append(y)
            key = e if mode == "specialist" else d
            entry = matrix.setdefault(key, {}).setdefault(b, dict(games=0, wins=0.))
            entry["games"] += 1
            entry["wins"] += y
        for bot, other, score in ((a, b, y), (b, a, 1-y)):
            row = h2h.setdefault(bot, {}).setdefault(other, dict(games=0, wins=0., draws=0, losses=0))
            row["games"] += 1
            row["wins"] += score
            row["draws"] += int(score == .5)
            row["losses"] += int(score == 0)
            row["win_rate"] = round(row["wins"] / row["games"], 4)
        if mode == "generalist" and d not in ix:
            continue
        if b not in local and (b not in refs or e not in ix):
            continue
        if mode == "specialist":
            if d not in ("__user_deck__", home) and home is not None:
                continue
            d = home or d
        if (a, d) == (b, e):
            continue
        i = cells.setdefault((a, d), len(cells))
        played[i].append(y)
        if b in local:
            j = cells.setdefault((b, e), len(cells))
            played[j].append(1-y)
            links[i].add(j)
            links[j].add(i)
            edges.append((i, j, 0., y))
        else:
            direct[i].append((b, -refs[b][ix[e]]))
            edges.append((i, None, -refs[b][ix[e]], y))

    n = len(cells)
    x, cov = _solve([(i, n if j is None else j, off, y) for i, j, off, y in edges], n, sa, iters)
    anchored = set(direct)
    todo = list(anchored)
    while todo:
        for j in links[todo.pop()] - anchored:
            anchored.add(j)
            todo.append(j)

    errors = {r["id"]: float(r.get("snapshot_elo_se", 18)) for r in snapshot["reference_opponents"]}
    # Propagate each shared reference shift once, including indirect connections.
    sensitivity = np.zeros((n, len(refs)))
    columns = {r: k for k, r in enumerate(refs)}
    for i, games in direct.items():
        probabilities = lf._sig(x[i] + np.array([offset for _, offset in games]))
        for (r, _), prob in zip(games, probabilities):
            sensitivity[i, columns[r]] += prob * (1 - prob)
    influence = cov @ sensitivity

    def rating(indices, w):
        used = dict(zip(refs, w @ influence[indices]))
        var = scale**2 * (w @ cov[np.ix_(indices, indices)] @ w)
        var += sum(used.values())**2 * lf._ref_calibration_var(used, post, errors)
        return _rating(origin + scale * (w @ x[indices]), var)

    result = dict(calibration_method="independent_bt_v1", calibrated=bool(anchored),
                  total_clean_games=clean, no_contest=nc)
    bots = {}
    for bot in local:
        deck_cells = {d: i for (a, d), i in cells.items() if a == bot}
        per_deck = _summary({d: played[i] for d, i in deck_cells.items()}, "empirical_wr")
        for d, i in deck_cells.items():
            per_deck[d].update(rating([i], np.ones(1)), anchored=i in anchored, estimated_wr=None)
        indices = list(deck_cells.values())
        coverage = float(sum(weights.get(d, 0.) for d in deck_cells))
        w = np.array([weights.get(d, 0.) for d in deck_cells])
        if indices:
            w = w / coverage if coverage else np.full(len(indices), 1 / len(indices))
        stats = dict(elo=None, elo_se=None, elo_ci95=None)
        is_anchored = bool(indices) and all(i in anchored for i in indices)
        if indices and (is_anchored or not anchored):
            stats = rating(indices, w)
        rows = h2h.get(bot, {})
        games = sum(r["games"] for r in rows.values())
        wins = sum(r["wins"] for r in rows.values())
        rg = sum(r["games"] for k, r in rows.items() if k in refs)
        rw = sum(r["wins"] for k, r in rows.items() if k in refs)
        bots[bot] = dict(id=bot, local=True, anchored=is_anchored, games=games, wins=wins,
                         win_rate=round(wins/games, 4) if games else None, vs_refs_games=rg,
                         vs_refs_wins=rw, vs_refs_win_rate=round(rw/rg, 4) if rg else None,
                         per_deck=per_deck, meta_coverage=round(coverage, 6),
                         tested_decks=len(indices), meta_win_rate=None, **stats)
    if not single:
        return dict(result, bots=bots, h2h=h2h)
    bot = bots[ids[0]]
    for k in ("elo", "elo_ci95", "elo_se", "meta_win_rate", "meta_coverage", "tested_decks", "per_deck"):
        result[k] = bot[k]
    if mode == "specialist":
        result.update(matched_pool_slug=home, custom_deck_unadjusted_matchups=home not in ix)
        result["per_deck"] = {d: dict(games=sum(c["games"] for c in row.values()),
                                       wins=sum(c["wins"] for c in row.values())) for d, row in matrix.items()}
        for row in result["per_deck"].values():
            row.update(empirical_wr=round(row["wins"]/row["games"], 4),
                       ci95=list(lf.wilson_ci(row["wins"], row["games"])))
    return dict(result, mode=mode, calibrated_games=len(edges), meta_win_rate_ci95=None,
                per_opponent=_summary(opponents, "win_rate"), deck_opponent_matrix=matrix)


def build_snapshot(template, records, *, snapshot_id, anchor_bot, anchor_rating, sa=3.):
    """Fit the whole unordered archive once. Export only requested, fully covered refs.

    The caller supplies the edition metadata, eligible reference specs and the
    post-reanchor overall rating of the designated anchor. No historical logits
    or matchup tables are carried over.
    """
    if not snapshot_id or snapshot_id == template.get("snapshot_id"):
        raise ValueError("A new snapshot ID is required")
    order = [d["slug"] for d in template["decks"]]
    w = lf._resolve_meta_weights(template, order)
    tick = int(lf._snapshot_fit_policy(template).get("no_contest_open_tick", lf.NO_CONTEST_OPEN_TICK))
    cells = {}
    edges = []
    for rec in records:
        game = lf._completed(rec)
        if not game or lf.is_no_contest_record(rec, open_tick=tick):
            continue
        (a, b), (d, e), y = game
        if d not in order or e not in order:
            raise ValueError("Unknown archive deck")
        if (a, d) != (b, e):
            i = cells.setdefault((a, d), len(cells))
            j = cells.setdefault((b, e), len(cells))
            edges.append((i, j, 0., y))
    x, cov = _solve(edges, len(cells), sa, 40)
    refs = [r["id"] for r in template["reference_opponents"]]
    if not refs or len(set(refs)) != len(refs):
        raise ValueError("Expected distinct references")

    def indices(bot):
        if any((bot, d) not in cells for d in order):
            raise ValueError(f"Incomplete archive coverage for {bot}")
        return [cells[bot, d] for d in order]

    anchor = indices(anchor_bot)
    origin = float(anchor_rating - lf.ELO_SCALE * (w @ x[anchor]))
    theta = {r: x[indices(r)].tolist() for r in refs}
    contrasts = np.zeros((len(refs), len(x)))
    for k, r in enumerate(refs):
        contrasts[k, indices(r)] += w
        contrasts[k, anchor] -= w
    errors = lf.ELO_SCALE**2 * contrasts @ cov @ contrasts.T
    catalog = [
        dict(spec, snapshot_elo=round(float(origin + lf.ELO_SCALE * (w @ theta[spec["id"]])), 1),
             snapshot_elo_se=round(float(np.sqrt(max(0., errors[k, k]))), 1))
        for k, spec in enumerate(template["reference_opponents"])
    ]
    result = dict(template, snapshot_id=snapshot_id, min_client_version="0.4.1",
                  fit_policy=dict(sa=sa, no_contest_open_tick=tick),
                  calibration=dict(method="independent_bt_v1", anchor_A=origin),
                  reference_opponents=catalog,
                  posterior=dict(deck_order=order, ref_theta=theta, ref_elo_cov_order=refs,
                                 ref_elo_cov_packed=errors[np.triu_indices(len(refs))].tolist()))
    result["ref_h2h_pct"] = {a: {b: round(100*p) for b, p in row.items()}
                             for a, row in lf.ref_pairwise_winrates(result, refs).items()}
    return result
