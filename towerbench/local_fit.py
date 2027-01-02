"""Snapshot-selected independent BT or legacy 3-table Bradley-Terry calibration and paired A/B comparison math.

Legacy snapshots use the three-table Bradley-Terry model of TowerBench (see technical report at
https://ofthevalley.cc/blog/towerbench-eval/)::

    logit P[(i, d) beats (j, e)] = theta(i, d) - theta(j, e) + c(d, e) + v(i, e) - v(j, d)
    theta(i, d) = a(i) + b(i, d)

During local evaluation (``towerbench eval``), reference opponent parameters ``(theta_r, v_r)``
and the shared deck-matchup matrix ``c(d, e)`` are held fixed at their snapshot values while the
candidate bot's parameters are estimated by penalized logistic MLE.

When a snapshot carries a Cut-6 ``"calibration"`` block (``method == "calibrated_elo_v1"``),
calibrated proficiency ``u(x, d) = s(x, d) - g_d + beta_d`` maps linearly to cell Elo
``R(x, d) = anchor_A + kappa * u(x, d)`` and meta-weighted Overall Elo
``R_overall = sum_d w_d * R(x, d)``. Legacy ``0.2.x`` snapshots without a ``"calibration"``
block fall back seamlessly to the original field-win-rate Elo mapping. Both finite-sample Laplace
uncertainty and reference-calibration uncertainty are propagated into the 95% confidence interval.
"""
from __future__ import annotations

from math import erf, sqrt
from typing import Any

import numpy as np

ELO_SCALE = 400.0 / np.log(10.0)
Z95 = 1.959963984540054
DEFAULT_TAU = 0.45
NO_CONTEST_OPEN_TICK = 3600  # 180 s (end of regulation); mutual stall if neither side plays before this


def is_no_contest_record(rec: dict[str, Any], *, open_tick: int = NO_CONTEST_OPEN_TICK) -> bool:
    """Return True if a completed game is a mutual-stall no-contest (no card by either side before 180 s)."""
    et = rec.get("end_tick")
    if et is None or int(et) <= int(open_tick):
        return False
    fpt = rec.get("first_play_tick")
    if not isinstance(fpt, (list, tuple)) or len(fpt) != 2:
        return False
    valid = [int(t) for t in fpt if t is not None and int(t) >= 0]
    return (not valid) or (min(valid) > int(open_tick))


def _completed(rec):
    """Read runner records and historical bots/winner records with identical filtering."""
    if rec.get("fault") is not None or rec.get("truncated"):
        return None
    seats = rec.get("seats") or rec.get("bots")
    decks = rec.get("decks")
    for pair in (seats, decks):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(pair):
            return None
    if "score_seat0" in rec:
        score = rec["score_seat0"]
    elif "winner" in rec and rec["winner"] in (0, 1, None):
        score = {0: 1., 1: 0., None: .5}[rec["winner"]]
    else:
        return None
    try:
        score = float(score)
    except (TypeError, ValueError):
        return None
    if not 0 <= score <= 1:
        return None
    return seats, decks, float(score)


def _independent(snapshot):
    method = (snapshot.get("calibration") or {}).get("method")
    if method not in (None, "legacy_field_wr", "calibrated_elo_v1", "independent_bt_v1"):
        raise ValueError(f"Unsupported calibration method {method!r}")
    return method == "independent_bt_v1"


def summarize_no_contest(
    records: list[dict[str, Any]],
    candidate_id: str | None = None,
    *,
    include_no_contest: bool = False,
    open_tick: int = NO_CONTEST_OPEN_TICK,
) -> dict[str, Any]:
    """Summarize mutual-stall no-contest games across completed records."""
    count = 0
    total_completed = 0
    by_opp: dict[str, int] = {}
    for rec in records:
        game = _completed(rec)
        if game is None:
            continue
        seats, _, _ = game
        if candidate_id is not None:
            if seats[0] == candidate_id:
                opp = str(seats[1])
            elif seats[1] == candidate_id:
                opp = str(seats[0])
            else:
                continue
        else:
            opp = f"{seats[0]} vs {seats[1]}"
        total_completed += 1
        if is_no_contest_record(rec, open_tick=open_tick):
            count += 1
            by_opp[opp] = by_opp.get(opp, 0) + 1
    return {
        "count": count,
        "total_completed": total_completed,
        "excluded": bool(count > 0 and not include_no_contest),
        "included_override": bool(count > 0 and include_no_contest),
        "open_tick": int(open_tick),
        "rule": f"neither side played a card before {int(open_tick) // 20} s (tick {int(open_tick)})",
        "by_opponent": dict(sorted(by_opp.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


def _logit(p):
    p_clip = np.clip(np.asarray(p, float), 1e-9, 1.0 - 1e-9)
    return np.log(p_clip / (1.0 - p_clip))


def _unpack_sym_matrix(order: list[str], packed: list[float]) -> tuple[dict[str, int], np.ndarray]:
    """Unpack row-major upper-triangular packed symmetric matrix into ``(index_map, R x R ndarray)``."""
    n = len(order)
    mat = np.zeros((n, n), dtype=float)
    k = 0
    for i in range(n):
        for j in range(i, n):
            v = float(packed[k])
            mat[i, j] = v
            mat[j, i] = v
            k += 1
    return {rid: idx for idx, rid in enumerate(order)}, mat


def _ref_calibration_var(used_refs: dict[str, int], post: dict[str, Any],
                         ref_elo_se_map: dict[str, float]) -> float:
    """Propagated reference Elo calibration variance using full packed covariance when available."""
    total_cal = sum(used_refs.values())
    if total_cal <= 0:
        return 0.0
    order = post.get("ref_elo_cov_order")
    packed = post.get("ref_elo_cov_packed")
    if order and packed and len(packed) == len(order) * (len(order) + 1) // 2:
        idx_map, cov = _unpack_sym_matrix(list(order), list(packed))
        if all(rid in idx_map for rid in used_refs):
            w_vec = np.zeros(len(order), dtype=float)
            for rid, cnt in used_refs.items():
                w_vec[idx_map[rid]] = cnt / total_cal
            return float(max(w_vec @ cov @ w_vec, 0.0))
    return float(sum((cnt / total_cal) ** 2 * (ref_elo_se_map.get(rid, 18.0) ** 2)
                     for rid, cnt in used_refs.items()))


def _norm_sf(z: float) -> float:
    return 0.5 * (1.0 - erf(abs(float(z)) / sqrt(2.0)))


def wilson_ci(wins: float, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a win rate (handles draws cleanly)."""
    if n <= 0:
        return (0.0, 1.0)
    p = float(np.clip(wins / n, 0.0, 1.0))
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * sqrt(max(p * (1.0 - p) / n + z * z / (4.0 * n * n), 0.0))
    return (max(0.0, center - half), min(1.0, center + half))


def _extract_cand_games(
    records: list[dict[str, Any]],
    candidate_id: str,
    *,
    include_no_contest: bool = False,
    open_tick: int = NO_CONTEST_OPEN_TICK,
) -> list[dict[str, Any]]:
    """Normalize clean completed games from the candidate's perspective."""
    out: list[dict[str, Any]] = []
    for rec in records:
        game = _completed(rec)
        if game is None:
            continue
        seats, decks, score0 = game
        no_contest = is_no_contest_record(rec, open_tick=open_tick)
        if no_contest and not include_no_contest:
            continue
        if seats[0] == candidate_id:
            seat = 0
            opp_id = seats[1]
            cand_deck = decks[0]
            opp_deck = decks[1]
            y = float(score0)
        elif seats[1] == candidate_id:
            seat = 1
            opp_id = seats[0]
            cand_deck = decks[1]
            opp_deck = decks[0]
            y = 1.0 - float(score0)
        else:
            continue
        row: dict[str, Any] = {
            "game": rec.get("game"),
            "matchup": rec.get("matchup"),
            "seed": rec.get("seed"),
            "seat": seat,
            "opp_id": opp_id,
            "cand_deck": cand_deck,
            "opp_deck": opp_deck,
            "y": y,
            "no_contest": no_contest,
        }
        crowns = rec.get("crowns")
        if isinstance(crowns, (list, tuple)) and len(crowns) == 2:
            row["cand_crowns"] = int(crowns[seat])
            row["opp_crowns"] = int(crowns[1 - seat])
        end_tick = rec.get("end_tick")
        if end_tick is not None:
            row["duration_s"] = round(float(end_tick) / 20.0, 2)
        cplays = rec.get("card_plays")
        if isinstance(cplays, (list, tuple)) and len(cplays) == 2:
            row["card_plays"] = int(cplays[seat])
        aw = rec.get("ability_windows")
        ap = rec.get("ability_plays")
        if isinstance(aw, (list, tuple)) and len(aw) == 2:
            row["ability_windows"] = int(aw[seat])
        if isinstance(ap, (list, tuple)) and len(ap) == 2:
            row["ability_plays"] = int(ap[seat])
        fpt = rec.get("first_play_tick")
        if isinstance(fpt, (list, tuple)) and len(fpt) == 2 and fpt[seat] is not None:
            row["first_play_s"] = round(float(fpt[seat]) / 20.0, 2)
        cwd = rec.get("capped_wait_decisions")
        if isinstance(cwd, (list, tuple)) and len(cwd) == 2 and cwd[seat] is not None:
            row["capped_wait_decisions"] = int(cwd[seat])
        eleak = rec.get("elixir_leaked")
        if isinstance(eleak, (list, tuple)) and len(eleak) == 2 and eleak[seat] is not None:
            row["elixir_leaked"] = round(float(eleak[seat]), 2)
        decs = rec.get("decisions")
        if isinstance(decs, (list, tuple)) and len(decs) == 2 and decs[seat] is not None:
            row["decisions"] = int(decs[seat])
        rref = rec.get("run_refusals")
        if isinstance(rref, (list, tuple)) and len(rref) == 2 and rref[seat] is not None:
            row["run_refusals"] = int(rref[seat])
        stl = rec.get("stalled")
        if isinstance(stl, (list, tuple)) and len(stl) == 2 and stl[seat] is not None:
            row["stalled"] = bool(stl[seat])
        lm = rec.get("latency_ms")
        if isinstance(lm, (list, tuple)) and len(lm) == 2 and isinstance(lm[seat], dict):
            for k in ("p50", "p95", "max"):
                if lm[seat].get(k) is not None:
                    row[f"latency_{k}_ms"] = float(lm[seat][k])
        nw = rec.get("non_wait_latency_ms")
        if isinstance(nw, (list, tuple)) and len(nw) == 2 and isinstance(nw[seat], dict):
            for k in ("p50", "p95", "max"):
                if nw[seat].get(k) is not None:
                    row[f"non_wait_{k}_ms"] = float(nw[seat][k])
        out.append(row)
    return out


def select_representative_decks(
    snapshot: dict[str, Any],
    deck_slugs: list[str],
    deck_probs: np.ndarray | list[float],
    k: int,
) -> list[str]:
    """Deterministically pick ``k`` representative decks via greedy weighted k-medoids on ``(ref_theta, c)``.

    Spans distinct skill/matchup archetypes while weighting coverage by meta share, so small budgets
    keep low bias on Overall Elo while achieving dense per-deck cell counts. Falls back to top-``k``
    by meta weight if the snapshot lacks a posterior block. Returned slugs are ordered by descending
    meta weight.
    """
    slugs = [str(s) for s in deck_slugs]
    D = len(slugs)
    if k <= 0 or k >= D:
        return list(slugs)
    w = np.asarray(deck_probs, dtype=float)
    w_sum = float(np.sum(w))
    w = (w / w_sum) if w_sum > 0 else np.full(D, 1.0 / max(D, 1), dtype=float)

    post = snapshot.get("posterior") if isinstance(snapshot, dict) else None
    post_order = list(post.get("deck_order") or ()) if isinstance(post, dict) else []
    ref_theta = (post.get("ref_theta") or {}) if isinstance(post, dict) else {}
    shared_m = post.get("shared_m") if isinstance(post, dict) else None

    feats_list: list[np.ndarray] = []
    if post_order and all(s in post_order for s in slugs):
        idx_map = {str(s): i for i, s in enumerate(post_order)}
        perm = [idx_map[s] for s in slugs]
        if ref_theta:
            rows = []
            for th_raw in ref_theta.values():
                if len(th_raw) == len(post_order):
                    th = np.asarray(th_raw, dtype=float)[perm]
                    rows.append(th - float(w @ th))
            if rows:
                B = np.vstack(rows)
                sd = float(np.std(B))
                if sd > 1e-8:
                    feats_list.append(B / sd)
        if shared_m is not None and len(shared_m) == len(post_order):
            c_mat = np.asarray(shared_m, dtype=float)[np.ix_(perm, perm)]
            u, sv, _ = np.linalg.svd(c_mat, full_matrices=False)
            n_pc = min(6, len(sv))
            if n_pc > 0:
                pc = (u[:, :n_pc] * sv[:n_pc]).T
                sd_c = float(np.std(pc))
                if sd_c > 1e-8:
                    feats_list.append(pc / sd_c)

    if not feats_list:
        top_idx = sorted(range(D), key=lambda i: (-w[i], slugs[i]))[:k]
        return [slugs[i] for i in top_idx]

    feats = np.vstack(feats_list)  # (F, D)
    dist2 = np.sum((feats[:, :, None] - feats[:, None, :]) ** 2, axis=0)  # (D, D)

    first = int(max(range(D), key=lambda i: (w[i], -i)))
    chosen = [first]
    chosen_set = {first}
    cur_min = dist2[:, first].copy()
    for _ in range(k - 1):
        best_i = -1
        best_key: tuple[float, float, str] | None = None
        for i in range(D):
            if i in chosen_set:
                continue
            obj = float(w @ np.minimum(cur_min, dist2[:, i]))
            key = (round(obj, 12), -float(w[i]), slugs[i])
            if best_key is None or key < best_key:
                best_key = key
                best_i = i
        if best_i < 0:
            break
        chosen.append(best_i)
        chosen_set.add(best_i)
        cur_min = np.minimum(cur_min, dist2[:, best_i])

    chosen.sort(key=lambda i: (-float(w[i]), slugs[i]))
    return [slugs[i] for i in chosen]


def _null_space_1d(w: np.ndarray) -> np.ndarray:
    """Orthonormal basis Z (D x D-1) orthogonal to weights vector w."""
    w = np.asarray(w, float).reshape(1, -1)
    _, _, vh = np.linalg.svd(w, full_matrices=True)
    return vh[1:].T


def _field_score_and_grad(
    a_x: float,
    b_x: np.ndarray,
    v_x: np.ndarray,
    field_theta: np.ndarray,
    field_v: np.ndarray,
    c_mat: np.ndarray,
    w: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Generalist field win rate O_x, per-deck W_x[d], and gradient wrt (a_x, b_x, v_x)."""
    # field_theta: (N_f, D), field_v: (N_f, D), c_mat: (D, D), w: (D,)
    N_f, D = field_theta.shape
    theta_x = a_x + b_x  # (D,)
    # lg[d, j, h] = theta_x[d] - field_theta[j, h] + c[d, h] + v_x[h] - field_v[j, d]
    lg = (
        theta_x[:, None, None]
        - field_theta[None, :, :]
        + c_mat[:, None, :]
        + v_x[None, None, :]
        - field_v.T[:, :, None]
    )
    P = _sig(lg)  # (D, N_f, D)
    dP = P * (1.0 - P)
    # W_x[d] = (1 / N_f) sum_{j, h} w[h] P[d, j, h]
    W_x = np.einsum("djh,h->d", P, w) / max(N_f, 1)
    O_x = float(W_x @ w)

    # Gradients of O_x wrt (a_x, b_x[d], v_x[h])
    w_outer = w[:, None, None] * w[None, None, :] / max(N_f, 1)
    weighted_dP = dP * w_outer
    g_a = float(np.sum(weighted_dP))
    g_b = np.sum(weighted_dP, axis=(1, 2))  # (D,)
    g_v = np.sum(weighted_dP, axis=(0, 1))  # (D,)
    grad_full = np.concatenate([[g_a], g_b, g_v])

    # Per-deck gradients of W_x[d] wrt (a_x, b_x, v_x) -> (D, 1 + 2D)
    grad_W = np.zeros((D, 1 + 2 * D), dtype=float)
    dP_h = np.einsum("djh,h->dj", dP, w) / max(N_f, 1)  # (D, N_f)
    dP_sum = np.sum(dP_h, axis=1)  # (D,)
    grad_W[:, 0] = dP_sum
    for d in range(D):
        grad_W[d, 1 + d] = dP_sum[d]
        grad_W[d, 1 + D:] = np.sum(dP[d], axis=0) * w / max(N_f, 1)

    return O_x, W_x, grad_full, grad_W


def _extract_calibration(snapshot: dict[str, Any], deck_order: list[str]) -> dict[str, Any] | None:
    """Extract and align a Cut-6 Calibrated Elo block (``method == "calibrated_elo_v1"``) if present."""
    cal = snapshot.get("calibration")
    if not isinstance(cal, dict) or cal.get("method") != "calibrated_elo_v1":
        return None
    if "anchor_A" not in cal or "g" not in cal or "beta" not in cal:
        return None
    cal_decks = list(cal.get("deck_order") or deck_order)
    if len(cal_decks) != len(deck_order):
        return None
    idx_map = {str(slug): i for i, slug in enumerate(cal_decks)}
    if not all(slug in idx_map for slug in deck_order):
        return None
    perm = [idx_map[slug] for slug in deck_order]
    g_raw = np.asarray(cal["g"], dtype=float)
    beta_raw = np.asarray(cal["beta"], dtype=float)
    if len(g_raw) != len(cal_decks) or len(beta_raw) != len(cal_decks):
        return None
    w_cal: np.ndarray | None = None
    if "w" in cal and len(cal["w"]) == len(cal_decks):
        w_tmp = np.asarray(cal["w"], dtype=float)[perm]
        w_sum = float(np.sum(w_tmp))
        if w_sum > 0.0:
            w_cal = w_tmp / w_sum
    return {
        "kappa": float(cal.get("kappa", ELO_SCALE)),
        "anchor_A": float(cal["anchor_A"]),
        "g": g_raw[perm],
        "beta": beta_raw[perm],
        "w_cal": w_cal,
        "ref_u": cal.get("ref_u") or {},
        "ref_elo_overall": cal.get("ref_elo_overall") or {},
    }


def _resolve_meta_weights(
    snapshot: dict[str, Any],
    deck_order: list[str],
    cal: dict[str, Any] | None = None,
) -> np.ndarray:
    """Resolve normalized meta deck weights from snapshot decks, calibration block, or uniform fallback."""
    D = len(deck_order)
    w_map = {
        str(d["slug"]): float(d["weight"])
        for d in snapshot.get("decks", [])
        if d.get("slug") is not None and d.get("weight") is not None
    }
    if w_map and all(slug in w_map for slug in deck_order):
        w = np.array([w_map[slug] for slug in deck_order], dtype=float)
    elif cal is not None and cal.get("w_cal") is not None:
        w = np.asarray(cal["w_cal"], dtype=float).copy()
    else:
        w = np.array([w_map.get(slug, 1.0 / max(D, 1)) for slug in deck_order], dtype=float)
    return w / max(float(np.sum(w)), 1e-12)


def _snapshot_fit_policy(snapshot: dict[str, Any] | None) -> dict[str, Any]:
    """Read optional self-describing ``fit_policy`` from a snapshot (fallback to local defaults)."""
    fp = snapshot.get("fit_policy") if isinstance(snapshot, dict) else None
    return dict(fp) if isinstance(fp, dict) else {}


def fit_generalist_local(
    records: list[dict[str, Any]],
    candidate_id: str,
    snapshot: dict[str, Any],
    *,
    sa: float | None = None,
    tau: float | None = None,
    sv: float | None = None,
    iters: int = 40,
    include_no_contest: bool = False,
) -> dict[str, Any]:
    """Fixed-reference Generalist calibration against a TowerBench snapshot."""
    policy = _snapshot_fit_policy(snapshot)
    sa = float(policy.get("sa", 3.0)) if sa is None else float(sa)
    tau = float(policy.get("tau", 0.45)) if tau is None else float(tau)
    sv = float(policy.get("sv", 0.3)) if sv is None else float(sv)
    open_tick = int(policy.get("no_contest_open_tick", NO_CONTEST_OPEN_TICK))
    if _independent(snapshot):
        from .independent_bt import fit
        return fit(records, [candidate_id], snapshot, "generalist", sa, iters, include_no_contest, open_tick,
                   None)
    nc_summary = summarize_no_contest(records, candidate_id, include_no_contest=include_no_contest, open_tick=open_tick)
    games = _extract_cand_games(records, candidate_id, include_no_contest=include_no_contest, open_tick=open_tick)
    post = snapshot["posterior"]
    deck_order: list[str] = list(post["deck_order"])
    D = len(deck_order)
    deck_idx = {slug: i for i, slug in enumerate(deck_order)}

    cal = _extract_calibration(snapshot, deck_order)
    w = _resolve_meta_weights(snapshot, deck_order, cal)

    c_mat = np.asarray(post["shared_m"], dtype=float)
    ref_theta_map: dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=float) for k, v in post["ref_theta"].items()
    }
    ref_v_map: dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=float) for k, v in post["ref_v"].items()
    }
    has_field = "field_theta" in post and "field_v" in post
    field_theta = np.asarray(post["field_theta"], dtype=float) if has_field else None
    field_v = np.asarray(post["field_v"], dtype=float) if has_field else None
    baseline_wr = float(post.get("baseline_win_rate", 0.5))
    baseline_rating = float(post.get("baseline_rating", 1200.0))

    ref_elo_se_map = {
        str(r["id"]): float(r.get("snapshot_elo_se", 18.0))
        for r in snapshot.get("reference_opponents", [])
    }

    # Build design rows for calibrated games (those against snapshot references on snapshot decks)
    Z_v = _null_space_1d(w) if D > 1 else np.zeros((D, 0), dtype=float)
    K_v = Z_v.shape[1]
    K = 1 + D + K_v  # [a_x, b_x (D), z_v (D-1)]

    # Map reduced coordinates u -> full [a_x, b_x, v_x]
    Z_full = np.zeros((1 + 2 * D, K), dtype=float)
    Z_full[0, 0] = 1.0
    Z_full[1:1 + D, 1:1 + D] = np.eye(D)
    if K_v > 0:
        Z_full[1 + D:, 1 + D:] = Z_v

    rows_X: list[np.ndarray] = []
    offsets: list[float] = []
    ys: list[float] = []
    used_refs: dict[str, int] = {}

    per_opp: dict[str, dict[str, float]] = {}
    per_deck_emp: dict[str, dict[str, float]] = {slug: {"games": 0, "wins": 0.0} for slug in deck_order}
    matrix_emp: dict[str, dict[str, dict[str, float]]] = {}

    for g in games:
        opp = str(g["opp_id"])
        d_slug = str(g["cand_deck"])
        h_slug = str(g["opp_deck"])
        y = float(g["y"])

        po = per_opp.setdefault(opp, {"games": 0, "wins": 0.0})
        po["games"] += 1
        po["wins"] += y
        if d_slug in per_deck_emp:
            per_deck_emp[d_slug]["games"] += 1
            per_deck_emp[d_slug]["wins"] += y
        cell = matrix_emp.setdefault(d_slug, {}).setdefault(opp, {"games": 0, "wins": 0.0})
        cell["games"] += 1
        cell["wins"] += y

        if opp not in ref_theta_map or d_slug not in deck_idx or h_slug not in deck_idx:
            continue
        di = deck_idx[d_slug]
        hi = deck_idx[h_slug]
        x_full = np.zeros(1 + 2 * D, dtype=float)
        x_full[0] = 1.0
        x_full[1 + di] = 1.0
        x_full[1 + D + hi] = 1.0
        rows_X.append(x_full @ Z_full)
        offsets.append(-float(ref_theta_map[opp][hi]) + float(c_mat[di, hi]) - float(ref_v_map[opp][di]))
        ys.append(y)
        used_refs[opp] = used_refs.get(opp, 0) + 1

    # Penalized logistic MLE via damped Newton's method
    prec = np.concatenate([
        [1.0 / (sa * sa)],
        np.full(D, 1.0 / (tau * tau)),
        np.full(K_v, 1.0 / (sv * sv)),
    ])
    u = np.zeros(K, dtype=float)

    if rows_X:
        X = np.vstack(rows_X)
        off = np.asarray(offsets, dtype=float)
        y_arr = np.asarray(ys, dtype=float)

        def _obj(vec: np.ndarray) -> float:
            eta = X @ vec + off
            # Numerically stable log-likelihood for y in {0, 0.5, 1}
            ll = float(np.sum(y_arr * eta - np.logaddexp(0.0, eta)))
            pen = 0.5 * float(np.sum(prec * (vec * vec)))
            return ll - pen

        obj_cur = _obj(u)
        for _ in range(iters):
            p = _sig(X @ u + off)
            g_vec = X.T @ (y_arr - p) - prec * u
            H = (X * (p * (1.0 - p))[:, None]).T @ X + np.diag(prec)
            step = np.linalg.solve(H, g_vec)
            alpha = 1.0
            while alpha > 1e-4:
                u_next = u + alpha * step
                obj_next = _obj(u_next)
                if obj_next >= obj_cur - 1e-10:
                    u = u_next
                    obj_cur = obj_next
                    break
                alpha *= 0.5
            if np.max(np.abs(alpha * step)) < 1e-9:
                break

        p = _sig(X @ u + off)
        H_total = (X * (p * (1.0 - p))[:, None]).T @ X + np.diag(prec)
        Sigma_u = np.linalg.inv(H_total)
        Sigma_u = 0.5 * (Sigma_u + Sigma_u.T)
    else:
        Sigma_u = np.diag(1.0 / prec)

    full = Z_full @ u
    a_x = float(full[0])
    b_x = full[1:1 + D]
    v_x = full[1 + D:]

    # Propagate correlated reference calibration covariance weighted by game share
    total_cal = sum(used_refs.values())
    ref_var_elo = _ref_calibration_var(used_refs, post, ref_elo_se_map)

    O_x: float | None = None
    W_x: np.ndarray | None = None
    grad_O_full: np.ndarray | None = None
    grad_W_full: np.ndarray | None = None
    if field_theta is not None and field_v is not None:
        O_x, W_x, grad_O_full, grad_W_full = _field_score_and_grad(
            a_x, b_x, v_x, field_theta, field_v, c_mat, w,
        )

    wr_lo: float | None = None
    wr_hi: float | None = None
    per_deck_out: dict[str, dict[str, Any]] = {}

    if cal is not None:
        # Cut-6 Calibrated Elo: u_{x,d} = s_{x,d} - g_d + beta_d, R_{x,d} = anchor_A + kappa * u_{x,d}
        kappa = float(cal["kappa"])
        anchor_A = float(cal["anchor_A"])
        g_cal = cal["g"]
        beta_cal = cal["beta"]
        s_x = a_x + b_x
        u_x = s_x - g_cal + beta_cal
        R_cells = anchor_A + kappa * u_x
        elo_val = float(w @ R_cells)

        grad_R_ov_full = np.zeros(1 + 2 * D, dtype=float)
        grad_R_ov_full[0] = kappa
        grad_R_ov_full[1:1 + D] = kappa * w
        grad_R_ov_u = Z_full.T @ grad_R_ov_full
        var_elo_sample = float(max(grad_R_ov_u @ Sigma_u @ grad_R_ov_u, 1e-12))

        elo_se = float(sqrt(var_elo_sample + ref_var_elo))
        elo_lo = elo_val - Z95 * elo_se
        elo_hi = elo_val + Z95 * elo_se

        if O_x is not None and grad_O_full is not None:
            grad_O_u = Z_full.T @ grad_O_full
            var_O_sample = float(max(grad_O_u @ Sigma_u @ grad_O_u, 1e-12))
            se_logit_O = sqrt(
                var_O_sample / (max(O_x * (1.0 - O_x), 1e-9) ** 2)
                + ref_var_elo / (kappa * kappa)
            )
            wr_lo = float(_sig(_logit(O_x) - Z95 * se_logit_O))
            wr_hi = float(_sig(_logit(O_x) + Z95 * se_logit_O))

        for di, slug in enumerate(deck_order):
            grad_Rd_full = np.zeros(1 + 2 * D, dtype=float)
            grad_Rd_full[0] = kappa
            grad_Rd_full[1 + di] = kappa
            grad_Rd_u = Z_full.T @ grad_Rd_full
            var_Rd_sample = float(max(grad_Rd_u @ Sigma_u @ grad_Rd_u, 1e-12))
            deck_elo = float(R_cells[di])
            deck_se = float(sqrt(var_Rd_sample + ref_var_elo))
            emp = per_deck_emp[slug]
            per_deck_out[slug] = {
                "games": int(emp["games"]),
                "wins": round(float(emp["wins"]), 2),
                "empirical_wr": round(float(emp["wins"] / emp["games"]), 4) if emp["games"] else None,
                "estimated_wr": round(float(W_x[di]), 4) if W_x is not None else None,
                "elo": round(deck_elo, 1),
                "elo_se": round(deck_se, 1),
                "elo_ci95": [round(deck_elo - Z95 * deck_se, 1), round(deck_elo + Z95 * deck_se, 1)],
            }
    else:
        assert O_x is not None and W_x is not None and grad_O_full is not None and grad_W_full is not None
        grad_O_u = Z_full.T @ grad_O_full
        var_O_sample = float(max(grad_O_u @ Sigma_u @ grad_O_u, 1e-12))

        # Legacy 0.2.x Elo transformation & delta-method SE + propagated reference calibration uncertainty
        elo_val = float(baseline_rating + ELO_SCALE * (_logit(O_x) - _logit(baseline_wr)))
        d_elo_dO = ELO_SCALE / max(O_x * (1.0 - O_x), 1e-9)
        var_elo_sample = (d_elo_dO ** 2) * var_O_sample

        elo_se = float(sqrt(var_elo_sample + ref_var_elo))
        elo_lo = elo_val - Z95 * elo_se
        elo_hi = elo_val + Z95 * elo_se

        # Convert Elo CI back to meta win-rate CI cleanly
        wr_lo = float(_sig(_logit(baseline_wr) + (elo_lo - baseline_rating) / ELO_SCALE))
        wr_hi = float(_sig(_logit(baseline_wr) + (elo_hi - baseline_rating) / ELO_SCALE))

        # Per-deck fitted win rates & CIs
        for di, slug in enumerate(deck_order):
            g_w = Z_full.T @ grad_W_full[di]
            var_wd = float(max(g_w @ Sigma_u @ g_w, 1e-12))
            wd = float(W_x[di])
            d_elo_wd = ELO_SCALE / max(wd * (1.0 - wd), 1e-9)
            deck_elo = float(baseline_rating + ELO_SCALE * (_logit(wd) - _logit(baseline_wr)))
            deck_se = float(sqrt((d_elo_wd ** 2) * var_wd + ref_var_elo))
            emp = per_deck_emp[slug]
            per_deck_out[slug] = {
                "games": int(emp["games"]),
                "wins": round(float(emp["wins"]), 2),
                "empirical_wr": round(float(emp["wins"] / emp["games"]), 4) if emp["games"] else None,
                "estimated_wr": round(wd, 4),
                "elo": round(deck_elo, 1),
                "elo_se": round(deck_se, 1),
                "elo_ci95": [round(deck_elo - Z95 * deck_se, 1), round(deck_elo + Z95 * deck_se, 1)],
            }

    per_opp_out: dict[str, dict[str, Any]] = {}
    for opp, st in per_opp.items():
        n_g = int(st["games"])
        w_g = float(st["wins"])
        lo, hi = wilson_ci(w_g, n_g)
        per_opp_out[opp] = {
            "games": n_g,
            "wins": round(w_g, 2),
            "win_rate": round(w_g / n_g, 4) if n_g else None,
            "ci95": [round(lo, 4), round(hi, 4)],
        }

    return {
        "mode": "generalist",
        "calibration_method": "calibrated_elo_v1" if cal is not None else "legacy_field_wr",
        "calibrated": total_cal > 0,
        "calibrated_games": total_cal,
        "total_clean_games": len(games),
        "elo": round(elo_val, 1) if total_cal > 0 else None,
        "elo_se": round(elo_se, 1) if total_cal > 0 else None,
        "elo_ci95": [round(elo_lo, 1), round(elo_hi, 1)] if total_cal > 0 else None,
        "meta_win_rate": round(O_x, 4) if (total_cal > 0 and O_x is not None) else None,
        "meta_win_rate_ci95": [round(wr_lo, 4), round(wr_hi, 4)] if (total_cal > 0 and wr_lo is not None and wr_hi is not None) else None,
        "per_opponent": per_opp_out,
        "per_deck": per_deck_out,
        "deck_opponent_matrix": matrix_emp,
        "no_contest": nc_summary,
    }


def fit_specialist_local(
    records: list[dict[str, Any]],
    candidate_id: str,
    snapshot: dict[str, Any],
    *,
    matched_pool_slug: str | None = None,
    sa: float | None = None,
    iters: int = 40,
    include_no_contest: bool = False,
) -> dict[str, Any]:
    """Fixed-reference Specialist calibration for a candidate locked to a single deck."""
    policy = _snapshot_fit_policy(snapshot)
    sa = float(policy.get("sa", 3.0)) if sa is None else float(sa)
    open_tick = int(policy.get("no_contest_open_tick", NO_CONTEST_OPEN_TICK))
    if _independent(snapshot):
        from .independent_bt import fit
        return fit(records, [candidate_id], snapshot, "specialist", sa, iters, include_no_contest, open_tick,
                   matched_pool_slug)
    nc_summary = summarize_no_contest(records, candidate_id, include_no_contest=include_no_contest, open_tick=open_tick)
    games = _extract_cand_games(records, candidate_id, include_no_contest=include_no_contest, open_tick=open_tick)
    post = snapshot["posterior"]
    deck_order: list[str] = list(post["deck_order"])
    D = len(deck_order)
    deck_idx = {slug: i for i, slug in enumerate(deck_order)}

    cal = _extract_calibration(snapshot, deck_order)
    w = _resolve_meta_weights(snapshot, deck_order, cal)

    c_mat = np.asarray(post["shared_m"], dtype=float)
    ref_theta_map = {k: np.asarray(v, dtype=float) for k, v in post["ref_theta"].items()}
    ref_v_map = {k: np.asarray(v, dtype=float) for k, v in post["ref_v"].items()}
    has_field = "field_theta" in post and "field_v" in post
    field_theta = np.asarray(post["field_theta"], dtype=float) if has_field else None
    field_v = np.asarray(post["field_v"], dtype=float) if has_field else None
    baseline_wr = float(post.get("baseline_win_rate", 0.5))
    baseline_rating = float(post.get("baseline_rating", 1200.0))

    ref_elo_se_map = {
        str(r["id"]): float(r.get("snapshot_elo_se", 18.0))
        for r in snapshot.get("reference_opponents", [])
    }

    in_pool = matched_pool_slug is not None and matched_pool_slug in deck_idx
    di = deck_idx[matched_pool_slug] if in_pool else None

    offsets: list[float] = []
    ys: list[float] = []
    used_refs: dict[str, int] = {}
    per_opp: dict[str, dict[str, float]] = {}
    per_opp_deck: dict[str, dict[str, float]] = {}
    matrix_emp: dict[str, dict[str, dict[str, float]]] = {}

    for g in games:
        opp = str(g["opp_id"])
        h_slug = str(g["opp_deck"])
        y = float(g["y"])

        po = per_opp.setdefault(opp, {"games": 0, "wins": 0.0})
        po["games"] += 1
        po["wins"] += y
        pd = per_opp_deck.setdefault(h_slug, {"games": 0, "wins": 0.0})
        pd["games"] += 1
        pd["wins"] += y
        cell = matrix_emp.setdefault(h_slug, {}).setdefault(opp, {"games": 0, "wins": 0.0})
        cell["games"] += 1
        cell["wins"] += y

        if opp not in ref_theta_map or h_slug not in deck_idx:
            continue
        hi = deck_idx[h_slug]
        if in_pool and di is not None:
            off = -float(ref_theta_map[opp][hi]) + float(c_mat[di, hi]) - float(ref_v_map[opp][di])
        else:
            off = -float(ref_theta_map[opp][hi])
        offsets.append(off)
        ys.append(y)
        used_refs[opp] = used_refs.get(opp, 0) + 1

    # Scalar penalized logistic MLE for eta_x (specialist deck strength)
    prec = 1.0 / (sa * sa)
    eta = 0.0
    if offsets:
        off_arr = np.asarray(offsets, dtype=float)
        y_arr = np.asarray(ys, dtype=float)
        # The penalized score is strictly decreasing. Keep Newton inside its
        # analytic bracket even for separated games or extreme reference logits.
        lo, hi = (y_arr.sum() - len(ys)) / prec, y_arr.sum() / prec
        for _ in range(iters):
            p = _sig(eta + off_arr)
            score = float(np.sum(y_arr - p)) - prec * eta
            if abs(score) < 1e-10:
                break
            if score > 0:
                lo = eta
            else:
                hi = eta
            nxt = eta + score / (float(np.sum(p * (1.0 - p))) + prec)
            eta = nxt if lo < nxt < hi else (lo + hi) / 2
        p = _sig(eta + off_arr)
        var_eta = 1.0 / (float(np.sum(p * (1.0 - p))) + prec)
    else:
        var_eta = 1.0 / prec

    # Map eta -> optional meta-weighted field win rate on d*
    W_star: float | None = None
    dW_deta: float | None = None
    if field_theta is not None and field_v is not None:
        N_f = field_theta.shape[0]
        if in_pool and di is not None:
            lg = eta - field_theta + c_mat[di][None, :] - field_v[:, di][:, None]
        else:
            lg = eta - field_theta
        P = _sig(lg)  # (N_f, D)
        dP = P * (1.0 - P)
        W_star = float(np.einsum("jh,h->", P, w) / max(N_f, 1))
        dW_deta = float(np.einsum("jh,h->", dP, w) / max(N_f, 1))

    total_cal = sum(used_refs.values())
    ref_var_elo = _ref_calibration_var(used_refs, post, ref_elo_se_map)

    wr_lo: float | None = None
    wr_hi: float | None = None
    if cal is not None:
        # Cut-6 Calibrated Elo on declared deck d* (or meta-average origin for custom out-of-pool deck)
        kappa = float(cal["kappa"])
        anchor_A = float(cal["anchor_A"])
        g_cal = cal["g"]
        beta_cal = cal["beta"]
        if in_pool and di is not None:
            u_star = eta - float(g_cal[di]) + float(beta_cal[di])
        else:
            u_star = eta - float(w @ g_cal)
        elo_val = float(anchor_A + kappa * u_star)
        var_elo_sample = (kappa * kappa) * var_eta
        elo_se = float(sqrt(var_elo_sample + ref_var_elo))
        elo_lo = elo_val - Z95 * elo_se
        elo_hi = elo_val + Z95 * elo_se
        if W_star is not None and dW_deta is not None:
            se_logit_W = sqrt(
                ((dW_deta / max(W_star * (1.0 - W_star), 1e-9)) ** 2) * var_eta
                + ref_var_elo / (kappa * kappa)
            )
            wr_lo = float(_sig(_logit(W_star) - Z95 * se_logit_W))
            wr_hi = float(_sig(_logit(W_star) + Z95 * se_logit_W))
    else:
        assert W_star is not None and dW_deta is not None
        elo_val = float(baseline_rating + ELO_SCALE * (_logit(W_star) - _logit(baseline_wr)))
        d_elo_deta = (ELO_SCALE / max(W_star * (1.0 - W_star), 1e-9)) * dW_deta
        var_elo_sample = (d_elo_deta ** 2) * var_eta

        elo_se = float(sqrt(var_elo_sample + ref_var_elo))
        elo_lo = elo_val - Z95 * elo_se
        elo_hi = elo_val + Z95 * elo_se
        wr_lo = float(_sig(_logit(baseline_wr) + (elo_lo - baseline_rating) / ELO_SCALE))
        wr_hi = float(_sig(_logit(baseline_wr) + (elo_hi - baseline_rating) / ELO_SCALE))

    per_opp_out = {}
    for opp, st in per_opp.items():
        n_g, w_g = int(st["games"]), float(st["wins"])
        lo, hi = wilson_ci(w_g, n_g)
        per_opp_out[opp] = {
            "games": n_g, "wins": round(w_g, 2),
            "win_rate": round(w_g / n_g, 4) if n_g else None,
            "ci95": [round(lo, 4), round(hi, 4)],
        }

    per_vs_deck_out = {}
    for slug, st in per_opp_deck.items():
        n_g, w_g = int(st["games"]), float(st["wins"])
        lo, hi = wilson_ci(w_g, n_g)
        per_vs_deck_out[slug] = {
            "games": n_g, "wins": round(w_g, 2),
            "empirical_wr": round(w_g / n_g, 4) if n_g else None,
            "ci95": [round(lo, 4), round(hi, 4)],
        }

    return {
        "mode": "specialist",
        "calibration_method": "calibrated_elo_v1" if cal is not None else "legacy_field_wr",
        "matched_pool_slug": matched_pool_slug if in_pool else None,
        "custom_deck_unadjusted_matchups": not in_pool,
        "calibrated": total_cal > 0,
        "calibrated_games": total_cal,
        "total_clean_games": len(games),
        "elo": round(elo_val, 1) if total_cal > 0 else None,
        "elo_se": round(elo_se, 1) if total_cal > 0 else None,
        "elo_ci95": [round(elo_lo, 1), round(elo_hi, 1)] if total_cal > 0 else None,
        "meta_win_rate": round(W_star, 4) if (total_cal > 0 and W_star is not None) else None,
        "meta_win_rate_ci95": [round(wr_lo, 4), round(wr_hi, 4)] if (total_cal > 0 and wr_lo is not None and wr_hi is not None) else None,
        "per_opponent": per_opp_out,
        "per_deck": per_vs_deck_out,
        "deck_opponent_matrix": matrix_emp,
        "no_contest": nc_summary,
    }


def paired_compare_outcomes(
    cand_outcomes: list[dict[str, Any]],
    base_outcomes: list[dict[str, Any]],
    *,
    cand_elo: float | None = None,
    base_elo: float | None = None,
    min_delta_elo: float = 0.0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Matched-seed paired comparison between candidate and baseline reference evaluations."""
    key_fn = lambda r: (str(r["opp_id"]), str(r["cand_deck"]), str(r["opp_deck"]), int(r["seed"]), int(r["seat"]))  # noqa: E731
    bmap = {key_fn(r): float(r["y"]) for r in base_outcomes}
    diffs = [float(r["y"]) - bmap[key_fn(r)] for r in cand_outcomes if key_fn(r) in bmap]
    n_pairs = len(diffs)
    if n_pairs == 0:
        return {
            "paired_games": 0,
            "delta_win_rate": None,
            "delta_elo": None,
            "delta_ci95": None,
            "p_value": 1.0,
            "improved": False,
        }
    arr = np.asarray(diffs, dtype=float)
    mean_d = float(np.mean(arr))
    se_d = float(np.std(arr, ddof=1) / sqrt(n_pairs)) if n_pairs > 1 else 0.0
    p_val = float(2.0 * _norm_sf(mean_d / se_d)) if se_d > 1e-12 else (0.0 if abs(mean_d) > 1e-12 else 1.0)

    # Approximate paired Elo delta: prefer calibrated difference if available, else local logit slope at mean WR
    if cand_elo is not None and base_elo is not None:
        delta_elo = float(cand_elo - base_elo)
    else:
        delta_elo = float(4.0 * ELO_SCALE * mean_d)
    # Paired SE on Elo scale (at p=0.5, d(Elo)/dp = 4 * ELO_SCALE ~= 695 Elo per 1.0 WR)
    cand_mean = float(np.mean([float(r["y"]) for r in cand_outcomes if key_fn(r) in bmap]))
    base_mean = float(np.mean([bmap[key_fn(r)] for r in cand_outcomes if key_fn(r) in bmap]))
    mid_p = float(np.clip(0.5 * (cand_mean + base_mean), 0.1, 0.9))
    slope = ELO_SCALE / (mid_p * (1.0 - mid_p))
    se_elo = float(slope * se_d)
    ci_lo = delta_elo - Z95 * se_elo
    ci_hi = delta_elo + Z95 * se_elo
    improved = bool((delta_elo >= min_delta_elo) and (p_val < alpha) and (mean_d > 0))
    return {
        "paired_games": n_pairs,
        "delta_win_rate": round(mean_d, 4),
        "delta_win_rate_se": round(se_d, 4),
        "delta_elo": round(delta_elo, 1),
        "delta_elo_se": round(se_elo, 1),
        "delta_ci95": [round(ci_lo, 1), round(ci_hi, 1)],
        "p_value": round(p_val, 6),
        "improved": improved,
    }


def head_to_head_stats(
    records: list[dict[str, Any]],
    candidate_id: str,
    baseline_id: str,
    *,
    min_delta_elo: float = 0.0,
    alpha: float = 0.05,
    include_no_contest: bool = False,
) -> dict[str, Any]:
    """Paired seat-swapped head-to-head statistics between candidate and baseline."""
    nc_summary = summarize_no_contest(records, candidate_id, include_no_contest=include_no_contest)
    games = [
        g for g in _extract_cand_games(records, candidate_id, include_no_contest=include_no_contest)
        if g["opp_id"] == baseline_id
    ]
    if not games:
        return {
            "games": 0, "pairs": 0, "wins": 0.0, "win_rate": None,
            "win_rate_ci95": None, "delta_elo": None, "delta_ci95": None,
            "p_value": 1.0, "improved": False, "no_contest": nc_summary,
        }
    # Group seat-swapped pairs by (seed, cand_deck, opp_deck)
    by_pair: dict[tuple, list[float]] = {}
    for g in games:
        k = (g["seed"], str(g["cand_deck"]), str(g["opp_deck"]))
        by_pair.setdefault(k, []).append(float(g["y"]))
    pair_scores = np.array([float(np.mean(vs)) for vs in by_pair.values()], dtype=float)
    n_pairs = len(pair_scores)
    n_games = len(games)
    total_wins = float(sum(g["y"] for g in games))
    wr = total_wins / n_games
    lo_wr, hi_wr = wilson_ci(total_wins, n_games)

    # Paired test around 0.5
    mean_p = float(np.mean(pair_scores))
    se_p = float(np.std(pair_scores, ddof=1) / sqrt(n_pairs)) if n_pairs > 1 else sqrt(max(wr * (1.0 - wr), 0.01) / max(n_games, 1))
    z_stat = (mean_p - 0.5) / se_p if se_p > 1e-12 else (10.0 if mean_p > 0.5 else (-10.0 if mean_p < 0.5 else 0.0))
    p_val = float(2.0 * _norm_sf(z_stat))

    # Smoothed Jeffreys logit for finite Elo even at 0% / 100%
    p_smooth = (total_wins + 0.5) / (n_games + 1.0)
    delta_elo = float(ELO_SCALE * _logit(p_smooth))
    elo_lo = float(ELO_SCALE * _logit(max(lo_wr, 1e-4)))
    elo_hi = float(ELO_SCALE * _logit(min(hi_wr, 1.0 - 1e-4)))
    improved = bool((delta_elo >= min_delta_elo) and (p_val < alpha) and (wr > 0.5))
    return {
        "games": n_games,
        "pairs": n_pairs,
        "wins": round(total_wins, 2),
        "win_rate": round(wr, 4),
        "win_rate_ci95": [round(lo_wr, 4), round(hi_wr, 4)],
        "delta_elo": round(delta_elo, 1),
        "delta_ci95": [round(elo_lo, 1), round(elo_hi, 1)],
        "p_value": round(p_val, 6),
        "improved": improved,
    }


def fit_multi_local(
    records: list[dict[str, Any]],
    local_bot_ids: list[str],
    snapshot: dict[str, Any],
    *,
    sa: float | None = None,
    iters: int = 40,
    include_no_contest: bool = False,
) -> dict[str, Any]:
    """Joint Bradley-Terry fit for multiple local bots/custom opponents anchored to snapshot refs.

    Supports both:
    - Anchored calibration when local bots play official snapshot references (directly or transitively
      through another local bot that played official references).
    - Pure relative calibration (centered at ``baseline_rating``) when no official references were played.

    Returns per-bot Elo/CI estimates and a symmetric pairwise ``h2h`` dictionary across all bots.
    """
    policy = _snapshot_fit_policy(snapshot)
    sa = float(policy.get("sa", 3.0)) if sa is None else float(sa)
    open_tick = int(policy.get("no_contest_open_tick", NO_CONTEST_OPEN_TICK))
    if _independent(snapshot):
        from .independent_bt import fit
        return fit(records, local_bot_ids, snapshot, "multi", sa, iters, include_no_contest, open_tick,
                   None)
    post = snapshot["posterior"]
    deck_order: list[str] = list(post["deck_order"])
    D = len(deck_order)
    deck_idx = {slug: i for i, slug in enumerate(deck_order)}

    cal = _extract_calibration(snapshot, deck_order)
    w = _resolve_meta_weights(snapshot, deck_order, cal)

    c_mat = np.asarray(post["shared_m"], dtype=float)
    ref_theta_map: dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=float) for k, v in post["ref_theta"].items()
    }
    ref_v_map: dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=float) for k, v in post["ref_v"].items()
    }
    has_field = "field_theta" in post and "field_v" in post
    field_theta = np.asarray(post["field_theta"], dtype=float) if has_field else None
    field_v = np.asarray(post["field_v"], dtype=float) if has_field else None
    baseline_wr = float(post.get("baseline_win_rate", 0.5))
    baseline_rating = float(post.get("baseline_rating", 1200.0))

    ref_elo_se_map = {
        str(r["id"]): float(r.get("snapshot_elo_se", 18.0))
        for r in snapshot.get("reference_opponents", [])
    }

    local_ids = []
    seen_local: set[str] = set()
    for bid in local_bot_ids:
        s = str(bid)
        if s not in ref_theta_map and s not in seen_local:
            seen_local.add(s)
            local_ids.append(s)
    local_idx = {bid: i for i, bid in enumerate(local_ids)}
    M = len(local_ids)

    h2h: dict[str, dict[str, dict[str, Any]]] = {}
    per_bot_tot: dict[str, dict[str, float]] = {
        bid: {"games": 0, "wins": 0.0, "ref_games": 0, "ref_wins": 0.0} for bid in local_ids
    }
    rows_X: list[np.ndarray] = []
    offsets: list[float] = []
    ys: list[float] = []
    used_refs: dict[str, int] = {}
    adj: dict[str, set[str]] = {bid: set() for bid in local_ids}
    anchored_direct: set[str] = set()

    def _add_h2h(a: str, b: str, y_a: float) -> None:
        cell = h2h.setdefault(a, {}).setdefault(b, {"wins": 0.0, "draws": 0, "losses": 0, "games": 0})
        cell["games"] += 1
        cell["wins"] += y_a
        if y_a == 0.5:
            cell["draws"] += 1
        elif y_a == 0.0:
            cell["losses"] += 1

    nc_summary = summarize_no_contest(records, None, include_no_contest=include_no_contest, open_tick=open_tick)
    clean_games = 0
    for rec in records:
        game = _completed(rec)
        if game is None or (not include_no_contest and is_no_contest_record(rec, open_tick=open_tick)):
            continue
        (b0, b1), (d0, d1), y0 = game
        y1 = 1.0 - y0
        clean_games += 1

        _add_h2h(b0, b1, y0)
        _add_h2h(b1, b0, y1)

        if b0 in per_bot_tot:
            per_bot_tot[b0]["games"] += 1
            per_bot_tot[b0]["wins"] += y0
            if b1 in ref_theta_map:
                per_bot_tot[b0]["ref_games"] += 1
                per_bot_tot[b0]["ref_wins"] += y0
        if b1 in per_bot_tot:
            per_bot_tot[b1]["games"] += 1
            per_bot_tot[b1]["wins"] += y1
            if b0 in ref_theta_map:
                per_bot_tot[b1]["ref_games"] += 1
                per_bot_tot[b1]["ref_wins"] += y1

        if M == 0:
            continue
        di0 = deck_idx.get(d0)
        di1 = deck_idx.get(d1)
        c_shift = float(c_mat[di0, di1]) if (di0 is not None and di1 is not None) else 0.0

        if b0 in local_idx and b1 in local_idx and b0 != b1:
            row = np.zeros(M, dtype=float)
            row[local_idx[b0]] = 1.0
            row[local_idx[b1]] = -1.0
            rows_X.append(row)
            offsets.append(c_shift)
            ys.append(y0)
            adj[b0].add(b1)
            adj[b1].add(b0)
        elif b0 in local_idx and b1 in ref_theta_map:
            row = np.zeros(M, dtype=float)
            row[local_idx[b0]] = 1.0
            r_th = float(ref_theta_map[b1][di1]) if di1 is not None else float(ref_theta_map[b1] @ w)
            r_v = float(ref_v_map[b1][di0]) if di0 is not None else 0.0
            rows_X.append(row)
            offsets.append(-r_th + c_shift - r_v)
            ys.append(y0)
            used_refs[b1] = used_refs.get(b1, 0) + 1
            anchored_direct.add(b0)
        elif b1 in local_idx and b0 in ref_theta_map:
            row = np.zeros(M, dtype=float)
            row[local_idx[b1]] = 1.0
            r_th = float(ref_theta_map[b0][di0]) if di0 is not None else float(ref_theta_map[b0] @ w)
            r_v = float(ref_v_map[b0][di1]) if di1 is not None else 0.0
            rows_X.append(row)
            offsets.append(-r_th - c_shift - r_v)
            ys.append(y1)
            used_refs[b0] = used_refs.get(b0, 0) + 1
            anchored_direct.add(b1)

    # Finalize win rates in h2h
    for a, row_map in h2h.items():
        for b, cell in row_map.items():
            g = int(cell["games"])
            cell["wins"] = round(float(cell["wins"]), 2)
            cell["win_rate"] = round(float(cell["wins"]) / g, 4) if g > 0 else None

    # Reachability from official reference anchors
    anchored_set: set[str] = set(anchored_direct)
    queue = list(anchored_direct)
    while queue:
        cur = queue.pop()
        for nb in adj.get(cur, ()):
            if nb not in anchored_set:
                anchored_set.add(nb)
                queue.append(nb)

    prec = np.full(M, 1.0 / (sa * sa), dtype=float)
    a_vec = np.zeros(M, dtype=float)
    if M > 0 and rows_X:
        X = np.vstack(rows_X)
        off = np.asarray(offsets, dtype=float)
        y_arr = np.asarray(ys, dtype=float)

        def _obj(vec: np.ndarray) -> float:
            eta = X @ vec + off
            ll = float(np.sum(y_arr * eta - np.logaddexp(0.0, eta)))
            pen = 0.5 * float(np.sum(prec * (vec * vec)))
            return ll - pen

        obj_cur = _obj(a_vec)
        for _ in range(iters):
            p = _sig(X @ a_vec + off)
            g_vec = X.T @ (y_arr - p) - prec * a_vec
            H = (X * (p * (1.0 - p))[:, None]).T @ X + np.diag(prec)
            step = np.linalg.solve(H, g_vec)
            alpha = 1.0
            while alpha > 1e-4:
                nxt = a_vec + alpha * step
                o_nxt = _obj(nxt)
                if o_nxt >= obj_cur - 1e-10:
                    a_vec = nxt
                    obj_cur = o_nxt
                    break
                alpha *= 0.5
            if np.max(np.abs(alpha * step)) < 1e-9:
                break

        p = _sig(X @ a_vec + off)
        H_tot = (X * (p * (1.0 - p))[:, None]).T @ X + np.diag(prec)
        Sigma_a = np.linalg.inv(H_tot)
        Sigma_a = 0.5 * (Sigma_a + Sigma_a.T)
    else:
        Sigma_a = np.diag(1.0 / prec) if M > 0 else np.zeros((0, 0), dtype=float)

    ref_var_elo = _ref_calibration_var(used_refs, post, ref_elo_se_map) if used_refs else 0.0
    zeros_D = np.zeros(D, dtype=float)

    bots_out: dict[str, dict[str, Any]] = {}
    for i, bid in enumerate(local_ids):
        st = per_bot_tot[bid]
        n_g = int(st["games"])
        w_g = float(st["wins"])
        rg = int(st["ref_games"])
        rw = float(st["ref_wins"])
        is_anc = bid in anchored_set

        if n_g > 0 and rows_X:
            if is_anc:
                O_i: float | None = None
                dO_da = 0.0
                if field_theta is not None and field_v is not None:
                    O_i, _, grad_O_full, _ = _field_score_and_grad(
                        float(a_vec[i]), zeros_D, zeros_D, field_theta, field_v, c_mat, w,
                    )
                    dO_da = float(grad_O_full[0])
                if cal is not None:
                    kappa = float(cal["kappa"])
                    anchor_A = float(cal["anchor_A"])
                    u_overall_i = float(a_vec[i]) - float(w @ cal["g"]) + float(w @ cal["beta"])
                    elo_i = float(anchor_A + kappa * u_overall_i)
                    elo_se_i = float(sqrt((kappa * kappa) * float(max(Sigma_a[i, i], 1e-12)) + ref_var_elo))
                else:
                    assert O_i is not None
                    var_O = (dO_da ** 2) * float(max(Sigma_a[i, i], 1e-12))
                    elo_i = float(baseline_rating + ELO_SCALE * (_logit(O_i) - _logit(baseline_wr)))
                    d_elo_dO = ELO_SCALE / max(O_i * (1.0 - O_i), 1e-9)
                    elo_se_i = float(sqrt((d_elo_dO ** 2) * var_O + ref_var_elo))
                mwr_i: float | None = round(O_i, 4) if O_i is not None else None
            else:
                # Pure relative scale centered at baseline_rating
                elo_i = float(baseline_rating + ELO_SCALE * float(a_vec[i]))
                elo_se_i = float(ELO_SCALE * sqrt(float(max(Sigma_a[i, i], 1e-12))))
                mwr_i = None
            elo_out: float | None = round(elo_i, 1)
            se_out: float | None = round(elo_se_i, 1)
            ci_out: list[float] | None = [round(elo_i - Z95 * elo_se_i, 1), round(elo_i + Z95 * elo_se_i, 1)]
        else:
            elo_out, se_out, ci_out, mwr_i = None, None, None, None

        bots_out[bid] = {
            "id": bid,
            "local": True,
            "anchored": is_anc,
            "elo": elo_out,
            "elo_se": se_out,
            "elo_ci95": ci_out,
            "meta_win_rate": mwr_i,
            "games": n_g,
            "wins": round(w_g, 2),
            "win_rate": round(w_g / n_g, 4) if n_g > 0 else None,
            "vs_refs_games": rg,
            "vs_refs_wins": round(rw, 2),
            "vs_refs_win_rate": round(rw / rg, 4) if rg > 0 else None,
        }

    return {
        "calibration_method": "calibrated_elo_v1" if cal is not None else "legacy_field_wr",
        "calibrated": bool(anchored_set),
        "total_clean_games": clean_games,
        "bots": bots_out,
        "h2h": h2h,
        "no_contest": nc_summary,
    }


def ref_pairwise_winrates(
    snapshot: dict[str, Any],
    ref_ids: list[str] | set[str],
) -> dict[str, dict[str, float]]:
    """Compute snapshot-calibrated pairwise win-rate % between official references from ``posterior``.

    Uses only the Bradley-Terry posterior already published in ``latest.json`` (no raw official W-L counts).
    """
    post = snapshot.get("posterior") or {}
    ref_theta = post.get("ref_theta") or {}
    ref_v = post.get("ref_v") or {}
    deck_order: list[str] = list(post.get("deck_order") or ())
    if _independent(snapshot):
        w = _resolve_meta_weights(snapshot, deck_order)
        refs = {r: np.asarray(ref_theta[r], float) for r in ref_ids if r in ref_theta}
        return {a: {b: round(float(w @ _sig(x[:, None] - y) @ w), 4)
                    for b, y in refs.items() if b != a} for a, x in refs.items()}
    if not deck_order or "shared_m" not in post:
        return {}
    w_map = {str(d["slug"]): float(d["weight"]) for d in snapshot.get("decks", [])}
    w = np.array([w_map.get(s, 1.0 / len(deck_order)) for s in deck_order], dtype=float)
    w = w / max(float(np.sum(w)), 1e-12)
    c_mat = np.asarray(post["shared_m"], dtype=float)

    valid = [str(r) for r in ref_ids if str(r) in ref_theta and str(r) in ref_v]
    out: dict[str, dict[str, float]] = {}
    for a in valid:
        ta = np.asarray(ref_theta[a], dtype=float)
        va = np.asarray(ref_v[a], dtype=float)
        for b in valid:
            if a == b:
                continue
            tb = np.asarray(ref_theta[b], dtype=float)
            vb = np.asarray(ref_v[b], dtype=float)
            lg = ta[:, None] - tb[None, :] + c_mat + va[None, :] - vb[:, None]
            p = float(np.einsum("d,h,dh->", w, w, _sig(lg)))
            out.setdefault(a, {})[b] = round(p, 4)
    return out
