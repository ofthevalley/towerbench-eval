"""Tests for towerbench-eval 0.3.0: Cut-6 Calibrated Elo, legacy 0.2.x fallback, and mastermind-v1 adapter."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import towerbench as tb
from towerbench import local_fit as LF
from towerbench.bots import refs as REFS
from towerbench.bots.refs import mastermind_v1 as MM

FALLBACK_SNAP = Path(__file__).resolve().parents[1] / "towerbench" / "data" / "fallback_references.json"
TABLES_V17 = Path(os.environ.get("CRFORGE_TABLES") or (Path.home() / ".crforge" / "tables" / "17.456.261213"))
CRFORGE_INSTALL = Path(os.environ.get("CRFORGE_INSTALL") or (Path.home() / ".crforge" / "install"))
LOCAL_MM_SOURCE = Path(
    os.environ.get("TOWERBENCH_MASTERMIND_SOURCE")
    or (Path.home() / ".cache" / "towerbench" / "models" / "mastermind-v1" / "source")
)
CACHED_MM_CKPT = Path.home() / ".cache" / "towerbench" / "models" / "mastermind-v1" / "mastermind_v1.pt"


def _build_synthetic_cut6_snapshot(*, with_ref_cov: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a self-consistent Cut-6 calibrated snapshot matching tblab.snapshot_builder's schema."""
    rng = np.random.default_rng(2026)
    N, D = 6, 5
    models = ["sfnet", "ref_a", "ref_b", "ref_c", "ref_d", "ref_e"]
    decks = [f"deck_{k}" for k in range(D)]
    w = np.array([0.32, 0.26, 0.20, 0.14, 0.08], dtype=float)
    w = w / np.sum(w)

    # Distinct per-model and per-deck piloting skills & opponent-deck vulnerabilities
    a = np.array([-0.55, 1.15, 0.45, -0.10, 0.80, -0.85], dtype=float)
    b = rng.normal(scale=0.35, size=(N, D))
    b -= (b @ w)[:, None]
    theta = a[:, None] + b

    v = rng.normal(scale=0.18, size=(N, D))
    v -= v.mean(axis=0, keepdims=True)
    v -= (v @ w)[:, None]

    c_raw = rng.normal(scale=0.30, size=(D, D))
    c_mat = 0.5 * (c_raw - c_raw.T)

    # Exact Cut-6 two-stage calibration (matching tblab.cellfit.calibrate_elo)
    t = np.ones(N, dtype=float) / float(N)
    g = np.einsum("i,id->d", t, theta)
    h_def = np.einsum("i,id->d", t, v)
    u_deck = g - h_def
    C_mat = u_deck[:, None] - u_deck[None, :] + c_mat
    beta = C_mat @ w
    u = theta - g[None, :] + beta[None, :]
    u_overall = u @ w

    kappa = float(LF.ELO_SCALE)
    base_idx = 0
    base_rating = 1028.0
    anchor_A = float(base_rating - kappa * u_overall[base_idx])
    R_cells = anchor_A + kappa * u
    R_overall = anchor_A + kappa * u_overall

    # Legacy field win rates for soft-compat fields in posterior
    lg = (
        theta[:, :, None, None]
        - theta[None, None, :, :]
        + c_mat[None, :, None, :]
        + v[:, None, None, :]
        - v.T[None, :, :, None]
    )
    P = LF._sig(lg) * (1.0 - np.eye(N))[:, None, :, None]
    W_field = np.einsum("idjh,h->id", P, w) / float(N - 1)
    O_field = W_field @ w
    baseline_wr = float(O_field[base_idx])

    ref_ids = models[1:]  # 5 reference opponents
    cov_mat = np.full((len(ref_ids), len(ref_ids)), 90.0, dtype=float)
    np.fill_diagonal(cov_mat, 180.0)
    cov_packed = [
        round(float(cov_mat[i, j]), 4)
        for i in range(len(ref_ids))
        for j in range(i, len(ref_ids))
    ]

    ref_opponents = []
    ref_theta = {}
    ref_v = {}
    ref_u = {}
    ref_elo_overall = {}
    for idx, rid in enumerate(ref_ids, start=1):
        ref_opponents.append({
            "id": rid,
            "snapshot_elo": round(float(R_overall[idx]), 1),
            "snapshot_elo_se": float(np.sqrt(cov_mat[idx - 1, idx - 1])) if with_ref_cov else 0.0,
            "status": "active",
        })
        ref_theta[rid] = theta[idx].tolist()
        ref_v[rid] = v[idx].tolist()
        ref_u[rid] = u[idx].tolist()
        ref_elo_overall[rid] = round(float(R_overall[idx]), 1)

    snap: dict[str, Any] = {
        "schema_version": 1,
        "snapshot_id": "17.456.261213-cut6-test",
        "game_data": "17.456.261213",
        "status": "active",
        "decks": [{"slug": s, "name": s, "weight": float(wi)} for s, wi in zip(decks, w)],
        "reference_opponents": ref_opponents,
        "calibration": {
            "method": "calibrated_elo_v1",
            "kappa": kappa,
            "anchor_A": anchor_A,
            "baseline_model_id": "sfnet",
            "baseline_rating": base_rating,
            "deck_order": decks,
            "w": w.tolist(),
            "g": g.tolist(),
            "beta": beta.tolist(),
            "n_cal_models": N,
            "ref_u": ref_u,
            "ref_elo_overall": ref_elo_overall,
        },
        "posterior": {
            "deck_order": decks,
            "baseline_win_rate": baseline_wr,
            "baseline_rating": base_rating,
            "shared_m": c_mat.tolist(),
            "ref_theta": ref_theta,
            "ref_v": ref_v,
            "ref_elo_cov_order": ref_ids if with_ref_cov else [],
            "ref_elo_cov_packed": cov_packed if with_ref_cov else [],
            "field_theta": theta.tolist(),
            "field_v": v.tolist(),
        },
    }
    truth = {
        "models": models,
        "decks": decks,
        "theta": theta,
        "v": v,
        "c": c_mat,
        "w": w,
        "R_cells": R_cells,
        "R_overall": R_overall,
        "g": g,
        "beta": beta,
        "anchor_A": anchor_A,
        "kappa": kappa,
    }
    return snap, truth


def test_cut6_calibrated_elo_generalist_recovers_reference_exact():
    snap, truth = _build_synthetic_cut6_snapshot(with_ref_cov=True)
    snap_nocov, _ = _build_synthetic_cut6_snapshot(with_ref_cov=False)
    decks = truth["decks"]
    c_mat = truth["c"]
    ref_theta = snap["posterior"]["ref_theta"]
    ref_v = snap["posterior"]["ref_v"]

    # Pick a non-trivial reference model (ref_a, index 1) and synthesize exact expected outcomes
    target_ref = "ref_a"
    target_idx = truth["models"].index(target_ref)
    target_elo = next(r["snapshot_elo"] for r in snap["reference_opponents"] if r["id"] == target_ref)
    true_th = np.asarray(ref_theta[target_ref], dtype=float)
    true_v = np.asarray(ref_v[target_ref], dtype=float)

    recs: list[dict[str, Any]] = []
    gid = 0
    # Dense exact-probability grid (repeated 6x so prior shrinkage is negligible)
    for rep in range(6):
        for opp in ref_theta:
            opp_th = np.asarray(ref_theta[opp], dtype=float)
            opp_v = np.asarray(ref_v[opp], dtype=float)
            for di, d_slug in enumerate(decks):
                for hi, h_slug in enumerate(decks):
                    p = float(LF._sig(true_th[di] - opp_th[hi] + c_mat[di, hi] + true_v[hi] - opp_v[di]))
                    recs.append({
                        "game": f"g{gid}_0", "matchup": f"m{gid}", "seed": gid,
                        "seats": ["__cand__", opp], "decks": [d_slug, h_slug],
                        "score_seat0": p, "fault": None, "truncated": False,
                    })
                    recs.append({
                        "game": f"g{gid}_1", "matchup": f"m{gid}", "seed": gid,
                        "seats": [opp, "__cand__"], "decks": [h_slug, d_slug],
                        "score_seat0": 1.0 - p, "fault": None, "truncated": False,
                    })
                    gid += 1

    fit = LF.fit_generalist_local(recs, "__cand__", snap, tau=1.2)
    fit_nocov = LF.fit_generalist_local(recs, "__cand__", snap_nocov, tau=1.2)

    assert fit["calibrated"] is True
    assert fit["calibration_method"] == "calibrated_elo_v1"
    assert abs(fit["elo"] - target_elo) < 0.5, f"expected {target_elo} within 0.5 Elo, got {fit['elo']}"
    assert fit["elo_ci95"][0] < fit["elo"] < fit["elo_ci95"][1]
    assert fit["meta_win_rate_ci95"][0] < fit["meta_win_rate"] < fit["meta_win_rate_ci95"][1]
    # Exact quadrature propagation: ref covariance var = (180 + 4*90)/5 = 108.0
    expected_se = float(np.hypot(fit_nocov["elo_se"], np.sqrt(108.0)))
    assert abs(fit["elo_se"] - expected_se) < 0.25, f"expected SE ~{expected_se:.2f}, got {fit['elo_se']}"

    # Per-deck Elo recovery across all decks
    for di, d_slug in enumerate(decks):
        expected_cell = float(truth["R_cells"][target_idx, di])
        got_cell = float(fit["per_deck"][d_slug]["elo"])
        assert abs(got_cell - expected_cell) < 0.8, f"deck {d_slug}: expected {expected_cell:.2f}, got {got_cell:.2f}"


def test_cut6_calibrated_elo_specialist_in_pool_and_custom():
    snap, truth = _build_synthetic_cut6_snapshot(with_ref_cov=True)
    snap_nocov, _ = _build_synthetic_cut6_snapshot(with_ref_cov=False)
    decks = truth["decks"]
    c_mat = truth["c"]
    ref_theta = snap["posterior"]["ref_theta"]
    ref_v = snap["posterior"]["ref_v"]

    target_ref = "ref_b"
    target_idx = truth["models"].index(target_ref)
    di = 2
    d_slug = decks[di]
    true_eta = float(truth["theta"][target_idx, di])
    expected_spec_elo = float(truth["R_cells"][target_idx, di])

    recs: list[dict[str, Any]] = []
    gid = 0
    for _rep in range(12):
        for opp in ref_theta:
            opp_th = np.asarray(ref_theta[opp], dtype=float)
            opp_v = np.asarray(ref_v[opp], dtype=float)
            for hi, h_slug in enumerate(decks):
                p = float(LF._sig(true_eta - opp_th[hi] + c_mat[di, hi] - opp_v[di]))
                recs.append({
                    "game": f"s{gid}_0", "matchup": f"ms{gid}", "seed": gid,
                    "seats": ["__cand__", opp], "decks": ["__user_deck__", h_slug],
                    "score_seat0": p, "fault": None, "truncated": False,
                })
                gid += 1

    in_pool = LF.fit_specialist_local(recs, "__cand__", snap, matched_pool_slug=d_slug)
    in_pool_nocov = LF.fit_specialist_local(recs, "__cand__", snap_nocov, matched_pool_slug=d_slug)
    assert in_pool["calibrated"] is True
    assert in_pool["calibration_method"] == "calibrated_elo_v1"
    assert abs(in_pool["elo"] - expected_spec_elo) < 0.5, (
        f"expected specialist Elo {expected_spec_elo:.2f}, got {in_pool['elo']}"
    )
    expected_spec_se = float(np.hypot(in_pool_nocov["elo_se"], np.sqrt(108.0)))
    assert abs(in_pool["elo_se"] - expected_spec_se) < 0.25, (
        f"expected specialist SE ~{expected_spec_se:.2f}, got {in_pool['elo_se']}"
    )
    assert in_pool["elo_ci95"][0] < in_pool["elo"] < in_pool["elo_ci95"][1]
    assert in_pool["meta_win_rate_ci95"][0] < in_pool["meta_win_rate"] < in_pool["meta_win_rate_ci95"][1]

    # Custom out-of-pool deck: candidate plays with scalar skill eta_custom against ref_theta[opp][hi]
    eta_custom = 0.65
    custom_recs: list[dict[str, Any]] = []
    for rep in range(12):
        for opp in ref_theta:
            opp_th = np.asarray(ref_theta[opp], dtype=float)
            for hi, h_slug in enumerate(decks):
                p = float(LF._sig(eta_custom - opp_th[hi]))
                custom_recs.append({
                    "game": f"c{rep}_{opp}_{hi}", "matchup": "mc", "seed": rep,
                    "seats": ["__cand__", opp], "decks": ["__user_deck__", h_slug],
                    "score_seat0": p, "fault": None, "truncated": False,
                })
    custom = LF.fit_specialist_local(custom_recs, "__cand__", snap, matched_pool_slug=None)
    expected_custom = float(truth["anchor_A"] + truth["kappa"] * (eta_custom - float(truth["w"] @ truth["g"])))
    assert custom["calibration_method"] == "calibrated_elo_v1"
    assert custom["custom_deck_unadjusted_matchups"] is True
    assert abs(custom["elo"] - expected_custom) < 0.5


def test_cut6_calibrated_elo_multi_local_and_legacy_02x_fallback():
    snap_cal, truth = _build_synthetic_cut6_snapshot(with_ref_cov=True)
    decks = truth["decks"]
    ref_ids = list(snap_cal["posterior"]["ref_theta"].keys())

    # 1. Multi-local with Cut-6 calibration
    recs_multi: list[dict[str, Any]] = []
    for i in range(40):
        opp = ref_ids[i % len(ref_ids)]
        d0, d1 = decks[i % len(decks)], decks[(i + 1) % len(decks)]
        recs_multi.append({"bots": ["bot_strong", opp], "decks": [d0, d1], "winner": 0 if i < 30 else 1})
        recs_multi.append({"bots": ["bot_weak", opp], "decks": [d0, d1], "winner": 0 if i < 10 else 1})
    mfit = LF.fit_multi_local(recs_multi, ["bot_strong", "bot_weak"], snap_cal)
    assert mfit["calibration_method"] == "calibrated_elo_v1"
    assert mfit["calibrated"] is True
    assert mfit["bots"]["bot_strong"]["elo"] > mfit["bots"]["bot_weak"]["elo"]

    # 2. Legacy 0.2.x fallback (no "calibration" key in snapshot)
    legacy_snap = json.loads(FALLBACK_SNAP.read_text(encoding="utf-8"))
    legacy_snap.pop("calibration", None)
    assert "calibration" not in legacy_snap

    l_decks = legacy_snap["posterior"]["deck_order"]
    l_refs = list(legacy_snap["posterior"]["ref_theta"].keys())
    l_recs = []
    for k in range(40):
        opp = l_refs[k % len(l_refs)]
        d0, d1 = l_decks[k % len(l_decks)], l_decks[(k + 2) % len(l_decks)]
        l_recs.append({
            "game": f"lg{k}", "matchup": f"lm{k}", "seed": k,
            "seats": ["__cand__", opp], "decks": [d0, d1],
            "score_seat0": 1.0 if k % 2 == 0 else 0.0, "fault": None, "truncated": False,
        })

    g_legacy = LF.fit_generalist_local(l_recs, "__cand__", legacy_snap)
    s_legacy = LF.fit_specialist_local(l_recs, "__cand__", legacy_snap, matched_pool_slug=l_decks[0])
    m_legacy = LF.fit_multi_local(
        [{"bots": ["b1", l_refs[0]], "decks": [l_decks[0], l_decks[1]], "winner": i % 2} for i in range(20)],
        ["b1"],
        legacy_snap,
    )
    assert g_legacy["calibration_method"] == "legacy_field_wr"
    assert s_legacy["calibration_method"] == "legacy_field_wr"
    assert m_legacy["calibration_method"] == "legacy_field_wr"
    # Verify legacy Elo matches exact baseline_rating + ELO_SCALE * (logit(O_x) - logit(baseline_wr))
    base_wr = float(legacy_snap["posterior"]["baseline_win_rate"])
    base_rating = float(legacy_snap["posterior"].get("baseline_rating", 1200.0))
    expected_legacy_elo = base_rating + LF.ELO_SCALE * (LF._logit(g_legacy["meta_win_rate"]) - LF._logit(base_wr))
    assert abs(g_legacy["elo"] - expected_legacy_elo) < 0.3


def test_mastermind_v1_registration_and_metadata():
    assert tuple(int(x) for x in tb.__version__.split(".")) >= (0, 3, 0)
    assert REFS.REF_ADAPTERS["mastermind-v1"] == "towerbench.bots.refs.mastermind_v1:make"
    assert MM.DEFAULT_WEIGHTS_SHA256 == "b6cdfdbeb722ad5202749f63187d874ef12c1113d7c7d38af689fc4946186514"
    assert MM.DEFAULT_SOURCE_COMMIT == "ca07ef4e56e1af3bc80d3e6a61b13f8f03bda0f8"
    assert callable(MM.make)


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("crforge_env") is None
    or not CRFORGE_INSTALL.exists()
    or not TABLES_V17.exists()
    or not LOCAL_MM_SOURCE.exists()
    or not CACHED_MM_CKPT.exists(),
    reason="live mastermind-v1 weights/source or crforge Schema-5 runtime not available",
)
def test_mastermind_v1_loads_and_handles_schema5_tick0_unseen_queue():
    import crforge_env as ce

    ref_spec = {
        "id": "mastermind-v1",
        "adapter": "towerbench.bots.refs.mastermind_v1:make",
        "weights_url": MM.DEFAULT_WEIGHTS_URL,
        "weights_sha256": MM.DEFAULT_WEIGHTS_SHA256,
        "source_url": MM.DEFAULT_SOURCE_URL,
        "needs_tables": False,
        "needs_fields": False,
        "adapter_kwargs": {
            "source_dir": str(LOCAL_MM_SOURCE),
            "checkpoint": str(CACHED_MM_CKPT),
            "device": "cpu",
            "threads": 2,
        },
    }
    entry = REFS.build_reference_roster_entry(ref_spec, tables=TABLES_V17, offline=True)
    bot = entry["bot"]
    assert entry["id"] == "mastermind-v1"
    assert entry["needs_fields"] is False
    assert entry["hidden_reads"] == []

    desc = bot.describe()
    assert desc["kind"] == "mastermind-v1"
    assert desc["license"] == "AGPL-3.0-only"
    assert desc["runtime"] == "torch"
    assert desc["weights_sha256"] == MM.DEFAULT_WEIGHTS_SHA256

    deck = ["ArcherQueen", "RoyalHogs", "Cannon", "Earthquake", "IceSpirits", "Log", "RoyalDelivery", "Skeletons"]
    v = ce.VectorBattle(1, install=str(CRFORGE_INSTALL), tables=str(TABLES_V17))
    try:
        assert v.schema.version == 5
        bot.bind(v)
        side = ce.SideSetup(towers="King_PrincessTowers")
        v.reset([42], [deck], [deck], [[0] * 8], [[0] * 8], [side], [side])
        # Confirm Schema 5 tick-0 queue[1..3] are -1
        q_cols = list(v.schema.header["queue"])
        q0 = v.observations[0, 0, q_cols].tolist()
        assert q0[0] >= 0 and q0[1:] == [-1, -1, -1], f"expected Schema 5 unseen queue [card, -1, -1, -1], got {q0}"

        game = tb.Game(
            "mm_test_0",
            0,
            tuple(deck),
            (0,) * 8,
            "King_PrincessTowers",
            "King_PrincessTowers",
            np.random.default_rng(7),
            card_level=11,
            tower_level=11,
        )
        bot.begin(0, 0, game)
        actions = bot.act(np.array([0], dtype=np.int32), np.array([0], dtype=np.int32))
        assert actions.shape == (1,)
        act_id = int(actions[0])
        assert bool(v.masks[0, 0, act_id]), f"mastermind-v1 returned illegal action {act_id}"
        bot.end(0, 0)
    finally:
        v.close()
