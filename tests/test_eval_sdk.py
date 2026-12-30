"""Unit tests for the TowerBench single-author evaluation SDK (deck, references, local_fit, plotting, CLI)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import towerbench as tb
from towerbench import deck as DK
from towerbench import local_fit as LF
from towerbench import plotting as PL
from towerbench import references as REF
from towerbench import sdk_cli

TABLES_V17 = Path.home() / ".crforge" / "tables" / "17.456.261213"
FALLBACK_SNAP = Path(__file__).resolve().parents[1] / "towerbench" / "data" / "fallback_references.json"


# ---------------------------------------------------------------------------
# 1. Deck parsing & validation
# ---------------------------------------------------------------------------
def test_deck_native_crforge_json_and_aliases():
    raw = {
        "name": "Hog 2.6",
        "cards": ["Cannon", "Musketeer", "Ice Golem", "Fireball", "Hog Rider", "Ice Spirit", "Skeletons", "The Log"],
        "slots": ["evo", "evo", "hero", "normal", "normal", "normal", "normal", "normal"],
        "tower": "Tower Princess",
    }
    d = DK.Deck.from_dict(raw, tables=TABLES_V17 if TABLES_V17.exists() else None)
    assert d.cards == ("Cannon", "Musketeer", "IceGolemite", "Fireball", "HogRider", "IceSpirits", "Skeletons", "Log")
    assert d.slots == ("evo", "evo", "hero", "normal", "normal", "normal", "normal", "normal")
    assert d.tower == "King_PrincessTowers"
    pe = d.to_pool_entry("hog26")
    assert pe["crforge"]["cards"] == list(d.cards)
    assert pe["crforge"]["forms"] == list(d.slots)
    assert pe["crforge"]["tower"] == "King_PrincessTowers"


@pytest.mark.skipif(not TABLES_V17.exists(), reason="local crforge v17 tables not present")
def test_deck_supercell_share_url_and_api_json():
    cat = DK.TableCatalog(TABLES_V17)
    rows = ["Cannon", "Musketeer", "IceGolemite", "Fireball", "HogRider", "IceSpirits", "Skeletons", "Log"]
    scids = [cat.card_to_scid[r] for r in rows]
    url = (
        "https://link.clashroyale.com/en/?clashroyale://copyDeck?"
        f"deck={';'.join(map(str, scids))}&slots=1;1;2;0;0;0;0;0&tt=159000000"
    )
    d_url = DK.Deck.parse(url, tables=cat)
    assert d_url.cards == tuple(rows)
    assert d_url.slots == ("evo", "evo", "hero", "normal", "normal", "normal", "normal", "normal")
    assert d_url.tower == "King_PrincessTowers"

    api_json = {
        "name": "API Hog 2.6",
        "cards": [
            {"id": scids[0], "name": "Cannon", "evolutionLevel": 1},
            {"id": scids[1], "name": "Musketeer", "evolutionLevel": 1},
            {"id": scids[2], "name": "Ice Golem", "evolutionLevel": 2},
            {"id": scids[3], "name": "Fireball"},
            {"id": scids[4], "name": "Hog Rider"},
            {"id": scids[5], "name": "Ice Spirit"},
            {"id": scids[6], "name": "Skeletons"},
            {"id": scids[7], "name": "The Log"},
        ],
        "supportCards": [{"id": 159000000, "name": "Tower Princess"}],
    }
    d_api = DK.Deck.parse(api_json, tables=cat)
    assert d_api.canonical_key() == d_url.canonical_key()


def test_deck_validation_errors():
    with pytest.raises(ValueError, match="8 cards"):
        DK.Deck(cards=("Cannon", "Log"))
    with pytest.raises(ValueError, match="duplicate"):
        DK.Deck(cards=("Cannon",) * 8)


# ---------------------------------------------------------------------------
# 2. Bot interface: SingleGameBot, PerSeatBot alias, from_fn, fair-play Game
# ---------------------------------------------------------------------------
def test_single_game_bot_and_from_fn():
    assert tb.PerSeatBot is tb.SingleGameBot
    bot2 = tb.from_fn(lambda obs, mask: int(np.flatnonzero(mask)[0]))
    bot3 = tb.from_fn(lambda obs, mask, game: int(game.seat) + int(mask[1]))

    class FakeVec:
        observations = np.zeros((2, 2, 4), np.int32)
        masks = np.array([[[0, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 1, 0]]], np.uint8)

    g = tb.Game("g0", 0, ("Cannon",) * 8, (0,) * 8, "King_PrincessTowers", "King_ChefTowers", np.random.default_rng(1))
    assert g.deck == ("Cannon",) * 8
    assert g.decks == (["Cannon"] * 8, [])
    assert g.towers == ("King_PrincessTowers", "King_ChefTowers")

    bot2.bind(FakeVec())
    bot2.begin(0, 0, g)
    out = bot2.act(np.array([0]), np.array([0]))
    assert out.tolist() == [1]
    bot2.end(0, 0)

    bot3.bind(FakeVec())
    bot3.begin(0, 0, g)
    assert bot3.act(np.array([0]), np.array([0])).tolist() == [1]


# ---------------------------------------------------------------------------
# 3. Version-indexed snapshots, frozen cutoffs, 3-tier fallback & SHA-256
# ---------------------------------------------------------------------------
def test_snapshot_version_matching_and_frozen_cutoff(tmp_path):
    cache_dir = tmp_path / "cache"
    sroot = cache_dir / "snapshots"
    (sroot / "16.635.8").mkdir(parents=True)
    (sroot / "17.456.261213").mkdir(parents=True)

    fb = json.loads(FALLBACK_SNAP.read_text(encoding="utf-8"))
    fb_sid = fb["snapshot_id"]
    snap17 = json.loads(json.dumps(fb))
    snap16 = json.loads(json.dumps(fb))
    snap16["snapshot_id"] = "16.635.8-20261205"
    snap16["game_data"] = "16.635.8"
    snap16["status"] = "frozen"
    snap16["cutoff_at"] = "2026-12-06T00:00:00Z"

    index = {
        "schema_version": 1,
        "updated_at": "2026-12-19T19:00:00Z",
        "active_game_data": "17.456.261213",
        "editions": {
            "17.456.261213": {
                "status": "active",
                "latest_snapshot_id": fb_sid,
                "latest_url": "17.456.261213/latest.json",
                "meta_pool_url": "17.456.261213/meta_pool.json",
                "cutoff_at": None,
                "snapshots": [fb_sid],
            },
            "16.635.8": {
                "status": "frozen",
                "latest_snapshot_id": "16.635.8-20261205",
                "latest_url": "16.635.8/latest.json",
                "meta_pool_url": "16.635.8/meta_pool.json",
                "cutoff_at": "2026-12-06T00:00:00Z",
                "snapshots": ["16.635.8-20261205"],
            },
        },
    }
    (sroot / "index.json").write_text(json.dumps(index), encoding="utf-8")
    (sroot / "17.456.261213" / "latest.json").write_text(json.dumps(snap17), encoding="utf-8")
    (sroot / "16.635.8" / "latest.json").write_text(json.dumps(snap16), encoding="utf-8")
    # Meta pool update on active 17.456.261213 shifts deck 0 weight cleanly
    meta = {
        "updated_at": "2026-12-19T04:00:00Z",
        "weights": {d["slug"]: (0.5 if i == 0 else 0.5 / (len(snap17["decks"]) - 1)) for i, d in enumerate(snap17["decks"])},
    }
    (sroot / "17.456.261213" / "meta_pool.json").write_text(json.dumps(meta), encoding="utf-8")

    # 1. Auto-match active 17.456.261213 merges meta_pool weights
    r17 = REF.resolve_snapshot("auto", local_game_data="17.456.261213", offline=True, cache_dir=cache_dir)
    assert r17.snapshot_id == fb_sid
    assert r17.frozen_notice is None
    assert abs(r17.decks[0]["weight"] - 0.5) < 1e-6

    # 2. Auto-match older 16.635.8 gets frozen cutoff + non-fatal notice
    r16 = REF.resolve_snapshot("auto", local_game_data="16.635.8", offline=True, cache_dir=cache_dir)
    assert r16.snapshot_id == "16.635.8-20261205"
    assert r16.frozen_notice is not None and "frozen cutoff edition 16.635.8" in r16.frozen_notice

    # 3. Bump-proof same-major min(crforge, published): newer minor/patch local crforge cleanly uses latest compatible snapshot
    r_ahead = REF.resolve_snapshot("auto", local_game_data="17.999.0", offline=True, cache_dir=cache_dir)
    assert r_ahead.game_data == "17.456.261213"
    assert r_ahead.frozen_notice is not None and "17.999.0" in r_ahead.frozen_notice
    assert r_ahead.version_mismatch_warning is None

    # 3a. Cross-major local crforge (e.g. 18.x when only 17.x published) raises SnapshotVersionMismatchError unless allow_mismatch=True
    with pytest.raises(REF.SnapshotVersionMismatchError, match="major version"):
        REF.resolve_snapshot("auto", local_game_data="18.0.0", offline=True, cache_dir=cache_dir)
    r_maj = REF.resolve_snapshot("auto", local_game_data="18.0.0", offline=True, allow_mismatch=True, cache_dir=cache_dir)
    assert r_maj.game_data == "17.456.261213"
    assert r_maj.version_mismatch_warning is not None and "major version" in r_maj.version_mismatch_warning

    # 3b. Local crforge OLDER than all published editions raises SnapshotVersionMismatchError unless allow_mismatch=True
    with pytest.raises(REF.SnapshotVersionMismatchError):
        REF.resolve_snapshot("auto", local_game_data="15.0.0", offline=True, cache_dir=cache_dir)
    r_mis = REF.resolve_snapshot("auto", local_game_data="15.0.0", offline=True, allow_mismatch=True, cache_dir=cache_dir)
    assert r_mis.version_mismatch_warning is not None

    # 3c. Deck-validity guard against local crforge TableCatalog catches missing cards / Evo / Hero forms
    bad_tables = tmp_path / "tables_missing_cards"
    bad_tables.mkdir()
    (bad_tables / "spells_characters.json").write_text(json.dumps({
        "version": "17.456.261213",
        "id": 26,
        "rows": {"Knight": {"index": 0}, "Archer": {"index": 1}},
    }), encoding="utf-8")
    with pytest.raises(REF.SnapshotVersionMismatchError, match="unsupported by local crforge tables"):
        REF.resolve_snapshot("auto", tables=bad_tables, offline=True, cache_dir=cache_dir)
    r_bad = REF.resolve_snapshot("auto", tables=bad_tables, offline=True, allow_mismatch=True, cache_dir=cache_dir)
    assert r_bad.version_mismatch_warning is not None and "unsupported by local crforge tables" in r_bad.version_mismatch_warning

    # 4. Bundled fallback works on completely empty offline cache
    r_fb = REF.resolve_snapshot("auto", local_game_data="17.456.261213", offline=True, cache_dir=tmp_path / "empty")
    assert r_fb.source == "bundled"
    assert len(r_fb.decks) >= 20
    assert len(r_fb.decks) == len(fb["decks"])


def test_ensure_artifact_weights_dir_and_sha_check(tmp_path):
    wdir = tmp_path / "weights"
    (wdir / "golemsmash-v1").mkdir(parents=True)
    f = wdir / "golemsmash-v1" / "model.onnx"
    f.write_bytes(b"fake-onnx-bytes")
    good_sha = hashlib.sha256(b"fake-onnx-bytes").hexdigest()

    got = REF.ensure_artifact(
        "https://example.invalid/model.onnx", sha256=good_sha,
        ref_id="golemsmash-v1", filename="model.onnx", weights_dir=wdir, offline=True,
    )
    assert got == f
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        REF.ensure_artifact(
            "https://example.invalid/model.onnx", sha256="0" * 64,
            ref_id="golemsmash-v1", filename="model.onnx", weights_dir=wdir, offline=True,
        )


# ---------------------------------------------------------------------------
# 4. Fixed-reference 3-table calibration & paired comparisons
# ---------------------------------------------------------------------------
def test_fixed_reference_generalist_recovers_true_elo():
    snap = json.loads(FALLBACK_SNAP.read_text(encoding="utf-8"))
    post = snap["posterior"]
    decks = post["deck_order"]
    c_mat = np.asarray(post["shared_m"], float)
    ref_theta = {k: np.asarray(v, float) for k, v in post["ref_theta"].items()}
    ref_v = {k: np.asarray(v, float) for k, v in post["ref_v"].items()}

    # Synthesize a candidate identical in strength to crrl-ppo-724m-v1 (expected fractional wins)
    target_ref = "crrl-ppo-724m-v1"
    target_elo = next(r["snapshot_elo"] for r in snap["reference_opponents"] if r["id"] == target_ref)
    true_theta = ref_theta[target_ref]
    true_v = ref_v[target_ref]

    recs = []
    idx = 0
    for opp in ref_theta:
        for di, d_slug in enumerate(decks):
            hi = (di * 3 + 1) % len(decks)
            h_slug = decks[hi]
            p = float(LF._sig(true_theta[di] - ref_theta[opp][hi] + c_mat[di, hi] + true_v[hi] - ref_v[opp][di]))
            # Fractional expected score in paired games tests exact MLE recovery with zero sampling noise
            recs.append({"game": f"g{idx}_0", "matchup": f"m{idx}", "seed": idx,
                         "seats": ["__cand__", opp], "decks": [d_slug, h_slug], "score_seat0": p, "fault": None, "truncated": False})
            recs.append({"game": f"g{idx}_1", "matchup": f"m{idx}", "seed": idx,
                         "seats": [opp, "__cand__"], "decks": [h_slug, d_slug], "score_seat0": 1.0 - p, "fault": None, "truncated": False})
            idx += 1

    fit = LF.fit_generalist_local(recs, "__cand__", snap)
    assert fit["calibrated"] is True
    assert abs(fit["elo"] - target_elo) < 12.0, f"expected ~{target_elo}, got {fit['elo']}"
    assert fit["elo_ci95"][0] < fit["elo"] < fit["elo_ci95"][1]


def test_fixed_reference_specialist_in_pool_and_custom():
    snap = json.loads(FALLBACK_SNAP.read_text(encoding="utf-8"))
    decks = snap["posterior"]["deck_order"]
    refs = list(snap["posterior"]["ref_theta"].keys())

    recs = []
    for k in range(60):
        opp = refs[k % len(refs)]
        h_slug = decks[k % len(decks)]
        y = 1.0 if opp == "royalefish-general-12m-v424k-r2" else (0.5 if opp == "crrl-ppo-724m-v1" else 0.0)
        recs.append({"game": f"s{k}", "matchup": f"m{k}", "seed": k,
                     "seats": ["__cand__", opp], "decks": ["__user_deck__", h_slug],
                     "score_seat0": y, "fault": None, "truncated": False})

    in_pool = LF.fit_specialist_local(recs, "__cand__", snap, matched_pool_slug="hog-26")
    assert in_pool["calibrated"] and not in_pool["custom_deck_unadjusted_matchups"]
    assert 900.0 < in_pool["elo"] < 1400.0

    custom = LF.fit_specialist_local(recs, "__cand__", snap, matched_pool_slug=None)
    assert custom["calibrated"] and custom["custom_deck_unadjusted_matchups"]
    assert 900.0 < custom["elo"] < 1400.0


def test_paired_compare_and_head_to_head():
    base = [{"opp_id": "golemsmash-v1", "cand_deck": "hog-rider", "opp_deck": "golem",
             "seed": i, "seat": i % 2, "y": 0.0 if i % 3 else 1.0} for i in range(60)]
    cand = [{**r, "y": 1.0 if i < 48 else r["y"]} for i, r in enumerate(base)]
    cmp = LF.paired_compare_outcomes(cand, base, cand_elo=1350.0, base_elo=1240.0, min_delta_elo=20.0)
    assert cmp["paired_games"] == 60
    assert cmp["improved"] is True
    assert cmp["p_value"] < 1e-4

    h2h_recs = []
    for p in range(40):
        # Candidate wins 34/40 pairs
        w = 1.0 if p < 34 else 0.0
        h2h_recs.append({"game": f"h{p}_0", "matchup": f"m{p}", "seed": p,
                         "seats": ["c", "b"], "decks": ["hog-rider", "golem"], "score_seat0": w, "fault": None, "truncated": False})
        h2h_recs.append({"game": f"h{p}_1", "matchup": f"m{p}", "seed": p,
                         "seats": ["b", "c"], "decks": ["golem", "hog-rider"], "score_seat0": 1.0 - w, "fault": None, "truncated": False})
    h2h = LF.head_to_head_stats(h2h_recs, "c", "b", min_delta_elo=50.0)
    assert h2h["pairs"] == 40 and h2h["improved"] is True and h2h["p_value"] < 1e-5


# ---------------------------------------------------------------------------
# 5. Plotting & CLI smoke
# ---------------------------------------------------------------------------
def test_plotting_writes_pngs_and_pdf(tmp_path):
    summary = {
        "bot": "demo_bot:make",
        "snapshot_id": "17.456.261213-20261219",
        "mode": "generalist",
        "elo": 1275.0,
        "elo_ci95": [1220.0, 1330.0],
        "reference_elos": {
            "royalefish-general-12m-v424k-r2": {"elo": 1082.3, "elo_se": 10.6},
            "crrl-ppo-724m-v1": {"elo": 1281.9, "elo_se": 8.2},
            "golemsmash-v1": {"elo": 1507.2, "elo_se": 9.8},
        },
        "per_opponent": {
            "royalefish-general-12m-v424k-r2": {"games": 20, "wins": 15.0, "win_rate": 0.75, "ci95": [0.53, 0.89]},
            "crrl-ppo-724m-v1": {"games": 20, "wins": 10.0, "win_rate": 0.50, "ci95": [0.30, 0.70]},
            "golemsmash-v1": {"games": 20, "wins": 4.0, "win_rate": 0.20, "ci95": [0.08, 0.42]},
        },
        "deck_opponent_matrix": {
            "hog-rider": {"golemsmash-v1": {"games": 4, "wins": 1.0}, "crrl-ppo-724m-v1": {"games": 4, "wins": 2.0}},
            "royal-hogs": {"golemsmash-v1": {"games": 4, "wins": 1.0}, "crrl-ppo-724m-v1": {"games": 4, "wins": 2.5}},
        },
        "runtime": {
            "latency_p50_ms": 12.4, "latency_p95_ms": 24.1, "latency_max_ms": 58.0,
            "non_wait_p50_ms": 14.2, "non_wait_p95_ms": 28.5, "non_wait_max_ms": 61.0,
            "hangs": 0, "illegal_actions": 0, "bot_errors": 0, "faults": 0,
            "decisions": 12000, "card_plays": 420, "ability_windows": 200, "ability_plays": 12,
        },
        "outcomes": [
            {"game": "g0", "seat": 0, "opp_id": "golemsmash-v1", "y": 0.0, "cand_crowns": 0, "opp_crowns": 2, "duration_s": 145.0, "card_plays": 19},
            {"game": "g1", "seat": 1, "opp_id": "royalefish-general-12m-v424k-r2", "y": 1.0, "cand_crowns": 2, "opp_crowns": 1, "duration_s": 215.0, "card_plays": 24},
        ],
    }
    paths = PL.save_eval_plots(summary, tmp_path)
    names = {p.name for p in paths}
    expected_pdf = PL.pdf_filename_for(summary)
    assert {"elo_ladder.png", "diagnostics.png", "deck_heatmap.png", expected_pdf} <= names
    assert all(p.stat().st_size > 1000 for p in paths)


def test_packed_ref_covariance_propagates_off_diagonals():
    snap = json.loads(FALLBACK_SNAP.read_text(encoding="utf-8"))
    post = snap["posterior"]
    assert "ref_elo_cov_order" in post and "ref_elo_cov_packed" in post
    order = post["ref_elo_cov_order"]
    packed = post["ref_elo_cov_packed"]
    assert len(packed) == len(order) * (len(order) + 1) // 2

    used = {rid: 20 for rid in order}
    se_map = {r["id"]: float(r["snapshot_elo_se"]) for r in snap["reference_opponents"]}
    var_full = LF._ref_calibration_var(used, post, se_map)
    var_diag = LF._ref_calibration_var(used, {}, se_map)
    # Off-diagonal anchor correlations are positive (~0.5), so full covariance variance must exceed diagonal-only
    assert var_full > var_diag * 1.3


def test_sdk_cli_decks_snapshots_and_compare(tmp_path, capsys):
    assert sdk_cli.main(["snapshots", "--offline", "--json", "-"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "editions" in out

    assert sdk_cli.main(["decks", "--offline", "--json", "-"]) == 0
    decks = json.loads(capsys.readouterr().out)
    assert len(decks) == 45

    base_p = tmp_path / "base.json"
    cand_p = tmp_path / "cand.json"
    base_outcomes = [{"opp_id": "golemsmash-v1", "cand_deck": "hog-rider", "opp_deck": "golem",
                      "seed": i, "seat": i % 2, "y": 0.0} for i in range(30)]
    cand_outcomes = [{**r, "y": 1.0} for r in base_outcomes]
    base_p.write_text(json.dumps({"bot": "b", "elo": 1100.0, "runtime": {"bot_errors": 0, "hangs": 0, "illegal_actions": 0}, "outcomes": base_outcomes}))
    cand_p.write_text(json.dumps({"bot": "c", "elo": 1350.0, "runtime": {"bot_errors": 0, "hangs": 0, "illegal_actions": 0}, "outcomes": cand_outcomes}))
    rc = sdk_cli.main(["compare", "--candidate", str(cand_p), "--baseline", str(base_p), "--json", "-"])
    assert rc == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert cmp_out["improved"] is True


def test_level_display_and_override(tmp_path):
    from towerbench.diagnostics import CheckItem, TestResult
    from towerbench.plotting import build_report_html
    from towerbench.sdk import EvalResult

    tr11 = TestResult(bot_name="my_bot:make", game_data="17.456.261213", checks=[CheckItem("k", "Check", "PASS", "ok")])
    assert "Level 11" in tr11.format_text()
    assert "(custom)" not in tr11.format_text()
    assert tr11.to_dict()["card_level"] == 11

    tr16 = TestResult(bot_name="my_bot:make", game_data="17.456.261213", checks=[CheckItem("k", "Check", "PASS", "ok")], card_level=16)
    assert "Level 16 (custom)" in tr16.format_text()
    assert tr16.to_dict()["card_level"] == 16

    er = EvalResult(data={
        "bot": "my_bot:make",
        "snapshot_id": "17.456.261213-20261219",
        "game_data": "17.456.261213",
        "card_level": 11,
        "mode": "generalist",
        "mode_detail": "20 meta decks",
        "total_clean_games": 60,
        "opponents": ["golemsmash-v1"],
        "elo": 1200.0,
        "elo_ci95": [1150.0, 1250.0],
        "meta_win_rate": 0.5,
        "meta_win_rate_ci95": [0.4, 0.6],
        "runtime": {"latency_p50_ms": 10.0, "non_wait_p50_ms": 12.0, "hangs": 0},
        "per_opponent": {"golemsmash-v1": {"wins": 30.0, "games": 60, "win_rate": 0.5}},
    })
    assert "Level 11 (cards & towers)" in er.format_text()
    html = build_report_html(er.data, tmp_path)
    assert "Level: <strong>11</strong> (cards &amp; towers)" in html


def test_win_rate_primary_cli_and_pdf_report(tmp_path):
    from towerbench.plotting import build_report_html
    from towerbench.sdk import EvalResult

    outcomes = [
        {
            "game": f"g{i}",
            "seat": i % 2,
            "opp_id": "golemsmash-v1" if i < 4 else "crrl-ppo-724m-v1",
            "cand_deck": "royal-hogs" if i % 2 == 0 else "graveyard",
            "opp_deck": "golem" if i % 2 == 0 else "bait",
            "y": 1.0 if i in (0, 2, 4, 5, 6) else 0.0,
            "cand_crowns": 2 if i in (0, 2, 4, 5, 6) else 0,
            "opp_crowns": 1 if i in (0, 2, 4, 5, 6) else 1,
            "duration_s": 165.0 if i < 3 else (240.0 if i < 6 else 300.0),
            "card_plays": 32,
            "ability_windows": 10,
            "ability_plays": 3,
            "first_play_s": 5.0,
            "capped_wait_decisions": 4,
            "decisions": 500,
            "run_refusals": 1 if i == 0 else 0,
            "stalled": False,
        }
        for i in range(8)
    ]
    data = {
        "bot": "Kylmaro-PlanC-u280",
        "snapshot_id": "17.456.261213-20261221",
        "game_data": "17.456.261213",
        "card_level": 11,
        "mode": "generalist",
        "mode_detail": "20 meta decks",
        "total_games": 10,
        "total_clean_games": 8,
        "opponents": ["golemsmash-v1", "crrl-ppo-724m-v1"],
        "elo": 1387.0,
        "elo_ci95": [1301.0, 1473.0],
        "meta_win_rate": 0.695,
        "meta_win_rate_ci95": [0.587, 0.785],
        "reference_elos": {
            "golemsmash-v1": {"elo": 1540.0, "elo_se": 17.0},
            "crrl-ppo-724m-v1": {"elo": 1316.0, "elo_se": 15.0},
        },
        "per_opponent": {
            "golemsmash-v1": {"wins": 2.0, "games": 4, "win_rate": 0.5, "ci95": [0.15, 0.85]},
            "crrl-ppo-724m-v1": {"wins": 3.0, "games": 4, "win_rate": 0.75, "ci95": [0.30, 0.95]},
        },
        "ref_h2h_pct": {
            "golemsmash-v1": {"crrl-ppo-724m-v1": 78},
            "crrl-ppo-724m-v1": {"golemsmash-v1": 22},
        },
        "deck_opponent_matrix": {
            "royal-hogs": {
                "golemsmash-v1": {"wins": 2.0, "games": 2},
                "crrl-ppo-724m-v1": {"wins": 1.0, "games": 2},
            },
            "graveyard": {
                "golemsmash-v1": {"wins": 0.0, "games": 2},
                "crrl-ppo-724m-v1": {"wins": 2.0, "games": 2},
            },
        },
        "runtime": {
            "latency_p50_ms": 13.8,
            "latency_p95_ms": 28.4,
            "latency_max_ms": 88.2,
            "non_wait_p50_ms": 16.1,
            "non_wait_p95_ms": 31.7,
            "non_wait_max_ms": 91.5,
            "hangs": 2,
            "illegal_actions": 0,
            "bot_errors": 0,
            "faults": 0,
            "decisions": 4000,
            "ability_windows": 80,
            "ability_plays": 24,
        },
        "outcomes": outcomes,
    }
    txt = EvalResult(data=data).format_text()
    # Win-rate primary (empirical first, Est. Field WR clearly separated), W-L format, Estimated Elo for reference only
    assert txt.index("Win Rate:") < txt.index("Est. Field WR:") < txt.index("Estimated Elo:")
    assert "62.5%" in txt and "69.5%" in txt
    assert "5W–3L" in txt
    assert "2W–2L" in txt
    assert "3W–1L" in txt
    assert "58.7%" not in txt and "15.0%" not in txt
    assert "[for reference only]" in txt
    assert "may differ" in txt
    assert "Reference Elo" not in txt

    html = build_report_html(data, tmp_path)
    # No KPI subtitles, no card-sub captions, no FOR REFERENCE clutter, empirical Win Rate, W-L records
    assert 'class="kpi-sub' not in html
    assert 'class="card-sub' not in html
    assert "FOR REFERENCE" not in html
    assert "62.5%" in html
    assert "2W–2L" in html and "3W–1L" in html
    assert "[15.0–85.0%]" not in html
    assert "◀ Lost" in html and "Won ▶" in html
    assert "Your Deck" in html and "Opponent Bot →" in html
    assert "Matchups vs. Opponent's Deck" in html
    assert "Elo-adjusted" in html
    assert "Est. Elo" in html
    assert "~1387 ± 86" in html and "(1301–1473)" not in html
    assert "hm-row-loc" in html and "hm-local-cell" in html
    assert "winning by 1 more crown" in html
    assert "Runtime &amp; Gameplay Diagnostics" in html
    assert "Game Phase Breakdown" in html and "Game Duration — Wins vs. Losses" in html
    assert "made decisions in a median of" in html
    assert "95%</strong> of ticks finished within" in html
    assert "<th>Opponent Deck</th><th class=\"num\">Expected</th>" in html and "Actual (W–L)" in html and "Delta" in html
    assert "The model won" in html
    assert "0.03%" in html  # 1 run refusal / 4000 decisions

    # Verify all dynamic diagnostic branches adapt to actual outcomes (never hardcoded!)
    bad_outcomes = [
        {
            **outcomes[0],
            "game": f"b{i}",
            "seat": i % 2,
            "y": 1.0 if (i % 2 == 0) else 0.0,  # 100% seat 0 vs 0% seat 1 -> 100 pp gap!
            "ability_windows": 20,
            "ability_plays": 0,  # 0 abilities pressed
            "capped_wait_decisions": 50,
            "decisions": 500,
            "run_refusals": 5,  # 1.0% elevated refusals
            "stalled": (i == 0),
        }
        for i in range(6)
    ]
    bad_data = {
        **data,
        "total_clean_games": 6,
        "outcomes": bad_outcomes,
        "runtime": {
            **data["runtime"],
            "latency_max_ms": 3450.0,
            "hangs": 2,
            "decisions": 3000,
            "ability_windows": 120,
            "ability_plays": 0,
            "run_refusals": 30,
        },
        "diagnostics": {
            "run_refusals": 30,
            "stalled_games": 1,
            "run_refusal_counts": {"INSUFFICIENT_ELIXIR": 25, "not_placed": 5},
        },
    }
    bad_html = build_report_html(bad_data, tmp_path)
    assert "Exceeded the" in bad_html and "3,000 ms" in bad_html
    assert "Never pressed a Hero or Champion ability" in bad_html
    assert "INSUFFICIENT_ELIXIR" in bad_html and "not_placed" in bad_html
    assert "elevated rate may hurt win rate" in bad_html
    assert "Opponent Bot →" in bad_html and "% of Games" in bad_html
    assert "When you WIN" in bad_html and "When you LOSE" in bad_html
    assert "check for a top/bottom coordinate-flip bug" in bad_html
    assert "check whether the bot gets stuck outputting WAIT" in bad_html
    assert "elevated elixir waste" in bad_html

    # And verify 0 refusals renders cleanly without refusal boilerplate
    zero_rref_data = {
        **data,
        "outcomes": [{**o, "run_refusals": 0} for o in outcomes],
        "runtime": {**data["runtime"], "run_refusals": 0},
        "diagnostics": {"run_refusals": 0, "stalled_games": 0, "run_refusal_counts": {}},
    }
    zero_html = build_report_html(zero_rref_data, tmp_path)
    assert "Had <strong>0</strong> delayed execution refusals." in zero_html
    assert "PLACEMENT_BLOCKED" not in zero_html

    # Verify objective Elo-based adjustment (NO manual specialist exclusion!):
    # Candidate (Elo 1400) plays a 1600-Elo 1-deck GolemSmash specialist (expected 24% -> actual 25% = +1%)
    # plus a 1400-Elo generalist (expected 50% -> 90% vs golem, 10% vs x-bow, 50% vs hog-rider).
    # All 60 golem games are kept (no exclusion), and golem lands in Best Matchups while x-bow is Hardest!
    spec_outcomes = []
    for i in range(40):
        spec_outcomes.append({"game": f"s{i}", "seat": i % 2, "opp_id": "golemsmash-spec", "cand_deck": "hog-rider", "opp_deck": "golem", "y": 1.0 if i < 10 else 0.0, "cand_crowns": 1 if i < 10 else 0, "opp_crowns": 0 if i < 10 else 1, "duration_s": 210.0})
    for i in range(20):
        spec_outcomes.append({"game": f"gg{i}", "seat": i % 2, "opp_id": "gen-bot", "cand_deck": "hog-rider", "opp_deck": "golem", "y": 1.0 if i < 18 else 0.0, "cand_crowns": 1, "opp_crowns": 0, "duration_s": 210.0})
        spec_outcomes.append({"game": f"gx{i}", "seat": i % 2, "opp_id": "gen-bot", "cand_deck": "hog-rider", "opp_deck": "x-bow", "y": 1.0 if i < 2 else 0.0, "cand_crowns": 0, "opp_crowns": 1, "duration_s": 210.0})
        spec_outcomes.append({"game": f"gh{i}", "seat": i % 2, "opp_id": "gen-bot", "cand_deck": "hog-rider", "opp_deck": "hog-rider", "y": 1.0 if i < 10 else 0.0, "cand_crowns": 1, "opp_crowns": 0, "duration_s": 210.0})
    spec_data = {
        **data,
        "elo": 1400.0,
        "total_clean_games": len(spec_outcomes),
        "reference_elos": {
            "golemsmash-spec": {"elo": 1600.0, "elo_se": 20.0},
            "gen-bot": {"elo": 1400.0, "elo_se": 20.0},
        },
        "per_opponent": {
            "golemsmash-spec": {"wins": 10.0, "games": 40, "win_rate": 0.25},
            "gen-bot": {"wins": 30.0, "games": 60, "win_rate": 0.5},
        },
        "outcomes": spec_outcomes,
    }
    spec_html = build_report_html(spec_data, tmp_path)
    best_sec = spec_html.split("<h3>Strongest Against</h3>", 1)[1].split("<h3>Weakest Against</h3>", 1)[0]
    hard_sec = spec_html.split("<h3>Weakest Against</h3>", 1)[1].split("</section>", 1)[0]
    assert "golem" in best_sec and "(28–32)" in best_sec and "x-bow" in hard_sec


def test_dynamic_opponent_presets_and_404_fallback(tmp_path, monkeypatch, capsys):
    import urllib.error
    from towerbench import sdk as SDK
    from towerbench import sdk_cli as CLI

    refs = [
        {
            "id": "bot-top", "default": True, "status": "active", "runtime": "onnxruntime",
            "adapter": "towerbench.bots.refs.golemsmash_v1:make", "snapshot_elo": 1540.0,
            "weights_url": "https://example.invalid/top.onnx",
        },
        {
            "id": "bot-upper", "default": True, "status": "active", "runtime": "torch",
            "adapter": "towerbench.bots.refs.planc_entity:make_u280", "snapshot_elo": 1415.0,
            "weights_url": "https://example.invalid/upper.pt",
        },
        {
            "id": "bot-mid-backup", "default": False, "status": "active", "runtime": "torch",
            "adapter": "towerbench.bots.refs.planc_entity:make_entityv2", "snapshot_elo": 1380.0,
            "weights_url": "https://example.invalid/mid.pt",
        },
        {
            "id": "bot-withdrawn", "default": True, "status": "withdrawn", "runtime": "torch",
            "adapter": "towerbench.bots.refs.crrl_ppo_724m:make", "snapshot_elo": 1315.0,
            "weights_url": "https://example.invalid/gone.pt",
        },
        {
            "id": "bot-future-arch", "default": False, "status": "active", "runtime": "torch",
            "adapter": "towerbench.bots.refs.not_installed_yet:make", "snapshot_elo": 1200.0,
            "weights_url": "https://example.invalid/future.pt",
        },
        {
            "id": "bot-low", "default": True, "status": "active", "runtime": "torch",
            "adapter": "towerbench.bots.refs.royalefish_12m:make", "snapshot_elo": 1114.0,
            "weights_url": "https://example.invalid/low.pt",
        },
    ]

    # 1. Preset selection skips withdrawn & unimportable adapters
    auto_sel, auto_warns = REF.select_reference_opponents(refs, "auto", cache_dir=tmp_path)
    assert [r["id"] for r in auto_sel] == ["bot-top", "bot-upper", "bot-low"]
    assert any("bot-withdrawn" in w for w in auto_warns)

    onnx_sel, _ = REF.select_reference_opponents(refs, "onnx", cache_dir=tmp_path)
    assert [r["id"] for r in onnx_sel] == ["bot-top"]

    top_sel, _ = REF.select_reference_opponents(refs, "top", cache_dir=tmp_path)
    assert [r["id"] for r in top_sel] == ["bot-top", "bot-upper", "bot-mid-backup"]

    entry_sel, _ = REF.select_reference_opponents(refs, "entry", cache_dir=tmp_path)
    assert [r["id"] for r in entry_sel] == ["bot-upper", "bot-mid-backup", "bot-low"]

    # 1b. When a newer #1 strongest bot lands (even if older bots still carry default=True),
    # `auto` always anchors Slot 1 at #1 and selects mid + lower-mid calibration tiers (not a 500-Elo floor)
    refs_v4 = [
        {
            "id": "golemsmash-v4", "default": False, "status": "active", "runtime": "onnxruntime",
            "adapter": "towerbench.bots.refs.golemsmash_v3:make", "snapshot_elo": 1700.0,
            "weights_url": "https://example.invalid/v4.onnx",
        },
        {
            "id": "golemsmash-v3", "default": True, "status": "active", "runtime": "onnxruntime",
            "adapter": "towerbench.bots.refs.golemsmash_v3:make", "snapshot_elo": 1608.0,
            "weights_url": "https://example.invalid/v3.onnx",
        },
        {
            "id": "golemsmash-v1", "default": True, "status": "active", "runtime": "onnxruntime",
            "adapter": "towerbench.bots.refs.golemsmash_v1:make", "snapshot_elo": 1513.0,
            "weights_url": "https://example.invalid/v1.onnx",
        },
        {
            "id": "kylmaro-entityv2", "default": True, "status": "active", "runtime": "torch",
            "adapter": "towerbench.bots.refs.planc_entity:make_entityv2", "snapshot_elo": 1372.0,
            "weights_url": "https://example.invalid/ent.pt",
        },
        {
            "id": "rf-weak", "default": True, "status": "active", "runtime": "torch",
            "adapter": "towerbench.bots.refs.royalefish_12m:make", "snapshot_elo": 1108.0,
            "weights_url": "https://example.invalid/rf.pt",
        },
    ]
    v4_sel, _ = REF.select_reference_opponents(refs_v4, "auto", cache_dir=tmp_path)
    assert [r["id"] for r in v4_sel] == ["golemsmash-v4", "golemsmash-v3", "golemsmash-v1"]

    # 2. Client-side 404 fallback substitutes nearest-Elo active opponent (`bot-mid-backup` for `bot-upper`)
    ev = SDK.Evaluator.__new__(SDK.Evaluator)
    ev.tables = tmp_path
    ev.cache_dir = tmp_path
    ev.weights_dir = None
    ev.offline = False
    ev.opponent_warnings = []
    ev.custom_opponent_ids = set()
    ev.resolved = REF.ResolvedSnapshot(
        data={"snapshot_id": "test", "reference_opponents": refs},
        source="cache",
    )

    def _fake_builder(spec, **kwargs):
        if spec["id"] == "bot-upper":
            raise urllib.error.HTTPError(spec["weights_url"], 404, "Not Found", {}, None)
        return {"id": spec["id"], "bot": object()}

    monkeypatch.setattr(SDK, "build_reference_roster_entry", _fake_builder)
    entries = ev._init_opponents("auto")
    assert [e["id"] for e in entries] == ["bot-top", "bot-mid-backup", "bot-low"]
    assert any("substituted 'bot-mid-backup'" in w for w in ev.opponent_warnings)

    # 3. `towerbench opponents --offline --json -` works cleanly against bundled fallback snapshot
    monkeypatch.setenv("TOWERBENCH_CACHE_DIR", str(tmp_path / "empty_cache"))
    rc = CLI.main(["opponents", "--offline", "--json", "-"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    ids = {r["id"]: r for r in payload["opponents"]}
    assert "cryptonite-v0-6" in ids and ids["cryptonite-v0-6"]["status"] == "active"
    assert "mastermind-v1" in ids and ids["mastermind-v1"]["status"] == "active"
    assert "kylmaro-u280" in ids and ids["kylmaro-u280"]["status"] == "withdrawn"
    assert "crrl-ppo-724m-v1" in ids and ids["crrl-ppo-724m-v1"]["status"] == "withdrawn"


def test_fit_multi_local_and_multibot_report(tmp_path):
    snap = json.loads(FALLBACK_SNAP.read_text(encoding="utf-8"))
    ref_id = snap["reference_opponents"][0]["id"]
    decks = [d["slug"] for d in snap["decks"][:4]]
    recs = []
    # bot_a beats ref_id 14/20 and beats bot_b 15/20; bot_b beats ref_id 6/20
    for i in range(20):
        d0, d1 = decks[i % len(decks)], decks[(i + 1) % len(decks)]
        recs.append({"bots": ["bot_a", ref_id], "decks": [d0, d1], "winner": 0 if i < 14 else 1})
        recs.append({"bots": ["bot_b", ref_id], "decks": [d0, d1], "winner": 0 if i < 6 else 1})
        recs.append({"bots": ["bot_a", "bot_b"], "decks": [d0, d1], "winner": 0 if i < 15 else 1})

    mfit = LF.fit_multi_local(recs, ["bot_a", "bot_b"], snap)
    assert mfit["calibrated"] is True
    assert mfit["bots"]["bot_a"]["elo"] > mfit["bots"]["bot_b"]["elo"]
    assert mfit["h2h"]["bot_a"]["bot_b"]["games"] == 20
    assert mfit["h2h"]["bot_a"]["bot_b"]["wins"] == 15.0

    # Verify multi-bot HTML + self-identifying PDF filename
    summary = {
        "kind": "multi_bot",
        "mode": "generalist",
        "mode_detail": "20 meta decks",
        "snapshot_id": "17.456.261213-20261224",
        "game_data": "17.456.261213",
        "card_level": 11,
        "seed": 42,
        "round_robin": True,
        "local_bots": ["bot_a", "bot_b"],
        "reference_elos": {ref_id: {"elo": snap["reference_opponents"][0]["snapshot_elo"], "elo_se": 18.0}},
        "per_bot_runtime": {
            "bot_a": {"latency_p50_ms": 12.0, "latency_p95_ms": 18.0, "hangs": 0, "illegal_actions": 0, "bot_errors": 0, "faults": 0},
            "bot_b": {"latency_p50_ms": 15.0, "latency_p95_ms": 22.0, "hangs": 0, "illegal_actions": 0, "bot_errors": 0, "faults": 0},
        },
        "per_bot_diagnostics": {
            "bot_a": {"seats": [{"win_rate": 0.72}, {"win_rate": 0.73}], "plays_per_game": 35.0, "ability_plays": 10, "ability_windows": 500, "decisions": 30000, "run_refusals": 3, "run_refusal_counts": {"PLACEMENT_BLOCKED": 3}},
            "bot_b": {"seats": [{"win_rate": 0.28}, {"win_rate": 0.27}], "plays_per_game": 31.0, "ability_plays": 5, "ability_windows": 500, "decisions": 30000, "run_refusals": 0, "run_refusal_counts": {}},
        },
        **mfit,
    }
    pdf_name = PL.pdf_filename_for(summary)
    assert pdf_name == "tb_arena_2bots_60g_1224.pdf"
    html_out = PL.build_multibot_report_html(summary, tmp_path)
    assert 'class="kpi-sub' not in html_out
    assert 'class="card-sub' not in html_out
    assert "Head-to-Head Win Rate" in html_out
    assert "bot_a" in html_out and "bot_b" in html_out
    assert "PLACEMENT_BLOCKED" in html_out


def test_level_adapted_bot_rescales_hp_and_preserves_sentinels():
    from types import SimpleNamespace
    from towerbench import sdk as SDK
    from towerbench.bots import Bot, Game

    seen = {}

    class _Recorder(Bot):
        needs_fields = True
        hidden_reads = ("enemy.ability.champion.true",)

        def bind(self, vector, registry=None):
            self.vector = vector
            seen["card_level"] = vector.card_level
            seen["meta_level"] = vector.metadata["config"]["level"]

        def begin(self, env, seat, game):
            seen["game"] = game

        def act(self, envs, seats):
            seen["obs"] = self.vector.observations[envs, seats].copy()
            seen["fields"] = self.vector.fields[envs].copy()
            return np.zeros(len(envs), dtype=np.int32)

    inner = _Recorder()
    wrapped = SDK._LevelAdaptedBot(inner, sim_level=16, target_level=11)
    assert wrapped.needs_fields is True
    assert wrapped.hidden_reads == ("enemy.ability.champion.true",)

    schema = SimpleNamespace(
        header={"own_king_hp": (0,), "enemy_left_hp": (1,), "own_tower_level": (2,), "hand_level": (12, 13, 14, 15)},
        entity={"hp": 0, "max_hp": 1, "shield": 2, "level": 3},
        header_ints=4,
        entity_ints=4,
        max_entities=2,
    )
    obs = np.zeros((1, 2, 16), dtype=np.int32)
    obs[0, 0] = [7769, 4915, 16, 0, -1, 1611, -1, 16, 1611, 1611, 483, 16, 16, 16, 16, 16]
    fields = np.array([[7769, 4915, -1, 1611, 483, 16, 999]], dtype=np.int32)
    fake_reg = SimpleNamespace(
        fields={
            "tower.hp": SimpleNamespace(offset=0, size=2, units="hp", alias_of=None),
            "entity.hp": SimpleNamespace(offset=2, size=2, units="hp", alias_of=None),
            "entity.shield": SimpleNamespace(offset=4, size=1, units="hp", alias_of=None),
            "entity.level": SimpleNamespace(offset=5, size=1, units="level", alias_of=None),
            "clock.tick": SimpleNamespace(offset=6, size=1, units="tick", alias_of=None),
        }
    )
    fake_view = SimpleNamespace(
        schema=schema,
        observations=obs,
        fields=fields,
        metadata={"config": {"level": 16, "tower_level": 16}},
    )

    wrapped.bind(fake_view, fake_reg)
    assert seen["card_level"] == 11 and seen["meta_level"] == 11

    wrapped.begin(
        0,
        0,
        Game(
            game="g0",
            seat=0,
            deck=("Knight",) * 8,
            slots=(0,) * 8,
            tower="King_PrincessTowers",
            opponent_tower="King_PrincessTowers",
            card_level=16,
            tower_level=16,
        ),
    )
    assert seen["game"].card_level == 11 and seen["game"].tower_level == 11

    wrapped.act(np.array([0], dtype=np.int32), np.array([0], dtype=np.int32))
    out = seen["obs"][0]
    # 1.10 ** -5 ≈ 0.62092 -> 7769 -> ~4824, 1611 -> ~1000, -1 sentinels untouched, levels -> 11
    assert abs(int(out[0]) - 4824) <= 2
    assert abs(int(out[1]) - 3052) <= 2
    assert int(out[2]) == 11
    assert int(out[4]) == -1 and int(out[6]) == -1  # sentinels preserved
    assert abs(int(out[5]) - 1000) <= 2
    assert abs(int(out[10]) - 300) <= 2
    assert all(int(out[k]) == 11 for k in (7, 11, 12, 13, 14, 15))
    # Fields block rescaled too, preserving -1 sentinel and non-hp clock.tick
    fout = seen["fields"][0]
    assert abs(int(fout[0]) - 4824) <= 2
    assert abs(int(fout[1]) - 3052) <= 2
    assert int(fout[2]) == -1
    assert abs(int(fout[3]) - 1000) <= 2
    assert abs(int(fout[4]) - 300) <= 2
    assert int(fout[5]) == 11
    assert int(fout[6]) == 999
    # Original buffers must not be mutated
    assert int(obs[0, 0, 0]) == 7769
    assert int(fields[0, 0]) == 7769

    # Also verify exact integer ref_h2h_pct extraction from fallback snapshot
    snap = json.loads(FALLBACK_SNAP.read_text(encoding="utf-8"))
    pct = SDK._snapshot_ref_h2h_pct(snap, ["cryptonite-v0-5", "kylmaro-u280"])
    expected_pct = snap["ref_h2h_pct"]["cryptonite-v0-5"]["kylmaro-u280"]
    assert isinstance(expected_pct, int) and 50 < expected_pct < 100
    assert pct["cryptonite-v0-5"]["kylmaro-u280"] == expected_pct
    assert pct["kylmaro-u280"]["cryptonite-v0-5"] == snap["ref_h2h_pct"]["kylmaro-u280"]["cryptonite-v0-5"]
    assert pct["cryptonite-v0-5"]["kylmaro-u280"] + pct["kylmaro-u280"]["cryptonite-v0-5"] == 100





