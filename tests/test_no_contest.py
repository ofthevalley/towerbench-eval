"""Tests for mutual-stall no-contest exclusion, --include-no-contest override, tau=0.45, and warnings."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

from towerbench import local_fit as LF
from towerbench import plotting as PL
from towerbench.bots.refs import REF_ADAPTERS
from towerbench.sdk import EvalResult, MultiEvalResult


def _sample_records() -> list[dict]:
    return [
        # Normal game: opened at tick 200 (10 s)
        {
            "game": "g1", "seed": 1, "seats": ["__cand__", "cryptonite-v0-5"], "bots": ["__cand__", "cryptonite-v0-5"],
            "decks": ["hog-26", "royal-hogs"], "score_seat0": 1.0, "winner": 0,
            "end_tick": 3800, "first_play_tick": [200, 220], "fault": None, "truncated": False,
        },
        # Normal game: opened at 2x elixir (tick 2400 = 120 s)
        {
            "game": "g2", "seed": 2, "seats": ["__cand__", "cryptonite-v0-5"], "bots": ["__cand__", "cryptonite-v0-5"],
            "decks": ["hog-26", "royal-hogs"], "score_seat0": 0.0, "winner": 1,
            "end_tick": 4200, "first_play_tick": [2400, 2420], "fault": None, "truncated": False,
        },
        # Mutual-stall no-contest: neither side played before tick 3600 (180 s)
        {
            "game": "g3", "seed": 3, "seats": ["__cand__", "cryptonite-v0-5"], "bots": ["__cand__", "cryptonite-v0-5"],
            "decks": ["hog-26", "royal-hogs"], "score_seat0": 1.0, "winner": 0,
            "end_tick": 6240, "first_play_tick": [5520, 5540], "fault": None, "truncated": False,
        },
    ]


def test_default_tau_matches_prod():
    assert LF.DEFAULT_TAU == 0.45
    assert LF._snapshot_fit_policy({"fit_policy": {"tau": 0.6}})["tau"] == 0.6


def test_no_contest_detection_and_override():
    recs = _sample_records()
    assert LF.is_no_contest_record(recs[0]) is False
    assert LF.is_no_contest_record(recs[1]) is False
    assert LF.is_no_contest_record(recs[2]) is True

    excl = LF._extract_cand_games(recs, "__cand__", include_no_contest=False)
    assert [g["game"] for g in excl] == ["g1", "g2"]

    incl = LF._extract_cand_games(recs, "__cand__", include_no_contest=True)
    assert [g["game"] for g in incl] == ["g1", "g2", "g3"]
    assert incl[2]["no_contest"] is True

    nc_excl = LF.summarize_no_contest(recs, "__cand__", include_no_contest=False)
    assert nc_excl["count"] == 1
    assert nc_excl["total_completed"] == 3
    assert nc_excl["excluded"] is True
    assert nc_excl["included_override"] is False
    assert nc_excl["by_opponent"] == {"cryptonite-v0-5": 1}

    nc_incl = LF.summarize_no_contest(recs, "__cand__", include_no_contest=True)
    assert nc_incl["excluded"] is False
    assert nc_incl["included_override"] is True


def test_cli_and_html_no_contest_warnings():
    nc_excl = {
        "count": 12, "total_completed": 60, "excluded": True, "included_override": False,
        "open_tick": 3600, "rule": "neither side played a card before 180 s (tick 3600)",
        "by_opponent": {"cryptonite-v0-5": 12},
    }
    res = EvalResult(data={
        "bot": "my-bot", "snapshot_id": "17.456.261213-20261231", "mode": "specialist",
        "mode_detail": "Hog 2.6", "total_clean_games": 48, "per_opponent": {},
        "runtime": {}, "no_contest": nc_excl,
    })
    cli_txt = res.format_text()
    assert "MUTUAL-STALL NO-CONTESTS" in cli_txt
    assert "EXCLUDED from scoring" in cli_txt
    assert "--include-no-contest" in cli_txt
    assert "cryptonite-v0-5 (12)" in cli_txt

    banner_excl = PL._render_no_contest_banner_html(nc_excl)
    assert "Excluded from Scoring" in banner_excl
    assert "--include-no-contest" in banner_excl

    nc_ovr = {**nc_excl, "excluded": False, "included_override": True}
    banner_ovr = PL._render_no_contest_banner_html(nc_ovr)
    assert "Scored via Override" in banner_ovr
    assert "nc-override" in banner_ovr

    mres = MultiEvalResult(data={
        "snapshot_id": "17.456.261213-20261231", "mode": "generalist", "mode_detail": "45 meta decks",
        "total_clean_games": 48, "bots": {}, "no_contest": nc_ovr,
    })
    assert "SCORED via --include-no-contest" in mres.format_text()


def test_fallback_snapshot_is_45_decks_and_v06_registered():
    fb_path = Path(__file__).resolve().parent.parent / "towerbench" / "data" / "fallback_references.json"
    fb = json.loads(fb_path.read_text(encoding="utf-8"))
    assert fb["snapshot_id"] == "17.456.261213-20261231"
    assert len(fb["decks"]) == 45
    assert "cryptonite-v0-6" in REF_ADAPTERS
