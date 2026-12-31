"""Tests for opt-in specialist reference opponents (never auto-selected; per-opponent locked deck)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from towerbench import references as REF
from towerbench import sdk as SDK
from towerbench.bots.refs import REF_ADAPTERS
from towerbench.plotting import build_report_html


def _sample_refs_with_specialist() -> list[dict]:
    return [
        {
            "id": "cryptonite-v0-5", "default": True, "status": "active", "runtime": "onnxruntime",
            "adapter": "towerbench.bots.refs.cryptonite_v05:make", "snapshot_elo": 1729.0,
            "weights_url": "https://example.invalid/c05.onnx",
        },
        {
            "id": "mastermind-v1", "default": True, "status": "active", "runtime": "torch",
            "adapter": "towerbench.bots.refs.mastermind_v1:make", "snapshot_elo": 1679.0,
            "weights_url": "https://example.invalid/mm.pt",
        },
        {
            "id": "hog26-specialist-v0-2", "default": False, "status": "active", "runtime": "torch",
            "specialist_only": True, "locked_deck": "hog-26",
            "adapter": "towerbench.bots.refs.hog26_specialist:make_v02", "snapshot_elo": 1725.0,
            "weights_url": "https://example.invalid/hog02.pt",
        },
    ]


def test_presets_never_select_specialist_only_refs(tmp_path):
    refs = _sample_refs_with_specialist()
    for preset in ("auto", "default", "top", "mid", "entry", "onnx", "all"):
        sel, _ = REF.select_reference_opponents(refs, preset, cache_dir=tmp_path)
        assert "hog26-specialist-v0-2" not in [r["id"] for r in sel], f"preset {preset} leaked specialist!"

    fb = REF.nearest_fallback_candidates(refs, refs[0], excluded_ids={"cryptonite-v0-5"}, cache_dir=tmp_path)
    assert "hog26-specialist-v0-2" not in [r["id"] for r in fb]


def test_explicit_specialist_ref_locks_only_its_own_deck(tmp_path):
    fb_path = Path(__file__).resolve().parent.parent / "towerbench" / "data" / "fallback_references.json"
    snap = json.loads(fb_path.read_text(encoding="utf-8"))
    slugs = [str(d["slug"]) for d in snap["decks"]]
    w = np.asarray([float(d["weight"]) for d in snap["decks"]], dtype=float)
    w /= w.sum()

    ev = SDK.Evaluator.__new__(SDK.Evaluator)
    ev.n_games = 40
    ev.seed = 42
    ev.snapshot = snap
    ev.deck_slugs = slugs
    ev.deck_probs = w
    ev.user_deck = None
    ev.opponent_deck = None
    ev.opponent_ids = ["cryptonite-v0-5", "hog26-specialist-v0-2"]
    ev.opponent_locked_decks = {"hog26-specialist-v0-2": "hog-26"}
    ev.deck_pool_resolved, ev.cand_deck_subset, ev.deck_pool_label = SDK._resolve_cand_deck_pool(
        "auto", 40, snap, slugs, w
    )
    specs = ev._build_schedule()
    hog_opp_decks = set()
    gen_opp_decks = set()
    for sp in specs:
        if "hog26-specialist-v0-2" in sp.seats:
            idx = sp.seats.index("hog26-specialist-v0-2")
            hog_opp_decks.add(sp.decks[idx])
        elif "cryptonite-v0-5" in sp.seats:
            idx = sp.seats.index("cryptonite-v0-5")
            gen_opp_decks.add(sp.decks[idx])
    assert hog_opp_decks == {"hog-26"}
    assert len(gen_opp_decks) >= 4


def test_hog26_adapters_registered_and_badged_in_cli_and_pdf(tmp_path):
    assert "hog26-specialist-v0-2" in REF_ADAPTERS
    assert "hog26-specialist-v0-1" in REF_ADAPTERS

    data = {
        "bot": "my-bot",
        "snapshot_id": "17.456.261213-20261231",
        "game_data": "17.456.261213",
        "card_level": 11,
        "mode": "generalist",
        "mode_detail": "10 / 45 representative meta decks (~6g/deck)",
        "total_clean_games": 20,
        "opponents": ["hog26-specialist-v0-2"],
        "elo": 1650.0,
        "elo_ci95": [1550.0, 1750.0],
        "reference_elos": {
            "hog26-specialist-v0-2": {
                "elo": 1725.0, "elo_se": 15.0, "specialist_only": True, "locked_deck": "hog-26",
            },
        },
        "per_opponent": {
            "hog26-specialist-v0-2": {"wins": 8.0, "games": 20, "win_rate": 0.4, "ci95": [0.22, 0.61]},
        },
        "runtime": {"latency_p50_ms": 12.0, "hangs": 0, "illegal_actions": 0, "bot_errors": 0, "faults": 0},
        "outcomes": [],
    }
    cli_txt = SDK.EvalResult(data=data).format_text()
    assert "hog26-specialist-v0-2 [hog-26]" in cli_txt
    html = build_report_html(data, tmp_path)
    assert '<span class="tag-spec">hog-26</span>' in html
