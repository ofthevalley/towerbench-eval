"""Tests for budget-scaled representative deck pool selection and --deck-pool scheduling."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from towerbench import local_fit as LF
from towerbench import sdk as SDK
from towerbench.sdk_cli import add_sdk_subcommands

FALLBACK_SNAP = Path(__file__).resolve().parent.parent / "towerbench" / "data" / "fallback_references.json"


def _load_snap_pool():
    snap = json.loads(FALLBACK_SNAP.read_text(encoding="utf-8"))
    slugs = [str(d["slug"]) for d in snap["decks"]]
    w = np.asarray([float(d["weight"]) for d in snap["decks"]], dtype=float)
    w /= w.sum()
    return snap, slugs, w


def test_select_representative_decks_deterministic_and_valid():
    snap, slugs, w = _load_snap_pool()
    sub10_a = LF.select_representative_decks(snap, slugs, w, 10)
    sub10_b = LF.select_representative_decks(snap, slugs, w, 10)
    assert sub10_a == sub10_b
    assert len(sub10_a) == 10
    assert len(set(sub10_a)) == 10
    assert all(s in slugs for s in sub10_a)
    # Highest-weight deck is always the medoid seed
    top_slug = slugs[int(np.argmax(w))]
    assert top_slug in sub10_a
    # Returned in descending meta-weight order
    w_map = dict(zip(slugs, w))
    assert [w_map[s] for s in sub10_a] == sorted((w_map[s] for s in sub10_a), reverse=True)


def test_resolve_deck_pool_auto_scales_with_budget():
    snap, slugs, w = _load_snap_pool()
    m60, s60, lbl60 = SDK._resolve_cand_deck_pool("auto", 60, snap, slugs, w)
    assert m60 == "rep10" and len(s60) == 10
    assert "10 / 45" in lbl60 and "~6g/deck" in lbl60

    m180, s180, lbl180 = SDK._resolve_cand_deck_pool("auto", 180, snap, slugs, w)
    assert m180 == "rep15" and len(s180) == 15
    assert "15 / 45" in lbl180 and "~12g/deck" in lbl180

    m600, s600, lbl600 = SDK._resolve_cand_deck_pool("auto", 600, snap, slugs, w)
    assert m600 == "full" and len(s600) == 45
    assert "45 meta decks (full)" in lbl600

    mf, sf, _ = SDK._resolve_cand_deck_pool("full", 60, snap, slugs, w)
    assert mf == "full" and len(sf) == 45

    m10, s10, _ = SDK._resolve_cand_deck_pool("top10", 600, snap, slugs, w)
    assert m10 == "rep10" and len(s10) == 10


def test_schedule_fills_every_deck_opponent_cell_evenly():
    snap, slugs, w = _load_snap_pool()
    for n_games, expected_k, expected_per_cell in [(60, 10, 2), (180, 15, 4)]:
        ev = SDK.Evaluator.__new__(SDK.Evaluator)
        ev.n_games = n_games
        ev.seed = 42
        ev.snapshot = snap
        ev.deck_slugs = slugs
        ev.deck_probs = w
        ev.user_deck = None
        ev.opponent_deck = None
        ev.opponent_ids = ["opp_a", "opp_b", "opp_c"]
        ev.deck_pool_resolved, ev.cand_deck_subset, ev.deck_pool_label = SDK._resolve_cand_deck_pool(
            "auto", n_games, snap, slugs, w
        )
        specs = ev._build_schedule()
        assert len(specs) == n_games
        cell_counts = Counter()
        opp_decks_seen = set()
        for sp in specs:
            if sp.seats[0] == "__cand__":
                cell_counts[(sp.decks[0], sp.seats[1])] += 1
                opp_decks_seen.add(sp.decks[1])
            else:
                cell_counts[(sp.decks[1], sp.seats[0])] += 1
                opp_decks_seen.add(sp.decks[0])
        assert len(cell_counts) == expected_k * 3
        assert set(cell_counts.values()) == {expected_per_cell}
        # Opponent decks still draw from the wider 45-deck meta pool
        assert len(opp_decks_seen) > expected_k or n_games == 60

    # Thorough 600g full pool covers all 45 decks via stratified quota
    ev600 = SDK.Evaluator.__new__(SDK.Evaluator)
    ev600.n_games = 600
    ev600.seed = 42
    ev600.snapshot = snap
    ev600.deck_slugs = slugs
    ev600.deck_probs = w
    ev600.user_deck = None
    ev600.opponent_deck = None
    ev600.opponent_ids = ["opp_a", "opp_b", "opp_c"]
    ev600.deck_pool_resolved, ev600.cand_deck_subset, ev600.deck_pool_label = SDK._resolve_cand_deck_pool(
        "auto", 600, snap, slugs, w
    )
    specs600 = ev600._build_schedule()
    cand_decks_600 = {sp.decks[0] if sp.seats[0] == "__cand__" else sp.decks[1] for sp in specs600}
    assert len(cand_decks_600) == 45


def test_cli_accepts_deck_pool_flag():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_sdk_subcommands(sub)
    p1 = ap.parse_args(["eval", "--bot", "a:b"])
    assert p1.deck_pool == "auto"
    p2 = ap.parse_args(["eval", "--bot", "a:b", "--deck-pool", "full"])
    assert p2.deck_pool == "full"
    p3 = ap.parse_args(["eval", "--bot", "a:b", "--deck-pool", "top10"])
    assert p3.deck_pool == "top10"
