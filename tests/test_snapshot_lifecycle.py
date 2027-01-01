"""Tests for snapshot lifecycle, staleness/freshness notices, pinning hints, and UI badges."""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from towerbench import plotting
from towerbench import references as REF
from towerbench.sdk import EvalResult, MultiEvalResult


def _make_resolved(
    *,
    snapshot_id: str = "17.456.261213-20261231",
    published_at: str | None = "2026-12-31T16:00:00Z",
    meta_pool_day: str | None = None,
    source: str = "live",
    status: str = "active",
) -> REF.ResolvedSnapshot:
    data: dict = {
        "snapshot_id": snapshot_id,
        "game_data": "17.456.261213",
        "status": status,
    }
    if published_at is not None:
        data["published_at"] = published_at
    if meta_pool_day is not None:
        data["meta_pool_day"] = meta_pool_day
    return REF.ResolvedSnapshot(data=data, source=source)


def test_snapshot_published_date_and_age():
    d1 = {"snapshot_id": "17.456.261213-20261225", "published_at": "2026-12-31T16:54:45Z"}
    assert REF.snapshot_published_date(d1) == date(2026, 12, 31)
    assert REF.snapshot_age_days(d1, now=datetime(2027, 1, 5, 12, 0, tzinfo=timezone.utc)) == 5
    # Clamped at 0 if clock skew
    assert REF.snapshot_age_days(d1, now=date(2026, 12, 29)) == 0

    # Fallback to snapshot_id tail when published_at is absent
    d2 = {"snapshot_id": "17.456.261213-20261220"}
    assert REF.snapshot_published_date(d2) == date(2026, 12, 20)
    assert REF.snapshot_age_days(d2, now=date(2026, 12, 24)) == 4


def test_snapshot_freshness_notice_states():
    today = date(2027, 1, 5)

    # 1. Fresh auto live snapshot (1d old)
    r_fresh = _make_resolved(snapshot_id="17.456.261213-20270104", published_at="2027-01-04T08:00:00Z")
    f_fresh = REF.snapshot_freshness_notice(r_fresh, requested="auto", now=today)
    assert f_fresh["pinned"] is False
    assert f_fresh["stale"] is False
    assert f_fresh["age_days"] == 1
    assert f_fresh["notice"] is None

    # 2. Stale auto live snapshot (5d old >= 3)
    r_stale = _make_resolved(snapshot_id="17.456.261213-20261231", published_at="2026-12-31T16:00:00Z")
    f_stale = REF.snapshot_freshness_notice(r_stale, requested="auto", now=today)
    assert f_stale["pinned"] is False
    assert f_stale["stale"] is True
    assert f_stale["age_days"] == 5
    assert "5 days old" in (f_stale["notice"] or "")

    # 3. Bundled offline fallback
    r_bundled = _make_resolved(source="bundled")
    f_bundled = REF.snapshot_freshness_notice(r_bundled, requested="auto", now=today)
    assert f_bundled["stale"] is True
    assert "bundled offline fallback" in (f_bundled["notice"] or "")

    # 4. Cached snapshot on auto
    r_cache = _make_resolved(source="cache")
    f_cache = REF.snapshot_freshness_notice(r_cache, requested="auto", now=today)
    assert f_cache["stale"] is True
    assert "cached snapshot" in (f_cache["notice"] or "")

    # 5. Explicitly pinned snapshot (5d old -> no stale alarm, no notice)
    f_pin_recent = REF.snapshot_freshness_notice(r_stale, requested="17.456.261213-20261231", now=today)
    assert f_pin_recent["pinned"] is True
    assert f_pin_recent["stale"] is False
    assert f_pin_recent["notice"] is None

    # 6. Explicitly pinned snapshot that is 20d old -> gentle reminder, still pinned=True, stale=False
    f_pin_old = REF.snapshot_freshness_notice(r_stale, requested="17.456.261213-20261231", now=date(2027, 1, 20))
    assert f_pin_old["pinned"] is True
    assert f_pin_old["stale"] is False
    assert f_pin_old["age_days"] == 20
    assert "Pinned snapshot" in (f_pin_old["notice"] or "")
    assert "--snapshot auto" in (f_pin_old["notice"] or "")

    # 7. meta_pool_day differing from published_date
    r_mp = _make_resolved(
        snapshot_id="17.456.261213-20270104",
        published_at="2027-01-04T08:00:00Z",
        meta_pool_day="2027-01-01",
    )
    f_mp = REF.snapshot_freshness_notice(r_mp, requested="auto", now=today)
    assert f_mp["published_date"] == "2027-01-04"
    assert f_mp["meta_pool_day"] == "2027-01-01"


def test_cli_format_text_notice_and_pinning_tip():
    base_data = {
        "bot": "my-bot",
        "snapshot_id": "17.456.261213-20261231",
        "mode": "generalist",
        "mode_detail": "15 / 45 representative meta decks",
        "card_level": 11,
        "total_clean_games": 60,
        "total_games": 60,
        "per_opponent": {"ref-a": {"games": 60, "wins": 30.0, "win_rate": 0.5}},
        "elo": 1500.0,
        "elo_ci95": [1440.0, 1560.0],
        "runtime": {"latency_p50_ms": 10.0, "non_wait_p50_ms": 12.0, "hangs": 0},
    }

    # Unpinned stale auto run -> shows Note + pinning Tip
    res_auto = EvalResult(data={
        **base_data,
        "snapshot_requested": "auto",
        "snapshot_pinned": False,
        "snapshot_freshness": {
            "snapshot_id": "17.456.261213-20261231",
            "source": "live",
            "requested": "auto",
            "pinned": False,
            "published_date": "2026-12-31",
            "meta_pool_day": "2026-12-31",
            "age_days": 5,
            "stale": True,
            "notice": "Snapshot 17.456.261213-20261231 is 5 days old (published 2026-12-31).",
        },
    })
    txt_auto = res_auto.format_text()
    assert "Note: Snapshot 17.456.261213-20261231 is 5 days old" in txt_auto
    assert "Tip: Pin this snapshot across training checkpoints with: --snapshot 17.456.261213-20261231" in txt_auto

    # Pinned run -> hides pinning Tip
    res_pin = EvalResult(data={
        **base_data,
        "snapshot_requested": "17.456.261213-20261231",
        "snapshot_pinned": True,
        "snapshot_freshness": {
            "snapshot_id": "17.456.261213-20261231",
            "source": "live",
            "requested": "17.456.261213-20261231",
            "pinned": True,
            "published_date": "2026-12-31",
            "meta_pool_day": "2026-12-31",
            "age_days": 2,
            "stale": False,
            "notice": None,
        },
    })
    txt_pin = res_pin.format_text()
    assert "Tip: Pin this snapshot" not in txt_pin

    # Multi-bot format_text also shows Notice + Tip on auto
    mres = MultiEvalResult(data={
        "kind": "multi_bot",
        "snapshot_id": "17.456.261213-20261231",
        "mode": "generalist",
        "mode_detail": "15 / 45 representative meta decks",
        "card_level": 11,
        "total_clean_games": 40,
        "calibrated": True,
        "bots": {"b1": {"elo": 1520.0, "elo_ci95": [1460.0, 1580.0], "games": 40, "wins": 22.0, "win_rate": 0.55}},
        "snapshot_freshness": {
            "pinned": False,
            "stale": True,
            "notice": "Using cached snapshot 17.456.261213-20261231 (4 days old).",
        },
    })
    mtxt = mres.format_text()
    assert "Note: Using cached snapshot" in mtxt
    assert "--snapshot 17.456.261213-20261231" in mtxt


def test_report_html_hero_badges_and_meta_pool_day(tmp_path: Path):
    base_summary = {
        "bot": "my-bot",
        "snapshot_id": "17.456.261213-20261231",
        "mode": "generalist",
        "mode_detail": "10 / 45 representative meta decks",
        "card_level": 11,
        "total_clean_games": 60,
        "games_scheduled": 60,
        "elo": 1510.0,
        "elo_ci95": [1450.0, 1570.0],
        "per_opponent": {"ref-a": {"games": 60, "wins": 32.0, "win_rate": 32.0 / 60.0}},
        "reference_elos": {"ref-a": {"elo": 1500.0, "elo_se": 15.0}},
        "runtime": {"latency_p50_ms": 8.0, "non_wait_p50_ms": 9.0, "hangs": 0, "bot_errors": 0, "illegal_actions": 0, "faults": 0},
        "outcomes": [],
    }

    # Stale snapshot + differing meta_pool_day
    html_stale = plotting.build_report_html({
        **base_summary,
        "snapshot_freshness": {
            "source": "live",
            "pinned": False,
            "published_date": "2026-12-31",
            "meta_pool_day": "2026-12-27",
            "age_days": 5,
            "stale": True,
            "notice": "Snapshot is 5 days old.",
        },
    }, tmp_path)
    assert "snap-pill-stale" in html_stale
    assert "5d old" in html_stale
    assert "Meta pool:" in html_stale
    assert "2026-12-27" in html_stale
    assert 'class="kpi-sub' not in html_stale
    assert 'class="card-sub' not in html_stale

    # Bundled offline fallback badge
    html_offline = plotting.build_report_html({
        **base_summary,
        "snapshot_freshness": {
            "source": "bundled",
            "pinned": False,
            "published_date": "2026-12-31",
            "meta_pool_day": "2026-12-31",
            "age_days": 10,
            "stale": True,
        },
    }, tmp_path)
    assert "snap-pill-stale" in html_offline
    assert "offline fallback" in html_offline
    # Same day -> no redundant Meta pool span
    assert "Meta pool:" not in html_offline

    # Pinned badge
    html_pinned = plotting.build_report_html({
        **base_summary,
        "snapshot_pinned": True,
        "snapshot_freshness": {
            "source": "live",
            "pinned": True,
            "published_date": "2026-12-31",
            "meta_pool_day": "2026-12-31",
            "age_days": 2,
            "stale": False,
        },
    }, tmp_path)
    assert "snap-pill-pinned" in html_pinned
    assert ">pinned<" in html_pinned


def test_version_mismatch_error_actionable_hints(tmp_path: Path):
    snap = {
        "snapshot_id": "17.456.261213-20261231",
        "game_data": "17.456.261213",
        "status": "active",
        "decks": [],
        "reference_opponents": [],
    }
    snap_path = tmp_path / "snap.json"
    snap_path.write_text(json.dumps(snap), encoding="utf-8")

    # Local crforge is older than snapshot -> error suggests --snapshot <local_game_data> and updating crforge
    with pytest.raises(REF.SnapshotVersionMismatchError) as exc_info:
        REF.resolve_snapshot(str(snap_path), local_game_data="16.635.8", allow_mismatch=False)
    msg = str(exc_info.value)
    assert "--snapshot 16.635.8" in msg
    assert "update crforge" in msg
    assert "--allow-mismatch" in msg


def test_schema_version_and_min_client_version_guards(tmp_path: Path):
    # Unsupported schema_version raises UnsupportedSnapshotSchemaError with upgrade hint
    snap_v2 = {
        "schema_version": 2,
        "snapshot_id": "17.456.261213-20270201",
        "game_data": "17.456.261213",
        "status": "active",
        "decks": [],
        "reference_opponents": [],
    }
    p_v2 = tmp_path / "snap_v2.json"
    p_v2.write_text(json.dumps(snap_v2), encoding="utf-8")
    with pytest.raises(REF.UnsupportedSnapshotSchemaError, match="pip install -U towerbench"):
        REF.resolve_snapshot(str(p_v2), local_game_data="17.456.261213")

    # Unsupported min_client_version on snapshot raises UnsupportedSnapshotSchemaError
    snap_min = {
        "schema_version": 1,
        "min_client_version": "9.9.0",
        "snapshot_id": "17.456.261213-20270201",
        "game_data": "17.456.261213",
        "status": "active",
        "decks": [],
        "reference_opponents": [],
    }
    p_min = tmp_path / "snap_min.json"
    p_min.write_text(json.dumps(snap_min), encoding="utf-8")
    with pytest.raises(REF.UnsupportedSnapshotSchemaError, match="towerbench>=9.9.0"):
        REF.resolve_snapshot(str(p_min), local_game_data="17.456.261213")

    # is_reference_runnable catches missing :function attribute on an existing adapter module
    ok_missing_fn, reason_fn = REF.is_reference_runnable({
        "id": "future-bot",
        "adapter": "towerbench.bots.refs.crforge_onnx:make_nonexistent_v99",
        "runtime": "python",
        "status": "active",
    })
    assert ok_missing_fn is False
    assert "make_nonexistent_v99" in (reason_fn or "")
    assert "pip install -U towerbench" in (reason_fn or "")

    # is_reference_runnable honors min_client_version
    ok_min_cli, reason_cli = REF.is_reference_runnable(
        {
            "id": "future-bot-2",
            "adapter": "towerbench.bots.refs.crforge_onnx:make",
            "runtime": "python",
            "status": "active",
            "min_client_version": "9.9.0",
        },
        client_version="0.4.1",
    )
    assert ok_min_cli is False
    assert "towerbench>=9.9.0" in (reason_cli or "")

    # Existing valid adapter + compatible min_client_version passes
    ok_good, reason_good = REF.is_reference_runnable(
        {
            "id": "ok-bot",
            "adapter": "towerbench.bots.refs.crforge_onnx:make",
            "runtime": "python",
            "status": "active",
            "min_client_version": "0.4.0",
        },
        client_version="0.4.1",
    )
    assert ok_good is True
    assert reason_good is None

