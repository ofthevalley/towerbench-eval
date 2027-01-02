from types import SimpleNamespace

import numpy as np
import pytest

from towerbench import independent_bt as bt, local_fit as lf, references


def game(a, d, b, e, score, **extra):
    return dict(seats=[a, b], decks=[d, e], score_seat0=score, **extra)


def snapshot():
    return dict(decks=[dict(slug="x", weight=.75), dict(slug="y", weight=.25)],
                reference_opponents=[dict(id="r"), dict(id="s")],
                posterior=dict(deck_order=["x", "y"], ref_theta={"r": [0., 0.], "s": [2., 1.]}),
                calibration=dict(method="independent_bt_v1", anchor_A=1500.))


def test_calibration_and_track_invariance():
    x = [game("a", "x", "r", "y", y) for y in [1, 1, 0, .5]]
    y = [game("s", "x", "a", "y", 1)] * 100
    snap = snapshot()
    one = lf.fit_specialist_local(x, "a", snap, matched_pool_slug="x")
    partial = lf.fit_generalist_local(x, "a", snap)
    full = lf.fit_generalist_local(y+x, "a", snap)
    multi = lf.fit_multi_local(x+y, ["a"], snap)["bots"]["a"]
    assert partial["meta_coverage"] == .75 and set(partial["per_deck"]) == {"x"}
    for key in ("elo", "elo_ci95", "elo_se"):
        assert one[key] == partial[key] == full["per_deck"]["x"][key] == multi["per_deck"]["x"][key]
    assert full["elo"] == multi["elo"] < one["elo"]
    assert full["elo"] == pytest.approx(sum(full["per_deck"][d]["elo"]*w for d, w in
                                           [("x", .75), ("y", .25)]), abs=.1)
    assert lf.fit_generalist_local([], "a", snap)["elo"] is None


def test_global_snapshot_rebuild_and_local_file(tmp_path):
    import json
    snap = snapshot()
    snap.update(schema_version=1, game_data="17.456.261213")
    games = [game("r", d, "s", e, y) for d in "xy" for e in "xy" for y in (1, 1, 0)]
    kwargs = dict(snapshot_id="bt-test", anchor_bot="r", anchor_rating=1600)
    a = bt.build_snapshot(snap, games, **kwargs)
    b = bt.build_snapshot(snap, games[::-1], **kwargs)
    assert a["reference_opponents"] == b["reference_opponents"]
    assert a["reference_opponents"][0]["snapshot_elo"] == 1600
    assert a["ref_h2h_pct"]["r"]["s"] > 50
    assert "shared_m" not in a["posterior"]
    path = tmp_path / "bt.json"
    path.write_text(json.dumps(a))
    resolved = references.resolve_snapshot(snapshot=str(path), offline=True)
    assert resolved.data["calibration"] == a["calibration"]
    with pytest.raises(ValueError, match="Incomplete"):
        bt.build_snapshot(snap, games[:2], **kwargs)
    snap["calibration"]["method"] = "future"
    with pytest.raises(ValueError, match="Unsupported"):
        lf.fit_generalist_local([], "a", snap)


@pytest.mark.parametrize("legacy", [False, True])
def test_runner_and_legacy_records(legacy):
    snap = references._load_bundled_fallback() if legacy else snapshot()
    snap["fit_policy"] = dict(no_contest_open_tick=20)
    d = snap["posterior"]["deck_order"][0]
    r = next(iter(snap["posterior"]["ref_theta"]))
    g = game(r, d, "a", d, 0)
    old = dict(bots=["a", r], decks=[d, d], winner=None)
    games = [g, old, dict(g, truncated=True), dict(g, fault={}), dict(g, score_seat0=None),
             dict(g, score_seat0=np.nan), dict(g, end_tick=30, first_play_tick=[21, None]),
             dict(g, decks=[]), dict(bots=["a", r], decks=[d, d])]
    multi = lf.fit_multi_local(games, ["a"], snap)
    assert multi["bots"]["a"]["wins"] == 1.5
    assert multi["total_clean_games"] == multi["bots"]["a"]["games"] == 2
    assert multi["no_contest"]["count"] == 1
    assert lf.fit_specialist_local(games, "a", snap, matched_pool_slug=d)["calibrated_games"] == 2
    assert lf.fit_generalist_local(games, "a", snap)["calibrated_games"] == 2


def test_transitive_reference_only_on_connected_decks():
    games = [game("a", "x", "r", "x", 1), game("b", "y", "a", "x", 0),
             game("c", "x", "a", "y", 1)]
    bots = lf.fit_multi_local(games, ["a", "b", "c"], snapshot())["bots"]
    assert bots["b"]["anchored"] and not bots["c"]["anchored"]
    assert bots["a"]["elo"] is None
    assert bots["a"]["per_deck"]["x"]["anchored"]
    assert not bots["a"]["per_deck"]["y"]["anchored"]


def test_legacy_specialist_extreme_offset():
    snap = references._load_bundled_fallback()
    r = next(iter(snap["posterior"]["ref_theta"]))
    d = snap["posterior"]["deck_order"][0]
    snap["posterior"]["ref_theta"][r][0] = 6.
    games = [game("a", "custom", r, d, float(i < 131)) for i in range(190)]
    fit = lf.fit_specialist_local(games, "a", snap)
    cal = snap["calibration"]
    eta = (fit["elo"] - cal["anchor_A"]) / cal["kappa"]
    eta += lf._resolve_meta_weights(snap, snap["posterior"]["deck_order"]) @ cal["g"]
    assert abs(131 - 190*lf._sig(eta-6) - eta/9) < .02


@pytest.mark.parametrize("ref_id", ["cryptonite-v0-5", "cryptonite-v0-6"])
def test_cuda_precision(monkeypatch, tmp_path, ref_id):
    import onnxruntime as ort
    from towerbench.bots.refs.cryptonite_v05 import CRYPtoniteV05Bot
    path = tmp_path / "weights"
    path.touch()
    provider = "CUDAExecutionProvider"
    requested = []
    active = {"use_tf32": "0"}
    def session(*args, providers, **kwargs):
        requested.append(providers[0])
        return SimpleNamespace(get_providers=lambda: [provider],
                               get_provider_options=lambda: {provider: active},
                               get_modelmeta=lambda: SimpleNamespace(custom_metadata_map={}))
    monkeypatch.setattr(ort, "get_available_providers", lambda: [provider])
    monkeypatch.setattr(ort, "InferenceSession", session)
    def load():
        bot = CRYPtoniteV05Bot(path, sha256=None, ref_id=ref_id, device="cuda")
        bot._ensure_session()
    load()
    assert requested[0][0] == provider and requested[0][1]["use_tf32"] == 0
    active["use_tf32"] = "1"
    with pytest.raises(RuntimeError, match="precision"):
        load()


def test_reports_preserve_one_percent_and_partial_coverage(tmp_path):
    from towerbench import plotting, sdk
    snap = snapshot()
    games = [game("a", "x", "r", "x", 1), game("a", "x", "s", "y", .5)]
    data = lf.fit_generalist_local(games, "a", snap)
    data.update(deck_weights=dict(x=.75, y=.25), bot="a")
    assert "1/2 (75.0%)" in plotting.build_report_html(data, tmp_path)
    multi = lf.fit_multi_local(games, ["a"], snap)
    raw = {"ref_h2h_pct": {"r": {"s": 1}, "s": {"r": 99}}}
    pct = sdk._snapshot_ref_h2h_pct(raw, ["r", "s"])
    assert pct["r"]["s"] == 1
    multi.update(ref_h2h_pct=pct, reference_elos={"r": dict(elo=1100), "s": dict(elo=1900)})
    assert ">1%</td>" in plotting.build_multibot_report_html(multi, tmp_path)
