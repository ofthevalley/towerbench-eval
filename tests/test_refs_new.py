"""Unit tests for CRYPtonite v0.5, Ss-babaaini 1.5, and JI-1.0 reference adapters."""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from towerbench.bots import refs as REFS
from towerbench.bots.refs import cryptonite_v05 as CRYP
from towerbench.bots.refs import ji_1_0 as JI

FALLBACK_SNAP = Path(__file__).resolve().parents[1] / "towerbench" / "data" / "fallback_references.json"


def test_new_ref_adapters_registered_and_importable():
    for ref_id, expected in (
        ("cryptonite-v0-6", "towerbench.bots.refs.cryptonite_v05:make_v06"),
        ("cryptonite-v0-5", "towerbench.bots.refs.cryptonite_v05:make"),
        ("ji-1-0", "towerbench.bots.refs.ji_1_0:make"),
        ("ss-bban-1p5", "towerbench.bots.refs.crforge_onnx:make"),
    ):
        assert REFS.REF_ADAPTERS[ref_id] == expected
        mod_name, _, fn_name = expected.partition(":")
        fn = getattr(importlib.import_module(mod_name), fn_name)
        assert callable(fn)


def test_cryptonite_level_scaling_and_sampling():
    obs = np.zeros((1, 7024), dtype=np.int32)
    king11 = CRYP._king_hp(11)
    king16 = CRYP._king_hp(16)
    obs[0, CRYP._H_TOWERS + 0] = king11
    obs[0, CRYP._H_TOWERS + 1] = king11
    obs[0, CRYP._H_DECK_LEVEL : CRYP._H_DECK_LEVEL + 8] = 11
    obs[0, CRYP._H_ENTITY_COUNT] = 2
    e0 = CRYP._HEADER_INTS
    obs[0, e0 + CRYP._E_KIND] = CRYP._KIND_TOWER
    obs[0, e0 + CRYP._E_FLAGS] = CRYP._FLAG_KING
    obs[0, e0 + CRYP._E_HP] = king11
    obs[0, e0 + CRYP._E_MAX_HP] = king11
    obs[0, e0 + CRYP._E_LEVEL] = 11
    e1 = CRYP._HEADER_INTS + CRYP._ENTITY_INTS
    obs[0, e1 + CRYP._E_KIND] = 1
    obs[0, e1 + CRYP._E_HP] = 1000
    obs[0, e1 + CRYP._E_MAX_HP] = 1000
    obs[0, e1 + CRYP._E_LEVEL] = 11

    scaled = CRYP._to_level(obs, 16)
    assert scaled[0, CRYP._H_TOWERS + 1] == king16
    assert np.all(scaled[0, CRYP._H_DECK_LEVEL : CRYP._H_DECK_LEVEL + 8] == 16)
    assert scaled[0, e0 + CRYP._E_HP] == king16
    assert scaled[0, e0 + CRYP._E_LEVEL] == 16
    assert scaled[0, e1 + CRYP._E_LEVEL] == 16
    assert scaled[0, e1 + CRYP._E_HP] > 1000

    masks = np.zeros((2, 2307), dtype=bool)
    masks[:, 0] = True
    masks[0, 1 + 2 * 576 + 17] = True
    masks[1, 2305] = True
    first_logp = np.full((2, 7), -10.0, dtype=np.float32)
    first_logp[0, 3] = -0.01
    first_logp[1, 5] = -0.01
    tile_logp = np.full((2, 4, 576), -10.0, dtype=np.float32)
    tile_logp[0, 2, 17] = -0.01
    rngs = [np.random.default_rng(1), np.random.default_rng(2)]
    acts = CRYP._sample_actions(first_logp, tile_logp, masks, rngs, temp=0.1)
    assert int(acts[0]) == 1 + 2 * 576 + 17
    assert int(acts[1]) == 2305


def test_ji10_sampling_and_sha_guard(tmp_path):
    mask = np.zeros(2307, dtype=bool)
    mask[0] = True
    mask[1 + 1 * 576 + 42] = True
    first = np.full(7, -12.0, dtype=np.float32)
    first[2] = -0.01
    tiles = np.full((4, 576), -12.0, dtype=np.float32)
    tiles[1, 42] = -0.01
    act = JI.sample_action(first, tiles, mask, np.random.default_rng(3), temperature=0.25)
    assert act == 1 + 1 * 576 + 42

    wait_only = np.zeros(2307, dtype=bool)
    wait_only[0] = True
    assert JI.sample_action(first, tiles, wait_only, np.random.default_rng(4)) == 0

    fake = tmp_path / "bad.onnx"
    fake.write_bytes(b"not-an-onnx-file")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        CRYP.make(model_path=fake, sha256=CRYP.DEFAULT_SHA256)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        JI.make(model_path=fake, sha256=JI.DEFAULT_SHA256)

    good_sha = hashlib.sha256(b"not-an-onnx-file").hexdigest()
    bot_c = CRYP.make(model_path=fake, sha256=good_sha)
    assert bot_c.model_sha256 == good_sha
    bot_c6 = CRYP.make_v06(model_path=fake, sha256=good_sha)
    assert bot_c6.model_sha256 == good_sha
    assert bot_c6.ref_id == "cryptonite-v0-6"
    assert "cryptonite-v0-6" in bot_c6.describe()["kind"]
    bot_j = JI.make(model_path=fake, sha256=good_sha)
    assert bot_j.model_sha256 == good_sha


def test_fallback_snapshot_lists_new_refs_and_valid_adapters():
    snap = json.loads(FALLBACK_SNAP.read_text(encoding="utf-8"))
    refs = {r["id"]: r for r in snap["reference_opponents"]}
    for expected_id in ("cryptonite-v0-6", "cryptonite-v0-5", "mastermind-v1", "ji-1-0"):
        assert expected_id in refs, f"missing reference opponent {expected_id}"
        adapter = refs[expected_id]["adapter"]
        mod_name, _, fn_name = REFS.REF_ADAPTERS.get(adapter, adapter).partition(":")
        assert callable(getattr(importlib.import_module(mod_name), fn_name))
    assert "sfnet" not in refs
    assert snap["calibration"]["baseline_model_id"] != "sfnet"
