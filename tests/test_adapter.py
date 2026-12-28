"""Tests for non-crforge adapter helpers, BotView/PublicRegistry wiring, VocabRemap, and stall diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import towerbench as tb
from towerbench import runner
from towerbench.adapter import (
    ENEMY_ABILITY_PUBLIC_READS,
    StaticTables,
    battle_delta_to_seat,
    battle_tile_to_seat,
    battle_to_seat,
    decode_action,
    legal_tiles_for_slot,
    parse_obs,
    scale_card_stat,
    seat_delta_to_battle,
    seat_tile_to_battle,
    seat_to_battle,
    snap_action,
    tile_center,
)
from towerbench.view import BotView, PublicRegistry, validate_user_hidden_reads
from towerbench.vocab import VocabRemap


class _DummySchema:
    version = 4
    cols = 18
    rows = 32
    hand_slots = 4
    ability_slots = 2
    wait = 0
    first_ability = 1 + 4 * 18 * 32
    actions = first_ability + 2
    header_ints = 25
    entity_ints = 34
    max_entities = 4
    seat_ints = header_ints + max_entities * entity_ints
    buff_slots = 3
    kinds = {"character": 1, "tower": 2, "projectile": 3, "area": 4}
    state_names = ("standing", "moving", "attacking")
    flags = {
        "alive": 1, "hidden": 2, "invisible": 4, "underground": 8, "air": 16,
        "building": 32, "king": 64, "clone": 128, "awake": 256, "no_move": 512,
        "no_attack": 1024, "charged": 2048,
    }
    play_flags = {"card_shown": 1, "point_shown": 2, "mirror": 4, "evolution_diamond": 8}
    refusals = {0: "NONE", 7: "NO_TILE"}
    header = {
        "tick": (0,), "result": (1,), "elixir": (2,), "elixir_reserved": (3,),
        "crowns": (4,), "crowns_enemy": (5,), "hand_refill_ms": (6,),
        "hand_card": (7,), "hand_cost": (8,), "hand_pending": (9,), "hand_form": (10,),
        "next_card": (11,), "entity_count": (12,), "entity_overflow": (13,),
        "seat": (14,), "last_refusal": (15,), "last_run_refusal": (16,),
        "last_ability_run_refusal": (17,), "enemy_play_count": (18,),
        "enemy_play_card": (19,), "enemy_play_cast": (20,), "enemy_play_form": (21,),
        "enemy_play_flags": (22,), "enemy_play_x": (23,), "enemy_play_y": (24,),
    }
    entity = {
        "id": 0, "kind": 1, "side": 2, "row": 3, "x": 4, "y": 5,
        "hp": 6, "max_hp": 7, "shield": 8, "state": 9, "flags": 10, "level": 11,
        "dx": 12, "dy": 13, "target": 14, "target_x": 15, "target_y": 16,
        "deploy_ms": 17, "attack_ms": 18, "load_ms": 19,
        "speed_percent": 20, "hit_speed_percent": 21, "buff_count": 22,
        "buff_0": 23, "buff_ms_0": 24, "buff_1": 25, "buff_ms_1": 26,
        "buff_2": 27, "buff_ms_2": 28, "aim_x": 29, "aim_y": 30,
        "time_left_ms": 31, "radius": 32, "ability_ticks": 33,
    }

    def play(self, slot: int, col: int, row: int) -> int:
        return 1 + slot * (self.cols * self.rows) + row * self.cols + col

    def decode(self, action: int) -> tuple[int, int, int]:
        slot, rest = divmod(action - 1, self.cols * self.rows)
        row, col = divmod(rest, self.cols)
        return slot, col, row

    def is_ability(self, action: int) -> bool:
        return self.first_ability <= action < self.actions

    def ability_slot(self, action: int) -> int:
        return action - self.first_ability


def test_coordinate_transforms_and_tile_snapping():
    # Seat 0 mirrors X, keeps Y; Seat 1 keeps X, mirrors Y
    assert seat_to_battle(3500, 6500, 0) == (14500.0, 6500.0)
    assert battle_to_seat(*seat_to_battle(3500, 6500, 0), 0) == (3500.0, 6500.0)
    assert seat_to_battle(3500, 6500, 1) == (3500.0, 25500.0)
    assert battle_to_seat(*seat_to_battle(3500, 6500, 1), 1) == (3500.0, 6500.0)

    assert seat_tile_to_battle(2, 5, 0) == (15, 5)
    assert battle_tile_to_seat(15, 5, 0) == (2, 5)
    assert seat_tile_to_battle(2, 5, 1) == (2, 26)
    assert battle_tile_to_seat(2, 26, 1) == (2, 5)

    assert seat_delta_to_battle(100, 200, 0) == (-100.0, 200.0)
    assert battle_delta_to_seat(-100, 200, 0) == (100.0, 200.0)
    assert seat_delta_to_battle(100, 200, 1) == (100.0, -200.0)
    assert tile_center(0, 0) == (500, 500)

    schema = _DummySchema()
    mask = np.zeros(schema.actions, dtype=np.uint8)
    mask[0] = 1
    mask[schema.play(1, 5, 10)] = 1
    mask[schema.play(1, 8, 12)] = 1

    grid = legal_tiles_for_slot(mask, 1, schema)
    assert grid.shape == (32, 18)
    assert grid[10, 5] and grid[12, 8] and int(grid.sum()) == 2

    # Exact hit
    assert snap_action(1, 5, 10, mask, schema) == schema.play(1, 5, 10)
    # Snap within max_dist
    snapped = snap_action(1, 6, 10, mask, schema, max_dist=2.0)
    assert snapped == schema.play(1, 5, 10)
    assert decode_action(snapped, schema) == {"kind": "play", "slot": 1, "col": 5, "row": 10, "action": snapped}
    # Outside max_dist returns WAIT
    assert snap_action(1, 0, 0, mask, schema, max_dist=2.0) == 0
    # Unbounded snap picks nearest
    assert snap_action(1, 0, 0, mask, schema, max_dist=None) == schema.play(1, 5, 10)
    # Ability & wait decode
    assert decode_action(0, schema) == {"kind": "wait", "action": 0}
    assert decode_action(schema.first_ability + 1, schema) == {"kind": "ability", "slot": 1, "action": schema.first_ability + 1}


def test_parse_obs_handles_sentinels_and_static_tables(tmp_path: Path):
    # Minimal synthetic tables folder
    (tmp_path / "spells_characters.json").write_text(json.dumps({
        "rows": {
            "DarkPrince": {"columns": {"ManaCost": 4, "Rarity": "Epic", "SummonCharacter": "DarkPrince"}},
            "Skeletons": {"columns": {"ManaCost": 1, "Rarity": "Common", "SummonCharacter": "Skeleton"}},
        }
    }), encoding="utf-8")
    (tmp_path / "spells_buildings.json").write_text(json.dumps({"rows": {}}), encoding="utf-8")
    (tmp_path / "spells_other.json").write_text(json.dumps({"rows": {}}), encoding="utf-8")
    (tmp_path / "spells_evolved.json").write_text(json.dumps({
        "rows": {"Skeletons_EV1": {"columns": {"DarkElixirCost": 2}}}
    }), encoding="utf-8")
    (tmp_path / "spells_hero_form.json").write_text(json.dumps({"rows": {}}), encoding="utf-8")
    (tmp_path / "characters.json").write_text(json.dumps({
        "rows": {
            "DarkPrince": {"columns": {
                "Hitpoints": 469, "ShieldHitpoints": 94, "Damage": 104,
                "HitSpeed": 1400, "Speed": 60, "Range": 1200, "Rarity": "Epic",
            }},
            "Skeleton": {"columns": {"Hitpoints": 32, "Damage": 32, "HitSpeed": 1100, "Rarity": "Common"}},
        }
    }), encoding="utf-8")
    (tmp_path / "buildings.json").write_text(json.dumps({"rows": {}}), encoding="utf-8")
    (tmp_path / "projectiles.json").write_text(json.dumps({"rows": {}}), encoding="utf-8")
    (tmp_path / "area_effect_objects.json").write_text(json.dumps({"rows": {}}), encoding="utf-8")
    (tmp_path / "character_buffs.json").write_text(json.dumps({
        "rows": {"Stun": {"columns": {"SpeedMultiplier": -100, "HitSpeedMultiplier": -100}}}
    }), encoding="utf-8")
    (tmp_path / "character_abilities.json").write_text(json.dumps({"rows": {}}), encoding="utf-8")

    st = StaticTables(tmp_path)
    assert st.card_cost("DarkPrince") == 4
    assert st.evo_cycles("Skeletons") == 2
    assert st.infer_card_for_row("Skeleton", deck=["DarkPrince", "Skeletons"]) == "Skeletons"
    assert st.buff_info("Stun")["stops_movement"] is True
    assert st.buff_info("Stun")["is_stun"] is True
    # Epic at level 11 = 5 steps above first level -> mult 160 -> 94 * 160 // 100 = 150
    assert scale_card_stat(94, "Epic", 11) == 150
    assert st.unit_shield_max("DarkPrince", 11) == 150

    schema = _DummySchema()
    vocab = ["DarkPrince", "Skeleton"]
    obs = np.zeros(schema.seat_ints, dtype=np.int32)
    obs[schema.header["tick"][0]] = 500
    obs[schema.header["elixir"][0]] = 65000
    obs[schema.header["hand_card"][0]] = 0
    obs[schema.header["last_refusal"][0]] = 7
    obs[schema.header["last_run_refusal"][0]] = 1000
    obs[schema.header["enemy_play_count"][0]] = 1
    obs[schema.header["enemy_play_card"][0]] = -1
    obs[schema.header["enemy_play_flags"][0]] = 0  # neither card nor point shown
    obs[schema.header["entity_count"][0]] = 2

    # Entity 0: undamaged enemy DarkPrince with hp=-1, shield=-1
    e0 = schema.header_ints
    obs[e0 + schema.entity["id"]] = 10
    obs[e0 + schema.entity["kind"]] = 1
    obs[e0 + schema.entity["side"]] = 1
    obs[e0 + schema.entity["row"]] = 0
    obs[e0 + schema.entity["hp"]] = -1
    obs[e0 + schema.entity["max_hp"]] = 750
    obs[e0 + schema.entity["shield"]] = -1
    obs[e0 + schema.entity["flags"]] = schema.flags["alive"]
    obs[e0 + schema.entity["level"]] = 11
    obs[e0 + schema.entity["buff_0"]] = 0
    obs[e0 + schema.entity["buff_ms_0"]] = 500
    obs[e0 + schema.entity["buff_1"]] = -1
    obs[e0 + schema.entity["buff_2"]] = -1

    # Entity 1: underground enemy tunnel trail with row=-1 (must NOT index vocab[-1])
    e1 = schema.header_ints + schema.entity_ints
    obs[e1 + schema.entity["id"]] = 11
    obs[e1 + schema.entity["kind"]] = 1
    obs[e1 + schema.entity["side"]] = 1
    obs[e1 + schema.entity["row"]] = -1
    obs[e1 + schema.entity["hp"]] = -1
    obs[e1 + schema.entity["max_hp"]] = -1
    obs[e1 + schema.entity["shield"]] = -1
    obs[e1 + schema.entity["flags"]] = schema.flags["alive"] | schema.flags["underground"]
    obs[e1 + schema.entity["buff_0"]] = -1
    obs[e1 + schema.entity["buff_1"]] = -1
    obs[e1 + schema.entity["buff_2"]] = -1

    parsed = parse_obs(obs, schema, vocab, ["Stun"], static_tables=st, card_level=11)
    assert parsed.tick == 500
    assert parsed.elixir == pytest.approx(6.5)
    assert parsed.last_refusal_name == "NO_TILE"
    assert parsed.last_run_refusal == 1000
    assert parsed.last_run_refusal_name == "not_placed"
    assert parsed.enemy_plays[0].card_name is None
    assert parsed.enemy_plays[0].x is None

    ent0, ent1 = parsed.entities
    assert ent0.row_name == "DarkPrince"
    assert ent0.hp == -1 and ent0.effective_hp == 750
    assert ent0.shield == -1 and ent0.shield_max == 150 and ent0.effective_shield == 150
    assert ent0.buffs == ((0, "Stun", 500),)

    assert ent1.row_id == -1 and ent1.row_name is None
    assert ent1.is_underground_trail is True
    assert ent1.effective_hp == 0


def test_user_hidden_reads_validation_and_registry_discovery():
    assert validate_user_hidden_reads(ENEMY_ABILITY_PUBLIC_READS) == ENEMY_ABILITY_PUBLIC_READS
    with pytest.raises(PermissionError):
        validate_user_hidden_reads(["enemy.hand.true"])
    with pytest.raises(PermissionError):
        validate_user_hidden_reads(["enemy.elixir.true"])

    class _F:
        def __init__(self, tag):
            self.tag = tag

    class _Reg:
        version = "1.1"
        fields = {
            "game.tick": _F("public"),
            "own.plays.count": _F("seat"),
            "enemy.ability.state.true": _F("hidden"),
            "enemy.hand.true": _F("hidden"),
        }

        def field(self, name):
            return self.fields[name]

        def view(self, block, names):
            return {n: block for n in names}

    pub = PublicRegistry(_Reg(), ENEMY_ABILITY_PUBLIC_READS)
    assert pub.public_fields() == ["game.tick"]
    assert pub.seat_fields() == ["own.plays.count"]
    assert pub.allowed_fields() == ["enemy.ability.state.true", "game.tick", "own.plays.count"]


def test_vocab_remap_translates_tick0_before_begin():
    from towerbench.vocab import load_vocabulary

    class _ObsCheckingBot(tb.Bot):
        def __init__(self):
            self.begin_hand_id = None

        def bind(self, vector, registry=None):
            self.vector = vector

        def begin(self, env, seat, game):
            self.begin_hand_id = int(self.vector.observations[env, seat, 0])

        def act(self, envs, seats):
            return np.zeros(len(envs), dtype=np.int32)

    class _FakeSchema:
        header = {"hand_card": (0,)}
        entity = {"row": 0}
        header_ints = 1
        entity_ints = 1
        max_entities = 0

    voc16 = load_vocabulary("16.635.8")
    voc17 = load_vocabulary("17.456.261213")
    src_knight = voc17["names"].index("Knight")
    dst_knight = voc16["names"].index("Knight")
    assert src_knight != dst_knight

    class _FakeVec:
        vocabulary = voc17["names"]
        data_version = "17.456.261213"
        schema = _FakeSchema()
        metadata = {"vocabulary": {"names": voc17["names"]}}

        def __init__(self):
            self.observations = np.zeros((1, 2, 1), dtype=np.int32)
            self.masks = np.ones((1, 2, 1), dtype=np.uint8)

    v = _FakeVec()
    v.observations[0, 0, 0] = src_knight
    inner = _ObsCheckingBot()
    wrapped = VocabRemap(inner, "16.635.8")
    wrapped.bind(v)
    # Simulate runner filling tick-0 obs after bind() and calling begin()
    v.observations[0, 0, 0] = src_knight
    wrapped.begin(0, 0, tb.Game("g0", 0, ("Knight",), (0,), "King_PrincessTowers", "King_PrincessTowers"))
    assert inner.begin_hand_id == dst_knight


def test_live_needs_fields_static_tables_and_stall_detection():
    """Live crforge integration check: needs_fields + StaticTables parity + late-game stall warning."""
    try:
        from towerbench.sdk import auto_detect_crforge
        inst, tab = auto_detect_crforge()
    except Exception:
        pytest.skip("local crforge not available")

    # 1. StaticTables level scaling matches live VectorBattle.unit_facts(11)
    v = runner.make_vector(1, inst, tab, fields=False, expected_data_version=None, level=11)
    try:
        st = StaticTables(tab)
        uf = v.unit_facts(11)
        for card_name in ("Knight", "Musketeer", "HogRider", "DarkPrince"):
            if card_name in v.vocabulary:
                cid = v.card_id(card_name)
                if cid in uf:
                    unit_name = v.vocabulary[uf[cid].unit]
                    assert st.unit_hitpoints(unit_name, 11) == uf[cid].hitpoints
        assert st.unit_shield_max("DarkPrince", 11) > 0
        assert st.card_cost("Fireball") == 4
    finally:
        v.close()

    # 2. User bot with needs_fields=True + ENEMY_ABILITY_PUBLIC_READS works via tb.test
    seen = {"fields": False, "tables": False, "level": None, "parsed_tick": None}

    class _FieldBot(tb.SingleGameBot):
        needs_fields = True
        hidden_reads = ENEMY_ABILITY_PUBLIC_READS

        def bind(self, vector, registry=None):
            super().bind(vector, registry)
            assert vector.fields is not None
            assert registry is not None
            self.F = registry.view(
                vector.fields,
                ["game.tick", "own.plays.count", "entity.visible", *ENEMY_ABILITY_PUBLIC_READS],
            )
            self.tables = vector.static_tables()
            seen["fields"] = True
            seen["tables"] = self.tables is not None

        def new_player(self, env, seat, game):
            seen["level"] = game.card_level
            return {"plays": 0}

        def player_act(self, player, env, seat) -> int:
            obs = parse_obs(
                self.vector.observations[env, seat],
                self.vector.schema,
                self.vector.vocabulary,
                self.vector.buff_names,
                static_tables=self.tables,
                card_level=self.vector.card_level,
            )
            seen["parsed_tick"] = obs.tick
            _ = int(self.F["own.plays.count"][env, seat])
            mask = self.vector.masks[env, seat]
            # Play a legal card whenever possible so it doesn't stall
            for slot in range(4):
                act = snap_action(slot, 9, 10, mask, self.vector.schema, max_dist=None)
                if act != 0:
                    return act
            return 0

    res = tb.test(_FieldBot(), install=inst, tables=tab, offline=True)
    assert seen["fields"] and seen["tables"] and seen["level"] == 11 and seen["parsed_tick"] is not None
    assert res.passed, res.format_text()

    # 3. User bot requesting genuinely hidden fields must be rejected
    class _CheatBot(tb.SingleGameBot):
        needs_fields = True
        hidden_reads = ("enemy.hand.true",)

        def new_player(self, env, seat, game):
            return None

        def player_act(self, player, env, seat) -> int:
            return 0

    with pytest.raises(PermissionError):
        tb.test(_CheatBot(), install=inst, tables=tab, offline=True)

    # 4. Mid-game desync / stall bot triggers Activity WARN in tb.test
    class _DesyncStallBot(tb.SingleGameBot):
        def new_player(self, env, seat, game):
            return {"plays": 0}

        def player_act(self, player, env, seat) -> int:
            if player["plays"] >= 2:
                return 0  # simulates shadow-board desync: waits forever
            mask = self.vector.masks[env, seat]
            for slot in range(4):
                act = snap_action(slot, 9, 10, mask, self.vector.schema, max_dist=None)
                if act != 0:
                    player["plays"] += 1
                    return act
            return 0

    stall_res = tb.test(_DesyncStallBot(), install=inst, tables=tab, offline=True)
    act_check = next(c for c in stall_res.checks if c.key == "activity")
    assert act_check.status == "WARN"
    assert act_check.metrics["stalled_games"] >= 1
    assert "stalled at 10 elixir" in act_check.detail
    # Paste-able diagnostic report is auto-attached on WARN and includes stall snapshot + hints
    stall_text = stall_res.format_text()
    assert "--- TowerBench Adapter Diagnostic Report" in stall_text
    assert "Stalls (>=10s at >=9.8 elixir after first play):" in stall_text
    assert "Likely compatibility hints:" in stall_text
    assert "start_tick=" in stall_text
    assert "towers=own" in stall_text

    # 5. EvalResult.format_text surfaces adapter-health warning + diagnostic block when stalled_games > 0
    rt = tb.sdk._aggregate_runtime_stats(stall_res.records, "cand")
    diag = tb.build_diagnostic_analytics(stall_res.records, "cand", bot_name="desync-bot", card_level=11)
    assert rt["stalled_games"] >= 1
    assert diag["has_issues"] is True
    dummy_eval = tb.EvalResult(data={
        "snapshot_id": "test",
        "mode": "generalist",
        "mode_detail": "20 meta decks",
        "card_level": 11,
        "total_clean_games": len(stall_res.records),
        "total_games": len(stall_res.records),
        "opponents": ["scripted"],
        "elo": 1100.0,
        "elo_ci95": [1000.0, 1200.0],
        "meta_win_rate": 0.25,
        "meta_win_rate_ci95": [0.1, 0.5],
        "runtime": rt,
        "diagnostics": diag,
        "per_opponent": {"scripted": {"wins": 1.0, "games": 4, "win_rate": 0.25}},
    })
    eval_text = dummy_eval.format_text()
    assert "Adapter health:   WARNING" in eval_text
    assert "stalled at 10 elixir" in eval_text
    assert "--- TowerBench Adapter Diagnostic Report" in eval_text


def test_diagnostic_analytics_refusals_seat_flip_and_hints():
    fake_records = [
        {
            "game": "g0_s0",
            "seats": ["cand", "opp"],
            "decks": ["hog-rider", "bait"],
            "score_seat0": 1.0,
            "end_tick": 2400,
            "truncated": False,
            "fault": None,
            "illegal": [0, 0],
            "bot_errors": [0, 0],
            "error_msgs": [],
            "refusal_counts": [{}, {}],
            "refusal_samples": [[], []],
            "run_refusals": [2, 0],
            "run_refusal_counts": [{"NO_TILE": 2}, {}],
            "run_refusal_samples": [[{"tick": 755, "code": "NO_TILE", "last_card": "Cannon"}], []],
            "ability_run_refusals": [0, 0],
            "ability_run_refusal_counts": [{}, {}],
            "slot_plays": [[5, 6, 5, 0], [4, 4, 4, 4]],
            "tile_stats": [
                {"n": 16, "sum_col": 144, "sum_row": 160, "own_half": 14, "left_half": 8},
                {"n": 16, "sum_col": 144, "sum_row": 160, "own_half": 14, "left_half": 8},
            ],
            "first_play_tick": [100, 120],
            "capped_wait_decisions": [0, 0],
            "max_capped_wait_streak": [0, 0],
            "capped_wait_tail": [0, 0],
            "stall_start_tick": [None, None],
            "stall_event": [None, None],
            "stalled": [False, False],
            "bot_stats": [{"desync": 0}, None],
            "decisions": [400, 400],
            "non_wait_decisions": [16, 16],
            "card_plays": [16, 16],
            "ability_windows": [50, 0],
            "ability_plays": [0, 0],
            "hangs": [0, 0],
            "hang_msgs": [],
            "hardware": {"cpu": "TestCPU", "gpu": None, "host": "secret-host-should-not-leak"},
            "pins": {"data": "17.456.261213", "commit": "00739ac", "schema": 4, "mask_version": 2},
        },
        {
            "game": "g0_s1",
            "seats": ["opp", "cand"],
            "decks": ["bait", "hog-rider"],
            "score_seat0": 1.0,
            "end_tick": 2100,
            "truncated": False,
            "fault": None,
            "illegal": [0, 8],
            "bot_errors": [0, 1],
            "error_msgs": [[820, 1, "ValueError: bad tile"]],
            "refusal_counts": [{}, {"NO_TILE": 6, "START_COOLDOWN": 2}],
            "refusal_samples": [[], [{"tick": 420, "code": "NO_TILE", "action": 123, "slot": 1, "card": "Cannon", "col": 8, "row": 22}]],
            "run_refusals": [0, 1],
            "run_refusal_counts": [{}, {"NO_TILE": 1}],
            "run_refusal_samples": [[], [{"tick": 790, "code": "NO_TILE", "last_card": "Cannon"}]],
            "ability_run_refusals": [0, 0],
            "ability_run_refusal_counts": [{}, {}],
            "slot_plays": [[4, 4, 4, 4], [5, 5, 6, 0]],
            "tile_stats": [
                {"n": 16, "sum_col": 144, "sum_row": 160, "own_half": 14, "left_half": 8},
                {"n": 16, "sum_col": 144, "sum_row": 352, "own_half": 2, "left_half": 8},
            ],
            "first_play_tick": [110, 5],
            "capped_wait_decisions": [0, 60],
            "max_capped_wait_streak": [0, 60],
            "capped_wait_tail": [0, 60],
            "stall_start_tick": [None, 800],
            "stall_event": [None, {
                "start_tick": 800, "detect_tick": 1000, "elixir": 10.0, "legal_tiles": 120,
                "entity_count": 12, "entity_overflow": 0, "own_towers_hp": [4008, 2534, 2534],
                "enemy_towers_hp": [4008, 2534, 1800], "last_played_card": "Cannon",
                "prior_illegal": 8, "prior_run_refusals": 1, "prior_errors": 1,
            }],
            "stalled": [False, True],
            "bot_stats": [None, {"desync": 1}],
            "decisions": [400, 400],
            "non_wait_decisions": [16, 16],
            "card_plays": [16, 16],
            "ability_windows": [0, 50],
            "ability_plays": [0, 0],
            "hangs": [0, 0],
            "hang_msgs": [],
            "hardware": {"cpu": "TestCPU", "gpu": None, "host": "secret-host-should-not-leak"},
            "pins": {"data": "17.456.261213", "commit": "00739ac", "schema": 4, "mask_version": 2},
        },
    ]

    diag = tb.build_diagnostic_analytics(
        fake_records,
        "cand",
        bot_name="external:make",
        bot_meta={"bot_class": "ExternalBot", "needs_fields": False, "max_batch": 1},
        card_level=11,
    )
    rep = tb.format_diagnostic_report(diag)
    assert "secret-host-should-not-leak" not in rep
    assert "NO_TILE: 6" in rep and "START_COOLDOWN: 2" in rep
    assert "card=Cannon tile=(8,22)" in rep
    assert "Run refusals (20 ticks after play): 3 total" in rep
    assert "Stalls (>=10s at >=9.8 elixir after first play): 1/2 games" in rep
    assert "ValueError: bad tile" in rep
    assert "desync=1" in rep
    # Automated compatibility hints
    assert "Seat 0 vs Seat 1 mean row differs" in rep
    assert "tb.snap_action" in rep
    assert "START_COOLDOWN" in rep
    assert "Hand slot distribution has an unused slot" in rep
    assert "0 / 100 legal Hero/Champion ability windows used" in rep
    assert "last_run_refusal" in rep


def test_parse_obs_schema5_unseen_queue_sentinels():
    """Schema 5 sets own.queue[1..3] == -1 until revealed; parse_obs must never index vocab[-1]."""
    class _Schema5(_DummySchema):
        version = 5
        header_ints = 29
        seat_ints = header_ints + _DummySchema.max_entities * _DummySchema.entity_ints
        header = {
            **_DummySchema.header,
            "queue": (25, 26, 27, 28),
        }

    schema = _Schema5()
    vocab = ["ArcherQueen", "RoyalHogs", "Cannon", "SentinelTrapCard"]
    obs = np.zeros(schema.seat_ints, dtype=np.int32)
    obs[schema.header["next_card"][0]] = 1
    q_cols = list(schema.header["queue"])
    obs[q_cols] = [1, -1, -1, -1]

    parsed = parse_obs(obs, schema, vocab)
    assert parsed.next_card_id == 1
    assert parsed.next_card_name == "RoyalHogs"
    assert parsed.queue == ((1, "RoyalHogs"),)
    assert all(name != "SentinelTrapCard" for _, name in parsed.queue)

    # Partially revealed queue: two known, two unseen
    obs[q_cols] = [1, 2, -1, -1]
    parsed_partial = parse_obs(obs, schema, vocab)
    assert parsed_partial.queue == ((1, "RoyalHogs"), (2, "Cannon"))

    # All unseen sentinel queue (defensive edge case)
    obs[schema.header["next_card"][0]] = -1
    obs[q_cols] = [-1, -1, -1, -1]
    parsed_empty = parse_obs(obs, schema, vocab)
    assert parsed_empty.next_card_id == -1
    assert parsed_empty.next_card_name is None
    assert parsed_empty.queue == ()
