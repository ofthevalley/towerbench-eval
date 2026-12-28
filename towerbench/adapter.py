"""Public adapter toolkit for bots trained outside ``crforge``.

Provides fair-play helpers that solve the most common adapter pitfalls when bringing models from
custom simulators or live-game pipelines onto ``crforge`` / TowerBench:

1. **Static game-data tables** (:class:`StaticTables`, also accessible via ``view.static_tables()``):
   card elixir costs for all cards (not just the 4 in hand), evolution cycles, resolved unit stats
   (``hit_speed_ms``, ``shield_hitpoints``, ``damage``, ``range``, ``speed``, ``air``,
   ``collision_radius``, ``ability_*``), buff metadata (``stops_movement``, ``stops_attacks``,
   ``speed_multiplier``, ``hit_speed_multiplier``), unit-row-to-card reverse lookup, and exact
   level scaling matching ``crforge``'s ``LevelScaling``.
2. **Coordinate-frame conversions** (:func:`seat_to_battle`, :func:`battle_to_seat`,
   :func:`seat_tile_to_battle`, :func:`battle_tile_to_seat`, :func:`seat_delta_to_battle`,
   :func:`battle_delta_to_seat`): ``crforge``'s seat frame mirrors X for seat 0 and mirrors Y for
   seat 1 (own king at bottom, own back line at ``y = 0``).
3. **Mask Rule 2 action snapping** (:func:`legal_tiles_for_slot`, :func:`snap_action`,
   :func:`decode_action`): projects a desired ``(col, row)`` onto the nearest legal landing tile in
   ``mask`` so models trained with live-game / custom-sim snapping do not emit illegal actions or
   stall on ``WAIT``.
4. **Safe Schema-5 observation parser** (:func:`parse_obs`): decodes the ``7,024``-int observation
   into typed dataclasses while safely handling ``crforge``'s ``-1`` sentinels (unseen
   ``queue[1..3] == -1`` behind ``next_card`` in Schema 5, undamaged enemy ``hp == -1``, unshown
   enemy ``shield == -1``, underground enemy trail ``row == -1``, fallen towers with
   ``F_ALIVE == 0``, enemy play visibility flags, and run-time refusal codes).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

# Arena dimensions in crforge game units (18 x 32 tiles, 1000 units/tile).
ARENA_WIDTH_UNITS = 18000
ARENA_HEIGHT_UNITS = 32000
ARENA_COLS = 18
ARENA_ROWS = 32
TILE_UNITS = 1000

# crforge FieldExport enum maps for H_LAST_RUN_REFUSAL and H_LAST_ABILITY_RUN_REFUSAL
RUN_REFUSAL_NAMES: dict[int, str] = {
    0: "none", 4: "over", 8: "king_dead", 9: "not_in_hand",
    13: "not_enough_elixir", 22: "start_cooldown", 1000: "not_placed",
}
ABILITY_RUN_REFUSAL_NAMES: dict[int, str] = {
    0: "none", 8: "not_champion", 10: "clone", 1004: "king_gone", 1005: "cooldown",
    1006: "no_champion", 1009: "pending", 1011: "frozen", 1013: "disabled",
    1014: "no_charges", 1050: "elixir",
}

# The four hidden-tagged crforge field-export fields permitted under TowerBench fair-play rules
# because an enemy champion's ability countdown and charges are fixed public state once deployed.
ENEMY_ABILITY_PUBLIC_READS: tuple[str, ...] = (
    "enemy.ability.champion.true",
    "enemy.ability.state.true",
    "enemy.ability.cooldown_ms.true",
    "enemy.ability.charges.true",
)

# Card level-scaling tables matching crforge RarityTable.java / LevelScaling.java.
_RARITY_RELATIVE_LEVEL: dict[str, int] = {
    "Common": 0,
    "Rare": 2,
    "Epic": 5,
    "Legendary": 8,
    "Champion": 10,
    "Experimental": 8,
}
_RARITY_MULTIPLIERS: dict[str, tuple[int, ...]] = {
    "Common": (110, 121, 133, 146, 160, 176, 193, 212, 233, 256, 281, 309, 339, 372, 409, 450, 495, 545, 600),
    "Rare": (110, 121, 133, 146, 160, 176, 193, 212, 233, 256, 281, 309, 339, 372, 409, 450, 495),
    "Epic": (110, 121, 133, 146, 160, 176, 193, 212, 233, 256, 281, 309, 339, 372),
    "Legendary": (110, 121, 133, 146, 160, 176, 193, 212, 233, 256, 281),
    "Champion": (110, 121, 133, 146, 160, 176, 193, 212, 233),
    "Experimental": (110, 121, 133, 146, 160, 176, 193, 212, 233),
}

_CARD_TABLES: tuple[tuple[str, str], ...] = (
    ("spells_characters", "troop"),
    ("spells_buildings", "building"),
    ("spells_other", "spell"),
)
_FORM_TABLES: tuple[str, ...] = ("spells_evolved", "spells_hero_form")
_ENTITY_TABLES: tuple[tuple[str, str], ...] = (
    ("characters", "character"),
    ("buildings", "building"),
    ("projectiles", "projectile"),
    ("area_effect_objects", "area_effect"),
)
_BASE_PREFIX_TO_TABLE: dict[str, str] = {
    "CHARACTER": "characters",
    "BUILDING": "buildings",
    "PROJECTILE": "projectiles",
    "AREA_EFFECT_OBJECT": "area_effect_objects",
    "BUFF": "character_buffs",
    "SPELL": "spells_other",
}


# ---------------------------------------------------------------------------
# Coordinate-frame conversions (seat frame <-> absolute battle frame)
# ---------------------------------------------------------------------------


def seat_to_battle(x: float, y: float, seat: int) -> tuple[float, float]:
    """Convert ``(x, y)`` in game units from ``seat``'s crforge frame to the battle's absolute frame.

    ``crforge`` writes seat 0 mirrored along X (``x' = 18000 - x, y' = y``) and seat 1 mirrored
    along Y (``x' = x, y' = 32000 - y``), so both seats see their own king at the bottom
    (``y' = 3000``) and ``x'`` increasing to the player's right.
    """
    if int(seat) == 0:
        return (float(ARENA_WIDTH_UNITS) - float(x), float(y))
    return (float(x), float(ARENA_HEIGHT_UNITS) - float(y))


def battle_to_seat(x: float, y: float, seat: int) -> tuple[float, float]:
    """Convert ``(x, y)`` in game units from the battle's absolute frame to ``seat``'s crforge frame."""
    return seat_to_battle(x, y, seat)  # involution for both seats


def seat_delta_to_battle(dx: float, dy: float, seat: int) -> tuple[float, float]:
    """Convert a velocity/displacement ``(dx, dy)`` from ``seat``'s crforge frame to absolute battle frame."""
    if int(seat) == 0:
        return (-float(dx), float(dy))
    return (float(dx), -float(dy))


def battle_delta_to_seat(dx: float, dy: float, seat: int) -> tuple[float, float]:
    """Convert a velocity/displacement ``(dx, dy)`` from absolute battle frame to ``seat``'s crforge frame."""
    return seat_delta_to_battle(dx, dy, seat)


def seat_tile_to_battle(col: int, row: int, seat: int, *, cols: int = ARENA_COLS, rows: int = ARENA_ROWS) -> tuple[int, int]:
    """Convert a tile ``(col, row)`` from ``seat``'s crforge frame to the battle's absolute grid."""
    if int(seat) == 0:
        return (int(cols) - 1 - int(col), int(row))
    return (int(col), int(rows) - 1 - int(row))


def battle_tile_to_seat(col: int, row: int, seat: int, *, cols: int = ARENA_COLS, rows: int = ARENA_ROWS) -> tuple[int, int]:
    """Convert a tile ``(col, row)`` from the battle's absolute grid to ``seat``'s crforge frame."""
    return seat_tile_to_battle(col, row, seat, cols=cols, rows=rows)


def tile_center(col: int, row: int, *, tile_units: int = TILE_UNITS) -> tuple[int, int]:
    """Return the game-unit center ``(x, y)`` of tile ``(col, row)``."""
    half = int(tile_units) // 2
    return (int(col) * int(tile_units) + half, int(row) * int(tile_units) + half)


# ---------------------------------------------------------------------------
# Action mask helpers & Mask Rule 2 tile snapping
# ---------------------------------------------------------------------------


def legal_tiles_for_slot(mask: np.ndarray, slot: int, schema: Any) -> np.ndarray:
    """Return a boolean ``(rows, cols)`` grid (``32 x 18``) of legal landing tiles for hand ``slot`` (``0..3``)."""
    slot_i = int(slot)
    cols = int(getattr(schema, "cols", ARENA_COLS))
    rows = int(getattr(schema, "rows", ARENA_ROWS))
    hand_slots = int(getattr(schema, "hand_slots", 4))
    if not (0 <= slot_i < hand_slots):
        raise ValueError(f"hand slot must be in 0..{hand_slots - 1}, got {slot_i}")
    start = int(schema.play(slot_i, 0, 0))
    block = np.asarray(mask[start:start + rows * cols], dtype=bool)
    return block.reshape(rows, cols)


def snap_action(
    slot: int,
    col: float,
    row: float,
    mask: np.ndarray,
    schema: Any,
    *,
    max_dist: float | None = 3.0,
) -> int:
    """Map a desired play ``(slot, col, row)`` in the seat's frame to a legal ``crforge`` action.

    If ``(round(col), round(row))`` is directly legal in ``mask``, returns its exact action ID.
    Otherwise searches legal tiles for ``slot`` and returns the nearest legal tile (by Euclidean
    distance, deterministic tie-breaking by ``(row, col)``) within ``max_dist`` tiles. Returns
    ``schema.wait`` (``0``) if no legal tile exists within ``max_dist`` (pass ``max_dist=None`` to
    snap to the nearest legal tile anywhere on the arena).
    """
    wait = int(getattr(schema, "wait", 0))
    cols = int(getattr(schema, "cols", ARENA_COLS))
    rows = int(getattr(schema, "rows", ARENA_ROWS))
    slot_i = int(slot)
    if not (0 <= slot_i < int(getattr(schema, "hand_slots", 4))):
        return wait

    c_int = max(0, min(cols - 1, int(round(float(col)))))
    r_int = max(0, min(rows - 1, int(round(float(row)))))
    exact = int(schema.play(slot_i, c_int, r_int))
    if mask[exact]:
        return exact

    grid = legal_tiles_for_slot(mask, slot_i, schema)
    ys, xs = np.nonzero(grid)
    if ys.size == 0:
        return wait

    dx = xs.astype(np.float64) - float(col)
    dy = ys.astype(np.float64) - float(row)
    dist2 = dx * dx + dy * dy
    best_idx = int(np.argmin(dist2))
    if max_dist is not None and float(dist2[best_idx]) > float(max_dist) * float(max_dist) + 1e-12:
        return wait
    return int(schema.play(slot_i, int(xs[best_idx]), int(ys[best_idx])))


def decode_action(action: int, schema: Any) -> dict[str, Any]:
    """Decode a ``crforge`` discrete action ID into a human-readable dict."""
    act = int(action)
    wait = int(getattr(schema, "wait", 0))
    if act == wait:
        return {"kind": "wait", "action": act}
    if hasattr(schema, "is_ability") and schema.is_ability(act):
        return {"kind": "ability", "slot": int(schema.ability_slot(act)), "action": act}
    first_ab = int(getattr(schema, "first_ability", 1 + 4 * ARENA_COLS * ARENA_ROWS))
    if 0 < act < first_ab:
        slot, col, row = schema.decode(act)
        return {"kind": "play", "slot": int(slot), "col": int(col), "row": int(row), "action": act}
    raise ValueError(f"action {act} out of range for schema (actions={getattr(schema, 'actions', '?')})")


# ---------------------------------------------------------------------------
# Static game-data tables (cached per crforge tables directory)
# ---------------------------------------------------------------------------


def _num(v: Any, default: float = 0.0) -> float:
    if isinstance(v, bool) or v is None:
        return default
    if isinstance(v, (int, float)):
        return float(v)
    return default


def _int_or_none(v: Any) -> int | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return int(v)
    return None


def scale_card_stat(base: int, rarity: str | None, level: int) -> int:
    """Scale a card/unit/shield/damage base stat to ``level`` (1-indexed), matching ``crforge``'s ``LevelScaling``."""
    base_i = int(base)
    if base_i == 0 or not rarity or rarity not in _RARITY_RELATIVE_LEVEL:
        return base_i
    lvl = int(level)
    if lvl < 1:
        raise ValueError(f"level is counted from 1, got {lvl}")
    rel = _RARITY_RELATIVE_LEVEL[rarity]
    steps = max(lvl - 1 - rel, 0)
    if steps == 0:
        return base_i
    idx = steps - 1
    table = _RARITY_MULTIPLIERS[rarity]
    if idx < len(table):
        mult = table[idx]
    else:
        mult = 100
        for _ in range(idx + 1):
            mult += mult // 10
    return (base_i * mult) // 100


class StaticTables:
    """Read-only static game-data facts loaded from a ``crforge`` tables directory.

    Contains zero battle state and zero hidden information: every value is a static constant of the
    game-data version, identical for both seats and every game.
    """

    def __init__(self, tables_dir: str | Path):
        self.tables_dir = Path(tables_dir)
        self._raw: dict[str, dict[str, dict[str, Any]]] = {}
        for f in sorted(self.tables_dir.glob("*.json")):
            try:
                blob = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(blob, dict) and isinstance(blob.get("rows"), dict):
                self._raw[f.stem] = blob["rows"]

        self._where: dict[str, list[str]] = defaultdict(list)
        for tname, rows in self._raw.items():
            for rname in rows:
                self._where[rname].append(tname)

        self._resolved_cache: dict[tuple[str, str], dict[str, Any]] = {}

        # Card metadata
        self._card_table: dict[str, str] = {}
        self._card_kind: dict[str, str] = {}
        for tname, kind in _CARD_TABLES:
            for rname in self._raw.get(tname, {}):
                self._card_table[rname] = tname
                self._card_kind[rname] = kind
        self.cards: tuple[str, ...] = tuple(sorted(self._card_table))
        self._all_card_rows: set[str] = set(self.cards) | {
            r for t in _FORM_TABLES for r in self._raw.get(t, {})
        }
        self._form_rows: dict[str, list[str]] = {
            c: [r for t in _FORM_TABLES for r in self._raw.get(t, {}) if r.startswith(c + "_")]
            for c in self.cards
        }

        # Evolution cycle counts
        ev_rows = self._raw.get("spells_evolved", {})
        self._evo_cycles: dict[str, int] = {}
        for c in self.cards:
            ev = ev_rows.get(c + "_EV1")
            if ev is not None:
                dec = _int_or_none(ev.get("columns", {}).get("DarkElixirCost"))
                if dec and dec > 0:
                    self._evo_cycles[c] = dec

        # Abilities metadata
        self._abilities: dict[str, dict[str, Any]] = {}
        for aname, row in self._raw.get("character_abilities", {}).items():
            cols = row.get("columns", {})
            self._abilities[aname] = {
                "name": aname,
                "mana_cost": _int_or_none(cols.get("ManaCost")) or 0,
                "cooldown_ms": _int_or_none(cols.get("Cooldown")) or 0,
                "max_charges": _int_or_none(cols.get("MaxCharges")),
                "cast_time_ms": _int_or_none(cols.get("CastTime")) or 0,
            }

        # Card info table
        self._card_info: dict[str, dict[str, Any]] = {}
        for c in self.cards:
            tname = self._card_table[c]
            cols = self._resolve(tname, c)
            self._card_info[c] = {
                "name": c,
                "kind": self._card_kind[c],
                "table": tname,
                "cost": _int_or_none(cols.get("ManaCost")),
                "rarity": cols.get("Rarity"),
                "evo_cycles": self._evo_cycles.get(c),
                "summon_character": cols.get("SummonCharacter"),
                "summon_character_second": cols.get("SummonCharacterSecond"),
                "summon_number": _int_or_none(cols.get("SummonNumber")),
                "radius": _int_or_none(cols.get("Radius")),
                "can_deploy_on_enemy_side": bool(cols.get("CanDeployOnEnemySide")),
                "hero_ability": cols.get("HeroAbility"),
            }

        # Entity info table (characters, buildings, projectiles, area effects)
        self._entity_info: dict[str, dict[str, Any]] = {}
        for tname, kind in _ENTITY_TABLES:
            for rname in self._raw.get(tname, {}):
                if rname in self._entity_info:
                    continue
                cols = self._resolve(tname, rname)
                fh = int(_num(cols.get("FlyingHeight"), 0.0))
                ab_name = cols.get("Ability")
                ab = self._abilities.get(ab_name) if isinstance(ab_name, str) else None
                self._entity_info[rname] = {
                    "name": rname,
                    "kind": kind,
                    "table": tname,
                    "rarity": cols.get("Rarity"),
                    "air": fh > 0,
                    "flying_height": fh,
                    "building": (kind == "building") or bool(cols.get("IsBuilding")),
                    "attacks_air": bool(cols.get("AttacksAir")),
                    "attacks_ground": bool(cols.get("AttacksGround")),
                    "target_only_buildings": bool(cols.get("TargetOnlyBuildings")),
                    "hitpoints": _int_or_none(cols.get("Hitpoints")) or 0,
                    "shield_hitpoints": _int_or_none(cols.get("ShieldHitpoints")) or 0,
                    "damage": _int_or_none(cols.get("Damage")) or 0,
                    "hit_speed_ms": _int_or_none(cols.get("HitSpeed")) or 0,
                    "speed": _int_or_none(cols.get("Speed")) or 0,
                    "range": _int_or_none(cols.get("Range")) or 0,
                    "sight_range": _int_or_none(cols.get("SightRange")) or 0,
                    "deploy_time_ms": _int_or_none(cols.get("DeployTime")) or 0,
                    "collision_radius": _int_or_none(cols.get("CollisionRadius")) or 0,
                    "area_damage_radius": _int_or_none(cols.get("AreaDamageRadius")) or 0,
                    "radius": _int_or_none(cols.get("Radius")) or 0,
                    "lifetime_ms": _int_or_none(cols.get("LifeTime")) or _int_or_none(cols.get("LifeDuration")) or 0,
                    "ability": ab_name,
                    "ability_cost": ab["mana_cost"] if ab else None,
                    "ability_cooldown_ms": ab["cooldown_ms"] if ab else None,
                    "ability_max_charges": ab["max_charges"] if ab else None,
                }

        # Buff info table
        self._buff_info: dict[str, dict[str, Any]] = {}
        for bname in self._raw.get("character_buffs", {}):
            cols = self._resolve("character_buffs", bname)
            sm = int(_num(cols.get("SpeedMultiplier"), 0.0))
            hsm = int(_num(cols.get("HitSpeedMultiplier"), 0.0))
            stops_move = sm <= -100 or "stun" in bname.lower() or "freeze" in bname.lower() or "frozen" in bname.lower()
            stops_attack = hsm <= -100 or "stun" in bname.lower() or "freeze" in bname.lower() or "frozen" in bname.lower()
            self._buff_info[bname] = {
                "name": bname,
                "speed_multiplier": sm,
                "hit_speed_multiplier": hsm,
                "spawn_speed_multiplier": int(_num(cols.get("SpawnSpeedMultiplier"), 0.0)),
                "stops_movement": stops_move,
                "stops_attacks": stops_attack,
                "is_stun": stops_move and stops_attack,
                "is_slow": (sm < 0 or hsm < 0) and not (stops_move and stops_attack),
                "is_rage": sm > 0 or hsm > 0,
                "damage_per_second": _int_or_none(cols.get("DamagePerSecond")) or 0,
                "damage_reduction": _int_or_none(cols.get("DamageReduction")) or 0,
                "shield": _int_or_none(cols.get("Shield")) or 0,
                "rarity": cols.get("Rarity"),
            }

        # Card <-> entity row closure & reverse lookup (built lazily on first query)
        self._card_rows_cache: dict[str, frozenset[str]] | None = None
        self._row_cards_cache: dict[str, frozenset[str]] | None = None
        self._referrers_cache: dict[str, set[str]] | None = None

    def _resolve(self, table: str, name: str, _depth: int = 0) -> dict[str, Any]:
        key = (table, name)
        if key in self._resolved_cache:
            return self._resolved_cache[key]
        row = self._raw.get(table, {}).get(name)
        if row is None or _depth > 8:
            return {}
        cols = {k: v for k, v in row.get("columns", {}).items() if v is not None and v != ""}
        base = cols.get("Base")
        if isinstance(base, str) and "." in base:
            bk, bn = base.split(".", 1)
            btab = _BASE_PREFIX_TO_TABLE.get(bk)
            if btab:
                merged = dict(self._resolve(btab, bn, _depth + 1))
                merged.update(cols)
                cols = merged
        self._resolved_cache[key] = cols
        return cols

    def _refs(self, val: Any):
        if isinstance(val, str):
            for s in {val, *(x.strip() for x in val.split(","))}:
                if s in self._where:
                    yield s
        elif isinstance(val, list):
            for x in val:
                yield from self._refs(x)
        elif isinstance(val, dict):
            for x in val.values():
                yield from self._refs(x)

    def _ensure_closures(self) -> None:
        if self._card_rows_cache is not None:
            return
        entity_table_names = {t for t, _ in _ENTITY_TABLES}
        card_rows: dict[str, frozenset[str]] = {}
        row_cards: dict[str, set[str]] = defaultdict(set)
        for c in self.cards:
            seen: set[str] = set()
            stack = [c, *self._form_rows.get(c, ())]
            out: set[str] = set()
            while stack:
                n = stack.pop()
                if n in seen:
                    continue
                seen.add(n)
                for t in self._where.get(n, ()):
                    if t in entity_table_names:
                        out.add(n)
                    row = self._raw[t][n]
                    for r in self._refs(row.get("columns", row)):
                        if r in self._all_card_rows and r != c and not r.startswith(c + "_"):
                            if any(t2 in entity_table_names for t2 in self._where.get(r, ())):
                                out.add(r)
                            continue
                        stack.append(r)
            card_rows[c] = frozenset(out)
            for r in out:
                row_cards[r].add(c)
        referrers: dict[str, set[str]] = defaultdict(set)
        for t, rows in self._raw.items():
            for k, row in rows.items():
                for col_name, v in row.get("columns", {}).items():
                    if col_name != "Name":
                        for r in self._refs(v):
                            if r != k:
                                referrers[r].add(k)
        self._card_rows_cache = card_rows
        self._row_cards_cache = {r: frozenset(cs) for r, cs in row_cards.items()}
        self._referrers_cache = referrers

    # -- public accessors -----------------------------------------------------

    def card_cost(self, card_name: str) -> int | None:
        info = self._card_info.get(card_name)
        return info["cost"] if info is not None else None

    def card_kind(self, card_name: str) -> str | None:
        return self._card_kind.get(card_name)

    def card_rarity(self, card_name: str) -> str | None:
        info = self._card_info.get(card_name)
        return info["rarity"] if info is not None else None

    def evo_cycles(self, card_name: str) -> int | None:
        return self._evo_cycles.get(card_name)

    def card_info(self, card_name: str) -> dict[str, Any] | None:
        info = self._card_info.get(card_name)
        return dict(info) if info is not None else None

    def entity_info(self, row_name: str) -> dict[str, Any] | None:
        info = self._entity_info.get(row_name)
        return dict(info) if info is not None else None

    def buff_info(self, buff_name: str) -> dict[str, Any] | None:
        info = self._buff_info.get(buff_name)
        return dict(info) if info is not None else None

    def ability_info(self, ability_name: str) -> dict[str, Any] | None:
        info = self._abilities.get(ability_name)
        return dict(info) if info is not None else None

    def card_to_rows(self, card_name: str) -> frozenset[str]:
        self._ensure_closures()
        assert self._card_rows_cache is not None
        return self._card_rows_cache.get(card_name, frozenset())

    def row_to_cards(self, row_name: str) -> frozenset[str]:
        self._ensure_closures()
        assert self._row_cards_cache is not None
        return self._row_cards_cache.get(row_name, frozenset())

    def infer_card_for_row(
        self,
        row_name: str,
        deck: Sequence[str] = (),
        recent: Sequence[str] = (),
        _depth: int = 0,
    ) -> str | None:
        """Infer which card summoned ``row_name``, prioritizing cards in ``deck`` and ``recent`` (newest first)."""
        self._ensure_closures()
        assert self._row_cards_cache is not None and self._referrers_cache is not None
        candidates_all = self._row_cards_cache.get(row_name, frozenset())
        deck_list = list(deck)
        cands = [c for c in deck_list if c in candidates_all] if deck_list else sorted(candidates_all)
        if not cands:
            if deck_list:
                pre = [c for c in deck_list if c and (row_name.startswith(c) or (c.endswith("s") and row_name.startswith(c[:-1])))]
                if pre:
                    return max(pre, key=len)
            if _depth < 3:
                for ref in sorted(self._referrers_cache.get(row_name, ())):
                    c = self.infer_card_for_row(ref, deck_list, recent, _depth + 1)
                    if c is not None:
                        return c
            stem = row_name.split("_")[0]
            if _depth == 0 and deck_list and len(stem) >= 5:
                near = [c for c in deck_list if c and any(stem in r for r in self.card_to_rows(c))]
                if near:
                    return near[0]
            return None
        if row_name in cands:
            return row_name
        base = row_name.split("_EV1")[0].replace("Hero", "")
        if base in cands:
            return base
        if len(cands) == 1:
            return cands[0]
        for c in recent:
            if c in cands:
                return c
        return cands[0]

    def scaled_stat(self, row_name: str, stat: str, level: int) -> int:
        """Return ``stat`` (``"hitpoints"``, ``"shield_hitpoints"``, or ``"damage"``) scaled to ``level``."""
        info = self._entity_info.get(row_name)
        if info is None:
            return 0
        base = int(info.get(stat) or 0)
        if base == 0:
            return 0
        return scale_card_stat(base, info.get("rarity"), level)

    def unit_shield_max(self, row_name: str, level: int) -> int:
        """Return a unit's maximum shield HP at ``level`` (0 if unshielded)."""
        return self.scaled_stat(row_name, "shield_hitpoints", level)

    def unit_hitpoints(self, row_name: str, level: int) -> int:
        """Return a unit's maximum HP at ``level``."""
        return self.scaled_stat(row_name, "hitpoints", level)

    def unit_damage(self, row_name: str, level: int) -> int:
        """Return a unit's damage at ``level``."""
        return self.scaled_stat(row_name, "damage", level)


@lru_cache(maxsize=8)
def load_static_tables(tables_dir: str) -> StaticTables:
    """Load and cache :class:`StaticTables` for ``tables_dir``."""
    return StaticTables(tables_dir)


# ---------------------------------------------------------------------------
# Safe Schema-5 observation parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedHandSlot:
    slot: int
    card_id: int
    card_name: str | None
    cost: int
    pending: bool
    form: int  # 0=plain, 1=evolved, 2=hero


@dataclass(frozen=True)
class ParsedPending:
    card_id: int
    card_name: str | None
    x: int
    y: int
    ticks_left: int


@dataclass(frozen=True)
class ParsedEnemyPlay:
    card_id: int
    card_name: str | None
    cast_id: int
    cast_name: str | None
    form: int
    ticks_since_run: int
    x: int | None
    y: int | None
    kind: int
    flags: int
    card_shown: bool
    point_shown: bool
    is_mirror: bool
    evolution_diamond: bool
    point_ticks: int


@dataclass(frozen=True)
class ParsedAbility:
    slot: int
    champion_id: int
    champion_name: str | None
    unit_id: int
    state: int
    cooldown_ms: int
    charges: int
    command_ticks: int


@dataclass(frozen=True)
class ParsedEntity:
    id: int
    kind: int
    kind_name: str | None
    side: int  # 0=own, 1=enemy, 2=neutral
    row_id: int
    row_name: str | None
    x: int
    y: int
    hp: int
    max_hp: int
    effective_hp: int
    shield: int
    effective_shield: int | None
    shield_max: int | None
    state: int
    state_name: str | None
    flags: int
    alive: bool
    hidden: bool
    invisible: bool
    underground: bool
    is_underground_trail: bool
    air: bool
    building: bool
    king: bool
    clone: bool
    awake: bool
    no_move: bool
    no_attack: bool
    charged: bool
    level: int
    dx: int
    dy: int
    target_id: int
    target_x: int
    target_y: int
    deploy_ms: int
    attack_ms: int
    load_ms: int
    speed_percent: int
    hit_speed_percent: int
    buff_count: int
    buffs: tuple[tuple[int, str | None, int], ...]  # (buff_id, buff_name, remaining_ms)
    aim_x: int
    aim_y: int
    time_left_ms: int
    radius: int
    ability_ticks: int


@dataclass(frozen=True)
class ParsedObs:
    tick: int
    result: int
    seat: int
    episode_step: int
    time_ms: int
    section: int
    section_type: int
    section_left_ms: int
    full_bar_ms: int
    overtime: bool
    play_open_in_ticks: int
    elixir: float
    elixir_raw: int
    elixir_reserved: float
    enemy_elixir: float
    crowns: int
    crowns_enemy: int
    hand_refill_ms: int
    last_refusal: int
    last_refusal_name: str
    last_run_refusal: int
    last_run_refusal_name: str
    last_ability_run_refusal: int
    last_ability_run_refusal_name: str
    illegal_count: int
    entity_count: int
    entity_overflow: int
    towers: dict[str, tuple[int, int]]  # name -> (hp, max_hp)
    hand: tuple[ParsedHandSlot, ...]
    next_card_id: int
    next_card_name: str | None
    queue: tuple[tuple[int, str | None], ...]
    deck: tuple[tuple[int, str | None, int, int, int], ...]  # (id, name, slot_flag, evo_count, level)
    pending: tuple[ParsedPending, ...]
    abilities: tuple[ParsedAbility, ...]
    enemy_seen: tuple[tuple[int, str | None, int, int], ...]  # (id, name, evo_progress, evo_need)
    enemy_play_count: int
    enemy_plays: tuple[ParsedEnemyPlay, ...]
    entities: tuple[ParsedEntity, ...]


def _safe_name(names: Sequence[str] | None, idx: int) -> str | None:
    if names is None or idx < 0 or idx >= len(names):
        return None
    return names[idx]


def parse_obs(
    obs: np.ndarray,
    schema: Any,
    vocabulary: Sequence[str],
    buff_names: Sequence[str] | None = None,
    *,
    static_tables: StaticTables | None = None,
    card_level: int | None = None,
    include_dead_towers: bool = True,
) -> ParsedObs:
    """Safely parse a raw ``crforge`` Schema-5 (or legacy Schema-4) seat observation into :class:`ParsedObs`.

    Handles ``crforge``'s ``-1`` sentinel conventions automatically so adapter code never suffers
    silent negative-index bugs or treats undamaged enemies as dead:

    - ``queue[1..3] == -1`` (Schema 5 unseen cards behind ``next_card``): omitted from ``queue``
      without negative-index lookups into ``vocabulary``.
    - ``row_id == -1`` (enemy underground tunnel trail): ``row_name=None``, ``is_underground_trail=True``.
    - ``hp == -1`` (undamaged enemy without health bar shown): ``effective_hp = max_hp``.
    - ``shield == -1`` (unshown enemy shield): ``effective_shield = shield_max`` when
      ``static_tables`` is provided, else ``None``.
    - ``enemy_plays``: only populates ``card_name``/``cast_name`` when ``card_shown`` flag is set
      and ``(x, y)`` when ``point_shown`` flag is set.
    """
    H = schema.header
    E = schema.entity
    F = schema.flags
    PF = getattr(schema, "play_flags", {"card_shown": 1, "point_shown": 2, "mirror": 4, "evolution_diamond": 8})
    kind_by_code = {v: k for k, v in getattr(schema, "kinds", {}).items()}
    state_names = getattr(schema, "state_names", ())
    refusals = getattr(schema, "refusals", {})

    def h1(name: str, default: int = 0) -> int:
        idxs = H.get(name)
        return int(obs[idxs[0]]) if idxs else default

    def hv(name: str) -> tuple[int, ...]:
        idxs = H.get(name, ())
        return tuple(int(obs[i]) for i in idxs)

    tick = h1("tick")
    elixir_raw = h1("elixir")
    elixir_res_raw = h1("elixir_reserved")
    enemy_elixir_raw = h1("enemy_elixir")
    last_ref = h1("last_refusal")

    towers = {
        "own_king": (h1("own_king_hp"), h1("own_king_max_hp")),
        "own_left": (h1("own_left_hp"), h1("own_left_max_hp")),
        "own_right": (h1("own_right_hp"), h1("own_right_max_hp")),
        "enemy_king": (h1("enemy_king_hp"), h1("enemy_king_max_hp")),
        "enemy_left": (h1("enemy_left_hp"), h1("enemy_left_max_hp")),
        "enemy_right": (h1("enemy_right_hp"), h1("enemy_right_max_hp")),
    }

    h_cards = hv("hand_card")
    h_costs = hv("hand_cost")
    h_pend = hv("hand_pending")
    h_forms = hv("hand_form")
    hand = tuple(
        ParsedHandSlot(
            slot=i,
            card_id=h_cards[i],
            card_name=_safe_name(vocabulary, h_cards[i]),
            cost=h_costs[i] if i < len(h_costs) else 0,
            pending=bool(h_pend[i]) if i < len(h_pend) else False,
            form=h_forms[i] if i < len(h_forms) else 0,
        )
        for i in range(len(h_cards))
    )

    next_id = h1("next_card", -1)
    queue = tuple((cid, _safe_name(vocabulary, cid)) for cid in hv("queue") if cid >= 0)

    d_ids = hv("deck")
    d_slots = hv("deck_slot")
    d_evos = hv("deck_evolution")
    d_lvls = hv("deck_level")
    deck = tuple(
        (
            d_ids[i],
            _safe_name(vocabulary, d_ids[i]),
            d_slots[i] if i < len(d_slots) else 0,
            d_evos[i] if i < len(d_evos) else 0,
            d_lvls[i] if i < len(d_lvls) else (card_level or 11),
        )
        for i in range(len(d_ids))
    )

    p_cnt = h1("pending_count")
    p_cards = hv("pending_card")
    p_xs = hv("pending_x")
    p_ys = hv("pending_y")
    p_ticks = hv("pending_ticks")
    pending = tuple(
        ParsedPending(
            card_id=p_cards[i],
            card_name=_safe_name(vocabulary, p_cards[i]),
            x=p_xs[i],
            y=p_ys[i],
            ticks_left=p_ticks[i],
        )
        for i in range(min(p_cnt, len(p_cards)))
        if p_cards[i] >= 0
    )

    ab_ch = hv("ability_champion")
    ab_u = hv("ability_unit")
    ab_st = hv("ability_state")
    ab_cd = hv("ability_cooldown_ms")
    ab_chg = hv("ability_charges")
    ab_cmd = hv("ability_command_ticks")
    abilities = tuple(
        ParsedAbility(
            slot=i,
            champion_id=ab_ch[i],
            champion_name=_safe_name(vocabulary, ab_ch[i]),
            unit_id=ab_u[i] if i < len(ab_u) else -1,
            state=ab_st[i] if i < len(ab_st) else 0,
            cooldown_ms=ab_cd[i] if i < len(ab_cd) else 0,
            charges=ab_chg[i] if i < len(ab_chg) else -1,
            command_ticks=ab_cmd[i] if i < len(ab_cmd) else 0,
        )
        for i in range(len(ab_ch))
    )

    es_ids = hv("enemy_seen")
    es_evo = hv("enemy_seen_evolution")
    es_need = hv("enemy_seen_evolution_need")
    enemy_seen = tuple(
        (
            es_ids[i],
            _safe_name(vocabulary, es_ids[i]),
            es_evo[i] if i < len(es_evo) else -1,
            es_need[i] if i < len(es_need) else 0,
        )
        for i in range(len(es_ids))
        if es_ids[i] >= 0
    )

    ep_cnt = h1("enemy_play_count")
    ep_card = hv("enemy_play_card")
    ep_cast = hv("enemy_play_cast")
    ep_form = hv("enemy_play_form")
    ep_ticks = hv("enemy_play_ticks")
    ep_x = hv("enemy_play_x")
    ep_y = hv("enemy_play_y")
    ep_kind = hv("enemy_play_kind")
    ep_flags = hv("enemy_play_flags")
    ep_pt = hv("enemy_play_point_ticks")
    pf_card = int(PF.get("card_shown", 1))
    pf_point = int(PF.get("point_shown", 2))
    pf_mirror = int(PF.get("mirror", 4))
    pf_evo = int(PF.get("evolution_diamond", 8))
    enemy_plays_list: list[ParsedEnemyPlay] = []
    for i in range(min(ep_cnt, len(ep_card))):
        fl = ep_flags[i] if i < len(ep_flags) else 0
        c_shown = bool(fl & pf_card)
        p_shown = bool(fl & pf_point)
        cid = ep_card[i] if c_shown else -1
        cast_id = ep_cast[i] if (c_shown and i < len(ep_cast)) else -1
        enemy_plays_list.append(
            ParsedEnemyPlay(
                card_id=cid,
                card_name=_safe_name(vocabulary, cid),
                cast_id=cast_id,
                cast_name=_safe_name(vocabulary, cast_id),
                form=ep_form[i] if (c_shown and i < len(ep_form)) else -1,
                ticks_since_run=ep_ticks[i] if i < len(ep_ticks) else 0,
                x=ep_x[i] if (p_shown and i < len(ep_x)) else None,
                y=ep_y[i] if (p_shown and i < len(ep_y)) else None,
                kind=ep_kind[i] if i < len(ep_kind) else 0,
                flags=fl,
                card_shown=c_shown,
                point_shown=p_shown,
                is_mirror=bool(fl & pf_mirror),
                evolution_diamond=bool(fl & pf_evo),
                point_ticks=ep_pt[i] if i < len(ep_pt) else -1,
            )
        )

    ent_count = h1("entity_count")
    ent_overflow = h1("entity_overflow")
    f_alive = int(F.get("alive", 1))
    f_hidden = int(F.get("hidden", 2))
    f_invisible = int(F.get("invisible", 4))
    f_underground = int(F.get("underground", 8))
    f_air = int(F.get("air", 16))
    f_building = int(F.get("building", 32))
    f_king = int(F.get("king", 64))
    f_clone = int(F.get("clone", 128))
    f_awake = int(F.get("awake", 256))
    f_no_move = int(F.get("no_move", 512))
    f_no_attack = int(F.get("no_attack", 1024))
    f_charged = int(F.get("charged", 2048))

    rows_arr = obs[schema.header_ints:schema.header_ints + ent_count * schema.entity_ints].reshape(ent_count, schema.entity_ints)
    buff_slots = int(getattr(schema, "buff_slots", 3))
    entities_list: list[ParsedEntity] = []
    for r in rows_arr:
        fl = int(r[E["flags"]])
        alive = bool(fl & f_alive)
        kind = int(r[E["kind"]])
        if not include_dead_towers and kind == int(getattr(schema, "kinds", {}).get("tower", 2)) and not alive:
            continue
        row_id = int(r[E["row"]])
        row_name = _safe_name(vocabulary, row_id)
        underground = bool(fl & f_underground)
        side = int(r[E["side"]])
        hp = int(r[E["hp"]])
        max_hp = int(r[E["max_hp"]])
        eff_hp = max_hp if (hp < 0 and max_hp > 0) else max(hp, 0)
        shield = int(r[E["shield"]])
        lvl = int(r[E["level"]])
        eff_lvl = lvl if lvl > 0 else (card_level or 11)
        shield_max: int | None = None
        if static_tables is not None and row_name is not None:
            sm = static_tables.unit_shield_max(row_name, eff_lvl)
            shield_max = sm if sm > 0 else 0
        if shield >= 0:
            eff_shield: int | None = shield
        elif shield_max is not None:
            eff_shield = shield_max
        else:
            eff_shield = None

        st = int(r[E["state"]])
        st_name = state_names[st] if 0 <= st < len(state_names) else None

        buffs: list[tuple[int, str | None, int]] = []
        for k in range(buff_slots):
            bk = E.get(f"buff_{k}")
            mk = E.get(f"buff_ms_{k}")
            if bk is None or mk is None:
                continue
            bid = int(r[bk])
            if bid >= 0:
                buffs.append((bid, _safe_name(buff_names, bid), int(r[mk])))

        entities_list.append(
            ParsedEntity(
                id=int(r[E["id"]]),
                kind=kind,
                kind_name=kind_by_code.get(kind),
                side=side,
                row_id=row_id,
                row_name=row_name,
                x=int(r[E["x"]]),
                y=int(r[E["y"]]),
                hp=hp,
                max_hp=max_hp,
                effective_hp=eff_hp,
                shield=shield,
                effective_shield=eff_shield,
                shield_max=shield_max,
                state=st,
                state_name=st_name,
                flags=fl,
                alive=alive,
                hidden=bool(fl & f_hidden),
                invisible=bool(fl & f_invisible),
                underground=underground,
                is_underground_trail=(underground and row_id < 0),
                air=bool(fl & f_air),
                building=bool(fl & f_building),
                king=bool(fl & f_king),
                clone=bool(fl & f_clone),
                awake=bool(fl & f_awake),
                no_move=bool(fl & f_no_move),
                no_attack=bool(fl & f_no_attack),
                charged=bool(fl & f_charged),
                level=lvl,
                dx=int(r[E["dx"]]),
                dy=int(r[E["dy"]]),
                target_id=int(r[E["target"]]),
                target_x=int(r[E["target_x"]]),
                target_y=int(r[E["target_y"]]),
                deploy_ms=int(r[E["deploy_ms"]]),
                attack_ms=int(r[E["attack_ms"]]),
                load_ms=int(r[E["load_ms"]]),
                speed_percent=int(r[E["speed_percent"]]),
                hit_speed_percent=int(r[E["hit_speed_percent"]]),
                buff_count=int(r[E["buff_count"]]),
                buffs=tuple(buffs),
                aim_x=int(r[E["aim_x"]]),
                aim_y=int(r[E["aim_y"]]),
                time_left_ms=int(r[E["time_left_ms"]]),
                radius=int(r[E["radius"]]),
                ability_ticks=int(r[E["ability_ticks"]]),
            )
        )

    return ParsedObs(
        tick=tick,
        result=h1("result"),
        seat=h1("seat"),
        episode_step=h1("episode_step"),
        time_ms=h1("time_ms"),
        section=h1("section"),
        section_type=h1("section_type"),
        section_left_ms=h1("section_left_ms"),
        full_bar_ms=h1("full_bar_ms"),
        overtime=bool(h1("overtime")),
        play_open_in_ticks=h1("play_open_in_ticks"),
        elixir=elixir_raw / 10000.0,
        elixir_raw=elixir_raw,
        elixir_reserved=elixir_res_raw / 10000.0,
        enemy_elixir=enemy_elixir_raw / 10000.0,
        crowns=h1("crowns"),
        crowns_enemy=h1("crowns_enemy"),
        hand_refill_ms=h1("hand_refill_ms"),
        last_refusal=last_ref,
        last_refusal_name=refusals.get(last_ref, str(last_ref)),
        last_run_refusal=(last_rr := h1("last_run_refusal")),
        last_run_refusal_name=RUN_REFUSAL_NAMES.get(last_rr, f"code_{last_rr}"),
        last_ability_run_refusal=(last_arr := h1("last_ability_run_refusal")),
        last_ability_run_refusal_name=ABILITY_RUN_REFUSAL_NAMES.get(last_arr, f"code_{last_arr}"),
        illegal_count=h1("illegal"),
        entity_count=ent_count,
        entity_overflow=ent_overflow,
        towers=towers,
        hand=hand,
        next_card_id=next_id,
        next_card_name=_safe_name(vocabulary, next_id),
        queue=queue,
        deck=deck,
        pending=pending,
        abilities=abilities,
        enemy_seen=enemy_seen,
        enemy_play_count=ep_cnt,
        enemy_plays=tuple(enemy_plays_list),
        entities=tuple(entities_list),
    )
