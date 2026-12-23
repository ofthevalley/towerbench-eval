"""Plan C Entity V2 (Superbaaaaber / Kylmaro AI, MIT) observation translator for crforge Schema 4.

Translates crforge's fair-play seat observation (`obs`, `mask`) directly into the tensor dictionary
consumed by ``planc_net.model.unit_net.UnitNet`` (23 keys + ``ent_combat`` zeros + ``opp_cycle``
zeros), without rasterizing the unused 32x18 grid.

Fair-play guarantees:
- Reads only the bot's own seat observation, own action mask, static crforge game-data tables,
  and per-seat RNG (`game.rng`).
- Enemy plays are recorded only once `card_shown` is set in `enemy_play_flags`.
- Hidden enemy elixir/hand/deck are never read; opponent elixir and seen-card cycle are tracked
  solely from public play events and visible enemy Elixir Collectors (`OpponentTracker` +
  `CollectorWatch`).
- Zero network calls, zero subprocess calls, strict tensor-only checkpoint loading
  (`torch.load(..., weights_only=True)`).
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"

ADAPTER_VERSION = "0.1.0"

# Pinned release checkpoints from https://github.com/kylmaroclash/kylmaro-ai/releases/tag/models
CHECKPOINTS: dict[str, dict[str, str]] = {
    "u280": {
        "filename": "Kylmaro-PlanC-u280.pt",
        "sha256": "bae7ce0d1844835ef3d23a3d1c50fb1904f0fe83687a3a8293a01549ec49d676",
        "display_name": "Kylmaro-PlanC-u280",
        "creator": "Superbaaaaber, fine-tuned by Kylmaro",
        "license": "MIT",
    },
    "entityv2": {
        "filename": "PlanC-EntityV2-106780410.pt",
        "sha256": "a0d98905dcdb51c50def569b33c96351b5f7ce6d17078ef439e19d7ac75ac0b3",
        "display_name": "PlanC-EntityV2-106780410",
        "creator": "Superbaaaaber",
        "license": "MIT",
    },
}

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "towerbench" / "models" / "kylmaro-ai"

# Unit classes matching cr_ai.env.engine_adapter
CLS_TROOP, CLS_BUILDING, CLS_TOWER, CLS_KING, CLS_SPELL, CLS_PROJ, CLS_EFFECT = range(7)
UNIT_DTYPE = np.dtype([
    ("oid", np.int32),
    ("uid", np.int16),
    ("player", np.int8),
    ("cls", np.int8),
    ("air", np.bool_),
    ("x", np.int32),
    ("y", np.int32),
    ("vx", np.float32),
    ("vy", np.float32),
    ("hp", np.int32),
    ("maxhp", np.int32),
    ("deploy", np.float32),
    ("radius", np.float32),
    ("ab_ready", np.int8),
    ("ab_cost", np.int8),
])

PAD, UNK = 0, 1
GW, GH = 18, 32
NCELL = GW * GH
MAX_ENT = 128
N_ENT_F = 18
N_SCAL = 15
N_HAND = 5
MAX_PEND = 2
MAX_SEEN = 8
AB_EXT = 3
FORM_EXT = 2
N_STATUS = 11
N_CORE = 30
SPEED_NORM = 100.0
DEPLOY_NORM_MS = 1000.0

TOWER_NAMES = ("KingTower", "PrincessTower", "Cannoneer", "DaggerDuchess", "ChefTower")
FORMS = {None: 0, "": 0, "evo": 1, "hero": 2}
ABILITY_READY_STATES = (2, 9)  # crforge ChampionController READY, NOT_ENOUGH_ELIXIR

# cr_ai/configs/default.yaml env defaults used during Plan C training
ENV_DEFAULTS: dict[str, Any] = {
    "frame_skip": 5,
    "max_ticks": 6000,
    "min_deploy_tick": 90,
    "deploy_delay_ticks": 20,
    "grid_w": 18,
    "grid_h": 32,
    "max_abilities": 2,
    "regulation_ticks": 3600,
    "double_elixir_tick": 2400,
    "triple_elixir_tick": 4800,
    "elixir_per_tick": [0.0178, 0.0357, 0.0537],
    "start_elixir": 6.0,
    "elixir_max": 10.0,
}

PLANC_KEYS = (
    "scal",
    "hand_id",
    "hand_form",
    "hand_num",
    "deck_id",
    "deck_form",
    "opp_id",
    "opp_form",
    "opp_num",
    "ab_id",
    "ab_num",
    "pend_id",
    "pend_num",
    "last_id",
    "last_num",
    "card_mask",
    "tstate",
    "ent_id",
    "ent_num",
    "ab_ext",
    "hand_ext",
    "opp_ext",
    "ent_ext",
)


class Cfg(dict):
    """Attribute-accessible config dict matching cr_ai.config.Cfg."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def __deepcopy__(self, memo: dict) -> Cfg:
        return wrap_cfg(copy.deepcopy(unwrap_cfg(self), memo))


def wrap_cfg(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Cfg({k: wrap_cfg(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [wrap_cfg(v) for v in obj]
    return obj


def unwrap_cfg(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: unwrap_cfg(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unwrap_cfg(v) for v in obj]
    return obj


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Static crforge table loader & vocabularies
# ---------------------------------------------------------------------------


def _rows(tdir: Path, name: str) -> dict[str, Any]:
    p = tdir / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8"))["rows"] if p.exists() else {}


def _resolved(rows_by_table: dict[str, dict[str, Any]], kind: str, name: str, depth: int = 0) -> dict[str, Any]:
    r = rows_by_table[kind].get(name)
    if r is None or depth > 8:
        return {}
    cols = {k: v for k, v in r["columns"].items() if v is not None and v != ""}
    base = cols.get("Base")
    if isinstance(base, str) and "." in base:
        bk, bn = base.split(".", 1)
        tab = {
            "CHARACTER": "characters",
            "BUILDING": "buildings",
            "PROJECTILE": "projectiles",
            "AREA_EFFECT_OBJECT": "area_effect_objects",
            "BUFF": "character_buffs",
        }.get(bk)
        if tab:
            out = dict(_resolved(rows_by_table, tab, bn, depth + 1))
            out.update(cols)
            return out
    return cols


def _num(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0


def load_game_tables(tables_dir: str | Path) -> dict[str, Any]:
    """Build Plan C static lookups from crforge's game-data JSON tables."""
    tdir = Path(tables_dir)
    rbt = {
        k: _rows(tdir, k)
        for k in (
            "characters",
            "buildings",
            "projectiles",
            "area_effect_objects",
            "character_buffs",
            "spells_other",
            "spells_evolved",
            "spells_characters",
            "spells_buildings",
            "spells_hero_form",
            "character_abilities",
        )
    }

    units: dict[str, dict[str, Any]] = {}
    for tab, typ in (
        ("characters", "character"),
        ("buildings", "building"),
        ("projectiles", "projectile"),
        ("area_effect_objects", "area_effect"),
    ):
        for n in rbt[tab]:
            d = _resolved(rbt, tab, n)
            fh = _num(d.get("FlyingHeight", 0))
            units.setdefault(
                n,
                {
                    "type": typ,
                    "air": bool(fh > 0),
                    "building": (typ == "building") or bool(d.get("IsBuilding")),
                    "radius": _num(d.get("Radius", 0)),
                    "deploy_ms": int(_num(d.get("DeployTime", 0))),
                    "lifetime_ms": int(_num(d.get("LifeTime", d.get("LifeDuration", 0)))),
                    "hp": int(_num(d.get("Hitpoints", 0))),
                },
            )
    for n in TOWER_NAMES:
        units.setdefault(
            n,
            {
                "type": "building",
                "air": False,
                "building": True,
                "radius": 0.0,
                "deploy_ms": 0,
                "lifetime_ms": 0,
                "hp": 0,
            },
        )
        units[n]["tower"] = True

    spell_obj: dict[str, str] = {}
    for tab in ("spells_other", "spells_evolved"):
        for n, r in rbt[tab].items():
            for col in ("Projectile", "AreaEffectObject", "CustomFirstProjectile"):
                v = r["columns"].get(col)
                if v:
                    spell_obj.setdefault(v, n)

    fx = {n for n, d in units.items() if d["type"] == "area_effect"}
    for tab in ("spells_other", "spells_evolved"):
        for n, r in rbt[tab].items():
            sc = r["columns"].get("SummonCharacter")
            if sc and units.get(sc, {}).get("type") == "building" and not units[sc].get("hp"):
                fx.add(sc)

    evo_cycles: dict[str, int] = {}
    for n, r in rbt["spells_evolved"].items():
        v = r["columns"].get("DarkElixirCost")
        if n.endswith("_EV1") and isinstance(v, int):
            evo_cycles[n[:-4]] = int(v)

    buffs = {n: _resolved(rbt, "character_buffs", n) for n in rbt["character_buffs"]}

    cards: dict[str, dict[str, Any]] = {}
    for tab, kind in (("spells_characters", "troop"), ("spells_buildings", "building"), ("spells_other", "spell")):
        for n, r in rbt[tab].items():
            c = r["columns"].get("ManaCost")
            cards[n] = {"cost": int(c) if isinstance(c, (int, float)) else 0, "kind": kind}

    ab_cost: dict[str, int] = {}
    for n in rbt["characters"]:
        d = _resolved(rbt, "characters", n)
        a = d.get("Ability")
        if a and a in rbt["character_abilities"]:
            c = _resolved(rbt, "character_abilities", a).get("ManaCost", 0)
            ab_cost[n] = int(c) if isinstance(c, (int, float)) else 0

    coll = _resolved(rbt, "buildings", "ElixirCollector").get("ManaGenerateTimeMs", 13000)

    # Alias table rows unknown to unit_vocab (e.g. BarrelGoblin -> Goblin) via their in-game Name
    unit_vocab: dict[str, int] = json.loads((ASSETS / "unit_vocab.json").read_text(encoding="utf-8"))
    card_vocab: dict[str, int] = json.loads((ASSETS / "card_vocab.json").read_text(encoding="utf-8"))
    aliases: dict[str, str] = {}
    for tab in ("characters", "buildings", "projectiles", "area_effect_objects"):
        rows = rbt[tab]
        for k, r in rows.items():
            if k in unit_vocab or k.split("_")[0] in unit_vocab:
                continue
            nm = (r.get("columns") or {}).get("Name")
            if isinstance(nm, str) and nm in unit_vocab and nm in rows:
                aliases[k] = nm

    return {
        "units": units,
        "spell_obj": spell_obj,
        "fx": fx,
        "evo_cycles": evo_cycles,
        "buffs": buffs,
        "cards": cards,
        "ability_cost": ab_cost,
        "collector_ms": int(coll),
        "unit_vocab": unit_vocab,
        "card_vocab": card_vocab,
        "aliases": aliases,
    }


def load_planc_model(
    checkpoint_path: str | Path,
    *,
    device: str = "cpu",
    threads: int = 1,
    expected_sha256: str | None = None,
) -> tuple[Any, Cfg, str, int]:
    """Load a Plan C Entity V2 checkpoint strictly via weights_only=True."""
    import sys
    import torch

    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from planc_net.model.unit_net import UnitNet

    torch.set_num_threads(max(1, int(threads)))
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Plan C checkpoint not found: {path}")
    sha = sha256_file(path)
    if expected_sha256 and sha.lower() != expected_sha256.lower():
        raise ValueError(f"Plan C checkpoint sha256 mismatch for {path.name}: got {sha}, expected {expected_sha256}")

    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model"), dict) or not isinstance(ckpt.get("cfg"), dict):
        raise ValueError(f"{path.name}: not a valid Plan C checkpoint")

    cfg_raw = copy.deepcopy(ckpt["cfg"])
    env = dict(ENV_DEFAULTS)
    env.update(cfg_raw.get("env") or {})
    cfg_raw["env"] = env
    cfg = wrap_cfg(cfg_raw)

    net = UnitNet(cfg, ckpt["model"]).eval()
    net.load_state_dict(ckpt["model"], strict=True)
    if int(net.card_emb.weight.shape[0]) != 148 or int(net.ent_uid.weight.shape[0]) != 569:
        raise ValueError("Unexpected Plan C vocab dimensions: expected 148 cards / 569 units")
    net.to(device)
    for p in net.parameters():
        p.requires_grad_(False)
    return net, cfg, sha, int(ckpt.get("step", 0))


# ---------------------------------------------------------------------------
# Feature encoders (matching cr_ai.env.features / rasterize / opponent_tracker)
# ---------------------------------------------------------------------------


def _mult_effect(v: Any) -> float:
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return 0.0
    return v / 100.0 - 1.0 if v >= 100 else v / 100.0


def _form_id(f: str | None) -> int:
    return FORMS.get(f, 0)


def _phase(tick: int, ec: Cfg) -> int:
    return 0 if tick < ec.double_elixir_tick else (1 if tick < ec.triple_elixir_tick else 2)


def _time_left(tick: int, ec: Cfg) -> float:
    if tick < ec.regulation_ticks:
        return (ec.regulation_ticks - tick) / ec.regulation_ticks
    ot = ec.max_ticks - ec.regulation_ticks
    return max(0.0, (ec.max_ticks - tick) / max(1, ot))


def _king_active(tw: np.ndarray) -> float:
    return 1.0 if (tw[0] < 0.999 or tw[1] <= 0 or tw[2] <= 0) else 0.0


def _cell_xy(cell: int | None) -> tuple[float, float]:
    if cell is None or cell < 0:
        return 0.0, 0.0
    return (cell % GW + 0.5) / GW, (cell // GW + 0.5) / GH


def _ability_card(unit_name: str, deck: list[str | None]) -> str | None:
    best = None
    for c in deck:
        if not c:
            continue
        if unit_name == c or unit_name.startswith(c):
            if best is None or len(c) > len(best):
                best = c
    return best


def _towers_hp_ratio(u: np.ndarray) -> np.ndarray:
    """Return shape (2, 3) [player, (king, left_princess, right_princess)] HP ratio."""
    out = np.zeros((2, 3), np.float32)
    tw = u[(u["cls"] == CLS_TOWER) | (u["cls"] == CLS_KING)]
    for r in tw:
        if r["hp"] <= 0:
            continue
        p = int(r["player"])
        slot = 0 if int(r["cls"]) == CLS_KING else (1 if int(r["x"]) < 9000 else 2)
        out[p, slot] = float(r["hp"]) / max(float(r["maxhp"]), 1.0)
    return out


def _tower_state(u: np.ndarray, p: int) -> int:
    t = u[(u["cls"] == CLS_TOWER) & (u["hp"] > 0)]
    left = t["x"] < 9000
    own = t["player"] == p
    el, er = (~own & left).any(), (~own & ~left).any()
    ol, orr = (own & left).any(), (own & ~left).any()
    return int(not el) + 2 * int(not er) + 4 * int(not ol) + 8 * int(not orr)


def _to_view(units: np.ndarray, p: int) -> np.ndarray:
    u = units.copy()
    if p == 1:
        u["y"] = 32000 - u["y"]
        u["vy"] = -u["vy"]
    u["player"] = (u["player"] != p).astype(np.int8)
    return u


def _entity_rows(units: np.ndarray, n: int = MAX_ENT) -> np.ndarray:
    idx = np.flatnonzero(units["cls"] < CLS_EFFECT)
    if len(idx) > n:
        u = units[idx]
        tower = (u["cls"] == CLS_TOWER) | (u["cls"] == CLS_KING)
        idx = idx[np.lexsort((-u["hp"], ~tower))[:n]]
    return idx


def _encode_entities(units: np.ndarray, p: int, n: int = MAX_ENT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows_idx = _entity_rows(units, n)
    u = units[rows_idx]
    k = len(u)
    eid = np.zeros((n, 1), np.int16)
    num = np.zeros((n, N_ENT_F), np.float32)
    if k:
        v = _to_view(u, p)
        eid[:k, 0] = v["uid"]
        num[:k, 0] = 1.0
        num[:k, 1] = v["x"] / 18000.0
        num[:k, 2] = v["y"] / 32000.0
        num[:k, 3] = v["vx"] / SPEED_NORM
        num[:k, 4] = v["vy"] / SPEED_NORM
        num[:k, 5] = np.where(v["maxhp"] > 0, v["hp"] / np.maximum(v["maxhp"], 1), 0.0)
        num[:k, 6] = np.log1p(np.maximum(v["hp"], 0)) / 10.0
        num[:k, 7] = np.minimum(v["deploy"] / DEPLOY_NORM_MS, 1.0)
        num[:k, 8] = v["radius"] / 5000.0
        num[:k, 9] = v["air"]
        num[:k, 10] = v["player"]
        num[np.arange(k), 11 + v["cls"].astype(np.int64)] = 1.0
        num[:k, 17] = v["ab_ready"]
    return eid, num.astype(np.float16), rows_idx


class OpponentTracker:
    """Public opponent play/cycle/elixir tracker matching cr_ai.env.opponent_tracker."""

    def __init__(self, env_cfg: Cfg) -> None:
        self.cfg = env_cfg
        self.reset()

    def reset(self) -> None:
        self.seen: list[tuple[str, str | None]] = []
        self.last_tick: dict[str, int] = {}
        self.history: list[str] = []
        self.counts: dict[str, int] = {}
        self.elixir = float(self.cfg.start_elixir)
        self.tick = 0

    def rate(self, tick: int) -> float:
        c = self.cfg
        r = c.elixir_per_tick
        return r[0] if tick < c.double_elixir_tick else (r[1] if tick < c.triple_elixir_tick else r[2])

    def advance(self, tick: int) -> None:
        c = self.cfg
        while self.tick < tick:
            nxt = tick
            for b in (c.double_elixir_tick, c.triple_elixir_tick):
                if self.tick < b < nxt:
                    nxt = b
            self.elixir = min(float(c.elixir_max), self.elixir + self.rate(self.tick) * (nxt - self.tick))
            self.tick = nxt

    def on_play(self, card: str, form: str | None, tick: int, cost: int) -> None:
        self.advance(tick)
        self.elixir = max(0.0, self.elixir - cost)
        if card not in [c for c, _ in self.seen] and len(self.seen) < MAX_SEEN:
            self.seen.append((card, form))
        self.last_tick[card] = tick
        self.history.append(card)
        self.counts[card] = self.counts.get(card, 0) + 1

    def on_ability(self, tick: int, cost: int) -> None:
        self.advance(tick)
        self.elixir = max(0.0, self.elixir - cost)

    def on_collector(self, tick: int, n: int) -> None:
        self.advance(tick)
        self.elixir = min(float(self.cfg.elixir_max), self.elixir + n)

    def features(self, tick: int, card_id_fn, since_norm_s: float = 30.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ids = np.zeros(MAX_SEEN, np.int16)
        forms = np.zeros(MAX_SEEN, np.int8)
        num = np.zeros((MAX_SEEN, 3), np.float32)
        r4 = set(self.history[-4:])
        for i, (c, f) in enumerate(self.seen):
            ids[i] = card_id_fn(c)
            forms[i] = _form_id(f)
            num[i, 0] = 1.0
            num[i, 1] = 1.0 if c in r4 else 0.0
            num[i, 2] = min(1.0, (tick - self.last_tick[c]) / 20.0 / since_norm_s)
        return ids, forms, num

    def ext_features(self, charge_fn) -> np.ndarray:
        out = np.zeros((MAX_SEEN, 2), np.float32)
        for i, (c, f) in enumerate(self.seen):
            out[i] = charge_fn(c, f, self.counts.get(c, 0))
        return out

    def elixir_estimate(self, tick: int) -> float:
        self.advance(tick)
        return self.elixir


class CollectorWatch:
    """Public enemy Elixir Collector production estimator matching cr_ai."""

    def __init__(self, interval_ms: int) -> None:
        self.interval = max(1, int(interval_ms))
        self.prev: dict[int, int] | None = None

    def update(self, ages: dict[int, int]) -> int:
        cur = {k: int(a) // self.interval for k, a in ages.items()}
        gain = 0
        if self.prev is not None:
            gain = sum(max(0, n - self.prev.get(k, 0)) for k, n in cur.items())
            gain += sum(1 for k in self.prev if k not in cur)
        self.prev = cur
        return gain


# ---------------------------------------------------------------------------
# crforge Schema-4 layout & shared Static container
# ---------------------------------------------------------------------------


class Layout:
    """Indices of a crforge Schema-4 seat observation from vector metadata."""

    def __init__(self, schema: dict[str, Any], vocabulary: list[str]) -> None:
        self.header_ints = int(schema["header_ints"])
        self.entity_ints = int(schema["entity_ints"])
        self.first_ability = int(schema["first_ability"])
        self.h: dict[str, tuple[int, ...]] = {}
        for i, f in enumerate(schema["header_fields"]):
            if f != "reserved":
                self.h[f] = (*self.h.get(f, ()), i)
        self.e = {f: i for i, f in enumerate(schema["entity_fields"]) if f != "reserved"}
        self.flag = {f: 1 << b for b, f in enumerate(schema["flag_names"])}
        self.play_flag = {f: 1 << b for b, f in enumerate(schema["play_flag_names"])}
        self.vocab = list(vocabulary)

    def one(self, header: np.ndarray, name: str) -> int:
        return int(header[self.h[name][0]])

    def many(self, header: np.ndarray, name: str) -> list[int]:
        return [int(header[i]) for i in self.h[name]]

    def name(self, vid: int) -> str | None:
        return self.vocab[vid] if 0 <= vid < len(self.vocab) else None

    @staticmethod
    def from_vector(v: Any) -> Layout:
        return Layout(v.metadata["schema"], list(v.vocabulary))


def split_obs(obs: np.ndarray, layout: Layout) -> tuple[np.ndarray, np.ndarray]:
    h = obs[: layout.header_ints]
    n = int(h[layout.h["entity_count"][0]])
    ents = obs[layout.header_ints :].reshape(-1, layout.entity_ints)[:n]
    return h, ents


class Static:
    """Shared state across games: network, config, crforge layout, and static tables."""

    def __init__(
        self,
        layout: Layout,
        buff_names: list[str],
        tables_dir: str | Path,
        *,
        net: Any,
        cfg: Cfg,
        device: str = "cpu",
        rule: str = "live",
    ) -> None:
        self.L = layout
        self.buff_names = list(buff_names)
        self.net = net
        self.cfg = cfg
        self.device = device
        self.rule = rule

        gt = load_game_tables(tables_dir)
        self.unit_table: dict[str, dict[str, Any]] = gt["units"]
        self.spell_obj: set[str] = set(gt["spell_obj"])
        self.fx: set[str] = set(gt["fx"])
        self.evo_cycles_map: dict[str, int] = gt["evo_cycles"]
        self.buff_table: dict[str, dict[str, Any]] = gt["buffs"]
        self.card_info: dict[str, dict[str, Any]] = gt["cards"]
        self.ability_cost: dict[str, int] = gt["ability_cost"]
        self.collector_ms: int = gt["collector_ms"]
        self.uvoc: dict[str, int] = gt["unit_vocab"]
        self.cvoc: dict[str, int] = gt["card_vocab"]
        self.aliases: dict[str, str] = gt["aliases"]

        self.show_effects = bool(cfg.obs.get("show_effects", True))
        self.king_shots = bool(cfg.obs.get("king_shots", True))
        self.king_proj = self.unit_id("KingProjectile")
        self.collector_uid = self.unit_id("ElixirCollector")
        self.king_tower_uid = self.unit_id("KingTower")
        self.princess_tower_uid = self.unit_id("PrincessTower")

        # Map each crforge vocabulary row -> Plan C unit_id (with prefix & alias fallback)
        self.uid_of_row = np.array([self.resolve_unit_id(n) for n in layout.vocab], np.int16)
        self._status_cache: dict[tuple[str, ...], np.ndarray] = {}

    def card_id(self, name: str | None) -> int:
        if not name:
            return PAD
        return int(self.cvoc.get(name, UNK))

    def card_cost(self, name: str | None) -> int:
        if not name:
            return 0
        return int(self.card_info.get(name, {}).get("cost", 0))

    def unit_id(self, name: str | None) -> int:
        if not name:
            return UNK
        return int(self.uvoc.get(name, UNK))

    def resolve_unit_id(self, name: str | None) -> int:
        if not name:
            return UNK
        uid = self.uvoc.get(name)
        if uid is not None:
            return int(uid)
        base = name.split("_")[0]
        uid = self.uvoc.get(base)
        if uid is not None:
            return int(uid)
        alias = self.aliases.get(name)
        if alias is not None:
            return int(self.uvoc.get(alias, UNK))
        return UNK

    def form_charge(self, card: str, form: str | None, n_played: int) -> tuple[float, float]:
        if form == "hero":
            return 1.0, 1.0
        if form != "evo":
            return 0.0, 0.0
        c = self.evo_cycles_map.get(card) or 2
        k = n_played % (c + 1)
        return (1.0 if k == c else 0.0), k / c

    def status_features(self, names: tuple[str, ...]) -> np.ndarray:
        v = self._status_cache.get(names)
        if v is not None:
            return v
        out = np.zeros(N_STATUS, np.float32)
        if names:
            out[0] = 1.0
            out[10] = min(1.0, len(names) / 4.0)
        for n in names:
            d = self.buff_table.get(n)
            if d is None:
                continue
            out[1] += _mult_effect(d.get("SpeedMultiplier", 0))
            out[2] += _mult_effect(d.get("HitSpeedMultiplier", 0))
            out[3] += _mult_effect(d.get("SpawnSpeedMultiplier", 0))
            dps = d.get("DamagePerSecond", 0)
            out[4] = max(out[4], 1.0 if isinstance(dps, (int, float)) and dps > 0 else 0.0)
            hps = d.get("HealPerSecond", 0)
            out[5] = max(out[5], 1.0 if (isinstance(hps, (int, float)) and hps > 0) or isinstance(hps, str) else 0.0)
            out[6] = max(out[6], 1.0 if d.get("Invisible") is True else 0.0)
            dr = d.get("DamageReduction", 0)
            out[7] = max(
                out[7],
                1.0 if (isinstance(dr, (int, float)) and dr > 0) or "UNKILLABLE" in str(d.get("GameTagsToSet", "")) else 0.0,
            )
            ap = d.get("AttractPercentage", 0)
            out[8] = max(out[8], 1.0 if isinstance(ap, (int, float)) and ap > 0 else 0.0)
            out[9] += _mult_effect(d.get("DamageMultiplier", 0))
        for i in (1, 2, 3, 9):
            out[i] = min(1.0, max(-1.0, out[i]))
        self._status_cache[names] = out
        return out


# ---------------------------------------------------------------------------
# Per-game seat adapter
# ---------------------------------------------------------------------------


class SeatAdapter:
    """One seat of one crforge battle running Plan C Entity V2."""

    def __init__(self, static: Static) -> None:
        self.S = static
        self.trk = OpponentTracker(static.cfg.env)
        self.colw = CollectorWatch(static.collector_ms)
        self.seen_plays: set[int] = set()
        self.enemy_ability_runs: dict[int, int] = {}
        self.enemy_first_seen: dict[int, int] = {}
        self.plays: dict[str, int] = {}
        self.ab_uses: dict[int, list[int]] = {}
        self.last: tuple[str | None, int] = (None, -1)
        self.last_given: tuple[str, str | None, int, int | None] | None = None
        self.king_fired = [False, False]
        self.state: tuple[Any, Any] | None = None
        self.p: int | None = None
        self.last_tick = -1
        self.rng: np.random.Generator | None = None
        self.stats: dict[str, int] = {
            "decisions": 0,
            "plays": 0,
            "abilities": 0,
            "given_plays": 0,
            "given_abilities": 0,
            "refused": 0,
            "ab_slot_closed": 0,
            "unknown_units": 0,
        }
        self.model_ms: list[float] = []

    def world_xy(self, x: int, y: int) -> tuple[int, int]:
        if self.p == 0:
            return (18000 - x, y)
        return (x, 32000 - y)

    def view_cell(self, x: int, y: int) -> int:
        xw, yw = self.world_xy(x, y)
        vy = yw if self.p == 0 else 32000 - yw
        return int(min(GH - 1, max(0, vy // 1000)) * GW + min(GW - 1, max(0, xw // 1000)))

    def seat_tile_of_cell(self, cell: int) -> int:
        cy, cx = divmod(int(cell), GW)
        return cy * GW + (GW - 1 - cx if self.p == 0 else cx)

    def units(self, header: np.ndarray, ents: np.ndarray):
        S, L = self.S, self.S.L
        E, F = L.e, L.flag
        p = int(self.p)
        dt = max(1, L.one(header, "decision_ticks"))
        champ_units = dict(zip(L.many(header, "ability_unit"), L.many(header, "ability_state")))

        keep = []
        for i, r in enumerate(ents):
            kind, side = int(r[E["kind"]]), int(r[E["side"]])
            if kind not in (1, 2, 3, 4) or side not in (0, 1):
                continue
            if kind in (1, 2) and not (int(r[E["flags"]]) & F["alive"]):
                continue
            keep.append(i)

        u = np.zeros(len(keep), UNIT_DTYPE)
        statuses: dict[int, tuple[str, ...]] = {}
        for j, i in enumerate(keep):
            r = ents[i]
            kind, side, row, fl = int(r[E["kind"]]), int(r[E["side"]]), int(r[E["row"]]), int(r[E["flags"]])
            nm = L.name(row) if row >= 0 else None
            info = S.unit_table.get(nm, {}) if nm else {}
            oid = int(r[E["id"]])
            u["oid"][j] = oid

            if kind == 2:
                king = bool(fl & F["king"])
                uid = S.uid_of_row[row] if row >= 0 else UNK
                if uid == UNK:
                    uid = S.king_tower_uid if king else S.princess_tower_uid
                u["uid"][j] = uid
            else:
                uid = S.uid_of_row[row] if row >= 0 else UNK
                u["uid"][j] = uid
                if uid == UNK:
                    self.stats["unknown_units"] += 1

            u["player"][j] = p if side == 0 else 1 - p
            xw, yw = self.world_xy(int(r[E["x"]]), int(r[E["y"]]))
            u["x"][j], u["y"][j] = xw, yw

            dx, dy = int(r[E["dx"]]), int(r[E["dy"]])
            if p == 0:
                dx = -dx
            else:
                dy = -dy
            u["vx"][j], u["vy"][j] = dx / float(dt), dy / float(dt)

            hp, mhp = int(r[E["hp"]]), int(r[E["max_hp"]])
            if mhp > 0 and hp < 0:
                hp = mhp
            if mhp < 0:
                hp, mhp = 0, 0
            u["hp"][j], u["maxhp"][j] = max(hp, 0), max(mhp, 0)
            u["air"][j] = info["air"] if info else bool(fl & F["air"])
            if kind == 4:
                u["radius"][j] = float(r[E["radius"]]) if r[E["radius"]] > 0 else info.get("radius", 0.0)
            else:
                u["radius"][j] = info.get("radius", 0.0) if info else 0.0
            if kind == 1:
                u["deploy"][j] = max(0, int(r[E["deploy_ms"]]))

            spellish = nm is not None and (nm in S.spell_obj or (S.show_effects and nm in S.fx))
            if kind == 2:
                cls = CLS_KING if (fl & F["king"]) else CLS_TOWER
            elif kind == 1:
                if nm is not None and mhp == 0:
                    cls = CLS_SPELL if spellish else CLS_EFFECT
                else:
                    bld = info.get("building", False) if info else bool(fl & F["building"])
                    cls = CLS_BUILDING if bld else CLS_TROOP
            elif kind == 3:
                cls = CLS_SPELL if spellish else CLS_PROJ
            else:
                cls = CLS_SPELL if spellish else CLS_EFFECT
            u["cls"][j] = cls

            if side == 0 and oid in champ_units and cls in (CLS_TROOP, CLS_BUILDING):
                u["ab_ready"][j] = 1 if champ_units[oid] in ABILITY_READY_STATES else 0

            if cls <= CLS_KING:
                names = []
                for b in range(3):
                    bid = int(r[E[f"buff_{b}"]])
                    if 0 <= bid < len(S.buff_names) and S.buff_names[bid] in S.buff_table:
                        names.append(S.buff_names[bid])
                if names:
                    statuses[oid] = tuple(names)

        return u, statuses, [ents[i] for i in keep]

    def observe(self, header: np.ndarray, ents: np.ndarray, u: np.ndarray) -> None:
        S, L = self.S, self.S.L
        tick = L.one(header, "tick")
        if tick < self.last_tick:
            raise RuntimeError("a new episode started on a previously used SeatAdapter")

        if self.last_given is not None:
            kind, card, cell, k_unit = self.last_given
            if L.one(header, "last_refusal") == 0:
                if kind == "play" and card is not None:
                    self.plays[card] = self.plays.get(card, 0) + 1
                    self.last = (card, cell)
                    self.stats["given_plays"] += 1
                elif kind == "ability" and k_unit is not None:
                    a = self.ab_uses.setdefault(k_unit, [0, -1])
                    a[0] += 1
                    a[1] = self.last_tick
                    self.stats["given_abilities"] += 1
            else:
                self.stats["refused"] += 1
            self.last_given = None

        # Public enemy play events (only when card_shown is set)
        events = []
        count = L.one(header, "enemy_play_count")
        cards = L.many(header, "enemy_play_card")
        forms = L.many(header, "enemy_play_form")
        ticks = L.many(header, "enemy_play_ticks")
        flags = L.many(header, "enemy_play_flags")
        for k in range(min(len(cards), count)):
            num = count - k
            if num in self.seen_plays or not (flags[k] & L.play_flag["card_shown"]) or cards[k] < 0:
                continue
            self.seen_plays.add(num)
            nm = L.name(cards[k])
            if not nm:
                continue
            form = (
                "hero"
                if forms[k] == 2
                else ("evo" if forms[k] == 1 or (flags[k] & L.play_flag["evolution_diamond"]) else None)
            )
            events.append((tick - ticks[k], 0, nm, form))

        E = L.e
        for r in ents:
            if r[E["side"]] != 1 or r[E["kind"]] != 1 or r[E["ability_ticks"]] < 0:
                continue
            ran = tick - int(r[E["ability_ticks"]])
            eid = int(r[E["id"]])
            if self.enemy_ability_runs.get(eid) != ran:
                self.enemy_ability_runs[eid] = ran
                events.append((ran, 1, L.name(int(r[E["row"]])), None))

        for t, kind, nm, form in sorted(events, key=lambda e: (e[0], e[1])):
            if kind == 0:
                self.trk.on_play(nm, form, t, S.card_cost(nm))
            else:
                self.trk.on_ability(t, S.ability_cost.get(nm or "", 0))

        enemy = 1 - int(self.p)
        ages: dict[int, int] = {}
        for j in np.flatnonzero((u["uid"] == S.collector_uid) & (u["player"] == enemy)):
            oid = int(u["oid"][j])
            first = self.enemy_first_seen.setdefault(oid, tick)
            ages[oid] = (tick - first) * 50
        g = self.colw.update(ages)
        if g:
            self.trk.on_collector(tick, g)

        if S.king_shots:
            kp = u["player"][u["uid"] == S.king_proj]
            for q in (0, 1):
                if (kp == q).any():
                    self.king_fired[q] = True

        self.last_tick = tick

    def build(self, header: np.ndarray, ents: np.ndarray, mask: np.ndarray):
        S, L = self.S, self.S.L
        cfg = S.cfg
        ec, oc = cfg.env, cfg.obs
        K = int(ec.max_abilities)
        p = int(self.p)
        tick = L.one(header, "tick")

        u, statuses, kept = self.units(header, ents)
        self.observe(header, ents, u)

        deck = [L.name(c) for c in L.many(header, "deck")]
        forms: dict[str, str] = {}
        for c, f in zip(deck, L.many(header, "deck_slot")):
            if not c:
                continue
            if f & 2:
                forms[c] = "hero"
            elif f & 1:
                forms[c] = "evo"

        hand = [L.name(c) if c >= 0 else None for c in L.many(header, "hand_card")]
        nc = L.one(header, "next_card")
        nxt = L.name(nc) if nc >= 0 else None
        elixir = L.one(header, "elixir") / 10000.0

        fa = L.first_ability
        open_slot = mask[1:fa].reshape(4, NCELL).any(1)
        cm = np.zeros(5 + K, bool)
        cm[0] = True
        for s in range(4):
            if hand[s] and hand[s] != "Mirror" and open_slot[s]:
                cm[1 + s] = True

        # Active own champion/hero abilities
        E = L.e
        ab_units = L.many(header, "ability_unit")
        ab_states = L.many(header, "ability_state")
        ab_champs = L.many(header, "ability_champion")
        order = {int(r[E["id"]]): i for i, r in enumerate(kept)}
        abil = []
        for k in range(len(ab_units)):
            uid = ab_units[k]
            if uid < 0 or uid not in order:
                continue
            j = order[uid]
            if int(u["cls"][j]) not in (CLS_TROOP, CLS_BUILDING) or int(u["player"][j]) != p:
                continue
            nm = L.name(int(kept[j][E["row"]])) or (L.name(ab_champs[k]) if k < len(ab_champs) and ab_champs[k] >= 0 else "")
            card = _ability_card(nm, deck) if nm else None
            if card is None and k < len(ab_champs) and ab_champs[k] >= 0:
                cnm = L.name(ab_champs[k])
                if cnm:
                    card = _ability_card(cnm, deck) or cnm
            cost = S.ability_cost.get(nm, 0)
            abil.append((j, k, uid, nm, card, ab_states[k] in ABILITY_READY_STATES, cost))
        abil.sort(key=lambda a: a[0])
        abil = abil[:K]
        for i, a in enumerate(abil):
            cm[5 + i] = bool(mask[fa + a[1]])

        tw = _towers_hp_ratio(u)
        st = _tower_state(u, p)

        # Scalars [15]
        scal = np.zeros(N_SCAL, np.float32)
        scal[0] = elixir / float(ec.elixir_max)
        scal[1 + _phase(tick, ec)] = 1.0
        scal[4] = 1.0 if tick >= ec.regulation_ticks else 0.0
        scal[5] = _time_left(tick, ec)
        scal[6:9] = tw[p]
        scal[9:12] = tw[1 - p]
        scal[12] = _king_active(tw[p])
        scal[13] = _king_active(tw[1 - p])
        if S.king_shots:
            scal[12] = max(scal[12], float(bool(self.king_fired[p])))
            scal[13] = max(scal[13], float(bool(self.king_fired[1 - p])))
        scal[14] = self.trk.elixir_estimate(tick) / float(ec.elixir_max)

        # Hand features [5]
        hand_id = np.zeros(N_HAND, np.int16)
        hand_form = np.zeros(N_HAND, np.int8)
        hand_num = np.zeros((N_HAND, 3), np.float32)
        hand_ext = np.zeros((N_HAND, FORM_EXT), np.float32)
        rate = ec.elixir_per_tick[_phase(tick, ec)] * 20.0
        wait_norm = float(oc.wait_norm_s)
        for i, c in enumerate(list(hand[:4]) + [nxt]):
            if not c:
                continue
            hand_id[i] = S.card_id(c)
            hand_form[i] = _form_id(forms.get(c))
            cost = S.card_cost(c)
            hand_num[i, 0] = cost / 10.0
            hand_num[i, 1] = 1.0 if (i < 4 and cm[1 + i]) else 0.0
            need = max(0.0, cost - elixir)
            hand_num[i, 2] = min(1.0, need / max(rate, 1e-6) / wait_norm)
            hand_ext[i] = S.form_charge(c, forms.get(c), self.plays.get(c, 0))

        # Deck features [8]
        deck_id = np.array([S.card_id(c) for c in deck], np.int16)
        deck_form = np.array([_form_id(forms.get(c)) for c in deck], np.int8)

        # Opponent features [8]
        opp_id, opp_form, opp_num = self.trk.features(tick, S.card_id, float(oc.since_norm_s))
        opp_ext = self.trk.ext_features(S.form_charge)

        # Abilities [K]
        ab_id = np.zeros(K, np.int16)
        ab_num = np.zeros((K, 2), np.float32)
        ab_ext = np.zeros((K, AB_EXT), np.float32)
        for i, (_j, _k, uid, _nm, card, ready, cost) in enumerate(abil):
            ab_id[i] = S.card_id(card) if card else UNK
            ab_num[i] = (1.0 if cm[5 + i] else 0.0, cost / 10.0)
            uses, last_t = self.ab_uses.get(uid, (0, -1))
            since = 1.0 if last_t < 0 else min(1.0, (tick - last_t) / 20.0 / 20.0)
            ab_ext[i] = (1.0 if ready else 0.0, 1.0 if uses else 0.0, since)

        # Pending plays [MAX_PEND]
        pend = []
        pc, px, py, pt = (L.many(header, f) for f in ("pending_card", "pending_x", "pending_y", "pending_ticks"))
        for c, x, y, t in zip(pc, px, py, pt):
            if c >= 0:
                pend.append((L.name(c), self.view_cell(x, y), t))
        ab_cmd = L.many(header, "ability_command_ticks")
        for (_j, k, _uid, _nm, card, _ready, _cost) in abil:
            if k < len(ab_cmd) and ab_cmd[k] > 0:
                pend.append((card, -1, ab_cmd[k]))
        pend.sort(key=lambda e: e[2])
        pend_id = np.zeros(MAX_PEND, np.int16)
        pend_num = np.zeros((MAX_PEND, 3), np.float32)
        for i, (card, cell, dt_t) in enumerate(pend[:MAX_PEND]):
            pend_id[i] = S.card_id(card)
            cx_f, cy_f = _cell_xy(cell)
            pend_num[i] = (cx_f, cy_f, max(0.0, float(dt_t)) / 20.0)

        # Last play
        lc, lcell = self.last
        last_id = np.array([S.card_id(lc)], np.int16)
        last_num = np.array(_cell_xy(lcell), np.float32)

        # Entities [MAX_ENT]
        ent_id, ent_num, rows_idx = _encode_entities(u, p, MAX_ENT)
        ent_ext = np.zeros((MAX_ENT, N_STATUS), np.float32)
        if statuses:
            for i, j in enumerate(rows_idx):
                st_names = statuses.get(int(u["oid"][j]))
                if st_names:
                    ent_ext[i] = S.status_features(st_names)

        o = {
            "scal": scal,
            "hand_id": hand_id,
            "hand_form": hand_form,
            "hand_num": hand_num,
            "deck_id": deck_id,
            "deck_form": deck_form,
            "opp_id": opp_id,
            "opp_form": opp_form,
            "opp_num": opp_num,
            "ab_id": ab_id,
            "ab_num": ab_num,
            "pend_id": pend_id,
            "pend_num": pend_num,
            "last_id": last_id,
            "last_num": last_num,
            "card_mask": cm,
            "tstate": np.int16(st),
            "ent_id": ent_id,
            "ent_num": ent_num,
            "ab_ext": ab_ext,
            "hand_ext": hand_ext,
            "opp_ext": opp_ext,
            "ent_ext": ent_ext.astype(np.float16),
        }
        return o, hand, abil

    def act(self, header: np.ndarray, ents: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> int:
        t0 = time.perf_counter()
        try:
            return self._act(header, ents, mask, rng)
        finally:
            self.model_ms.append((time.perf_counter() - t0) * 1000.0)

    def _tensors(self, o: dict[str, Any]) -> dict[str, Any]:
        import torch

        dev = self.S.device
        ot = {k: torch.as_tensor(np.asarray(o[k])[None]).to(dev) for k in PLANC_KEYS}
        n_ent = ot["ent_id"].shape[1]
        ot["ent_combat"] = torch.zeros(1, n_ent, N_CORE, dtype=torch.float16, device=dev)
        ot["opp_cycle"] = torch.zeros(1, MAX_SEEN, 5, dtype=torch.float32, device=dev)
        return ot

    def _act(self, header: np.ndarray, ents: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> int:
        import torch

        S, L = self.S, self.S.L
        if self.p is None:
            self.p = L.one(header, "seat")
        mask_b = np.asarray(mask, dtype=bool)
        o, hand, abil = self.build(header, ents, mask_b)
        self.stats["decisions"] += 1

        net = S.net
        ot = self._tensors(o)
        if self.state is None:
            self.state = net.init_state(1, S.device)
        cuda = S.device.startswith("cuda")

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            out, (h, c) = net.forward_policy(ot, self.state)
            self.state = (h.float(), c.float())
            pol = net.policy_logits(out["card"].float())[0].double().cpu().numpy()

        pc = _softmax(pol)
        if S.rule == "live":
            # Kylmaro live/exam rule: draw play-vs-wait with p_act = 1 - p_wait, then argmax legal option
            p_act = float(pc[1:].sum())
            if p_act <= 0.0 or rng.random() >= p_act:
                sel = 0
            else:
                sel = 1 + int(np.argmax(pol[1:]))
        else:
            sel = _draw(pc, rng)

        if 1 <= sel <= 4:
            s = sel - 1
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                pl = net.place_logits(out, torch.tensor([sel], device=S.device))[0].float().double().cpu().numpy()
            seat_open = mask_b[1 + s * NCELL : 1 + (s + 1) * NCELL]
            legal = seat_open.reshape(GH, GW)
            if self.p == 0:
                legal = legal[:, ::-1]
            legal_flat = legal.reshape(-1)
            if not legal_flat.any():
                return 0
            masked_pl = np.where(legal_flat, pl, -np.inf)
            if S.rule == "live":
                cell = int(np.argmax(masked_pl))
            else:
                cell = _draw(_softmax(masked_pl), rng)
            action = 1 + s * NCELL + self.seat_tile_of_cell(cell)
            if not mask_b[action]:
                return 0
            self.last_given = ("play", hand[s], cell, None)
            self.stats["plays"] += 1
            return int(action)

        if sel >= 5:
            idx = sel - 5
            if idx >= len(abil):
                self.stats["ab_slot_closed"] += 1
                return 0
            _j, k, uid, _nm, card, _ready, _cost = abil[idx]
            action = L.first_ability + k
            if not mask_b[action]:
                self.stats["ab_slot_closed"] += 1
                return 0
            self.last_given = ("ability", card, -1, uid)
            self.stats["abilities"] += 1
            return int(action)

        return 0


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, np.float64)
    z = np.where(z < -1e8, -np.inf, z)
    finite = np.isfinite(z)
    if not finite.any():
        out = np.zeros_like(z)
        out[0] = 1.0
        return out
    m = float(np.max(z[finite]))
    p = np.where(finite, np.exp(np.clip(z - m, -745.0, 0.0)), 0.0)
    total = float(p.sum())
    if total <= 0.0:
        out = np.zeros_like(z)
        out[0] = 1.0
        return out
    return p / total


def _draw(p: np.ndarray, rng: np.random.Generator) -> int:
    cdf = np.cumsum(p)
    u = float(rng.random()) * float(cdf[-1])
    return int(min(int(np.searchsorted(cdf, u, side="right")), len(p) - 1))
