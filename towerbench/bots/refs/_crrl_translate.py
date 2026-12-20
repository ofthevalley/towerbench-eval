"""cr-rl-public ``ppo_step724051358`` (github.com/Superbaaaaber/cr-rl-public, MIT) on crforge: the TowerBench adapter.

The model reads its own observation dict (``cr_ai/env/game_env.py: GameEnv._obs``), which its environment builds from
a unit array (``engine_adapter.UNIT_DTYPE``, world coordinates) and a few trackers. This adapter fills that unit
array and those trackers from one crforge seat's observation (header + entity rows, the seat's fair view) and then
calls the author's own feature code for everything:

- ``rasterize.rasterize`` (grids), ``rasterize.entities`` and ``entity_status`` (unit list and statuses),
- ``features.scalars``, ``hand_features``, ``deck_features``, ``hand_ext``, ``ability_ext``, ``form_charge``,
  ``status_features``, ``cell_xy``,
- ``opponent_tracker.OpponentTracker`` and ``CollectorWatch`` (opponent cards, cycle and elixir estimate),
- ``masks.tower_state`` / ``place_class`` / ``troop_area``, ``EngineAdapter.towers``, ``tables.ability_card``,
- ``model.net.Net`` + ``load_weights`` (the network), ``Net.policy_logits`` (the no-op logit adjustment) and
  ``Net.place_logits``.

The author's static game tables (``cr_ai/env/tables.py`` reads ``data/game/csv_logic``, not published, and
``crx.cards.catalog``, the private engine) are given from crforge's own 16.635.8 tables with the same column rules
(``install_tables``): unit type, FlyingHeight, IsBuilding, Radius, DeployTime, Hitpoints; spell objects; visible
effects; evolution cycles (DarkElixirCost); buffs; card costs. The vocabularies and the placement-mask table are
the author's (``cr_ai/assets``).

What the adapter itself decides (all declared in NOTES.md):
- coordinates: crforge's seat frame is turned back into battle coordinates (seat 0: x = 18000 - x'; seat 1:
  y = 32000 - y'), and the author's own view rule (``to_view``: player 1 flips y only) then applies, with the
  model's player index = the crforge seat (``pl``);
- velocities: crforge's move since the last decision (5 ticks) / 5, per tick as the author's engine reads it;
- an enemy character whose health bar the screen does not draw (crforge hp -1, max_hp shown) is undamaged, so
  hp = max_hp; an enemy trail underground (row, hp and max_hp unknown) is an unknown unit (UNK) with hp 0;
- what crforge's seat hides stays out (waiting-to-deploy enemy units, enemy ability readiness, a tunnel's card
  until it shows); the model's own UNK / zero is used, as its code does for an unknown name;
- legality: the card mask is crforge's (a hand slot is open where crforge's mask opens any tile), with the
  author's own rule that Mirror is never playable (its engine could not run Mirror); an ability option exists
  only for a living own champion *troop* (the author's ``units()`` lists ability units of class troop only), and
  is open where crforge's mask opens its slot;
- decoding (the author's eval: ``arena.Policy`` -> ``InferEngine._sample``): card head = ``policy_logits`` at
  temperature 1, sampled; then the placement head conditioned on the sampled card, sampled at temperature 1
  over the card's legal tiles. The tiles are crforge's mask (rule 2) for the slot, not the author's table (whose
  cells crforge may refuse); the mass the author's table would give outside crforge's tiles is counted.
  Draws use the seat's own numpy generator (inverse CDF), which is the same distribution as the author's
  Gumbel-max;
- the model is called at every crforge decision (every 5 ticks, the author's ``frame_skip``) with its LSTM state
  carried through the game, as the author's ``Policy(stateful=True)``.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
UPSTREAM = Path(os.environ.get("CRRL_HOME", ".")).resolve()
CHECKPOINT = Path(os.environ.get("CRRL_CKPT", "ppo_step724051358.pt"))
CHECKPOINT_SHA256 = "eb93bd3b44cefc18a059682aff80e82b435087bab05e46120e83e60eed90fef5"
SOURCE_COMMIT = "1e48faccf10f1465d4a88dd018959aafec7eeb0a"
ADAPTER_VERSION = "0.1.0"

ABILITY_READY_STATES = (2, 9)     # crforge ChampionController READY, NOT_ENOUGH_ELIXIR: ready whatever the elixir


def _import_upstream():
    up = Path(os.environ.get("CRRL_HOME", str(UPSTREAM))).resolve()
    p = str(up)
    if p not in sys.path:
        sys.path.insert(0, p)
    import cr_ai
    return cr_ai


# ---------------------------------------------------------------- the author's tables, from crforge's
def _rows(tdir: Path, name: str) -> dict:
    p = tdir / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8"))["rows"] if p.exists() else {}


def _resolved(rows_by_table: dict, kind: str, name: str, depth: int = 0) -> dict:
    """A row's columns with its Base row's columns under them (the author's EXT inheritance)."""
    r = rows_by_table[kind].get(name)
    if r is None or depth > 8:
        return {}
    cols = {k: v for k, v in r["columns"].items() if v is not None and v != ""}
    base = cols.get("Base")
    if isinstance(base, str) and "." in base:
        bk, bn = base.split(".", 1)
        tab = {"CHARACTER": "characters", "BUILDING": "buildings", "PROJECTILE": "projectiles",
               "AREA_EFFECT_OBJECT": "area_effect_objects", "BUFF": "character_buffs"}.get(bk)
        if tab:
            out = dict(_resolved(rows_by_table, tab, bn, depth + 1))
            out.update(cols)
            return out
    return cols


def install_tables(tables_dir: str | Path):
    """Fill ``cr_ai.env.tables``' caches from crforge's tables (16.635.8), with the author's column rules."""
    _import_upstream()
    from cr_ai.env import tables as T
    tdir = Path(tables_dir)
    rbt = {k: _rows(tdir, k) for k in ("characters", "buildings", "projectiles", "area_effect_objects",
                                       "character_buffs", "spells_other", "spells_evolved", "spells_characters",
                                       "spells_buildings", "spells_hero_form", "character_abilities")}
    units = {}
    for tab, typ in (("characters", "character"), ("buildings", "building"), ("projectiles", "projectile"),
                     ("area_effect_objects", "area_effect")):
        for n in rbt[tab]:
            d = _resolved(rbt, tab, n)
            fh = d.get("FlyingHeight", 0)
            num = lambda v: v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0  # noqa: E731
            units.setdefault(n, dict(type=typ, air=bool(num(fh) > 0),
                                     building=(typ == "building") or bool(d.get("IsBuilding")),
                                     radius=float(num(d.get("Radius", 0))), deploy_ms=int(num(d.get("DeployTime", 0))),
                                     lifetime_ms=int(num(d.get("LifeTime", d.get("LifeDuration", 0)))),
                                     hp=int(num(d.get("Hitpoints", 0))), target_buildings=d.get("TargetOnlyBuildings") is True))
    for n in T.TOWER_NAMES:
        units.setdefault(n, dict(type="building", air=False, building=True, radius=0.0, deploy_ms=0, lifetime_ms=0, hp=0))
        units[n]["tower"] = True
    spell_obj = {}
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
    evo = {}
    for n, r in rbt["spells_evolved"].items():
        v = r["columns"].get("DarkElixirCost")
        if n.endswith("_EV1") and isinstance(v, int):
            evo[n[:-4]] = int(v)
    buffs = {n: _resolved(rbt, "character_buffs", n) for n in rbt["character_buffs"]}
    cards = {}
    for tab, kind in (("spells_characters", "troop"), ("spells_buildings", "building"), ("spells_other", "spell")):
        for n, r in rbt[tab].items():
            c = r["columns"].get("ManaCost")
            cards[n] = dict(cost=int(c) if isinstance(c, (int, float)) else 0, kind=kind)
    T.LOGIC = str(tdir)        # status_features' cache key
    T._UNITS, T._SPELL_OBJ, T._FX_VIS, T._EVO_CYC, T._BUFFS, T._CARD_INFO = units, spell_obj, fx, evo, buffs, cards
    # champion ability cost by unit row (character -> Ability -> character_abilities ManaCost)
    ab_cost = {}
    for n in rbt["characters"]:
        d = _resolved(rbt, "characters", n)
        a = d.get("Ability")
        if a and a in rbt["character_abilities"]:
            c = _resolved(rbt, "character_abilities", a).get("ManaCost", 0)
            ab_cost[n] = int(c) if isinstance(c, (int, float)) else 0
    coll = _resolved(rbt, "buildings", "ElixirCollector").get("ManaGenerateTimeMs", 13000)
    return {"ability_cost": ab_cost, "collector_ms": int(coll)}


# ---------------------------------------------------------------- the model
def build_cfg(ckpt_cfg: dict):
    """The author's ``arena.Policy``: default config updated with the checkpoint's own (top-level keys)."""
    from cr_ai.config import _wrap, load
    cfg = load(overrides=())
    cfg.update(_wrap(ckpt_cfg))
    return cfg


def load_model(path: str | Path | None = None, device: str = "cpu", threads: int = 1, check_sha: bool = True):
    """The checkpoint loaded with weights_only=True (pickle globals: collections.OrderedDict, torch.FloatStorage,
    torch.LongStorage, torch._utils._rebuild_tensor_v2; checked with pickletools), built with the author's Net."""
    import torch
    torch.set_num_threads(int(threads))
    _import_upstream()
    from cr_ai.model.net import Net, load_weights
    path = Path(path or CHECKPOINT)
    if check_sha:
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        if h != CHECKPOINT_SHA256:
            raise ValueError(f"checkpoint sha256 {h} != {CHECKPOINT_SHA256}")
    st = torch.load(path, map_location="cpu", weights_only=True)
    cfg = build_cfg(st["cfg"])
    net = Net(cfg)
    missing = load_weights(net, st["model"])
    if missing:
        raise RuntimeError(f"checkpoint misses {missing[:8]}")
    net = net.to(device).eval()
    return net, cfg


# ---------------------------------------------------------------- crforge layout
class Layout:
    """Indices of a crforge seat observation (schema version 4), from the metadata's ``schema`` block."""

    def __init__(self, schema: dict, vocabulary: list[str]):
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

    def one(self, header, name):
        return int(header[self.h[name][0]])

    def many(self, header, name):
        return [int(header[i]) for i in self.h[name]]

    def name(self, vid):
        return self.vocab[vid] if 0 <= vid < len(self.vocab) else None

    @staticmethod
    def from_vector(v):
        return Layout(v.metadata["schema"], list(v.vocabulary))


def split_obs(obs, layout: Layout):
    h = obs[:layout.header_ints]
    n = int(h[layout.h["entity_count"][0]])
    ents = obs[layout.header_ints:].reshape(-1, layout.entity_ints)[:n]
    return h, ents


class Static:
    """What every seat shares: the model, its config, the tables, the vocab maps."""

    def __init__(self, layout: Layout, buff_names: list[str], tables_dir: str | Path, net=None, cfg=None,
                 device: str = "cpu", threads: int = 1):
        _import_upstream()
        self.extra = install_tables(tables_dir)
        if net is None:
            net, cfg = load_model(device=device, threads=threads)
        from cr_ai.env import tables as T
        from cr_ai.env.game_env import obs_spec
        self.T = T
        self.net, self.cfg, self.device = net, cfg, device
        self.L = layout
        self.buff_names = list(buff_names)
        self.spec = {k: v for k, v in obs_spec(cfg).items() if not k.startswith("priv_")}
        self.keys = [k for k in net.input_keys]
        self.unit_table = T.unit_table()
        self.spell_obj = set(T.spell_objects())
        self.fx = set(T.visible_effects())
        self.buff_table = T.buff_table()
        self.show_effects = bool(cfg.obs.get("show_effects", False))
        self.king_shots = bool(cfg.obs.get("king_shots", False))
        self.king_proj = T.unit_id("KingProjectile")
        self.collector_uid = T.unit_id("ElixirCollector")
        # crforge vocabulary id -> the author's unit id
        self.uid_of_row = np.array([T.unit_id(n) for n in layout.vocab], np.int16)
        self.unknown_rows = sorted({n for n in layout.vocab if T.unit_id(n) == T.UNK})
        from cr_ai.env import masks as MK
        flat, card_cls = MK.all_masks()
        self.author_flat, self.author_card_cls = flat, card_cls


# ---------------------------------------------------------------- one seat of one game
class SeatAdapter:
    name = "crrl-ppo724m"
    version = ADAPTER_VERSION

    def __init__(self, static: Static, keep_inputs: bool = False, frame: str = "world"):
        from cr_ai.env.opponent_tracker import CollectorWatch, OpponentTracker
        self.S = static
        S = static
        self.trk = OpponentTracker(S.cfg.env)
        self.colw = CollectorWatch(S.extra["collector_ms"])
        self.seen_plays: set[int] = set()        # enemy play numbers already given to the tracker
        self.enemy_ability_runs: dict[int, int] = {}
        self.enemy_first_seen: dict[int, int] = {}   # seat id of an enemy collector -> tick first shown
        self.plays: dict[str, int] = {}          # own plays accepted, by card (the author's ad.plays)
        self.ab_uses: dict[int, list] = {}       # own champion seat id -> [uses, last tick]
        self.last = (None, -1)
        self.last_given = None
        self.king_fired = [False, False]
        self.state = None
        self.p = None
        self.keep_inputs = keep_inputs
        self.mirror0 = {"world": True, "seat": False}[frame]   # "seat": the crforge seat frame as the view (test only)
        self.last_obs = None
        self.last_tick = -1
        self.stats = {"decisions": 0, "plays": 0, "abilities": 0, "given_plays": 0, "given_abilities": 0,
                      "refused": 0, "ab_slot_closed": 0, "unknown_units": 0, "hp_from_max": 0,
                      "author_mask_outside_mass": 0.0, "author_mask_calls": 0, "author_pick_illegal": 0,
                      "author_cardmask_diff": 0}
        self.model_ms: list[float] = []

    # ------------------------------------------------------------ frames
    def world_xy(self, x, y):
        """crforge seat frame -> battle coordinates."""
        if self.p == 0:
            return (18000 - x, y) if self.mirror0 else (x, y)
        return (x, 32000 - y)

    def view_cell(self, x, y):
        """A seat-frame point -> the author's view cell (row*18+col; player 1 flips y only)."""
        xw, yw = self.world_xy(x, y)
        vy = yw if self.p == 0 else 32000 - yw
        return int(min(31, max(0, vy // 1000)) * 18 + min(17, max(0, xw // 1000)))

    def seat_tile_of_cell(self, cell):
        cy, cx = divmod(int(cell), 18)
        return cy * 18 + (17 - cx if (self.p == 0 and self.mirror0) else cx)

    # ------------------------------------------------------------ the unit array
    def units(self, header, ents):
        from cr_ai.env.engine_adapter import (CLS_BUILDING, CLS_EFFECT, CLS_KING, CLS_PROJ, CLS_SPELL, CLS_TOWER,
                                              CLS_TROOP, UNIT_DTYPE)
        S, L = self.S, self.S.L
        E, F = L.e, L.flag
        p = self.p
        champ_units = dict(zip(L.many(header, "ability_unit"), L.many(header, "ability_state")))
        keep = []
        for i, r in enumerate(ents):
            kind, side = int(r[E["kind"]]), int(r[E["side"]])
            if kind not in (1, 2, 3, 4) or side not in (0, 1):
                continue
            if kind in (1, 2) and not int(r[E["flags"]]) & F["alive"]:
                continue
            keep.append(i)
        u = np.zeros(len(keep), UNIT_DTYPE)
        statuses = {}
        for j, i in enumerate(keep):
            r = ents[i]
            kind, side, row, fl = int(r[E["kind"]]), int(r[E["side"]]), int(r[E["row"]]), int(r[E["flags"]])
            nm = L.name(row) if row >= 0 else None
            info = S.unit_table.get(nm, {}) if nm else {}
            oid = int(r[E["id"]])
            u["oid"][j] = oid
            u["uid"][j] = S.uid_of_row[row] if row >= 0 else S.T.UNK
            if u["uid"][j] == S.T.UNK:
                self.stats["unknown_units"] += 1
            u["player"][j] = p if side == 0 else 1 - p
            xw, yw = self.world_xy(int(r[E["x"]]), int(r[E["y"]]))
            u["x"][j], u["y"][j] = xw, yw
            dx, dy = int(r[E["dx"]]), int(r[E["dy"]])
            if p == 0:
                dx = -dx if self.mirror0 else dx
            else:
                dy = -dy
            u["vx"][j], u["vy"][j] = dx / 5.0, dy / 5.0
            hp, mhp = int(r[E["hp"]]), int(r[E["max_hp"]])
            if mhp > 0 and hp < 0:
                hp = mhp                      # no health bar on the screen: undamaged
                self.stats["hp_from_max"] += 1
            if mhp < 0:
                hp, mhp = 0, 0                # a trail underground: nothing of it shown
            u["hp"][j], u["maxhp"][j] = max(hp, 0), max(mhp, 0)
            u["air"][j] = info["air"] if info else bool(fl & F["air"])
            u["radius"][j] = info.get("radius", 0.0) if info else 0.0
            if kind == 1:
                u["deploy"][j] = max(0, int(r[E["deploy_ms"]]))
            spellish = nm is not None and (nm in S.spell_obj or (S.show_effects and nm in S.fx))
            if kind == 2:
                cls = CLS_KING if fl & F["king"] else CLS_TOWER
            elif kind == 1:
                if nm is not None and mhp == 0:
                    cls = CLS_SPELL if spellish else CLS_EFFECT     # an object without hit points
                else:
                    bld = info.get("building", False) if info else bool(fl & F["building"])
                    cls = CLS_BUILDING if bld else CLS_TROOP
            elif kind == 3:
                cls = CLS_SPELL if spellish else CLS_PROJ
            else:
                cls = CLS_SPELL if spellish else CLS_EFFECT
            u["cls"][j] = cls
            if side == 0 and oid in champ_units and cls == CLS_TROOP:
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

    # ------------------------------------------------------------ public history (every decision)
    def observe(self, header, ents, u):
        from cr_ai.env import features as FT  # noqa: F401
        S, L = self.S, self.S.L
        T = S.T
        tick = L.one(header, "tick")
        if tick < self.last_tick:
            raise RuntimeError("a new episode on a used seat adapter")
        # own action of the last decision: given if the engine did not refuse it at the giving
        if self.last_given is not None:
            kind, card, cell, k_unit = self.last_given
            if L.one(header, "last_refusal") == 0:
                if kind == "play":
                    self.plays[card] = self.plays.get(card, 0) + 1
                    self.last = (card, cell)
                    self.stats["given_plays"] += 1
                else:
                    a = self.ab_uses.setdefault(k_unit, [0, -1])
                    a[0] += 1
                    a[1] = self.last_tick
                    self.stats["given_abilities"] += 1
            else:
                self.stats["refused"] += 1
            self.last_given = None
        # enemy plays, at their run tick, once the screen shows the card (the author: at the command's effect)
        events = []
        count = L.one(header, "enemy_play_count")
        cards, forms = L.many(header, "enemy_play_card"), L.many(header, "enemy_play_form")
        ticks, flags = L.many(header, "enemy_play_ticks"), L.many(header, "enemy_play_flags")
        for k in range(min(len(cards), count)):
            num = count - k
            if num in self.seen_plays or not flags[k] & L.play_flag["card_shown"] or cards[k] < 0:
                continue
            self.seen_plays.add(num)
            nm = L.name(cards[k])
            form = "hero" if forms[k] == 2 else ("evo" if forms[k] == 1 or flags[k] & L.play_flag["evolution_diamond"] else None)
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
                self.trk.on_play(nm, form, t, T.card_cost(nm))
            else:
                self.trk.on_ability(t, S.extra["ability_cost"].get(nm, 0))
        # enemy elixir collectors (age from the tick each was first shown), the author's CollectorWatch
        enemy = 1 - self.p
        ages = {}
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

    # ------------------------------------------------------------ the observation dict
    def build(self, header, ents, mask):
        from cr_ai.env import features as FT
        from cr_ai.env import masks as MK
        from cr_ai.env.engine_adapter import CLS_TROOP, EngineAdapter
        from cr_ai.env.rasterize import entities, entity_status, rasterize
        S, L = self.S, self.S.L
        T = S.T
        cfg = S.cfg
        ec, oc = cfg.env, cfg.obs
        K = ec.max_abilities
        p = self.p
        tick = L.one(header, "tick")
        u, statuses, kept = self.units(header, ents)
        self.observe(header, ents, u)
        deck = [L.name(c) for c in L.many(header, "deck")]
        forms = {}
        for c, f in zip(deck, L.many(header, "deck_slot")):
            if f & 2:
                forms[c] = "hero"
            elif f & 1:
                forms[c] = "evo"
        hand = [L.name(c) if c >= 0 else None for c in L.many(header, "hand_card")]
        nc = L.one(header, "next_card")
        nxt = L.name(nc) if nc >= 0 else None
        elixir = L.one(header, "elixir") / 10000.0
        avail = float(np.floor(elixir) - L.one(header, "elixir_reserved") / 10000.0)
        fa = L.first_ability
        open_slot = mask[1:fa].reshape(4, 576).any(1)
        cm = np.zeros(5 + K, bool)
        cm[0] = True
        for s in range(4):
            if hand[s] and hand[s] != "Mirror" and open_slot[s]:
                cm[1 + s] = True
        # abilities: living own champion troops of the king's slots, in the unit list's order (max K)
        E = L.e
        ab_units = L.many(header, "ability_unit")
        ab_states = L.many(header, "ability_state")
        order = {int(r[E["id"]]): i for i, r in enumerate(kept)}
        abil = []
        for k in range(len(ab_units)):
            uid = ab_units[k]
            if uid < 0 or uid not in order:
                continue
            j = order[uid]
            if int(u["cls"][j]) != CLS_TROOP or int(u["player"][j]) != p:
                continue
            nm = L.name(int(kept[j][E["row"]]))
            abil.append((j, k, uid, nm, T.ability_card(nm, deck), ab_states[k] in ABILITY_READY_STATES,
                         S.extra["ability_cost"].get(nm, 0)))
        abil.sort(key=lambda a: a[0])
        abil = abil[:K]
        for i, a in enumerate(abil):
            cm[5 + i] = bool(mask[fa + a[1]])
        tw = EngineAdapter.towers(None, u)
        st = MK.tower_state(u, p)
        gi, gf = rasterize(u, p)
        o = {"gi": gi, "gf": gf}
        kf = (self.king_fired[p], self.king_fired[1 - p]) if S.king_shots else None
        o["scal"] = FT.scalars(tick, elixir, tw[p], tw[1 - p], self.trk.elixir_estimate(tick), ec, king_fired=kf)
        o["hand_id"], o["hand_form"], o["hand_num"] = FT.hand_features(hand, nxt, forms, avail, elixir, tick, ec,
                                                                        oc.wait_norm_s, cm[1:5])
        o["deck_id"], o["deck_form"] = FT.deck_features(deck, forms)
        o["opp_id"], o["opp_form"], o["opp_num"] = self.trk.features(tick, T.card_id, FT.form_id, oc.since_norm_s)
        ab_id = np.zeros(K, np.int16)
        ab_num = np.zeros((K, 2), np.float32)
        ab_ext = np.zeros((K, FT.AB_EXT), np.float32)
        for i, (j, k, uid, nm, card, ready, cost) in enumerate(abil):
            ab_id[i] = T.card_id(card) if card else T.UNK
            ab_num[i] = (1.0 if cm[5 + i] else 0.0, cost / 10.0)
            uses, last = self.ab_uses.get(uid, (0, -1))
            ab_ext[i] = FT.ability_ext(ready, uses, last, tick)
        o["ab_id"], o["ab_num"] = ab_id, ab_num
        pend = []
        pc, px, py, pt = (L.many(header, f) for f in ("pending_card", "pending_x", "pending_y", "pending_ticks"))
        for c, x, y, t in zip(pc, px, py, pt):
            if c >= 0:
                pend.append((L.name(c), self.view_cell(x, y), t))
        ab_cmd = L.many(header, "ability_command_ticks")
        for (j, k, uid, nm, card, ready, cost) in abil:
            if ab_cmd[k] > 0:
                pend.append((card, -1, ab_cmd[k]))
        pend.sort(key=lambda e: e[2])
        pid = np.zeros(FT.MAX_PEND, np.int16)
        pnum = np.zeros((FT.MAX_PEND, 3), np.float32)
        for i, (card, cell, dt) in enumerate(pend[:FT.MAX_PEND]):
            pid[i] = T.card_id(card)
            x, y = FT.cell_xy(cell)
            pnum[i] = (x, y, max(0.0, dt) / 20.0)
        o["pend_id"], o["pend_num"] = pid, pnum
        lc, lcell = self.last
        o["last_id"] = np.array([T.card_id(lc)], np.int16)
        o["last_num"] = np.array(FT.cell_xy(lcell), np.float32)
        o["card_mask"] = cm
        o["place_cls"] = MK.place_class([T.card_id(h) for h in hand]).astype(np.int16)
        o["tstate"] = np.int16(st)
        o["pl"] = np.int8(p)
        o["forced_noop"] = np.bool_(not cm[1:].any())
        o["tick"] = np.int32(tick)
        o["ent_id"], o["ent_num"] = entities(u, p)
        o["ab_ext"] = ab_ext
        o["hand_ext"] = FT.hand_ext(hand, nxt, forms, self.plays)
        o["opp_ext"] = self.trk.ext_features(FT.form_charge)
        o["ent_ext"] = entity_status(u, statuses)
        # the author's own card legality, for the record (its env: in hand, not Mirror, not busy, elixir, a tile)
        busy = {L.name(c) for c in pc if c >= 0}
        pm = MK.hand_place_masks([T.card_id(h) for h in hand], p, st)
        acm = [bool(h and h != "Mirror" and h not in busy and T.card_cost(h) <= avail and pm[s].any()
                    and tick >= ec.min_deploy_tick) for s, h in enumerate(hand)]
        if acm != list(cm[1:5]):
            self.stats["author_cardmask_diff"] += 1
        return o, hand, abil, st

    # ------------------------------------------------------------ the decision
    def act(self, header, ents, mask, rng) -> int:
        t0 = time.perf_counter()
        try:
            return self._act(header, ents, mask, rng)
        finally:
            self.model_ms.append((time.perf_counter() - t0) * 1000.0)

    def _tensors(self, o):
        import torch
        dev = self.S.device
        return {k: torch.as_tensor(np.array(o[k])[None]).to(dev) for k in list(self.S.keys) + ["pl"]}

    def _act(self, header, ents, mask, rng) -> int:
        import torch
        S, L = self.S, self.S.L
        if self.p is None:
            self.p = L.one(header, "seat")
        mask = np.asarray(mask).astype(bool)
        o, hand, abil, st = self.build(header, ents, mask)
        if self.keep_inputs:
            self.last_obs = o
        self.stats["decisions"] += 1
        net = S.net
        ot = self._tensors(o)
        if self.state is None:
            self.state = net.init_state(1, S.device)
        cuda = S.device.startswith("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            out, (h, c) = net(ot, self.state)
            self.state = (h.float(), c.float())
            pol = net.policy_logits(out["card"].float())[0].double().cpu().numpy()
        pc = _softmax(pol)
        sel = _draw(pc, rng)
        if 1 <= sel <= 4:
            s = sel - 1
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                pl = net.place_logits(out, torch.tensor([sel], device=S.device))[0].float().double().cpu().numpy()
            seat_open = mask[1 + s * 576: 1 + (s + 1) * 576]
            legal = np.zeros(576, bool)
            for cell in range(576):
                legal[cell] = seat_open[self.seat_tile_of_cell(cell)]
            # the author's own table, for the record
            am = S.author_flat[S.author_card_cls[S.T.card_id(hand[s])], self.p, st]
            pa = _softmax(np.where(am, pl, -np.inf)) if am.any() else None
            if pa is not None:
                self.stats["author_mask_calls"] += 1
                self.stats["author_mask_outside_mass"] += float(pa[~legal].sum())
            cell = _draw(_softmax(np.where(legal, pl, -np.inf)), rng)
            self.last_given = ("play", hand[s], cell, None)
            self.stats["plays"] += 1
            return 1 + s * 576 + self.seat_tile_of_cell(cell)
        if sel >= 5:
            j, k, uid, nm, card, ready, cost = abil[sel - 5]
            if not mask[L.first_ability + k]:
                self.stats["ab_slot_closed"] += 1
                return 0
            self.last_given = ("ability", card, -1, uid)
            self.stats["abilities"] += 1
            return L.first_ability + k
        return 0


def _softmax(z):
    z = np.asarray(z, np.float64)
    z = np.where(z < -1e8, -np.inf, z)
    m = np.max(z[np.isfinite(z)])
    p = np.where(np.isfinite(z), np.exp(np.clip(z - m, -745, 0)), 0.0)
    return p / p.sum()


def _draw(p, rng) -> int:
    cdf = np.cumsum(p)
    u = rng.random() * cdf[-1]
    return int(min(np.searchsorted(cdf, u, side="right"), len(p) - 1))
