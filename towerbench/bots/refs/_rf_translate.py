"""RoyaleFish B-general-12m-424k on crforge: the TowerBench adapter.

RoyaleFish (github.com/fabiospalla9-tech/RoyaleFish, Apache-2.0) was trained in RoyaleSim. Its encoder,
``conversion/prepare_dataset.py encode()``, reads RoyaleSim's raw battle state. This adapter rewrites a crforge
seat's fair view (the field export, seat and public fields) into that RoyaleSim state shape and calls RoyaleFish's
own ``encode()`` on it, so the features are built by RoyaleFish's code, not a re-implementation. The rest of the
model input (hand rows H, history M, masks A, S, X, ready R) follows RoyaleFish's runner (``training/league.py``
worker encode, as ``rf_eval/play.py`` copies it). The model's choice maps back to a crforge action.

What it reads: seat and public fields only, plus four hidden fields the ladder rules public (open_questions.md,
2 Dec: "Enemy champion ability charge: public, because its countdown is fixed"): ``enemy.ability.champion.true``,
``.state.true``, ``.cooldown_ms.true`` and ``.charges.true``. They are reduced to RoyaleFish's two enemy button bits
(available, active) by a rule that never looks at the enemy's elixir (see ``enemy_buttons``).

What it keeps: the match's play history (its own plays as it gives them, the enemy's as the screen shows them),
the cards it has seen, and the decision rhythm. All built from earlier fair views.

Decision rule (RoyaleFish's own, declared): decide on ticks that are multiples of 10 (RoyaleFish's
``rl_env.DECISION_TICKS``), and only when no own command is waiting and some card or ability is affordable
(``rl_env.Battle.can_play``); answer the wait otherwise. The first card is forced at full elixir if none was played
yet (RoyaleFish's ``X`` rule in ``league_common._act``).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ._rf_static_tables import StaticFacts  # noqa: E402

RF = Path(os.environ.get("RF_HOME", "."))
os.environ.setdefault("RF_TABLE", "client160635007_20261103")   # RoyaleFish's 16.635 unit table (UNIT_REMAP)
for p in (RF / "conversion", RF / "training", RF):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import prepare_dataset as P  # noqa: E402  RoyaleFish's encoder (imports royalesim for its vocabulary only)
import royalesim  # noqa: E402

ADAPTER_VERSION = "0.1.1"
LAND = 20                 # RoyaleFish's COMMAND_DELAY; the ladder's play delay is the same 20 ticks
DECISION_TICKS = 10       # RoyaleFish's rl_env.DECISION_TICKS
HISTORY = 160             # rl_env.MAXH: the last 160 plays of the match
ENEMY_ABILITY_READS = ("enemy.ability.champion.true", "enemy.ability.state.true",
                       "enemy.ability.cooldown_ms.true", "enemy.ability.charges.true")

# crforge enums (fields registry 1.1)
K_CHAR, K_TOWER, K_PROJ, K_AREA = 1, 2, 3, 4
F_ALIVE, F_HIDDEN, F_INVISIBLE, F_UNDERGROUND, F_AIR, F_BUILDING, F_KING, F_CLONE, F_AWAKE = (1 << i for i in range(9))
F_CHARGED = 1 << 11
S_ATTACKING, S_DASHING, S_DEPLOYING, S_CASTING, S_WAITING = 2, 3, 4, 10, 11
AB_ABSENT, AB_READY, AB_DEPLOYING, AB_ALLCONSUMED, AB_PENDING, AB_COOLDOWN, AB_NOELIXIR, AB_CASTING, AB_DISABLED = 1, 2, 3, 6, 7, 8, 9, 10, 11
PLAY_CARD_SHOWN, PLAY_POINT_SHOWN = 1, 2

# RoyaleSim names that differ from crforge rows (none found for cards; units handled by UNIT_ALIAS)
UNIT_ALIAS: dict[str, str] = {}
# RoyaleSim unit types of evolved forms crforge plays on the plain row (form told by the play, not the row)
EVO_UNIT_ALIAS = {"ElectroDragon": "electro_dragon_ev1"}


def rs_tables():
    """RoyaleFish's own vocabularies: card catalogue (VOCAB order) and the RF_TABLE unit list P.encode remaps."""
    b = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2]] * 2,
                         calibration_overrides={"cards.CARD_TABLE": json.dumps(os.environ["RF_TABLE"])})
    cat = {r[0]: r for r in json.loads(b.catalogue_json())}
    units16 = json.loads(b.unit_types_json())
    return cat, units16


class Static:
    """Everything the adapter derives once from the vector's vocabulary and the tables folder."""

    def __init__(self, vocabulary: list[str], buff_names: list[str], tables: str | Path):
        self.vocab = list(vocabulary)
        self.facts = StaticFacts(tables)
        self.cat, units16 = rs_tables()
        self.cat0 = {r[0]: r for r in json.loads(royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2]] * 2).catalogue_json())}
        uidx = {u: i for i, u in enumerate(units16)}
        self.unit_of_row = np.full(len(self.vocab), -1, np.int64)
        self.unmapped_units = []
        for i, n in enumerate(self.vocab):
            n2 = UNIT_ALIAS.get(n, n)
            if n2 in uidx:
                self.unit_of_row[i] = uidx[n2]
            elif self.facts.entity_table.get(n) in ("characters", "buildings"):
                self.unmapped_units.append(n)
        # the unit type of a plain row played evolved (RoyaleSim's <row>_EV1) or as a hero (<row>Hero)
        self.evo_unit = np.full(len(self.vocab), -1, np.int64)
        self.hero_unit = np.full(len(self.vocab), -1, np.int64)
        for i, n in enumerate(self.vocab):
            ev = EVO_UNIT_ALIAS.get(n, n + "_EV1")
            if ev in uidx and n + "_EV1" not in self.vocab:
                self.evo_unit[i] = uidx[ev]
            if n + "Hero" in uidx and n + "Hero" not in self.vocab:
                self.hero_unit[i] = uidx[n + "Hero"]
        stun = [i for i, b in enumerate(buff_names) if any(k in b.lower() for k in ("stun", "freeze", "frozen"))]
        self.stun_buffs = np.array(stun or [-99], np.int64)
        self.spell_cards = {c for c in self.facts.cards if self.cat.get(c, self.cat0.get(c, [None] * 9))[8] == "SPELL"}

    def placement(self, card: str) -> int:
        r = self.cat.get(card) or self.cat0.get(card)
        return r[1] if r else 0

    def cost(self, card: str) -> int:
        r = self.cat.get(card) or self.cat0.get(card)
        return int(r[2]) if r else 0


class SeatMemory:
    """What one seat's adapter remembers of the match: built only from its earlier fair views."""

    def __init__(self):
        self.history: list[tuple] = []      # (give tick, mine, card name, form, x, y, game side) in the seat's frame
        self.enemy_added: set = set()       # enemy plays already in the history, by run tick and card
        self.enemy_count = 0
        self.own_count = 0
        self.tentative = None               # own play given at the last decision, confirmed by the next view
        self.recent = {0: [], 1: []}        # cards played, newest first, by relative side (0 own, 1 enemy)
        self.last_tick = -1
        self.seen_enemy: list[str] = []
        self.ent_of: dict = {}              # entity id -> (card, form) as first seen: the play it came from


class RoyaleFishAdapter:
    """One seat of one battle. ``act(F, seat, mask)`` gives the crforge action for this decision."""

    name = "royalefish_b_general_12m_424k"
    version = "0.1.1"

    def __init__(self, static: Static, model, seed: int = 0, cell_mask: str = "crforge", enemy_ability: bool = True):
        import torch
        self.S = static
        self.model = model
        self.cell_mask = cell_mask
        self.enemy_ability = enemy_ability
        self.gen = torch.Generator().manual_seed(int(seed))
        self.mem = SeatMemory()
        self.stats = {"decisions": 0, "model_calls": 0, "plays": 0, "abilities": 0, "waits": 0, "masked_cells": 0,
                      "masked_slots": 0, "forced": 0, "unmapped_rows": {}, "unknown_cards": {}}
        self.last_input = None
        self.view_ticks = 5

    # ------------------------------------------------------------------ the RoyaleSim-shaped state
    def reads(self) -> tuple[str, ...]:
        return READS + (ENEMY_ABILITY_READS if self.enemy_ability else ())

    def _name(self, vid: int) -> str | None:
        return self.S.vocab[vid] if 0 <= vid < len(self.S.vocab) else None

    def update_memory(self, F, seat: int, e: int = 0):
        """Fold this view's plays into the history (call at every view, decision or not)."""
        m = self.mem
        tick = int(F["game.tick"][e])
        if tick < m.last_tick:      # a new episode on this battle
            self.mem = m = SeatMemory()
        m.last_tick = tick
        # own plays: confirm the play given at the last decision once it shows as waiting or run
        if m.tentative is not None:
            t0, name, form, x, y = m.tentative
            pend = [self._name(int(c)) for c in F["own.pending.card"][e, seat][: int(F["own.pending.count"][e, seat])]]
            ran = int(F["own.plays.count"][e, seat]) > m.own_count
            if name in pend or ran:
                m.history.append((t0, 1, name, form, x, y, seat))
                m.recent[0].insert(0, name)
            m.tentative = None
        m.own_count = int(F["own.plays.count"][e, seat])
        # enemy plays: enter when the screen shows the card and its point
        n = int(F["enemy.plays.count"][e, seat])
        for k in range(min(8, n)):
            fl = int(F["enemy.plays.flags"][e, seat, k])
            if not (fl & PLAY_CARD_SHOWN and fl & PLAY_POINT_SHOWN):
                continue
            run = tick - int(F["enemy.plays.ticks"][e, seat, k])
            key = (n - k, )      # the play's number in the episode: stable while it is listed
            if key in m.enemy_added:
                continue
            m.enemy_added.add(key)
            card = self._name(int(F["enemy.plays.card"][e, seat, k]))
            form = int(F["enemy.plays.form"][e, seat, k])
            m.history.append((run - LAND, 0, card, form, int(F["enemy.plays.x"][e, seat, k]), int(F["enemy.plays.y"][e, seat, k]), 1 - seat))
            m.recent[1].insert(0, card)
        m.history.sort(key=lambda h: (h[0], h[6]))     # RoyaleSim's order: by give tick, game side 0 first
        m.seen_enemy = [self._name(int(c)) for c in F["enemy.seen.card"][e, seat] if c >= 0]

    def state(self, F, seat: int, e: int = 0):
        """The RoyaleSim state dict P.encode takes, in RoyaleFish's team-0 frame (= the crforge seat frame), and
        the card-name list its card ids index."""
        S = self.S
        names: list[str] = []

        def idx(n):
            if n is None:
                return -1
            if n not in names:
                names.append(n)
            return names.index(n)

        own_deck = [self._name(int(c)) for c in F["own.deck.card"][e, seat]]
        for c in own_deck:
            idx(c)
        decks = {0: own_deck, 1: self.mem.seen_enemy}
        ents, spells, raw_spells = [], [], []
        th = {0: [0, 0, 0], 1: [0, 0, 0]}
        hp6 = F["tower.hp"][e, seat]
        for k in range(3):
            th[0][k] = int(hp6[k]); th[1][k] = int(hp6[3 + k])
        vis = np.flatnonzero(F["entity.visible"][e, seat])
        col = lambda n: F["entity." + n][e, seat]  # noqa: E731
        kind, side, row = col("kind"), col("side"), col("row")
        for k in vis:
            kd, sd, rw = int(kind[k]), int(side[k]), int(row[k])
            team = 0 if sd == 0 else 1
            x, y = int(col("x")[k]), int(col("y")[k])
            flags = int(col("flags")[k])
            rname = self._name(rw)
            if kd == K_TOWER:
                if not flags & F_ALIVE:
                    continue
                king = bool(flags & F_KING)
                t_stun = 1 if np.isin(F["entity.buff"][e, seat, k], S.stun_buffs).any() else 0
                ents.append((int(col("id")[k]), team, 2 if king else 3, -1, x, y, int(col("hp")[k]), int(col("max_hp")[k]),
                             False, 0, t_stun, 0, 1 if int(col("state")[k]) == S_ATTACKING else 0, 0,
                             int(S.unit_of_row[rw]) if rw >= 0 else -1, max(0, int(col("shield")[k])), 0, int(col("buff_count")[k])))
                continue
            if kd in (K_PROJ, K_AREA):
                if rname is None:
                    continue
                card = S.facts.card_of_row(rname, decks[team], self.mem.recent[team])
                if card is None or card not in S.spell_cards:
                    continue
                ax, ay = int(col("aim_x")[k]), int(col("aim_y")[k])
                if kd == K_AREA or ax < 0 or (ax == 0 and ay == 0):
                    ax, ay = x, y          # an area effect sits where it hits; an enemy launch's aim is not shown
                delay = 0
                if kd == K_PROJ:
                    dx, dy = int(col("dx")[k]), int(col("dy")[k])
                    sp = math.hypot(dx, dy) / max(1, self.view_ticks)
                    dist = math.hypot(ax - x, ay - y)
                    delay = int(round(dist / sp)) if sp > 0 else 0
                raw_spells.append((team, card, ax, ay, delay, kd))
                continue
            # characters and buildings
            if rw < 0:                     # an enemy trail underground: nothing of its row is shown
                continue
            eid = (team, int(col("id")[k]))
            if eid in self.mem.ent_of and self.mem.ent_of[eid][2] == rw:
                card, pform = self.mem.ent_of[eid][:2]
            else:                          # first sight: the card, and the form of that card's latest play
                card = S.facts.card_of_row(rname, decks[team], self.mem.recent[team])
                pform = 0
                for h in reversed(self.mem.history):
                    if h[1] == (1 if team == 0 else 0) and h[2] == card:
                        pform = int(h[3]); break
                if rname not in S.facts.primary.get(card, ()):
                    pform = 0              # a death spawn or a building's spawn keeps the plain form (RoyaleSim's)
                self.mem.ent_of[eid] = (card, pform, rw)
            if card is None:
                self.stats["unknown_cards"][rname] = self.stats["unknown_cards"].get(rname, 0) + 1
            ut = int(S.unit_of_row[rw])
            if pform == 1 and S.evo_unit[rw] >= 0:
                ut = int(S.evo_unit[rw])
            elif pform == 2 and S.hero_unit[rw] >= 0:
                ut = int(S.hero_unit[rw])
            if ut < 0:
                self.stats["unmapped_rows"][rname] = self.stats["unmapped_rows"].get(rname, 0) + 1
            hp, mhp = int(col("hp")[k]), int(col("max_hp")[k])
            if hp < 0:                     # no health bar drawn: an undamaged unit (crforge's bar rule), else unknown
                hp = mhp
            st = int(col("state")[k])
            buffs = F["entity.buff"][e, seat, k]
            stunned = bool(np.isin(buffs, S.stun_buffs).any())
            fl = 0
            BITS = P.BITS
            if "_ev1" in rname.lower() or pform == 1:
                fl |= BITS["evolved"]
            if "Hero" in rname or "hero" in rname or pform == 2:
                fl |= BITS["hero"]
            if flags & F_INVISIBLE:
                fl |= BITS["invisible"]
            if flags & F_HIDDEN:
                fl |= BITS["hidden"]
            if flags & F_UNDERGROUND:
                fl |= BITS["underground"]
            if flags & F_CLONE:
                fl |= BITS["clone"]
            if flags & F_CHARGED:
                fl |= BITS["charged"]
            if st == S_CASTING:
                fl |= BITS["ability_windup"]
            at = int(col("ability_ticks")[k])
            if 0 <= at < ABILITY_ACTIVE_TICKS:
                fl |= BITS["ability_active"]
            ents.append((int(col("id")[k]), team, 1 if flags & F_BUILDING else 0, idx(card), x, y, hp, mhp,
                         bool(flags & F_AIR), int(col("deploy_ms")[k]) // 50 if st in (S_DEPLOYING,) or col("deploy_ms")[k] > 0 else 0,
                         1 if stunned else 0, 0, 1 if st in (S_ATTACKING, S_DASHING) else 0, fl, ut,
                         max(0, int(col("shield")[k])), 1 if flags & F_CHARGED else 0, int(col("buff_count")[k])))
        # spells: one row per volley. A card that fires many projectiles at once (Arrows' waves) is one RoyaleSim
        # spell per wave: projectiles of one card and side whose times to land lie within 3 ticks are one wave,
        # aimed at their mean aim point.
        groups: dict = {}
        for (team, card, ax, ay, delay, kd) in sorted(raw_spells, key=lambda r: (r[0], r[1], r[4])):
            g = groups.setdefault((team, card), [])
            if kd == K_PROJ and g and g[-1][-1][5] == K_PROJ and delay - g[-1][-1][4] <= 3:
                g[-1].append((team, card, ax, ay, delay, kd))
            else:
                g.append([(team, card, ax, ay, delay, kd)])
        for (team, card), waves in groups.items():
            for w in waves:
                n = len(w)
                spells.append((team, idx(card), int(round(sum(r[2] for r in w) / n)), int(round(sum(r[3] for r in w) / n)),
                               int(round(sum(r[4] for r in w) / n))))
        # players
        elixir = int(F["own.elixir"][e, seat]) // 10
        hand_c = [int(c) for c in F["own.hand.card"][e, seat]]
        hand = [idx(self._name(c)) if c >= 0 else -1 for c in hand_c]
        nxt = int(F["own.next_card"][e, seat])
        evo = []
        slots = F["own.deck.slot"][e, seat]
        for d, c in enumerate(own_deck):
            if int(slots[d]) & 1 and c in S.facts.evo_need:
                need = S.facts.evo_need[c]
                prog = max(0, int(F["own.deck.evolution"][e, seat, d]))
                evo.append((idx(c), min(prog, need), 1 if prog >= need else 0, need))
        me_ab, op_ab = self.own_buttons(F, seat, e, idx), self.enemy_buttons(F, seat, e, idx)
        players = [(elixir, tuple(hand), idx(self._name(nxt)) if nxt >= 0 else -1, tuple(th[0]), tuple(evo), tuple(me_ab)),
                   (0, (-1, -1, -1, -1), -1, tuple(th[1]), (), tuple(op_ab))]   # the enemy's elixir, hand and cycle are hidden
        rate = 28000 / max(1, int(F["game.full_bar_ms"][e]))
        rate = int(round(rate)) if abs(rate - round(rate)) < 0.05 else rate
        st = {"tick": int(F["game.tick"][e]) + LAND, "ents": ents, "spells": spells, "players": players,
              "overtime": bool(F["game.overtime"][e]), "rate": rate}
        return st, names, own_deck, hand_c

    def own_buttons(self, F, seat, e, idx):
        """RoyaleSim's ability rows (available, active, cost, card id, -) of the seat's own champion slots."""
        out = []
        for k in range(F["own.ability.champion"].shape[-1]):
            ch = int(F["own.ability.champion"][e, seat, k])
            if ch < 0:
                continue
            row = self._name(ch)
            card = self.S.facts.card_of_row(row, [self._name(int(c)) for c in F["own.deck.card"][e, seat]], [])
            stt = int(F["own.ability.state"][e, seat, k])
            # RoyaleSim keeps a row per champion or hero card from the start: available while the unit stands with
            # its charge left and no cooldown (whatever the elixir), active once used while the unit lives
            avail = stt in (AB_READY, AB_NOELIXIR, AB_DISABLED)
            active = stt in (AB_CASTING, AB_PENDING, AB_ALLCONSUMED)
            out.append((1 if avail else 0, 1 if active else 0, self.S.facts.ability_cost.get(row, 0), idx(card), k))
        return out

    def enemy_buttons(self, F, seat, e, idx):
        """The enemy's ability rows, reduced to what the ladder rules public: whether the button is up (a champion
        stands, a charge is left, no cooldown left; a tap still waiting out its delay is not shown) and whether the champion is casting (its
        unit's state, shown). The state is read only through this reduction: a NotEnoughElixir state, which follows
        the cooldown check, reads as up, exactly as Ready does, so nothing of the enemy's elixir gets through."""
        if not self.enemy_ability:
            return []
        out = []
        for k in range(F["enemy.ability.champion.true"].shape[-1]):
            ch = int(F["enemy.ability.champion.true"][e, seat, k])
            if ch < 0:
                continue
            stt = int(F["enemy.ability.state.true"][e, seat, k])
            cd = int(F["enemy.ability.cooldown_ms.true"][e, seat, k])
            charges = int(F["enemy.ability.charges.true"][e, seat, k])
            # The engine works the state out in a fixed order: absent, no charges, pending, cooldown, THEN short of
            # elixir, then casting, disabled, ready. Every state from "short of elixir" on reads as up and not
            # active, so the enemy's elixir never shows; the states before it are fixed by the champion's own
            # history (a charge used, the fixed cooldown), which the ladder rules public. A tapped ability is not:
            # until it runs (the 20-tick command delay) it is a pending command (spec_v0 §4.3), so the slot reads
            # as it did just before the tap: up (a tap needs a ready ability) and no charge used.
            if stt == AB_PENDING:
                out.append((1, 0, 0, -1, k))
                continue
            used = stt == AB_ALLCONSUMED or charges == 0
            up = stt in (AB_READY, AB_NOELIXIR, AB_CASTING, AB_DISABLED) and cd <= 0
            out.append((1 if up else 0, 1 if used and stt not in (0, AB_ABSENT, AB_DEPLOYING) else 0, 0, -1, k))
        return out

    # ------------------------------------------------------------------ the model input and the decision
    def encode(self, F, seat, e=0):
        st, names, own_deck, hand_c = self.state(F, seat, e)
        now = st["tick"]
        E, G, hand, buttons, ready = P.encode(st, names)
        slots = F["own.deck.slot"][e, seat]
        fm = {c: (2 if int(slots[d]) & 2 else 0) for d, c in enumerate(own_deck)}
        H = np.zeros((8, 3), np.int16)
        for k, h in enumerate(hand):
            nm = P.VOCAB[h[0]] if h[0] else None
            H[k] = [h[0], h[1] if h[1] is not None else (2 if fm.get(nm) == 2 else 0), h[2]]
        for k, x in enumerate(buttons):
            H[5 + k] = [x[0], x[1], 0]
        rows = []
        for (tk, mine, nm, f, x, y, _side) in self.mem.history[-HISTORY:]:
            land = tk + LAND
            if not mine and land > now - LAND:
                continue
            rows.append((P.VID.get(nm, 3), f, 1.0 if mine else 0.0, x / 18000, y / 32000, (now - land) / 600, 1.0))
        M = np.array(rows, np.float16).reshape(-1, 7)
        me = st["players"][0]
        cost = [int(c) for c in F["own.hand.cost"][e, seat]]
        A = [hand_c[k] >= 0 and cost[k] * 1000 <= me[0] for k in range(4)]
        Sx = [hand_c[k] >= 0 and self.S.placement(self._name(hand_c[k])) in (2, 4, 5) for k in range(4)]
        X = any(A) and me[0] >= 10000 and not any(h[1] for h in self.mem.history)
        b = {"E": E[None], "N": np.array([len(E)], np.int16), "G": G[None], "H": H[None],
             "M": np.zeros((1, max(1, len(M)), 7), np.float16), "R": np.array([ready], np.int8),
             "A": np.array([A], bool), "S": np.array([Sx], bool), "X": np.array([X], bool)}
        b["M"][0, :len(M)] = M
        return b, st, names

    def can_play(self, F, seat, e, st):
        """RoyaleFish's rl_env.Battle.can_play: nothing waiting, and a card or an ability affordable."""
        if int(F["own.pending.count"][e, seat]) > 0 or (F["own.ability.command_ticks"][e, seat] > 0).any():
            return False
        me = st["players"][0]
        cost = [int(c) for c in F["own.hand.cost"][e, seat]]
        hand = [int(c) for c in F["own.hand.card"][e, seat]]
        if any(hand[k] >= 0 and cost[k] <= me[0] // 1000 for k in range(4)):
            return True
        return any(r[0] and r[2] * 1000 <= me[0] for r in me[5])

    def act(self, F, seat: int, mask: np.ndarray, e: int = 0, first_ability: int = 2305) -> int:
        """The crforge action for this seat at this view: 0 (wait), a play, or an ability."""
        self.update_memory(F, seat, e)
        tick = int(F["game.tick"][e])
        if tick % DECISION_TICKS:
            return 0
        self.stats["decisions"] += 1
        b, st, names = self.encode(F, seat, e)
        self.last_input = b
        if not self.can_play(F, seat, e, st):
            self.stats["waits"] += 1
            return 0
        c, cell = self.sample(b, mask, st, first_ability)
        self.stats["model_calls"] += 1
        if c < 0:
            self.stats["waits"] += 1
            return 0
        if c < 4:
            hand = F["own.hand.card"][e, seat]
            name = self._name(int(hand[c]))
            form = int(F["own.hand.form"][e, seat, c])
            cx, cy = cell % 18, cell // 18
            self.mem.tentative = (tick, name, form, cx * 1000 + 500, cy * 1000 + 500)
            self.stats["plays"] += 1
            return 1 + c * 576 + cell
        k = st["players"][0][5][c - 4][4] if c - 4 < len(st["players"][0][5]) else 0
        self.stats["abilities"] += 1
        return first_ability + int(k)

    def sample(self, b, mask, st, first_ability):
        """RoyaleFish's league_common._act for one item, with its own masks (A, S, X) and the seat's legal mask
        added to them: a hand slot the crforge mask closes is not affordable (A), and a cell it closes is not
        offered (cell mode "crforge"). The draws use this adapter's own generator, so a fixed seed repeats a game."""
        import torch
        import torch.nn.functional as Fn
        from league_common import own_mask
        model = self.model
        A = b["A"].copy()
        open_tiles = mask[1:first_ability].reshape(4, 576).astype(bool)
        slot_open = open_tiles.any(1)
        if (A[0] & ~slot_open).any():
            self.stats["masked_slots"] += 1
        A[0] &= slot_open
        ready = int(b["R"][0])
        n_btn = len(st["players"][0][5])
        ab_open = mask[first_ability:first_ability + 2].astype(bool)
        R = 0
        for k in range(min(3, n_btn)):
            slot = st["players"][0][5][k][4]
            if ready & (1 << k) and slot < len(ab_open) and ab_open[slot]:
                R |= 1 << k
        with torch.no_grad():
            f = lambda a, ty: torch.as_tensor(a).to(ty)  # noqa: E731
            E = f(b["E"][:, : max(1, int(b["N"].max()))].astype(np.float32), torch.float32)
            M = f(b["M"].astype(np.float32), torch.float32)
            h, lp, v = model(E, f(b["N"].astype(np.int64), torch.long), f(b["G"], torch.float32), f(b["H"].astype(np.int64), torch.long),
                             M, f(np.array([R], np.int64), torch.long), f(A, torch.bool))
            lp = lp.clone()
            if b["X"][0] and A[0].any():
                lp[:, 0] = -1e4; lp[:, 5:] = -1e4
                self.stats["forced"] += 1
            for k in range(3):        # an ability button that is not ready is no choice (as RoyaleSim refuses it)
                if not R & (1 << k):
                    lp[:, 5 + k] = -1e4
            c = int(torch.multinomial(lp.float().exp()[0] / lp.float().exp()[0].sum(), 1, generator=self.gen)[0])
            if 1 <= c <= 4:
                sl = c - 1
                cm = own_mask("cpu").clone()
                if b["S"][0, sl]:
                    cm[:] = True
                if self.cell_mask == "crforge":
                    legal = torch.as_tensor(open_tiles[sl])
                    if (cm & legal).any():
                        if (cm & ~legal).any():
                            self.stats["masked_cells"] += 1
                        cm &= legal
                logits = model.cell(h, torch.tensor([sl]), cm[None])
                p = Fn.softmax(logits[0].float(), -1)
                cell = int(torch.multinomial(p, 1, generator=self.gen)[0])
                return sl, cell
        return c - 1, 0


READS = (
    "game.tick", "game.overtime", "game.full_bar_ms",
    "own.elixir", "own.hand.card", "own.hand.cost", "own.hand.form", "own.next_card",
    "own.deck.card", "own.deck.slot", "own.deck.evolution",
    "own.pending.count", "own.pending.card", "own.ability.champion", "own.ability.state", "own.ability.command_ticks",
    "own.plays.count", "tower.hp",
    "enemy.seen.card", "enemy.plays.count", "enemy.plays.card", "enemy.plays.form", "enemy.plays.ticks",
    "enemy.plays.x", "enemy.plays.y", "enemy.plays.flags",
    "entity.visible", "entity.id", "entity.kind", "entity.side", "entity.row", "entity.x", "entity.y", "entity.hp",
    "entity.max_hp", "entity.shield", "entity.state", "entity.flags", "entity.deploy_ms", "entity.buff_count",
    "entity.buff", "entity.aim_x", "entity.aim_y", "entity.dx", "entity.dy", "entity.ability_ticks",
)
ABILITY_ACTIVE_TICKS = 60     # RoyaleSim shows ability_active for ~30-100 ticks after an ability runs (probe, 2 Dec); approximate


def load_model():
    """RoyaleFish's B-general-12m-424k, loaded as its own runner loads it (rf_eval/play.py)."""
    import torch
    from league_common import RLB, grow
    torch.set_num_threads(int(os.environ.get("RF_THREADS", "1")))
    meta = json.load(open(RF / "royalefish12m/meta.json"))
    sd = torch.load(os.environ.get("RF_CKPT") or str(RF / "models/B-general-12m-424k.pt"), map_location="cpu", weights_only=True)
    m = RLB(len(meta["vocab"]), meta["units"], meta["g_w"], float(sd["tau"]))
    m.load_state_dict(grow(sd, meta["units"], meta["grow"]))
    m.eval()
    assert meta["vocab"] == P.VOCAB, "RoyaleFish's checkpoint vocabulary differs from royalesim's catalogue"
    return m
