"""Static facts the adapter needs, read once from the game tables folder crforge plays on (16.635.8).

Nothing here is a field of a battle: every value is a fact of the data version, the same for both seats
and every game, like crforge's own row facts. Read from the tables JSON the crforge build writes.

- card_rows[card]: every entity row (character, building, projectile, area effect) a card's play can
  bring onto the field, found by following every table reference out of the card's rows (its plain,
  evolved and hero spell rows) without crossing into another card. Inverted to row_cards[row].
- spell_kind[card]: the card's table (spells_characters, spells_buildings, spells_other).
- evo_need[card]: DarkElixirCost of the card's evolved row (<card>_EV1), the plays an evolution takes.
- ability_cost[row]: ManaCost of the ability a champion or hero row names.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

CARD_TABLES = ("spells_characters", "spells_buildings", "spells_other")
FORM_TABLES = ("spells_evolved", "spells_hero_form")
ENTITY_TABLES = ("characters", "buildings", "projectiles", "area_effect_objects")


class StaticFacts:
    def __init__(self, tables: str | Path):
        folder = Path(tables)
        self.tables = {}
        for f in sorted(folder.glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(d, dict) and "rows" in d:
                self.tables[f.stem] = d["rows"]
        self.where = defaultdict(list)
        for t, rows in self.tables.items():
            for k in rows:
                self.where[k].append(t)
        self.cards = sorted({r for t in CARD_TABLES for r in self.tables[t]})
        self.card_table = {r: t for t in CARD_TABLES for r in self.tables[t]}
        self.card_rows_all = set(self.cards) | {r for t in FORM_TABLES for r in self.tables[t]}
        self.form_rows = {c: [r for t in FORM_TABLES for r in self.tables.get(t, {}) if r.startswith(c + "_")] for c in self.cards}
        self.card_rows = {c: self._closure(c) for c in self.cards}
        self.row_cards = defaultdict(set)
        for c, rows in self.card_rows.items():
            for r in rows:
                self.row_cards[r].add(c)
        ev = self.tables.get("spells_evolved", {})
        self.evo_need = {c: int(ev[c + "_EV1"]["columns"].get("DarkElixirCost") or 0)
                         for c in self.cards if c + "_EV1" in ev}
        ab = self.tables.get("character_abilities", {})
        self.ability_cost = {}
        for t in ("characters", "buildings"):
            for name, row in self.tables.get(t, {}).items():
                a = row["columns"].get("Ability")
                if a and a in ab:
                    self.ability_cost[name] = int(ab[a]["columns"].get("ManaCost") or 0)
        self.entity_table = {r: t for t in ENTITY_TABLES for r in self.tables.get(t, {})}
        # primary[card]: the rows a plain play of the card puts down itself (SummonCharacter, or its projectile's
        # SpawnCharacter: GoblinBarrel's Goblins). A play's form reaches these, not their death spawns.
        self.primary = {}
        for c in self.cards:
            cols = self.tables[self.card_table[c]][c]["columns"]
            rows = {cols.get("SummonCharacter") or "", cols.get("SummonCharacterSecond") or ""}
            pr = cols.get("Projectile") or ""
            if pr in self.tables.get("projectiles", {}):
                rows.add(self.tables["projectiles"][pr]["columns"].get("SpawnCharacter") or "")
            self.primary[c] = {r for r in rows if r}
        self.referrers = defaultdict(set)       # row -> rows whose columns name it (Name columns aside)
        for t, rows in self.tables.items():
            for k, row in rows.items():
                for c, v in row.get("columns", {}).items():
                    if c != "Name":
                        for r in self._refs(v):
                            if r != k:
                                self.referrers[r].add(k)

    def _refs(self, v):
        if isinstance(v, str):
            for s in {v, *[x.strip() for x in v.split(",")]}:
                if s in self.where:
                    yield s
        elif isinstance(v, list):
            for x in v:
                yield from self._refs(x)
        elif isinstance(v, dict):
            for x in v.values():
                yield from self._refs(x)

    def _closure(self, card: str) -> set[str]:
        seen, stack, out = set(), [card, *self.form_rows.get(card, [])], set()
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            for t in self.where[n]:
                if t in ENTITY_TABLES:
                    out.add(n)
                row = self.tables[t][n]
                for r in self._refs(row.get("columns", row)):
                    # never cross into another card's spell rows (a Mirror, a Clone, a variant naming a card)
                    if r in self.card_rows_all and r != card and not r.startswith(card + "_"):
                        # a unit another card also names (a Furnace's Fire Spirits): the unit itself, nothing past it
                        if any(t2 in ENTITY_TABLES for t2 in self.where[r]):
                            out.add(r)
                        continue
                    stack.append(r)
        return out

    def card_of_row(self, row: str, deck: list[str], recent: list[str], _depth: int = 0) -> str | None:
        """The card of `deck` an entity row comes from: the card whose own row it is, else the one candidate,
        else the candidate played most recently (`recent`, newest first), else the first candidate in deck order.
        Rows no table reference reaches (units the battle code spawns by name: Ghost_EV1_Summon_Left,
        Graveyard_rework_Skeleton, IceWizardHero_IceCube, Wallbreaker_mini) fall back to the deck card the row's
        name starts with, then to the card of a row that names it."""
        cands = [c for c in deck if c in self.row_cards.get(row, ())]
        if not cands:
            pre = [c for c in deck if c and (row.startswith(c) or (c.endswith("s") and row.startswith(c[:-1])))]
            if pre:
                return max(pre, key=len)
            if _depth < 3:
                for ref in sorted(self.referrers.get(row, ())):
                    c = self.card_of_row(ref, deck, recent, _depth + 1)
                    if c is not None:
                        return c
            stem = row.split("_")[0]          # SpearGoblin_Dummy: the GoblinHut's GoblinHut_Rework_SpearGoblin
            if _depth == 0 and len(stem) >= 5:
                near = [c for c in deck if c and any(stem in r for r in self.card_rows.get(c, ()))]
                if near:
                    return near[0]
            return None
        if row in cands:
            return row
        base = row.split("_EV1")[0].replace("Hero", "")
        if base in cands:
            return base
        if len(cands) == 1:
            return cands[0]
        for c in recent:
            if c in cands:
                return c
        return cands[0]

