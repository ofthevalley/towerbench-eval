"""Standardized Clash Royale deck specification, parsing, and validation.

Accepted input formats (auto-detected by :func:`Deck.parse` / :func:`load_deck`):

1. **Native crforge deck JSON / dict** (primary)::

       {
         "name": "Hog 2.6",
         "cards": ["Cannon", "Musketeer", "Ice Golem", "Fireball", "Hog Rider", "Ice Spirit", "Skeletons", "The Log"],
         "slots": ["evo", "evo", "hero", "normal", "normal", "normal", "normal", "normal"],
         "tower": "Tower Princess"
       }

   Card names may be either ``crforge`` table row names (``"Log"``, ``"MiniPekka"``) or standard
   English display names (``"The Log"``, ``"Mini P.E.K.K.A"``). ``slots`` entries may be strings
   (``"normal"``, ``"evo"``, ``"hero"``) or integer flags (``0``, ``1``, ``2``).

2. **Official Supercell / RoyaleAPI deck-share link**::

       https://link.clashroyale.com/en/?clashroyale://copyDeck?deck=27000000;26000014;...&slots=1;1;2;0;0;0;0;0&tt=159000000

3. **Official Supercell Clash Royale API deck JSON**::

       {"cards": [{"id": 27000000, "name": "Cannon", "evolutionLevel": 1}, ...],
        "supportCards": [{"id": 159000000, "name": "Tower Princess"}]}
"""
from __future__ import annotations

import json
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Standard Supercell English display names -> crforge table row names.
DISPLAY_TO_ROW: dict[str, str] = {
    "Archer Queen": "ArcherQueen",
    "Archers": "Archer",
    "Baby Dragon": "BabyDragon",
    "Bandit": "Assassin",
    "Barbarian Barrel": "BarbLog",
    "Barbarian King": "BarbarianKing",
    "Battle Healer": "BattleHealer",
    "Battle Ram": "BattleRam",
    "Bomb Tower": "BombTower",
    "Boss Bandit": "BossBandit",
    "Cannon Cart": "MovingCannon",
    "Dark Prince": "DarkPrince",
    "Dart Goblin": "BlowdartGoblin",
    "Electro Dragon": "ElectroDragon",
    "Electro Giant": "ElectroGiant",
    "Electro Spirit": "ElectroSpirit",
    "Electro Wizard": "ElectroWizard",
    "Elite Barbarians": "AngryBarbarians",
    "ElixirCollector": "Elixir Collector",
    "Elixir Collector": "Elixir Collector",
    "Elixir Golem": "ElixirGolem",
    "Executioner": "AxeMan",
    "Fire Spirit": "FireSpirits",
    "Flying Machine": "DartBarrell",
    "Furnace": "FirespiritHut",
    "Giant Skeleton": "GiantSkeleton",
    "Giant Snowball": "Snowball",
    "Goblin Barrel": "GoblinBarrel",
    "Goblin Cage": "GoblinCage",
    "Goblin Curse": "GoblinCurse",
    "Goblin Demolisher": "GoblinDemolisher",
    "Goblin Drill": "GoblinDrill",
    "Goblin Gang": "GoblinGang",
    "Goblin Giant": "GoblinGiant",
    "Goblin Hut": "GoblinHut",
    "Goblin Machine": "GoblinMachine",
    "Golden Knight": "GoldenKnight",
    "Guards": "SkeletonWarriors",
    "Heal Spirit": "Heal",
    "Hog Rider": "HogRider",
    "Ice Golem": "IceGolemite",
    "Ice Spirit": "IceSpirits",
    "Ice Wizard": "IceWizard",
    "Inferno Dragon": "InfernoDragon",
    "Inferno Tower": "InfernoTower",
    "Lava Hound": "LavaHound",
    "Little Prince": "LittlePrince",
    "Lumberjack": "RageBarbarian",
    "Magic Archer": "EliteArcher",
    "Mega Knight": "MegaKnight",
    "Mega Minion": "MegaMinion",
    "Mighty Miner": "MightyMiner",
    "Mini P.E.K.K.A": "MiniPekka",
    "Minion Giant": "MinionGiant",
    "Minion Horde": "MinionHorde",
    "Mother Witch": "WitchMother",
    "Night Witch": "DarkWitch",
    "P.E.K.K.A": "Pekka",
    "Ram Rider": "RamRider",
    "Royal Delivery": "RoyalDelivery",
    "Royal Ghost": "Ghost",
    "Royal Giant": "RoyalGiant",
    "Royal Hogs": "RoyalHogs",
    "Royal Recruits": "RoyalRecruits",
    "Rune Giant": "GiantBuffer",
    "Skeleton Army": "SkeletonArmy",
    "Skeleton Barrel": "SkeletonBalloon",
    "Skeleton Dragons": "SkeletonDragons",
    "Skeleton King": "SkeletonKing",
    "Sparky": "ZapMachine",
    "Spear Goblins": "SpearGoblins",
    "Spirit Empress": "MergeMaiden",
    "Suspicious Bush": "SuspiciousBush",
    "The Log": "Log",
    "Three Musketeers": "ThreeMusketeers",
    "Void": "DarkMagic",
    "Wall Breakers": "Wallbreakers",
    "X-Bow": "Xbow",
    "Zappies": "MiniSparkys",
}

TOWER_DISPLAY_TO_ROW: dict[str, str] = {
    "Tower Princess": "King_PrincessTowers",
    "Princess Tower": "King_PrincessTowers",
    "Cannoneer": "King_CannonTowers",
    "Dagger Duchess": "King_KnifeTowers",
    "Royal Chef": "King_ChefTowers",
}

ROW_TO_DISPLAY: dict[str, str] = {v: k for k, v in DISPLAY_TO_ROW.items()}
TOWER_ROW_TO_DISPLAY: dict[str, str] = {
    "King_PrincessTowers": "Tower Princess",
    "King_CannonTowers": "Cannoneer",
    "King_KnifeTowers": "Dagger Duchess",
    "King_ChefTowers": "Royal Chef",
}

_SLOT_STR_MAP = {
    "normal": "normal", "none": "normal", "0": "normal", "": "normal",
    "evo": "evo", "evolution": "evo", "1": "evo",
    "hero": "hero", "champion": "hero", "2": "hero",
}


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.strip().lower())


_NORM_DISPLAY_TO_ROW = {_norm_key(k): v for k, v in DISPLAY_TO_ROW.items()}
_NORM_TOWER_TO_ROW = {_norm_key(k): v for k, v in TOWER_DISPLAY_TO_ROW.items()}


def normalize_slot(val: Any) -> str:
    """Normalize a slot form value (``"normal"|"evo"|"hero"`` or ``0|1|2``)."""
    if isinstance(val, bool):
        return "evo" if val else "normal"
    if isinstance(val, (int, float)):
        iv = int(val)
        if iv == 0:
            return "normal"
        if iv == 1:
            return "evo"
        if iv == 2:
            return "hero"
        raise ValueError(f"unsupported numeric slot flag: {val!r} (expected 0, 1, or 2)")
    key = str(val).strip().lower()
    if key in _SLOT_STR_MAP:
        return _SLOT_STR_MAP[key]
    raise ValueError(f"unsupported slot form: {val!r} (expected 'normal', 'evo', or 'hero')")


class TableCatalog:
    """Card, Evolution, Hero, and Tower-Troop index loaded directly from a ``crforge`` tables dir."""

    def __init__(self, tables_dir: str | Path):
        self.tables_dir = Path(tables_dir)
        self.cards: set[str] = set()
        self.scid_to_card: dict[int, str] = {}
        self.card_to_scid: dict[str, int] = {}
        self.norm_to_card: dict[str, str] = {}
        self.evo_cards: set[str] = set()
        self.hero_cards: set[str] = set()
        self.towers: set[str] = set()
        self.scid_to_tower: dict[int, str] = {}
        self.norm_to_tower: dict[str, str] = {}
        self.data_version: str | None = None
        self._load()

    def _load(self) -> None:
        for fn in ("spells_characters.json", "spells_buildings.json", "spells_other.json"):
            p = self.tables_dir / fn
            if not p.exists():
                continue
            data = json.loads(p.read_text(encoding="utf-8"))
            if self.data_version is None and data.get("version"):
                self.data_version = str(data["version"])
            tid = int(data["id"])
            for row_name, entry in data.get("rows", {}).items():
                idx = int(entry["index"])
                scid = tid * 1_000_000 + idx
                self.cards.add(row_name)
                self.scid_to_card[scid] = row_name
                self.card_to_scid[row_name] = scid
                self.norm_to_card[_norm_key(row_name)] = row_name

        ev_p = self.tables_dir / "spells_evolved.json"
        if ev_p.exists():
            data = json.loads(ev_p.read_text(encoding="utf-8"))
            for row_name, entry in data.get("rows", {}).items():
                cols = entry.get("columns", {})
                if cols.get("NotInUse"):
                    continue
                base = row_name[:-4] if row_name.endswith("_EV1") else row_name
                if base in self.cards:
                    self.evo_cards.add(base)

        hr_p = self.tables_dir / "spells_hero_form.json"
        if hr_p.exists():
            data = json.loads(hr_p.read_text(encoding="utf-8"))
            for row_name, entry in data.get("rows", {}).items():
                cols = entry.get("columns", {})
                if cols.get("NotInUse"):
                    continue
                base = row_name[:-5] if row_name.endswith("_hero") else row_name
                if base in self.cards:
                    self.hero_cards.add(base)

        sc_p = self.tables_dir / "support_cards.json"
        if sc_p.exists():
            data = json.loads(sc_p.read_text(encoding="utf-8"))
            tid = int(data["id"])
            for row_name, entry in data.get("rows", {}).items():
                scid = tid * 1_000_000 + int(entry["index"])
                self.towers.add(row_name)
                self.scid_to_tower[scid] = row_name
                self.norm_to_tower[_norm_key(row_name)] = row_name

    def resolve_card(self, card: str | int) -> str:
        if isinstance(card, int) or (isinstance(card, str) and card.isdigit()):
            scid = int(card)
            if scid in self.scid_to_card:
                return self.scid_to_card[scid]
            raise ValueError(f"unknown Supercell card ID {scid} in tables {self.tables_dir}")
        name = str(card).strip()
        if name in self.cards:
            return name
        if name in DISPLAY_TO_ROW and DISPLAY_TO_ROW[name] in self.cards:
            return DISPLAY_TO_ROW[name]
        nk = _norm_key(name)
        if nk in _NORM_DISPLAY_TO_ROW and _NORM_DISPLAY_TO_ROW[nk] in self.cards:
            return _NORM_DISPLAY_TO_ROW[nk]
        if nk in self.norm_to_card:
            return self.norm_to_card[nk]
        raise ValueError(f"unknown card {card!r} in crforge tables {self.tables_dir}")

    def resolve_tower(self, tower: str | int) -> str:
        if isinstance(tower, int) or (isinstance(tower, str) and tower.isdigit()):
            scid = int(tower)
            if scid in self.scid_to_tower:
                return self.scid_to_tower[scid]
            raise ValueError(f"unknown Supercell tower ID {scid} in tables {self.tables_dir}")
        name = str(tower).strip()
        if name in self.towers:
            return name
        if name in TOWER_DISPLAY_TO_ROW and TOWER_DISPLAY_TO_ROW[name] in self.towers:
            return TOWER_DISPLAY_TO_ROW[name]
        nk = _norm_key(name)
        if nk in _NORM_TOWER_TO_ROW and _NORM_TOWER_TO_ROW[nk] in self.towers:
            return _NORM_TOWER_TO_ROW[nk]
        if nk in self.norm_to_tower:
            return self.norm_to_tower[nk]
        raise ValueError(f"unknown tower troop {tower!r} in crforge tables {self.tables_dir}")


def _resolve_card_without_tables(card: str | int) -> str:
    if isinstance(card, int) or (isinstance(card, str) and card.isdigit()):
        raise ValueError(f"numeric card ID {card} requires crforge tables to resolve")
    name = str(card).strip()
    if name in DISPLAY_TO_ROW:
        return DISPLAY_TO_ROW[name]
    nk = _norm_key(name)
    if nk in _NORM_DISPLAY_TO_ROW:
        return _NORM_DISPLAY_TO_ROW[nk]
    return name


def _resolve_tower_without_tables(tower: str | int) -> str:
    if isinstance(tower, int) or (isinstance(tower, str) and tower.isdigit()):
        if int(tower) == 159000000:
            return "King_PrincessTowers"
        if int(tower) == 159000001:
            return "King_CannonTowers"
        if int(tower) == 159000002:
            return "King_KnifeTowers"
        if int(tower) == 159000004:
            return "King_ChefTowers"
        raise ValueError(f"unknown tower ID {tower}")
    name = str(tower).strip()
    if name in TOWER_DISPLAY_TO_ROW:
        return TOWER_DISPLAY_TO_ROW[name]
    nk = _norm_key(name)
    if nk in _NORM_TOWER_TO_ROW:
        return _NORM_TOWER_TO_ROW[nk]
    return name


@dataclass(frozen=True)
class Deck:
    """Canonical immutable Clash Royale deck normalized to ``crforge`` row names."""

    cards: tuple[str, ...]
    slots: tuple[str, ...] = ("normal",) * 8
    tower: str = "King_PrincessTowers"
    name: str = "custom"
    slug: str | None = None

    def __post_init__(self) -> None:
        if len(self.cards) != 8:
            raise ValueError(f"a Clash Royale deck must have exactly 8 cards, got {len(self.cards)}")
        if len(self.slots) != 8:
            raise ValueError(f"slots must have length 8, got {len(self.slots)}")
        if len(set(self.cards)) != 8:
            raise ValueError(f"deck contains duplicate cards: {self.cards}")
        for s in self.slots:
            if s not in ("normal", "evo", "hero"):
                raise ValueError(f"invalid slot form {s!r}")

    def validate(self, tables: str | Path | TableCatalog, *, strict_forms: bool = False) -> None:
        """Validate all cards and tower troop against ``crforge`` tables.

        By default ``strict_forms=False`` matches Clash Royale / ``crforge`` deck-tray semantics
        (cards without an Evolution/Hero form in an Evo/Hero tray slot still play normally).
        Set ``strict_forms=True`` to reject tray slots whose card lacks that form.
        """
        cat = tables if isinstance(tables, TableCatalog) else TableCatalog(tables)
        for card, form in zip(self.cards, self.slots):
            if card not in cat.cards:
                raise ValueError(f"card {card!r} not found in crforge tables {cat.tables_dir}")
            if strict_forms:
                if form == "evo" and cat.evo_cards and card not in cat.evo_cards:
                    raise ValueError(f"card {card!r} has no Evolution form in tables {cat.tables_dir}")
                if form == "hero" and cat.hero_cards and card not in cat.hero_cards:
                    raise ValueError(f"card {card!r} has no Hero form in tables {cat.tables_dir}")
        if cat.towers and self.tower not in cat.towers:
            raise ValueError(f"tower troop {self.tower!r} not found in crforge tables {cat.tables_dir}")

    def canonical_key(self) -> tuple[tuple[tuple[str, str], ...], str]:
        """Order-independent canonical identity ``(sorted (card, slot) pairs, tower)``."""
        return (tuple(sorted(zip(self.cards, self.slots))), self.tower)

    def to_pool_entry(self, deck_id: int | str = "custom") -> dict[str, Any]:
        """Convert to the pool-entry dictionary consumed by :func:`towerbench.runner.deck_setup`."""
        return {
            "id": deck_id,
            "name": self.name,
            "slug": self.slug or self.name,
            "cards": [ROW_TO_DISPLAY.get(c, c) for c in self.cards],
            "forms": list(self.slots),
            "tower": TOWER_ROW_TO_DISPLAY.get(self.tower, self.tower),
            "crforge": {
                "cards": list(self.cards),
                "forms": list(self.slots),
                "tower": self.tower,
            },
        }

    def to_crforge_json(self) -> dict[str, Any]:
        """Serialize in the native ``crforge`` deck JSON format."""
        return {
            "name": self.name,
            "cards": list(self.cards),
            "slots": list(self.slots),
            "tower": self.tower,
        }

    @classmethod
    def from_share_url(cls, url: str, *, tables: str | Path | TableCatalog | None = None,
                       name: str = "custom") -> Deck:
        """Parse an official Supercell / RoyaleAPI ``copyDeck`` share link."""
        raw = url.strip()
        # Handle wrapped links like https://link.clashroyale.com/en/?clashroyale://copyDeck?deck=...
        inner = raw
        if "copyDeck?" in raw:
            inner = raw.split("copyDeck?", 1)[1]
        elif "?" in raw:
            inner = raw.split("?", 1)[1]
        qs = urllib.parse.parse_qs(inner)
        deck_param = qs.get("deck", [""])[0]
        if not deck_param:
            raise ValueError(f"missing 'deck' parameter in share URL: {url!r}")
        card_tokens = [tok for tok in re.split(r"[;,]", deck_param) if tok.strip()]
        if len(card_tokens) != 8:
            raise ValueError(f"expected 8 cards in share URL, got {len(card_tokens)}")

        slots_param = qs.get("slots", [""])[0]
        if slots_param:
            slot_tokens = [tok for tok in re.split(r"[;,]", slots_param) if tok.strip()]
            slots = tuple(normalize_slot(t) for t in slot_tokens)
            if len(slots) < 8:
                slots = slots + ("normal",) * (8 - len(slots))
            slots = slots[:8]
        else:
            slots = ("normal",) * 8

        tt_param = qs.get("tt", ["159000000"])[0]
        cat = tables if isinstance(tables, TableCatalog) else (TableCatalog(tables) if tables else None)
        if cat is not None:
            cards = tuple(cat.resolve_card(int(tok)) for tok in card_tokens)
            tower = cat.resolve_tower(int(tt_param))
        else:
            cards = tuple(_resolve_card_without_tables(int(tok)) for tok in card_tokens)
            tower = _resolve_tower_without_tables(int(tt_param))
        deck = cls(cards=cards, slots=slots, tower=tower, name=name)
        if cat is not None:
            deck.validate(cat)
        return deck

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, tables: str | Path | TableCatalog | None = None) -> Deck:
        """Parse either native ``crforge`` JSON, TowerBench pool entry, or Supercell CR API JSON."""
        cat = tables if isinstance(tables, TableCatalog) else (TableCatalog(tables) if tables else None)
        resolve_c = cat.resolve_card if cat is not None else _resolve_card_without_tables
        resolve_t = cat.resolve_tower if cat is not None else _resolve_tower_without_tables

        # 1. Pool-entry style with explicit crforge block
        if isinstance(data.get("crforge"), dict):
            cf = data["crforge"]
            cards = tuple(resolve_c(c) for c in cf["cards"])
            slots = tuple(normalize_slot(s) for s in cf.get("forms", cf.get("slots", ("normal",) * 8)))
            tower = resolve_t(cf.get("tower", "King_PrincessTowers"))
            deck = cls(cards=cards, slots=slots, tower=tower,
                       name=str(data.get("name") or data.get("slug") or "custom"),
                       slug=data.get("slug"))
            if cat is not None:
                deck.validate(cat)
            return deck

        raw_cards = data.get("cards")
        if not isinstance(raw_cards, list) or len(raw_cards) != 8:
            raise ValueError(f"deck JSON must contain a list of 8 cards, got {type(raw_cards).__name__}")

        # 2. Supercell Official API JSON: cards is list of dicts {id, name, evolutionLevel}
        if raw_cards and isinstance(raw_cards[0], dict):
            cards_list: list[str] = []
            slots_list: list[str] = []
            for item in raw_cards:
                key = item.get("id") if (cat is not None and item.get("id") is not None) else item.get("name")
                if key is None:
                    raise ValueError(f"card object missing 'id' and 'name': {item!r}")
                cards_list.append(resolve_c(key))
                if "slot" in item:
                    slots_list.append(normalize_slot(item["slot"]))
                elif item.get("hero"):
                    slots_list.append("hero")
                elif item.get("evo"):
                    slots_list.append("evo")
                elif "evolutionLevel" in item:
                    el = int(item["evolutionLevel"])
                    slots_list.append("hero" if el >= 2 else ("evo" if el == 1 else "normal"))
                else:
                    slots_list.append("normal")
            tower_raw: Any = data.get("tower", "King_PrincessTowers")
            if isinstance(data.get("supportCards"), list) and data["supportCards"]:
                sc0 = data["supportCards"][0]
                tower_raw = sc0.get("id") if (cat is not None and sc0.get("id") is not None) else sc0.get("name", tower_raw)
            deck = cls(
                cards=tuple(cards_list),
                slots=tuple(slots_list),
                tower=resolve_t(tower_raw),
                name=str(data.get("name", "custom")),
                slug=data.get("slug"),
            )
            if cat is not None:
                deck.validate(cat)
            return deck

        # 3. Native crforge deck JSON: cards is list[str], slots/forms is list[str|int], tower is str
        cards = tuple(resolve_c(c) for c in raw_cards)
        raw_slots = data.get("slots", data.get("forms", ("normal",) * 8))
        slots = tuple(normalize_slot(s) for s in raw_slots)
        tower = resolve_t(data.get("tower", "King_PrincessTowers"))
        deck = cls(
            cards=cards,
            slots=slots,
            tower=tower,
            name=str(data.get("name") or data.get("slug") or "custom"),
            slug=data.get("slug"),
        )
        if cat is not None:
            deck.validate(cat)
        return deck

    @classmethod
    def from_json(cls, source: str | Path | dict[str, Any], *,
                  tables: str | Path | TableCatalog | None = None) -> Deck:
        """Load a deck from a JSON file path, JSON string, or Python dict."""
        if isinstance(source, dict):
            return cls.from_dict(source, tables=tables)
        if isinstance(source, Path) or (isinstance(source, str) and not source.lstrip().startswith("{")):
            p = Path(source)
            if not p.exists():
                raise FileNotFoundError(f"deck file not found: {p}")
            return cls.from_dict(json.loads(p.read_text(encoding="utf-8")), tables=tables)
        return cls.from_dict(json.loads(str(source)), tables=tables)

    @classmethod
    def parse(cls, spec: Deck | str | Path | dict[str, Any], *,
              tables: str | Path | TableCatalog | None = None,
              pool_decks: list[dict[str, Any]] | None = None) -> Deck:
        """Auto-detect and parse a Deck from a Deck, dict, JSON path, Supercell share URL, or pool slug."""
        if isinstance(spec, Deck):
            if tables is not None:
                spec.validate(tables)
            return spec
        if isinstance(spec, dict):
            return cls.from_dict(spec, tables=tables)
        if isinstance(spec, Path):
            return cls.from_json(spec, tables=tables)
        s = str(spec).strip()
        if "copyDeck?" in s or s.startswith(("http://", "https://", "clashroyale://")):
            return cls.from_share_url(s, tables=tables)
        if s.startswith("{"):
            return cls.from_json(s, tables=tables)
        p = Path(s)
        if p.exists():
            return cls.from_json(p, tables=tables)
        if pool_decks:
            for d in pool_decks:
                if d.get("slug") == s or str(d.get("id", "")) == s or d.get("name") == s:
                    return cls.from_dict(d, tables=tables)
        raise ValueError(f"could not resolve deck {spec!r} as a JSON file, Supercell share URL, or pool slug")


def load_deck(spec: Deck | str | Path | dict[str, Any], *,
              tables: str | Path | TableCatalog | None = None,
              pool_decks: list[dict[str, Any]] | None = None) -> Deck:
    """Convenience alias for :meth:`Deck.parse`."""
    return Deck.parse(spec, tables=tables, pool_decks=pool_decks)
