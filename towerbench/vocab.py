"""Vocabulary translation for bots trained on another crforge data version.

crforge numbers every row name of a data version's tables in one sorted list (its vocabulary), and
an observation refers to cards and entities by that number. The numbering holds only within one
data version: a row added or removed by another version moves every later name's id (crforge
``env/.../Vocabulary.java``). Between 16.635.8 and 17.456.261209, 119 of the 120 cards of the deck
pool change id, and even 17.456.261206 and 261209 differ by two names, which moves 1,284 ids.

A bot trained on another data version therefore reads the wrong cards and units in TowerBench's
battles, which run on ``rules.GAME_DATA``. A roster entry's ``"vocabulary": "<data version>"`` says
which numbering the bot was trained on; the runner then wraps the bot in :class:`VocabRemap`, which
rewrites every vocabulary-id field of the observation (the hand, the next card, the deck, the
enemy's cards seen and played, the waiting commands' cards, the queue, a champion slot, each
entity's row) from the battle's numbering to the bot's, by name, before the bot reads it.

Only the numbering changes: the battle still runs on ``rules.GAME_DATA``'s tables and card stats,
the same for every bot. A name the bot's version lacks is given the id ``len(bot vocabulary)``, one
past its last, which the bot never saw in training. The name lists are in
``pool/vocabularies/<data version>.json``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .bots import Bot

PKG_VOCAB_DIR = Path(__file__).resolve().parent / "data" / "vocabularies"
VOCAB_DIR = Path(__file__).resolve().parent.parent / "pool" / "vocabularies"

# crforge_env.schema._ID_HEADER_FIELDS / _ID_ENTITY_FIELDS (schema 4): the fields holding a
# vocabulary id, -1 for none.
ID_HEADER_FIELDS = ("hand_card", "next_card", "deck", "enemy_seen", "pending_card",
                    "ability_champion", "enemy_play_card", "enemy_play_cast", "queue")
ID_ENTITY_FIELDS = ("row",)


def names_sha256(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def load_vocabulary(data_version: str) -> dict:
    """A data version's vocabulary file: ``data_version``, ``content_sha``, ``names_sha256``,
    ``names``; the names are checked against their hash."""
    path = PKG_VOCAB_DIR / f"{data_version}.json"
    if not path.exists():
        path = VOCAB_DIR / f"{data_version}.json"
    if not path.exists():
        raise FileNotFoundError(f"no vocabulary for data version {data_version} at {path}")
    voc = json.loads(path.read_text(encoding="utf-8"))
    if voc["data_version"] != data_version or names_sha256(voc["names"]) != voc["names_sha256"]:
        raise ValueError(f"{path} does not hold data version {data_version}'s names")
    return voc


def id_positions(schema) -> np.ndarray:
    """Every index of a seat observation that holds a vocabulary id: the id header fields and
    the id column of every entity row slot (written or not)."""
    pos = [i for f in ID_HEADER_FIELDS if f in schema.header for i in schema.header[f]]
    for f in ID_ENTITY_FIELDS:
        col = schema.entity[f]
        pos += [schema.header_ints + k * schema.entity_ints + col for k in range(schema.max_entities)]
    return np.array(sorted(set(pos)), np.int64)


# Proxies for cards and units a bot of an older version never saw (Axiom's rule, research runs, lab only):
# the Barbarian King is read as a Skeleton King (with the Barbarian King's true HP, which the observation
# carries), the evolved Archer Queen as an Archer Queen and her two Rangers as Archers. Applied even where
# the older numbering lists the name (crforge lists rows the game had not released, which no bot trained on).
PROXIES = {
    "17.456": {"BarbarianKing": "SkeletonKing", "ArcherQueen_EV1": "ArcherQueen",
               "ArcherQueen_EV1_Ranger": "Archer", "ArcherQueen_EV1_Arrow": "ArcherQueenArrow",
               "ArcherQueen_EV1_Ranger_Arrow": "ArcherArrow",
               # Spirit Empress (Season 90): mounted 6-elixir flying ranged form -> Electro Dragon,
               # dismounted 3-elixir fast short-range ground form -> Bandit (internal name Assassin)
               "MergeMaiden_Mounted": "ElectroDragon", "MergeMaidenProjectile_Mounted": "ElectroDragonProjectile",
               "MergeMaiden_Normal": "Assassin"},
}


# Cards whose slot form (evolution / hero) a bot of an older version is not told about: the evolved Archer
# Queen is played to it as a plain Archer Queen.
UNFORMED = {"17.456": {"ArcherQueen"}}


def unformed_for(source_version: str | None, target_version: str | None) -> set[str]:
    if not source_version or not target_version or source_version == target_version:
        return set()
    return {n for p, names in UNFORMED.items()
            if source_version.startswith(p) and not target_version.startswith(p) for n in names}


def proxies_for(source_version: str | None, target_version: str | None) -> dict[str, str]:
    """The proxies a bot of ``target_version`` gets in battles of ``source_version``."""
    if not source_version or not target_version or source_version == target_version:
        return {}
    out = {}
    for prefix, table in PROXIES.items():
        if source_version.startswith(prefix) and not target_version.startswith(prefix):
            out.update(table)
    return out


def translation(source: list[str], target: list[str], proxies: dict[str, str] | None = None
                ) -> tuple[np.ndarray, list[str]]:
    """The id of each source name in the target numbering (``len(target)`` for a name the target
    lacks), and the names it lacks. A name in ``proxies`` is read as its proxy."""
    tid = {n: i for i, n in enumerate(target)}
    proxies = proxies or {}
    src = [proxies.get(n, n) for n in source]
    missing = [n for n in src if n not in tid]
    return np.array([tid.get(n, len(target)) for n in src], np.int64), missing


class _VectorView:
    """The vector as the wrapped bot sees it: the real one, but with the observations rewritten
    into its numbering and its own vocabulary."""

    def __init__(self, vector, voc: dict):
        self._vector = vector
        self.observations = None
        self.vocabulary = list(voc["names"])
        self._ids = {name: i for i, name in enumerate(self.vocabulary)}
        self.vocabulary_size = len(self.vocabulary)
        self.data_version = voc["data_version"]
        self.content_sha = voc.get("content_sha")
        # some adapters read the names from the metadata (FirstLight): give them the bot's numbering there too
        meta = dict(getattr(vector, "metadata", None) or {})
        if isinstance(meta.get("vocabulary"), dict):
            meta["vocabulary"] = dict(meta["vocabulary"], names=list(voc["names"]))
        self.metadata = meta

    def card_id(self, name: str) -> int:
        if name not in self._ids:
            raise KeyError(f"the tables have no row named {name}")
        return self._ids[name]

    def __getattr__(self, name):
        return getattr(self._vector, name)


class VocabRemap(Bot):
    """Wraps a bot trained on another data version's numbering (see the module docstring)."""

    def __init__(self, inner: Bot, data_version: str):
        if getattr(inner, "needs_fields", False):
            raise ValueError("a bot that reads the field export can't be given another numbering")
        self.inner = inner
        self.voc = load_vocabulary(data_version)
        self.max_batch = getattr(inner, "max_batch", None)
        self.missing: list[str] = []

    def bind(self, vector, registry=None, oracle=None):
        self.real = vector
        self.proxies = proxies_for(getattr(vector, "data_version", None), self.voc["data_version"])
        self.lut, self.missing = translation(list(vector.vocabulary), self.voc["names"], self.proxies)
        self.pos = id_positions(vector.schema)
        self.view = _VectorView(vector, self.voc)
        self._buf = np.zeros(vector.observations.shape, dtype=vector.observations.dtype)
        self._buf_ro = self._buf.view()
        self._buf_ro.flags.writeable = False
        self._translate_all()
        self.view.observations = self._buf_ro
        if oracle is not None:
            self.inner.bind(self.view, registry, oracle)
        else:
            self.inner.bind(self.view, registry)

    def _remap_rows(self, rows: np.ndarray) -> np.ndarray:
        ids = rows[..., self.pos]
        ok = (ids >= 0) & (ids < len(self.lut))
        ids[ok] = self.lut[ids[ok]]
        rows[..., self.pos] = ids
        return rows

    def _translate_all(self) -> None:
        np.copyto(self._buf, self.real.observations)
        self._remap_rows(self._buf)

    def _translate_rows(self, envs, seats) -> None:
        rows = np.array(self.real.observations[envs, seats], copy=True)
        self._buf[envs, seats] = self._remap_rows(rows)

    def begin(self, env, seat, game):
        self._translate_rows(np.array([env], dtype=np.int32), np.array([seat], dtype=np.int32))
        if self.proxies:
            from dataclasses import replace
            uf = unformed_for(self.real.data_version, self.voc["data_version"])
            slots = tuple(0 if n in uf else f for n, f in zip(game.deck, game.slots))
            game = replace(game, deck=tuple(self.proxies.get(n, n) for n in game.deck), slots=slots)
        self.inner.begin(env, seat, game)

    def act(self, envs, seats):
        self._translate_rows(envs, seats)
        out = self.inner.act(envs, seats)
        self.row_errors = getattr(self.inner, "row_errors", [])
        return out

    def end(self, env, seat):
        self._buf[env, seat] = 0
        self.inner.end(env, seat)

    def game_stats(self, env, seat):
        return self.inner.game_stats(env, seat)

    def describe(self) -> dict[str, Any]:
        d = dict(self.inner.describe() or {})
        d["vocabulary_remap"] = {"from": self.real.data_version, "to": self.voc["data_version"],
                                 "names_sha256": self.voc["names_sha256"],
                                 "names_missing_in_target": len(self.missing), "proxies": self.proxies}
        return d
