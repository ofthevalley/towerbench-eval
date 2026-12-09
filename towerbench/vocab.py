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


def translation(source: list[str], target: list[str]) -> tuple[np.ndarray, list[str]]:
    """The id of each source name in the target numbering (``len(target)`` for a name the target
    lacks), and the names it lacks."""
    tid = {n: i for i, n in enumerate(target)}
    missing = [n for n in source if n not in tid]
    return np.array([tid.get(n, len(target)) for n in source], np.int64), missing


class _VectorView:
    """The vector as the wrapped bot sees it: the real one, but with the observations rewritten
    into its numbering and its own vocabulary."""

    def __init__(self, vector, voc: dict):
        self._vector = vector
        self.observations = None
        self.vocabulary = list(voc["names"])
        self.vocabulary_size = len(self.vocabulary)
        self.data_version = voc["data_version"]
        self.content_sha = voc.get("content_sha")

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

    def bind(self, vector, registry=None):
        self.real = vector
        self.lut, self.missing = translation(list(vector.vocabulary), self.voc["names"])
        self.pos = id_positions(vector.schema)
        self.view = _VectorView(vector, self.voc)
        self.view.observations = self._translate()
        self.inner.bind(self.view, registry)

    def _translate(self) -> np.ndarray:
        obs = np.array(self.real.observations, copy=True)
        ids = obs[..., self.pos]
        ok = (ids >= 0) & (ids < len(self.lut))
        ids[ok] = self.lut[ids[ok]]
        obs[..., self.pos] = ids
        return obs

    def begin(self, env, seat, game):
        self.inner.begin(env, seat, game)

    def act(self, envs, seats):
        self.view.observations = self._translate()
        out = self.inner.act(envs, seats)
        self.row_errors = getattr(self.inner, "row_errors", [])
        return out

    def end(self, env, seat):
        self.inner.end(env, seat)

    def game_stats(self, env, seat):
        return self.inner.game_stats(env, seat)

    def describe(self) -> dict[str, Any]:
        d = dict(self.inner.describe() or {})
        d["vocabulary_remap"] = {"from": self.real.data_version, "to": self.voc["data_version"],
                                 "names_sha256": self.voc["names_sha256"],
                                 "names_missing_in_target": len(self.missing)}
        return d
