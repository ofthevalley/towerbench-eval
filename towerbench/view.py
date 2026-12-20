"""What a bot is given at ``bind``: a read-only view of its own seats, never the battle (spec_v0 §4.3, §4.4).

A :class:`BotView` holds

- ``observations`` and ``masks``, shaped like the vector's (``[battle, seat, ...]``) but filled only on the rows of
  the battles and seats the bot plays; every other row is zero. The runner copies the rows in before each
  decision; the arrays cannot be written through the view;
- the static tables: ``schema``, ``metadata``, ``vocabulary`` (``vocabulary_size``, ``data_version``,
  ``content_sha``, ``vocabulary_hash``), ``buff_names``, ``max_elixir``, ``mask_version``, ``id_version``,
  ``count``, ``card_id()``, ``card_types()``, ``spell_facts()``, ``unit_facts()`` (read once at the vector's card
  level);
- for a bot with ``needs_fields``, ``fields``: the field export block, read-only. The registry it gets refuses a
  field tagged ``hidden`` unless the bot's roster entry lists it in ``hidden_reads`` (each listed read is in the run
  manifest, and the adapter's notes say which part of it the bot may use).

Anything else (the engine, ``fork_from``, ``infos``, the seed, ``save()``) raises AttributeError. This is the
interface, not a sandbox: a bot runs in the runner's process, so the code of every entry is read before it plays.
"""
from __future__ import annotations

import json
from typing import Iterable

import numpy as np

STATIC = ("schema", "vocabulary", "vocabulary_size", "data_version", "content_sha", "vocabulary_hash",
          "buff_names", "max_elixir", "mask_version", "id_version", "count")


def _readonly(a: np.ndarray) -> np.ndarray:
    view = a.view()
    view.flags.writeable = False
    return view


class BotView:
    def __init__(self, vector, fields: bool = False):
        for k in STATIC:
            setattr(self, k, getattr(vector, k, None))
        self.vocabulary = list(self.vocabulary or [])
        self.buff_names = list(self.buff_names or [])
        self.metadata = json.loads(json.dumps(getattr(vector, "metadata", {}) or {}))
        self._ids = {name: i for i, name in enumerate(self.vocabulary)}
        self._level = int(self.metadata.get("config", {}).get("level", 0)) or None
        tables = hasattr(vector, "card_types")  # a stand-in vector may have no tables
        self._card_types = dict(vector.card_types()) if tables else {}
        self._spell_facts = dict(vector.spell_facts()) if tables else {}
        self._unit_facts = dict(vector.unit_facts()) if tables else {}
        self._obs = np.zeros(vector.observations.shape, vector.observations.dtype)
        self._masks = np.zeros(vector.masks.shape, vector.masks.dtype)
        self.observations = _readonly(self._obs)
        self.masks = _readonly(self._masks)
        block = getattr(vector, "fields", None)
        self.fields = _readonly(block) if fields and block is not None else None

    # -- filled by the runner -----------------------------------------------------------------
    def _clear(self) -> None:
        self._obs[:] = 0
        self._masks[:] = 0

    def _fill(self, observations: np.ndarray, masks: np.ndarray, envs, seats) -> None:
        self._obs[envs, seats] = observations[envs, seats]
        self._masks[envs, seats] = masks[envs, seats]

    # -- the static tables --------------------------------------------------------------------
    def card_id(self, name: str) -> int:
        if name not in self._ids:
            raise KeyError(f"the tables have no row named {name}")
        return self._ids[name]

    def card_types(self) -> dict:
        return dict(self._card_types)

    def _at_level(self, facts: dict, level: int | None) -> dict:
        if level is not None and level != self._level:
            raise ValueError(f"a bot's view has the facts at the ladder's level {self._level} only, not {level}")
        return dict(facts)

    def spell_facts(self, level: int | None = None) -> dict:
        return self._at_level(self._spell_facts, level)

    def unit_facts(self, level: int | None = None) -> dict:
        return self._at_level(self._unit_facts, level)

    def __getattr__(self, name: str):
        raise AttributeError(f"a bot's view has no {name!r}: a bot gets its seats' observations and masks and the "
                             "static tables, never the battle (spec_v0 §4.4)")


class PublicRegistry:
    """The field registry a ``needs_fields`` bot gets: ``view`` refuses hidden fields not declared in the bot's
    roster entry (``hidden_reads``)."""

    def __init__(self, registry, allowed: Iterable[str] = ()):
        self._registry = registry
        self.allowed = tuple(allowed)
        self.version = getattr(registry, "version", None)

    def field(self, name: str):
        f = self._registry.field(name)
        if getattr(f, "tag", None) == "hidden" and name not in self.allowed:
            raise PermissionError(f"hidden field not declared in the roster entry's hidden_reads: {name!r}")
        return f

    def view(self, block: np.ndarray, names: Iterable[str]):
        names = list(names)
        refused = [n for n in names if self._registry.field(n).tag == "hidden" and n not in self.allowed]
        if refused:
            raise PermissionError(f"hidden fields not declared in the roster entry's hidden_reads: {refused}")
        return self._registry.view(block, names)

    def views(self, block):
        raise PermissionError("a bot names the fields it reads: use view(block, names)")
