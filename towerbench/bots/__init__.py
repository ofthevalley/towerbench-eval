"""The bot interface.

A bot is an object made once per worker process by a factory named in the roster
(``"package.module:function"``, called with the roster entry's ``args``). The runner then:

1. calls ``bind(vector, registry)`` once, with the ``crforge_env.VectorBattle`` it plays on and the
   field registry (``None`` unless some bot in the process has ``needs_fields``);
2. calls ``begin(env, seat, game)`` when a game starts on battle ``env`` with the bot on ``seat``;
   ``game`` is a :class:`Game` (seed, both decks, both tower troops, a per-seat random generator);
3. each decision (every 5 ticks), calls ``act(envs, seats)`` once with every battle and seat the bot
   plays in that process, and takes one action per row (``int`` array). The bot reads only what its
   seat may see: ``vector.observations[env, seat]`` and ``vector.masks[env, seat]``, or, for a bot
   with ``needs_fields``, the seat and public fields of the field export;
4. calls ``end(env, seat)`` when the game is over.

An exception in ``act`` makes every row of that call wait for that decision (counted as a bot
error in the game record). A bot never sees the other seat's observation, and the runner never
looks ahead or gives a bot extra time: one call, one action, every decision.

``describe()`` returns what goes into the run manifest (name, version, checkpoint hash, decoding).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Game:
    game: str
    seed: int
    seat: int
    decks: tuple[list[str], list[str]]
    """crforge card row names, by seat"""
    slots: tuple[list[int], list[int]]
    """slot flags (evolution / hero) by seat, as given to ``VectorBattle.reset``"""
    towers: tuple[str, str]
    """tower troop rows by seat"""
    rng: np.random.Generator = field(repr=False, default=None)
    """this seat's own generator, seeded from the game seed, the seat and the bot id"""


class Bot:
    needs_fields: bool = False

    def bind(self, vector, registry=None) -> None:
        self.vector = vector

    def begin(self, env: int, seat: int, game: Game) -> None:
        pass

    def act(self, envs: np.ndarray, seats: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def end(self, env: int, seat: int) -> None:
        pass

    def game_stats(self, env: int, seat: int) -> dict | None:
        """Counters the bot kept for this game (written into the game record), or None."""
        return None

    def describe(self) -> dict[str, Any]:
        return {}


class PerSeatBot(Bot):
    """A bot made of one independent player per battle and seat (most adapters)."""

    def __init__(self):
        self.players: dict[tuple[int, int], Any] = {}

    def new_player(self, env: int, seat: int, game: Game):
        raise NotImplementedError

    def player_act(self, player, env: int, seat: int) -> int:
        raise NotImplementedError

    def begin(self, env, seat, game):
        self.players[(env, seat)] = self.new_player(env, seat, game)

    def act(self, envs, seats):
        """One player at a time; a player's exception makes that row alone wait, reported in
        ``row_errors`` as (env, seat, message)."""
        out = np.zeros(len(envs), np.int32)
        self.row_errors = []
        for i, (e, s) in enumerate(zip(envs.tolist(), seats.tolist())):
            try:
                out[i] = int(self.player_act(self.players[(e, s)], e, s))
            except Exception as error:  # noqa: BLE001 - a bot error is a wait, recorded
                out[i] = 0
                self.row_errors.append((e, s, f"{type(error).__name__}: {error}"[:300]))
        return out

    def end(self, env, seat):
        self.players.pop((env, seat), None)

    def game_stats(self, env, seat):
        """The player's ``stats`` dict, scalar entries only."""
        stats = getattr(self.players.get((env, seat)), "stats", None)
        if not isinstance(stats, dict):
            return None
        return {k: v for k, v in stats.items()
                if isinstance(v, (int, float, str)) or v is None}


def make(factory: str, args: dict | None = None) -> Bot:
    module, _, name = factory.partition(":")
    return getattr(importlib.import_module(module), name)(**(args or {}))
