"""The bot interface.

A bot is an object made once per worker process by a factory named in the roster
(``"package.module:function"``, called with the roster entry's ``args``). The runner then:

1. calls ``bind(view, registry)`` once, with a :class:`towerbench.view.BotView` of the battles it plays
   (its own seats' observations and masks, the static tables; never the battle itself) and, for a bot with
   ``needs_fields``, a registry that refuses hidden fields its roster entry does not declare (``None`` otherwise);
2. calls ``begin(env, seat, game)`` when a game starts on battle ``env`` with the bot on ``seat``;
   ``game`` is a :class:`Game` (both decks, which the pairing deals openly, both tower troops, a per-seat
   random generator; never the battle seed);
3. each decision (every 5 ticks), calls ``act(envs, seats)`` once with every battle and seat the bot
   plays in that process, and takes one action per row (``int`` array). The bot reads only what its
   seat may see: ``vector.observations[env, seat]`` and ``vector.masks[env, seat]``, or, for a bot
   with ``needs_fields``, the seat and public fields of the field export;
4. calls ``end(env, seat)`` when the game is over.

An exception in ``act`` makes every row of that call wait for that decision (counted as a bot
error in the game record). A bot never sees the other seat's observation, and the runner never
looks ahead or gives a bot extra time: one call, one action, every decision.

Real time: each call must return within the run's decision deadline (its manifest's
``rules.decision_deadline_ms``): since 9 Dec 2026, CPU only, ``rules.CPU_DECISION_DEADLINE_MS`` (2,200 ms on the
reference core, scaled by ``rules.CPU_SPEED``); before that, ``rules.DECISION_DEADLINE_MS`` (250 ms, with a GPU). Every
row of a call is charged the whole call, and a late call is forfeited: all its rows wait and its
answer is dropped. The bot is not told; it sees the wait in its next observation. A bot that batches
games (one GPU forward for all rows) must fit the whole batch in the limit; one that works row by
row sets ``max_batch = 1`` (``PerSeatBot`` does) so that each game's decision is timed on its own.
A roster entry's ``max_batch`` overrides the bot's.
A seat's first decision of each game is not timed (warm-up): load models lazily there if needed.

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
    seat: int
    decks: tuple[list[str], list[str]]
    """crforge card row names, by seat"""
    slots: tuple[list[int], list[int]]
    """slot flags (evolution / hero) by seat, as given to ``VectorBattle.reset``"""
    towers: tuple[str, str]
    """tower troop rows by seat"""
    rng: np.random.Generator = field(repr=False, default=None)
    """this seat's own generator, seeded from the game seed, the seat and the bot id (the seed itself is not
    given: with it a bot could rebuild the battle and its draws)"""


class Bot:
    needs_fields: bool = False
    max_batch: int | None = None
    """at most this many rows per ``act`` call, each call timed apart; None: all rows in one call"""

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
    """A bot made of one independent player per battle and seat (most adapters). Its rows are
    given one per call, so each game's decision is timed on its own."""

    max_batch = 1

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
