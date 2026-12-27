"""The bot interface.

A bot is either a stateless callable wrapped via :func:`from_fn`, a :class:`SingleGameBot`
(one isolated player object per active game), or a batched :class:`Bot` (all active parallel
games passed together in one ``act`` call for GPU batch inference).

The runner drives a bot in four steps:

1. ``bind(view, registry)`` once, with a :class:`towerbench.view.BotView` of the bot's own seats
   (never the battle object or opponent observations);
2. ``begin(env, seat, game)`` when a game starts on battle ``env`` with the bot on ``seat``;
   ``game`` is a fair-play :class:`Game` exposing only this seat's own deck, own Evolution/Hero
   slot flags, own tower troop, the opponent's visible tower troop, and a per-seat RNG;
3. ``act(envs, seats)`` each decision (every 5 ticks), returning one ``int`` action per row;
4. ``end(env, seat)`` when the game finishes.
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class Game:
    game: str
    seat: int
    deck: tuple[str, ...]
    """this seat's 8 crforge card row names"""
    slots: tuple[int, ...]
    """this seat's 8 slot flags (0=normal, 1=evo, 2=hero), as given to ``VectorBattle.reset``"""
    tower: str
    """this seat's tower troop row name"""
    opponent_tower: str
    """opponent's visible tower troop row name"""
    rng: np.random.Generator = field(repr=False, default=None)
    """this seat's own generator, seeded from the game seed, seat, and bot id (the battle seed is
    never exposed)"""
    card_level: int = 11
    """card level for this battle (11 for all calibrated TowerBench evaluations)"""
    tower_level: int = 11
    """tower level for this battle (11 for all calibrated TowerBench evaluations)"""

    @property
    def decks(self) -> tuple[list[str], list[str]]:
        """Backward-compatible per-seat tuple with the opponent's deck always blanked."""
        own = list(self.deck)
        return (own, []) if self.seat == 0 else ([], own)

    @property
    def towers(self) -> tuple[str, str]:
        """Visible tower troops indexed by seat (both tower troops are visible at tick 0)."""
        return (self.tower, self.opponent_tower) if self.seat == 0 else (self.opponent_tower, self.tower)


class Bot:
    """Batched bot interface: one ``act(envs, seats)`` call receives all active games at once."""

    needs_fields: bool = False
    hidden_reads: tuple[str, ...] = ()
    """Optional public-equivalent hidden fields (e.g. ``towerbench.ENEMY_ABILITY_PUBLIC_READS``)."""
    needs_oracle: bool = False
    """Set True to receive a fair-play :class:`towerbench.PublicLookahead` in ``bind(view, reg, oracle)``."""
    oracle_reseed: int = 20261217
    max_batch: int | None = None
    """at most this many rows per ``act`` call, each call timed apart; None: all rows in one call"""

    def bind(self, vector, registry=None, oracle=None) -> None:
        self.vector = vector
        self.oracle = oracle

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


class SingleGameBot(Bot):
    """Stateful single-game bot helper: one independent player object per active game.

    Each row is stepped one at a time (``max_batch = 1``), timed individually, and isolated so an
    exception in one game only makes that game wait without affecting sibling parallel games.
    """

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


# Backward-compatibility alias for existing internal adapters
PerSeatBot = SingleGameBot


class _FnBot(SingleGameBot):
    def __init__(self, fn: Callable, *, name: str | None = None):
        super().__init__()
        self._fn = fn
        self._name = name or getattr(fn, "__name__", type(fn).__name__)
        try:
            sig = inspect.signature(fn)
            pos = [
                p for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            self._takes_game = has_varargs or len(pos) >= 3
        except (TypeError, ValueError):
            self._takes_game = False

    def new_player(self, env: int, seat: int, game: Game):
        return game

    def player_act(self, player: Game, env: int, seat: int) -> int:
        obs = self.vector.observations[env, seat]
        mask = self.vector.masks[env, seat]
        if self._takes_game:
            return int(self._fn(obs, mask, player))
        return int(self._fn(obs, mask))

    def describe(self) -> dict[str, Any]:
        return {"kind": "callable", "name": self._name}


def from_fn(fn: Callable, *, name: str | None = None) -> SingleGameBot:
    """Wrap a stateless ``(obs, mask) -> int`` or ``(obs, mask, game) -> int`` callable as a bot."""
    if not callable(fn):
        raise TypeError(f"from_fn expects a callable, got {type(fn).__name__}")
    return _FnBot(fn, name=name)


def make(factory: str | Bot | Callable, args: dict | None = None) -> Bot:
    """Resolve a bot from a ``module:function`` factory string, an existing :class:`Bot`, or callable."""
    if isinstance(factory, Bot):
        return factory
    if callable(factory):
        return from_fn(factory)
    module, _, name = factory.partition(":")
    obj = getattr(importlib.import_module(module), name)(**(args or {}))
    if isinstance(obj, Bot):
        return obj
    if callable(obj):
        return from_fn(obj, name=factory)
    raise TypeError(f"factory {factory!r} returned {type(obj).__name__}, expected Bot or callable")
