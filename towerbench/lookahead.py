"""Restricted public-state projections for models that require short-horizon effects.

A bot receives candidate observations only: never a battle handle, the original battle seed,
or the real battle's future random stream. crforge reseeds every projection fork.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class Projection:
    before: np.ndarray
    after20: np.ndarray
    after60: np.ndarray
    actions: np.ndarray
    seconds20: float
    seconds60: float

    @property
    def seconds(self) -> float:
        return self.seconds20 + self.seconds60


def _ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


class PublicLookahead:
    """Batched public lookahead restricted to the calling bot's own seats and legal actions."""

    def __init__(self, vector, *, reseed: int = 20261217):
        self.__vector = vector
        self.__reseed = int(reseed)
        self.__vector.set_lookahead_reseed(self.__reseed)
        self.__allowed: set[tuple[int, int]] | None = None

    def _set_allowed(self, pairs) -> None:
        """Restrict lookahead queries to the calling bot's currently active (env, seat) rows."""
        self.__allowed = {(int(e), int(s)) for e, s in pairs}

    def _check_seat(self, index: int, seat: int) -> tuple[int, int]:
        idx, st = int(index), int(seat)
        if st not in (0, 1):
            raise ValueError(f"seat must be 0 or 1, got {st}")
        if self.__allowed is not None and (idx, st) not in self.__allowed:
            raise PermissionError(
                f"lookahead denied for (env={idx}, seat={st}): bot may only query its own active seats"
            )
        return idx, st

    def sweep(self, index: int, seat: int, card_slots=(0, 1, 2, 3), mask=None) -> Projection:
        index, seat = self._check_seat(index, seat)
        v = self.__vector
        schema = v.schema
        before = _ro(v.observations[index, seat].copy())
        true_mask = np.asarray(v.masks[index, seat], dtype=bool)
        eff_mask = true_mask if mask is None else (true_mask & np.asarray(mask, dtype=bool))
        chunks = []
        for slot in card_slots:
            slot_i = int(slot)
            if not (0 <= slot_i < 4):
                raise ValueError(f"card slot must be in 0..3, got {slot_i}")
            base = int(schema.play(slot_i, 0, 0))
            rel = np.flatnonzero(eff_mask[base:base + 576])
            if rel.size:
                chunks.append(rel.astype(np.int32) + base)
        actions = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int32)
        if not len(actions):
            empty = _ro(np.zeros((0, schema.seat_ints), dtype=np.int32))
            return Projection(before, empty, empty, _ro(actions), 0.0, 0.0)
        indices = np.full(len(actions), index, dtype=np.int32)
        seats = np.full(len(actions), seat, dtype=np.int32)
        t0 = perf_counter()
        after20, info20 = v.lookahead(indices, seats, actions, 20)
        seconds20 = perf_counter() - t0
        t0 = perf_counter()
        after60, info60 = v.lookahead(indices, seats, actions, 60)
        seconds60 = perf_counter() - t0
        fault = schema.info["fault"]
        faults = int(np.count_nonzero(info20[:, fault])) + int(np.count_nonzero(info60[:, fault]))
        if faults:
            raise RuntimeError(f"crforge public lookahead reported {faults} faults")
        return Projection(before, _ro(after20.copy()), _ro(after60.copy()), _ro(actions), seconds20, seconds60)

    def idle(self, index: int, seat: int) -> Projection:
        """Project the WAIT action, used for the packet's idle-ghost metadata."""
        index, seat = self._check_seat(index, seat)
        v = self.__vector
        before = _ro(v.observations[index, seat].copy())
        actions = np.asarray([v.schema.wait], dtype=np.int32)
        indices = np.asarray([index], dtype=np.int32)
        seats = np.asarray([seat], dtype=np.int32)
        t0 = perf_counter()
        after20, info20 = v.lookahead(indices, seats, actions, 20)
        seconds20 = perf_counter() - t0
        t0 = perf_counter()
        after60, info60 = v.lookahead(indices, seats, actions, 60)
        seconds60 = perf_counter() - t0
        fault = v.schema.info["fault"]
        if int(info20[0, fault]) or int(info60[0, fault]):
            raise RuntimeError("crforge idle lookahead reported a fault")
        return Projection(before, _ro(after20.copy()), _ro(after60.copy()), _ro(actions), seconds20, seconds60)

    def ability(self, index: int, seat: int, slots) -> tuple[np.ndarray, dict[int, np.ndarray], float]:
        """Project WAIT and legal champion ability slots over 30 ticks."""
        index, seat = self._check_seat(index, seat)
        v = self.__vector
        slots = [int(s) for s in slots]
        for s in slots:
            if s not in (0, 1):
                raise ValueError(f"ability slot must be 0 or 1, got {s}")
        if not slots:
            return _ro(v.observations[index, seat].copy()), {}, 0.0
        true_mask = v.masks[index, seat]
        legal = [s for s in slots if int(true_mask[v.schema.ability(s)])]
        if not legal:
            return _ro(v.observations[index, seat].copy()), {}, 0.0
        actions = np.asarray([v.schema.wait] + [v.schema.ability(s) for s in legal], dtype=np.int32)
        indices = np.full(len(actions), index, dtype=np.int32)
        seats = np.full(len(actions), seat, dtype=np.int32)
        t0 = perf_counter()
        after30, info30 = v.lookahead(indices, seats, actions, 30)
        elapsed = perf_counter() - t0
        fault = v.schema.info["fault"]
        if int(np.count_nonzero(info30[:, fault])):
            raise RuntimeError("crforge ability lookahead reported a fault")
        return _ro(after30[0].copy()), {s: _ro(after30[1 + i].copy()) for i, s in enumerate(legal)}, elapsed
