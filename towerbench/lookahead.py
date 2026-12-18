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


class PublicLookahead:
    """Batched public lookahead restricted to legal hand-card placements."""

    def __init__(self, vector, *, reseed: int = 20261217):
        self.__vector = vector
        self.__reseed = int(reseed)
        self.__vector.set_lookahead_reseed(self.__reseed)

    def sweep(self, index: int, seat: int, card_slots=(0, 1, 2, 3), mask=None) -> Projection:
        v = self.__vector
        schema = v.schema
        before = v.observations[index, seat].copy()
        mask = v.masks[index, seat] if mask is None else mask
        actions = []
        for slot in card_slots:
            for tile in range(576):
                action = schema.play(slot, tile % 18, tile // 18)
                if int(mask[action]):
                    actions.append(action)
        actions = np.asarray(actions, dtype=np.int32)
        if not len(actions):
            empty = np.zeros((0, schema.seat_ints), dtype=np.int32)
            return Projection(before, empty, empty, actions, 0.0, 0.0)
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
        return Projection(before, after20, after60, actions, seconds20, seconds60)

    def idle(self, index: int, seat: int) -> Projection:
        """Project the WAIT action, used for the packet's idle-ghost metadata."""
        v = self.__vector
        before = v.observations[index, seat].copy()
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
        return Projection(before, after20, after60, actions, seconds20, seconds60)

    def ability(self, index: int, seat: int, slots) -> tuple[np.ndarray, dict[int, np.ndarray], float]:
        """Project WAIT and legal champion ability slots over 30 ticks."""
        v = self.__vector
        slots = [int(s) for s in slots]
        if not slots:
            return v.observations[index, seat].copy(), {}, 0.0
        actions = np.asarray([v.schema.wait] + [v.schema.ability(s) for s in slots], dtype=np.int32)
        indices = np.full(len(actions), index, dtype=np.int32)
        seats = np.full(len(actions), seat, dtype=np.int32)
        t0 = perf_counter()
        after30, info30 = v.lookahead(indices, seats, actions, 30)
        elapsed = perf_counter() - t0
        fault = v.schema.info["fault"]
        if int(np.count_nonzero(info30[:, fault])):
            raise RuntimeError("crforge ability lookahead reported a fault")
        return after30[0], {s: after30[1 + i] for i, s in enumerate(slots)}, elapsed
