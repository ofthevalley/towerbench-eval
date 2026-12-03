"""crforge's own scripted bot (``crforge_env.ScriptedBot``) with its default settings."""

from __future__ import annotations

import numpy as np

from . import Bot


class Scripted(Bot):
    max_batch = 1  # answers row by row, so each game is timed on its own

    def __init__(self):
        from crforge_env import ScriptedBot

        self.policy = ScriptedBot()
        self.rngs: dict[tuple[int, int], np.random.Generator] = {}

    def bind(self, vector, registry=None):
        self.vector = vector
        self.policy.bind(vector)

    def begin(self, env, seat, game):
        self.rngs[(env, seat)] = game.rng

    def act(self, envs, seats):
        v = self.vector
        return np.array([int(self.policy(v.observations[e, s], v.masks[e, s], self.rngs[(e, s)]))
                         for e, s in zip(envs.tolist(), seats.tolist())], np.int32)

    def end(self, env, seat):
        self.rngs.pop((env, seat), None)

    def describe(self):
        return {"kind": "crforge_env.ScriptedBot", "settings": "defaults"}


def make() -> Scripted:
    return Scripted()
