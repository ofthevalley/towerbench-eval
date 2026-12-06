"""Replays game records without the bots and checks them bit for bit.

Each record is reset with its seed, decks and tower troops, its recorded actions are given on
their decision ticks (every other decision waits), and the observation hashes and the result are
compared with the record.
"""

from __future__ import annotations

import numpy as np

from . import rules as R
from .runner import deck_setup, make_vector, obs_hash
from .schedule import Decks


def check(records: list[dict], pool, install: str, tables: str, jvm_args=()) -> list[dict]:
    if isinstance(pool, list):  # a bare pool list: deck ids only
        pool = Decks(pool)
    v = make_vector(1, install, tables, False, jvm_args)
    s = v.schema
    out = []
    for rec in records:
        setups = [deck_setup(v, pool[rec["decks"][seat]]) for seat in (0, 1)]
        v.reset([rec["seed"]], [setups[0][0]], [setups[1][0]], [setups[0][1]], [setups[1][1]],
                [setups[0][2]], [setups[1][2]])
        todo = [{t: a for t, a in rec["actions"][seat]} for seat in (0, 1)]
        hashes = []
        steps = 0
        while True:
            tick = int(v.infos[0, s.info["tick"]])
            if tick % R.HASH_EVERY_TICKS == 0:
                hashes.append([tick, obs_hash(v, 0)])
            acts = np.array([[todo[0].get(tick, s.wait), todo[1].get(tick, s.wait)]], np.int32)
            v.step(acts)
            steps += 1
            if v.dones[0] or steps >= R.MAX_DECISIONS:
                break
        end_tick = int(v.infos[0, s.info["tick"]])
        hashes.append([end_tick, obs_hash(v, 0)])
        crowns = [int(v.infos[0, s.info["crowns_0"]]), int(v.infos[0, s.info["crowns_1"]])]
        ok = hashes == rec["state_hashes"] and end_tick == rec["end_tick"] and crowns == rec["crowns"]
        out.append({"game": rec["game"], "ok": bool(ok), "end_tick": end_tick, "crowns": crowns,
                    "hashes_match": hashes == rec["state_hashes"]})
    v.close()
    return out
