"""Plays a list of games on one crforge vector and writes one JSON line per game.

Games are played in waves of up to ``envs`` battles. Every decision, each bot is called once with
all the battles and seats it plays in the process; the actions are written, the vector steps, and
finished games are written out. A shard's output file is appended to as games finish, so a worker
that is stopped can be restarted and skips the games already written.

Each game record holds what is needed to replay it bit for bit without the bots (``replay.py``):
the pins, seed, decks, tower troops, every non-wait action with its decision tick, and a hash of
both seats' observations every 100 ticks and at the end.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import rules as R
from .bots import Game, make
from .schedule import GameSpec


def ladder_config():
    from crforge_env import LadderConfig

    return LadderConfig(decision_ticks=R.DECISION_TICKS, level=R.CARD_LEVEL,
                        tower_level=R.TOWER_LEVEL, mask_version=R.MASK_VERSION)


def make_vector(count: int, install: str, tables: str, fields: bool, jvm_args=()):
    from crforge_env import VectorBattle

    v = VectorBattle(count, 1, install=install, tables=tables, config=ladder_config(),
                     fields=fields, jvm_args=list(jvm_args))
    # Autoreset stays on: crforge refuses to step a finished battle otherwise, and a wave steps
    # every battle until its last game ends. A finished battle's next episode is never read.
    if v.schema.play_delay_ticks != R.COMMAND_DELAY_TICKS:
        raise RuntimeError(f"command delay {v.schema.play_delay_ticks} != {R.COMMAND_DELAY_TICKS}")
    if v.data_version != R.GAME_DATA:
        raise RuntimeError(f"tables are data version {v.data_version}, not {R.GAME_DATA}")
    return v


def pins(v) -> dict:
    return {"engine": R.ENGINE_TAG, "commit": R.ENGINE_COMMIT[:12], "data": v.data_version,
            "content_sha": v.content_sha, "vocabulary_hash": v.vocabulary_hash,
            "schema": v.schema.version, "mask_version": v.mask_version}


def deck_setup(v, deck: dict):
    """A pool deck as crforge reset arguments: card rows, slot flags and the side setup."""
    from crforge_env import SideSetup

    c = deck["crforge"]
    flags = []
    for form in c["forms"]:
        attr = R.FORM_SLOTS[form]
        flags.append(0 if attr == 0 else int(getattr(v.schema, attr)))
    return list(c["cards"]), flags, SideSetup(towers=c["tower"])


def obs_hash(v, i: int) -> str:
    return hashlib.sha256(np.ascontiguousarray(v.observations[i]).tobytes()).hexdigest()[:16]


def seat_rng(seed: int, seat: int, bot: str) -> np.random.Generator:
    tag = int.from_bytes(hashlib.sha256(bot.encode()).digest()[:4], "big")
    return np.random.default_rng([seed & 0xFFFFFFFF, seat, tag])


def done_games(path: Path) -> set[str]:
    out = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.add(json.loads(line)["game"])
                except json.JSONDecodeError:
                    pass  # a line cut short by a stop; the game is played again
    return out


def play(games: list[GameSpec], roster: dict, pool: list[dict], install: str, tables: str,
         out_path: str | Path, envs: int = 16, jvm_args=(), log=sys.stderr) -> dict:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    skip = done_games(out_path)
    todo = [g for g in games if g.game not in skip]
    log.write(f"[runner] {len(games)} games, {len(skip)} already written, {len(todo)} to play\n")
    if not todo:
        return {"played": 0}
    entries = {b["id"]: b for b in roster["bots"]}
    needed = sorted({b for g in todo for b in g.seats})
    fields = any(entries[b].get("needs_fields", False) for b in needed)
    n = min(envs, len(todo))
    v = make_vector(n, install, tables, fields, jvm_args)
    registry = None
    if fields:
        from crforge_env.fields import Registry

        registry = Registry.from_metadata(v.metadata["fields"])
    bots = {}
    for b in needed:
        t0 = time.time()
        bots[b] = make(entries[b]["factory"], entries[b].get("args"))
        bots[b].bind(v, registry)
        log.write(f"[runner] bot {b} ready in {time.time() - t0:.1f} s\n")
    s = v.schema
    info = s.info
    pin = pins(v)
    played = 0
    t_start = time.time()
    with open(out_path, "a", encoding="utf-8") as out:
        for w in range(0, len(todo), n):
            wave = todo[w:w + n]
            real = len(wave)
            padded = wave + [wave[-1]] * (n - real)
            setups = [[deck_setup(v, pool[g.decks[seat] - 1]) for g in padded] for seat in (0, 1)]
            v.reset([g.seed for g in padded],
                    [x[0] for x in setups[0]], [x[0] for x in setups[1]],
                    [x[1] for x in setups[0]], [x[1] for x in setups[1]],
                    [x[2] for x in setups[0]], [x[2] for x in setups[1]])
            recs = []
            for i, g in enumerate(wave):
                decks = (setups[0][i][0], setups[1][i][0])
                slots = (setups[0][i][1], setups[1][i][1])
                towers = (setups[0][i][2].towers, setups[1][i][2].towers)
                for seat in (0, 1):
                    bots[g.seats[seat]].begin(i, seat, Game(g.game, g.seed, seat, decks, slots, towers,
                                                            seat_rng(g.seed, seat, g.seats[seat])))
                recs.append({"actions": [[], []], "hashes": [], "illegal": [0, 0],
                             "bot_errors": [0, 0], "error_msgs": [], "t0": time.time()})
            active = np.zeros(n, bool)
            active[:real] = True
            seat_bots = np.array([[g.seats[0], g.seats[1]] for g in padded])
            steps = 0
            while active.any():
                ticks = v.infos[:, info["tick"]].copy()
                live = np.flatnonzero(active)
                for i in live:
                    if ticks[i] % R.HASH_EVERY_TICKS == 0:
                        recs[i]["hashes"].append([int(ticks[i]), obs_hash(v, i)])
                acts = np.zeros((n, 2), np.int32)
                for b, bot in bots.items():
                    rows_e, rows_s = [], []
                    for seat in (0, 1):
                        sel = live[seat_bots[live, seat] == b]
                        rows_e.append(sel)
                        rows_s.append(np.full(len(sel), seat))
                    e = np.concatenate(rows_e)
                    if not len(e):
                        continue
                    st = np.concatenate(rows_s)
                    try:
                        a = np.asarray(bot.act(e, st), np.int32)
                        for (ee, ss, msg) in getattr(bot, "row_errors", []) or []:
                            recs[ee]["bot_errors"][ss] += 1
                            if len(recs[ee]["error_msgs"]) < 3:
                                recs[ee]["error_msgs"].append([int(ticks[ee]), ss, msg])
                    except Exception as error:  # noqa: BLE001 - the whole call waits, recorded
                        a = np.zeros(len(e), np.int32)
                        msg = f"{type(error).__name__}: {error}"[:300]
                        for ee, ss in zip(e.tolist(), st.tolist()):
                            recs[ee]["bot_errors"][ss] += 1
                            if len(recs[ee]["error_msgs"]) < 3:
                                recs[ee]["error_msgs"].append([int(ticks[ee]), ss, msg])
                    acts[e, st] = a
                for i in live:
                    for seat in (0, 1):
                        if acts[i, seat] != s.wait:
                            recs[i]["actions"][seat].append([int(ticks[i]), int(acts[i, seat])])
                v.step(acts)
                steps += 1
                for i in live:
                    for seat in (0, 1):
                        recs[i]["illegal"][seat] += int(v.infos[i, info[f"illegal_{seat}"]])
                    if not v.dones[i] and steps < R.MAX_DECISIONS:
                        continue
                    active[i] = False
                    g = wave[i]
                    row = v.infos[i]
                    winner = int(row[info["winner"]])
                    if winner in (0, 1):
                        result, score = f"seat{winner}", 1.0 - winner
                    elif winner == s.winner_draw:
                        result, score = "draw", 0.5
                    else:
                        result, score = "none", None
                    fault = v.fault(i)
                    end_tick = int(row[info["tick"]])
                    r = recs[i]
                    r["hashes"].append([end_tick, obs_hash(v, i)])
                    record = {
                        "run": g.run, "game": g.game, "matchup": g.matchup, "seed": g.seed,
                        "seats": list(g.seats), "decks": list(g.decks),
                        "towers": [setups[0][i][2].towers, setups[1][i][2].towers],
                        "result": result, "score_seat0": score,
                        "crowns": [int(row[info["crowns_0"]]), int(row[info["crowns_1"]])],
                        "end_tick": end_tick, "truncated": bool(row[info["truncated"]]) or not v.dones[i],
                        "fault": None if fault is None else {"kind": fault.kind, "signature": fault.signature,
                                                             "tick": fault.tick},
                        "illegal": r["illegal"], "bot_errors": r["bot_errors"], "error_msgs": r["error_msgs"],
                        "bot_stats": [bots[g.seats[seat]].game_stats(i, seat) for seat in (0, 1)],
                        "wall_s": round(time.time() - r["t0"], 1),
                        "pins": pin, "actions": r["actions"], "state_hashes": r["hashes"],
                    }
                    out.write(json.dumps(record, separators=(",", ":")) + "\n")
                    out.flush()
                    for seat in (0, 1):
                        bots[g.seats[seat]].end(i, seat)
                    played += 1
            el = time.time() - t_start
            log.write(f"[runner] wave {w // n + 1}: {played}/{len(todo)} games, {el:.0f} s, "
                      f"{el / max(played, 1):.1f} s/game\n")
            log.flush()
    v.close()
    return {"played": played, "seconds": time.time() - t_start,
            "bots": {b: bots[b].describe() for b in bots}}
