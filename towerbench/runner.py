"""Plays a list of games on one crforge vector and writes one JSON line per game.

Games are played in waves of up to ``envs`` battles. Every decision, each bot is called once with
all the battles and seats it plays in the process (or in calls of at most its ``max_batch`` rows);
the actions are written, the vector steps, and finished games are written out. A shard's output
file is appended to as games finish, so a worker that is stopped can be restarted and skips the
games already written.

Each game record holds what is needed to replay it bit for bit without the bots (``replay.py``):
the pins, seed, decks, tower troops, every non-wait action with its decision tick, and a hash of
both seats' observations every 100 ticks and at the end.

Real time. Each call to a bot's ``act`` is timed on the wall clock, from the call (the bot is handed
its observations) to the return of its actions, so the adapter's own translation counts. Every row
of a call is charged the call's whole time: a game's action is ready only when the call returns, so
a batch of N decisions answered in one call of T ms is N decisions of T ms each, whether the bot
works on them in parallel (one GPU batch) or one after the other. When a call takes longer than the
deadline (``rules.DECISION_DEADLINE_MS``), every row of it is forfeited: the wait is applied, and
recorded as any wait is (not in ``actions``), and the late answer is dropped. A replay therefore
applies exactly what was applied in the game.

Warm-up. A seat's first decision of each game is not timed (model loading, compilation and other
one-off set-up land there): it is never forfeited and its time is recorded apart (``warmup_ms``);
``decisions`` and ``late`` count the timed decisions only.

A bot whose games should be timed one by one sets ``max_batch`` (the roster entry's ``max_batch``,
else the bot's own attribute): its rows are then given in calls of at most that many, each timed
apart. ``PerSeatBot`` has ``max_batch = 1``, since its players answer one at a time anyway. The
game clock does not run between calls (lockstep), so a row is never charged for an earlier call.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import rules as R
from .bots import Game, make
from .schedule import Decks, GameSpec
from .view import BotView, PublicRegistry


def ladder_config():
    from crforge_env import LadderConfig

    return LadderConfig(decision_ticks=R.DECISION_TICKS, level=R.CARD_LEVEL,
                        tower_level=R.TOWER_LEVEL, mask_version=R.MASK_VERSION)


def make_vector(count: int, install: str, tables: str, fields: bool, jvm_args=()):
    from crforge_env import VectorBattle

    threads = int(os.environ.get("TB_ORACLE_THREADS", "1"))
    v = VectorBattle(count, threads, install=install, tables=tables, config=ladder_config(),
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


def latency_stats(ms: list[float]) -> dict:
    """Mean, 95th percentile and maximum of one seat's decision times, in ms."""
    if not ms:
        return {"mean": None, "p95": None, "max": None}
    a = np.asarray(ms, float)
    return {"mean": round(float(a.mean()), 2), "p95": round(float(np.percentile(a, 95)), 2),
            "max": round(float(a.max()), 2)}


def hardware() -> dict:
    """The evaluation hardware this process sees: CPU model, the cores it may run on, and the GPU
    (``nvidia-smi`` over ``CUDA_VISIBLE_DEVICES``), or None when there is none."""
    import os
    import platform
    import subprocess

    cpu = platform.processor() or None
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        cores = sorted(os.sched_getaffinity(0))
    except AttributeError:
        cores = None
    gpu = None
    if os.environ.get("CUDA_VISIBLE_DEVICES", "x") not in ("", "-1"):
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=20)
            names = [x.strip() for x in q.stdout.splitlines() if x.strip()]
            vis = os.environ.get("CUDA_VISIBLE_DEVICES")
            if vis and names and q.returncode == 0:
                # nvidia-smi lists every GPU of the node; keep the visible one(s) when given by index
                idx = [int(x) for x in vis.split(",") if x.strip().isdigit()]
                if idx and all(i < len(names) for i in idx):
                    names = [names[i] for i in idx]
            gpu = "; ".join(names) if q.returncode == 0 and names else None
        except (OSError, subprocess.SubprocessError):
            gpu = None
    return {"cpu": cpu, "cores": cores, "gpu": gpu, "host": platform.node()}


def play(games: list[GameSpec], roster: dict, pool, install: str, tables: str,
         out_path: str | Path, envs: int = 16, jvm_args=(), log=sys.stderr,
         deadline_ms: float | None = R.DECISION_DEADLINE_MS) -> dict:
    """Plays ``games``. ``deadline_ms`` is the per-decision limit; with ``None`` decisions are
    timed but none is forfeited (for tests and checks only)."""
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
    bots, views = {}, {}
    for b in needed:
        t0 = time.time()
        bots[b] = make(entries[b]["factory"], entries[b].get("args"))
        if entries[b].get("vocabulary") and entries[b]["vocabulary"] != v.data_version:
            from .vocab import VocabRemap

            bots[b] = VocabRemap(bots[b], entries[b]["vocabulary"])
        view = BotView(v, fields=bool(entries[b].get("needs_fields")))
        views[b] = view
        reg = None if registry is None or not entries[b].get("needs_fields") else             PublicRegistry(registry, entries[b].get("hidden_reads", ()))
        if entries[b].get("needs_oracle"):
            from .lookahead import PublicLookahead

            oracle = PublicLookahead(v, reseed=int(entries[b].get("oracle_reseed", 20261217)))
            bots[b].bind(view, reg, oracle)
        else:
            bots[b].bind(view, reg)
        log.write(f"[runner] bot {b} ready in {time.time() - t0:.1f} s\n")
    batch = {}
    for b in needed:
        mb = entries[b].get("max_batch", getattr(bots[b], "max_batch", None))
        batch[b] = int(mb) if mb else None
    if isinstance(pool, list):  # a bare pool list: deck ids only
        pool = Decks(pool)
    hw = hardware()
    log.write(f"[runner] hardware: {json.dumps(hw)}\n")
    limit = "not enforced" if deadline_ms is None else f"{deadline_ms:g} ms"
    log.write(f"[runner] decision deadline: {limit}\n")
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
            setups = [[deck_setup(v, pool[g.decks[seat]]) for g in padded] for seat in (0, 1)]
            v.reset([g.seed for g in padded],
                    [x[0] for x in setups[0]], [x[0] for x in setups[1]],
                    [x[1] for x in setups[0]], [x[1] for x in setups[1]],
                    [x[2] for x in setups[0]], [x[2] for x in setups[1]])
            for b, view in views.items():  # each bot sees its own seats' rows only
                view._clear()
                own = [(i, seat) for i, g in enumerate(wave) for seat in (0, 1) if g.seats[seat] == b]
                if own:
                    view._fill(v.observations, v.masks, *map(np.array, zip(*own)))
            recs = []
            for i, g in enumerate(wave):
                decks = (setups[0][i][0], setups[1][i][0])
                slots = (setups[0][i][1], setups[1][i][1])
                towers = (setups[0][i][2].towers, setups[1][i][2].towers)
                for seat in (0, 1):
                    # Hide opponent deck, opponent slot flags, and schedule ID (which can encode deck IDs)
                    # at startup: bots only see their own deck and discover opponent cards as played.
                    seat_decks = (decks[0], []) if seat == 0 else ([], decks[1])
                    seat_slots = (slots[0], []) if seat == 0 else ([], slots[1])
                    opaque_id = f"g{played + i}"
                    bots[g.seats[seat]].begin(i, seat, Game(opaque_id, seat, seat_decks, seat_slots, towers,
                                                            seat_rng(g.seed, seat, g.seats[seat])))
                recs.append({"actions": [[], []], "hashes": [], "illegal": [0, 0],
                             "bot_errors": [0, 0], "error_msgs": [], "t0": time.time(),
                             "late": [0, 0], "ms": [[], []], "warmup_ms": [None, None]})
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
                    e_all, st_all = e, np.concatenate(rows_s)
                    views[b]._fill(v.observations, v.masks, e_all, st_all)  # before the clock starts
                    size = batch[b] or len(e_all)
                    for c in range(0, len(e_all), size):
                        e, st = e_all[c:c + size], st_all[c:c + size]
                        t_call = time.perf_counter()
                        try:
                            a = np.asarray(bot.act(e, st), np.int32)
                            ms = (time.perf_counter() - t_call) * 1000.0
                            for (ee, ss, msg) in getattr(bot, "row_errors", []) or []:
                                recs[ee]["bot_errors"][ss] += 1
                                if len(recs[ee]["error_msgs"]) < 3:
                                    recs[ee]["error_msgs"].append([int(ticks[ee]), ss, msg])
                        except Exception as error:  # noqa: BLE001 - the whole call waits, recorded
                            ms = (time.perf_counter() - t_call) * 1000.0
                            a = np.zeros(len(e), np.int32)
                            msg = f"{type(error).__name__}: {error}"[:300]
                            for ee, ss in zip(e.tolist(), st.tolist()):
                                recs[ee]["bot_errors"][ss] += 1
                                if len(recs[ee]["error_msgs"]) < 3:
                                    recs[ee]["error_msgs"].append([int(ticks[ee]), ss, msg])
                        late = deadline_ms is not None and ms > deadline_ms
                        for k, (ee, ss) in enumerate(zip(e.tolist(), st.tolist())):
                            if recs[ee]["warmup_ms"][ss] is None:
                                # the seat's first decision of the game (warm-up, model load) is
                                # not timed: never forfeited, its time recorded apart
                                recs[ee]["warmup_ms"][ss] = round(ms, 2)
                                continue
                            recs[ee]["ms"][ss].append(ms)
                            if late:  # forfeited: the wait is applied, the late answer dropped
                                recs[ee]["late"][ss] += 1
                                a[k] = s.wait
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
                        "deadline_ms": deadline_ms,
                        "decisions": [len(r["ms"][0]), len(r["ms"][1])], "late": r["late"],
                        "latency_ms": [latency_stats(r["ms"][0]), latency_stats(r["ms"][1])],
                        "warmup_ms": r["warmup_ms"], "hardware": hw,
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
    return {"played": played, "seconds": time.time() - t_start, "hardware": hw,
            "bots": {b: bots[b].describe() for b in bots}}
