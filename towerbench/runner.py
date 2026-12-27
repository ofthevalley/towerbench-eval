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
from .view import BotView, PublicRegistry, validate_user_hidden_reads

STALL_ELIXIR_RAW = 98000       # >= 9.8 elixir (in ten-thousandths)
STALL_STREAK_THRESHOLD = 40    # 40 consecutive 250 ms decisions = 10 s stalled at cap after first play

# crforge FieldExport enum maps for H_LAST_RUN_REFUSAL and H_LAST_ABILITY_RUN_REFUSAL (distinct from H_LAST_REFUSAL)
RUN_REFUSAL_NAMES: dict[int, str] = {
    0: "none", 4: "over", 8: "king_dead", 9: "not_in_hand",
    13: "not_enough_elixir", 22: "start_cooldown", 1000: "not_placed",
}
ABILITY_RUN_REFUSAL_NAMES: dict[int, str] = {
    0: "none", 8: "not_champion", 10: "clone", 1004: "king_gone", 1005: "cooldown",
    1006: "no_champion", 1009: "pending", 1011: "frozen", 1013: "disabled",
    1014: "no_charges", 1050: "elixir",
}


def ladder_config(level: int | None = None, tower_level: int | None = None):
    from crforge_env import LadderConfig

    card_lvl = R.CARD_LEVEL if level is None else int(level)
    twr_lvl = (card_lvl if level is not None else R.TOWER_LEVEL) if tower_level is None else int(tower_level)
    return LadderConfig(decision_ticks=R.DECISION_TICKS, level=card_lvl,
                        tower_level=twr_lvl, mask_version=R.MASK_VERSION)


def make_vector(count: int, install: str, tables: str, fields: bool, jvm_args=(),
                expected_data_version: str | None = R.GAME_DATA,
                level: int | None = None):
    from crforge_env import VectorBattle

    threads = int(os.environ.get("TB_ORACLE_THREADS", "1"))
    v = VectorBattle(count, threads, install=install, tables=tables, config=ladder_config(level=level),
                     fields=fields, jvm_args=list(jvm_args))
    # Autoreset stays on: crforge refuses to step a finished battle otherwise, and a wave steps
    # every battle until its last game ends. A finished battle's next episode is never read.
    if v.schema.play_delay_ticks != R.COMMAND_DELAY_TICKS:
        raise RuntimeError(f"command delay {v.schema.play_delay_ticks} != {R.COMMAND_DELAY_TICKS}")
    if expected_data_version is not None and v.data_version != expected_data_version:
        raise RuntimeError(f"tables are data version {v.data_version}, not {expected_data_version}")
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


def _is_tty(stream) -> bool:
    try:
        return bool(stream is not None and callable(getattr(stream, "isatty", None)) and stream.isatty())
    except Exception:
        return False


def _render_tty_bar(done: int, total: int, elapsed: float, *, note: str = "") -> str:
    width = 20
    frac = min(1.0, max(0.0, done / max(total, 1)))
    filled = int(round(frac * width))
    bar = "█" * filled + "░" * (width - filled)
    pct = 100.0 * frac
    if done > 0 and done < total:
        rate = elapsed / done
        tail = f" · {rate:.1f} s/game · ETA {_fmt_dur(rate * (total - done))}"
    elif done >= total:
        rate = elapsed / max(done, 1)
        tail = f" · {rate:.1f} s/game · done"
    else:
        tail = f" · {note}" if note else ""
    return f"\r[runner] [{bar}] {done}/{total} games ({pct:.0f}%) · elapsed {_fmt_dur(elapsed)}{tail}\x1b[K"


def _fmt_dur(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


def latency_stats(ms: list[float]) -> dict:
    """Mean, median (p50), 95th percentile and maximum of one seat's decision times, in ms."""
    if not ms:
        return {"mean": None, "p50": None, "p95": None, "max": None}
    a = np.asarray(ms, float)
    return {"mean": round(float(a.mean()), 2), "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2), "max": round(float(a.max()), 2)}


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
    if platform.system() == "Darwin" and (not cpu or cpu.lower() in ("arm", "arm64", "i386")):
        try:
            q_cpu = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5,
            )
            brand = q_cpu.stdout.strip()
            if q_cpu.returncode == 0 and brand:
                cpu = brand
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        cores = sorted(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count()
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
         out_path: str | Path | None, envs: int = 16, jvm_args=(), log=sys.stderr,
         deadline_ms: float | None = None,
         hang_watchdog_s: float | None = R.HANG_WATCHDOG_S,
         expected_data_version: str | None = R.GAME_DATA,
         return_records: bool = False,
         level: int | None = None) -> dict:
    """Plays ``games``.

    By default ``deadline_ms=None`` runs deterministically without auto-forfeiting minor per-tick
    lag spikes; when an explicit ``deadline_ms`` is passed, calls exceeding it are forfeited to
    ``WAIT`` as before. ``hang_watchdog_s`` (default ``rules.HANG_WATCHDOG_S``, 3.0 s) aborts and
    flags genuinely frozen bot calls as hang faults for review."""
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        skip = done_games(out_path)
    else:
        skip = set()
    todo = [g for g in games if g.game not in skip]
    log.write(f"[runner] {len(games)} games, {len(skip)} already written, {len(todo)} to play\n")
    if not todo:
        res = {"played": 0}
        if return_records:
            res["records"] = []
        return res
    entries = {b["id"]: b for b in roster["bots"]}
    needed = sorted({b for g in todo for b in g.seats})
    bots, views, oracles = {}, {}, {}
    bot_needs_fields: dict[str, bool] = {}
    bot_needs_oracle: dict[str, bool] = {}
    bot_hidden_reads: dict[str, tuple[str, ...]] = {}
    bot_init_times: dict[str, float] = {}
    for b in needed:
        t0 = time.time()
        if "bot" in entries[b] and entries[b]["bot"] is not None:
            bots[b] = make(entries[b]["bot"])
        else:
            bots[b] = make(entries[b]["factory"], entries[b].get("args"))
        bot_init_times[b] = time.time() - t0
        bot_needs_fields[b] = bool(entries[b].get("needs_fields") or getattr(bots[b], "needs_fields", False))
        bot_needs_oracle[b] = bool(entries[b].get("needs_oracle") or getattr(bots[b], "needs_oracle", False))
        if "hidden_reads" in entries[b]:
            bot_hidden_reads[b] = tuple(entries[b]["hidden_reads"])
        elif getattr(bots[b], "hidden_reads", ()):
            bot_hidden_reads[b] = validate_user_hidden_reads(getattr(bots[b], "hidden_reads", ()))
        else:
            bot_hidden_reads[b] = ()
    fields = any(bot_needs_fields.values())
    n = min(envs, len(todo))
    v = make_vector(n, install, tables, fields, jvm_args, expected_data_version=expected_data_version, level=level)
    registry = None
    if fields:
        from crforge_env.fields import Registry

        registry = Registry.from_metadata(v.metadata["fields"])
    for b in needed:
        t0 = time.time()
        if entries[b].get("vocabulary") and entries[b]["vocabulary"] != v.data_version:
            from .vocab import VocabRemap

            bots[b] = VocabRemap(bots[b], entries[b]["vocabulary"])
        view = BotView(v, fields=bot_needs_fields[b], tables_dir=tables)
        views[b] = view
        reg = None if registry is None or not bot_needs_fields[b] else \
            PublicRegistry(registry, bot_hidden_reads[b])
        if bot_needs_oracle[b]:
            from .lookahead import PublicLookahead

            reseed = int(entries[b].get("oracle_reseed", getattr(bots[b], "oracle_reseed", 20261217)))
            oracle = PublicLookahead(v, reseed=reseed, install=install, tables=tables)
            oracle._set_allowed(())
            oracles[b] = oracle
            bots[b].bind(view, reg, oracle)
        else:
            bots[b].bind(view, reg)
        log.write(f"[runner] bot {b} ready in {bot_init_times[b] + (time.time() - t0):.1f} s\n")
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
    first_ability = getattr(s, "ability", lambda k: 1 + 4 * 18 * 32 + k)(0) if hasattr(s, "ability") else 1 + 4 * 18 * 32
    header_map = getattr(s, "header", None) or {}
    obs_width = v.observations.shape[-1]

    def _hdr_idx(name: str) -> int | None:
        idxs = header_map.get(name)
        if idxs and int(idxs[0]) < obs_width:
            return int(idxs[0])
        return None

    h_elixir = _hdr_idx("elixir")
    h_pending_count = _hdr_idx("pending_count")
    h_last_refusal = _hdr_idx("last_refusal")
    h_last_run_refusal = _hdr_idx("last_run_refusal")
    h_last_ab_run_refusal = _hdr_idx("last_ability_run_refusal")
    h_ent_count = _hdr_idx("entity_count")
    h_ent_overflow = _hdr_idx("entity_overflow")
    h_hand_card = tuple(int(x) for x in (header_map.get("hand_card") or ()) if int(x) < obs_width)
    h_own_towers = tuple(_hdr_idx(k) for k in ("own_king_hp", "own_left_hp", "own_right_hp"))
    h_enemy_towers = tuple(_hdr_idx(k) for k in ("enemy_king_hp", "enemy_left_hp", "enemy_right_hp"))
    refusal_names = dict(getattr(s, "refusals", None) or {})
    meta_enums = ((getattr(v, "metadata", None) or {}).get("fields") or {}).get("enums") or {}
    run_refusal_names = {int(k): str(val) for k, val in (meta_enums.get("run_refusal") or {}).items()} or dict(RUN_REFUSAL_NAMES)
    ab_run_refusal_names = {int(k): str(val) for k, val in (meta_enums.get("ability_refusal") or {}).items()} or dict(ABILITY_RUN_REFUSAL_NAMES)
    vocab_names = list(getattr(v, "vocabulary", None) or ())
    cols_n = int(getattr(s, "cols", 18))
    rows_n = int(getattr(s, "rows", 32))
    cfg_meta = (getattr(v, "metadata", None) or {}).get("config", {})
    eff_card_level = int(cfg_meta.get("level", R.CARD_LEVEL if level is None else int(level)))
    eff_tower_level = int(cfg_meta.get("tower_level", eff_card_level))
    played = 0
    collected: list[dict] = []
    t_start = time.time()
    n_waves = (len(todo) + n - 1) // n
    tty = _is_tty(log)
    out_ctx = open(out_path, "a", encoding="utf-8") if out_path is not None else None
    try:
        for w in range(0, len(todo), n):
            wave = todo[w:w + n]
            real = len(wave)
            padded = wave + [wave[-1]] * (n - real)
            setups = [[deck_setup(v, pool[g.decks[seat]]) for g in padded] for seat in (0, 1)]
            v.reset([g.seed for g in padded],
                    [x[0] for x in setups[0]], [x[0] for x in setups[1]],
                    [x[1] for x in setups[0]], [x[1] for x in setups[1]],
                    [x[2] for x in setups[0]], [x[2] for x in setups[1]])
            bot_wave_seats = {b: [] for b in bots}
            for i, g in enumerate(wave):
                for seat in (0, 1):
                    bot_wave_seats[g.seats[seat]].append((i, seat))
            for b, view in views.items():  # each bot sees its own seats' rows only
                view._clear()
                own = bot_wave_seats[b]
                if own:
                    view._fill(v.observations, v.masks, *map(np.array, zip(*own)))
            recs = []
            for i, g in enumerate(wave):
                decks = (setups[0][i][0], setups[1][i][0])
                slots = (setups[0][i][1], setups[1][i][1])
                towers = (setups[0][i][2].towers, setups[1][i][2].towers)
                for seat in (0, 1):
                    # Fair-play Game metadata: own deck, own slots, own tower, visible opponent tower only.
                    opaque_id = f"g{played + i}"
                    bots[g.seats[seat]].begin(
                        i, seat,
                        Game(
                            opaque_id, seat,
                            tuple(decks[seat]), tuple(slots[seat]),
                            towers[seat], towers[1 - seat],
                            seat_rng(g.seed, seat, g.seats[seat]),
                            card_level=eff_card_level,
                            tower_level=eff_tower_level,
                        ),
                    )
                recs.append({"actions": [[], []], "hashes": [], "illegal": [0, 0],
                             "run_refusals": [0, 0], "ability_run_refusals": [0, 0],
                             "refusal_counts": [{}, {}], "refusal_samples": [[], []],
                             "run_refusal_counts": [{}, {}], "run_refusal_samples": [[], []],
                             "ability_run_refusal_counts": [{}, {}],
                             "slot_plays": [[0, 0, 0, 0], [0, 0, 0, 0]],
                             "tile_stats": [{"n": 0, "sum_col": 0, "sum_row": 0, "own_half": 0, "left_half": 0},
                                            {"n": 0, "sum_col": 0, "sum_row": 0, "own_half": 0, "left_half": 0}],
                             "first_play_tick": [None, None],
                             "last_played_card": [None, None],
                             "capped_wait_decisions": [0, 0], "capped_wait_streak": [0, 0],
                             "elixir_leaked": [0.0, 0.0],
                             "max_capped_wait_streak": [0, 0], "cur_streak_start": [None, None],
                             "stall_start_tick": [None, None], "stall_event": [None, None],
                             "bot_errors": [0, 0], "error_msgs": [], "t0": time.time(),
                             "late": [0, 0], "ms": [[], []], "non_wait_ms": [[], []],
                             "card_plays": [0, 0], "ability_windows": [0, 0], "ability_plays": [0, 0],
                             "hangs": [0, 0], "hang_msgs": [], "hang_fault": None,
                             "warmup_ms": [None, None]})
            active = np.zeros(n, bool)
            active[:real] = True
            # Precompute per-bot (env, seat) arrays per wave; filter by active[e] each tick.
            bot_e = {b: np.array([e for e, _ in pairs], np.int32) for b, pairs in bot_wave_seats.items()}
            bot_s = {b: np.array([st for _, st in pairs], np.int32) for b, pairs in bot_wave_seats.items()}
            steps = 0
            next_hb = (time.time() + 1.0) if tty else ((time.time() + 15.0) if w == 0 else float("inf"))
            if tty and w == 0:
                log.write(_render_tty_bar(0, len(todo), 0.0, note=f"wave 1/{n_waves}"))
                log.flush()
            while active.any():
                ticks = v.infos[:, info["tick"]].copy()
                live = np.flatnonzero(active)
                now = time.time()
                if now >= next_hb:
                    max_tick = int(ticks[live].max()) if len(live) else 0
                    if tty:
                        log.write(_render_tty_bar(played, len(todo), now - t_start, note=f"wave {w // n + 1}/{n_waves}, tick {max_tick}"))
                        log.flush()
                        next_hb = now + 1.0
                    else:
                        log.write(f"[runner] wave 1/{n_waves} in progress (tick {max_tick}, {_fmt_dur(now - t_start)} elapsed)...\n")
                        log.flush()
                        next_hb = now + 30.0
                for i in live:
                    if ticks[i] % R.HASH_EVERY_TICKS == 0:
                        recs[i]["hashes"].append([int(ticks[i]), obs_hash(v, i)])
                    if v.masks.shape[-1] > first_ability:
                        for seat in (0, 1):
                            if np.any(v.masks[i, seat, first_ability:] != 0):
                                recs[i]["ability_windows"][seat] += 1
                acts = np.zeros((n, 2), np.int32)
                for b, bot in bots.items():
                    be = bot_e[b]
                    if not len(be):
                        continue
                    keep = active[be]
                    if not keep.any():
                        continue
                    e_all, st_all = be[keep], bot_s[b][keep]
                    views[b]._fill(v.observations, v.masks, e_all, st_all)  # before the clock starts
                    size = batch[b] or len(e_all)
                    oracle = oracles.get(b)
                    for c in range(0, len(e_all), size):
                        e, st = e_all[c:c + size], st_all[c:c + size]
                        if oracle is not None:
                            oracle._set_allowed(zip(e.tolist(), st.tolist()))
                        t_call = time.perf_counter()
                        try:
                            a = np.asarray(bot.act(e, st), np.int32)
                            if a.shape != (len(e),):
                                raise ValueError(f"act() returned shape {a.shape}, expected ({len(e)},)")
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
                        finally:
                            if oracle is not None:
                                oracle._set_allowed(())
                        late = deadline_ms is not None and ms > deadline_ms
                        hung = hang_watchdog_s is not None and ms > hang_watchdog_s * 1000.0
                        for k, (ee, ss) in enumerate(zip(e.tolist(), st.tolist())):
                            if recs[ee]["warmup_ms"][ss] is None:
                                # the seat's first decision of the game (warm-up, model load) is
                                # not timed: never forfeited, its time recorded apart
                                recs[ee]["warmup_ms"][ss] = round(ms, 2)
                                continue
                            recs[ee]["ms"][ss].append(ms)
                            if int(a[k]) != s.wait:
                                recs[ee]["non_wait_ms"][ss].append(ms)
                            if hung:
                                recs[ee]["hangs"][ss] += 1
                                if len(recs[ee]["hang_msgs"]) < 3:
                                    recs[ee]["hang_msgs"].append([int(ticks[ee]), ss, round(ms, 2)])
                                if recs[ee]["hang_fault"] is None:
                                    recs[ee]["hang_fault"] = {
                                        "kind": "hang_watchdog",
                                        "signature": f"seat{ss}_hang",
                                        "tick": int(ticks[ee]),
                                        "ms": round(ms, 2),
                                    }
                                log.write(f"[runner] hang watchdog: {wave[ee].game} seat {ss} ({b}) "
                                          f"took {ms:.1f} ms (> {hang_watchdog_s * 1000.0:.0f} ms) "
                                          f"at tick {int(ticks[ee])}\n")
                            if late:  # forfeited: the wait is applied, the late answer dropped
                                recs[ee]["late"][ss] += 1
                                a[k] = s.wait
                        acts[e, st] = a
                step_meta: dict[tuple[int, int], tuple[int, str | None, int | None, int | None, int | None]] = {}
                for i in live:
                    for seat in (0, 1):
                        if h_last_run_refusal is not None:
                            rr = int(v.observations[i, seat, h_last_run_refusal])
                            if rr != 0:
                                recs[i]["run_refusals"][seat] += 1
                                rr_name = run_refusal_names.get(rr, f"code_{rr}")
                                rc = recs[i]["run_refusal_counts"][seat]
                                rc[rr_name] = rc.get(rr_name, 0) + 1
                                if len(recs[i]["run_refusal_samples"][seat]) < 3:
                                    recs[i]["run_refusal_samples"][seat].append({
                                        "tick": int(ticks[i]), "code": rr_name,
                                        "last_card": recs[i]["last_played_card"][seat],
                                    })
                        if h_last_ab_run_refusal is not None:
                            arr = int(v.observations[i, seat, h_last_ab_run_refusal])
                            if arr != 0:
                                recs[i]["ability_run_refusals"][seat] += 1
                                arr_name = ab_run_refusal_names.get(arr, f"code_{arr}")
                                arc = recs[i]["ability_run_refusal_counts"][seat]
                                arc[arr_name] = arc.get(arr_name, 0) + 1
                        act_val = int(acts[i, seat])
                        if act_val != s.wait:
                            recs[i]["actions"][seat].append([int(ticks[i]), act_val])
                            if recs[i]["first_play_tick"][seat] is None:
                                recs[i]["first_play_tick"][seat] = int(ticks[i])
                            slot_i: int | None = None
                            col_i: int | None = None
                            row_i: int | None = None
                            card_n: str | None = None
                            if act_val >= first_ability:
                                recs[i]["ability_plays"][seat] += 1
                                slot_i = act_val - first_ability
                            else:
                                recs[i]["card_plays"][seat] += 1
                                if 0 < act_val < first_ability:
                                    slot_i, rem_t = divmod(act_val - 1, cols_n * rows_n)
                                    row_i, col_i = divmod(rem_t, cols_n)
                                    if 0 <= slot_i < 4:
                                        recs[i]["slot_plays"][seat][slot_i] += 1
                                        if slot_i < len(h_hand_card):
                                            cid = int(v.observations[i, seat, h_hand_card[slot_i]])
                                            if 0 <= cid < len(vocab_names):
                                                card_n = vocab_names[cid]
                                                recs[i]["last_played_card"][seat] = card_n
                                    ts = recs[i]["tile_stats"][seat]
                                    ts["n"] += 1
                                    ts["sum_col"] += col_i
                                    ts["sum_row"] += row_i
                                    if row_i < (rows_n // 2):
                                        ts["own_half"] += 1
                                    if col_i < (cols_n // 2):
                                        ts["left_half"] += 1
                            step_meta[(i, seat)] = (act_val, card_n, slot_i, col_i, row_i)
                            recs[i]["capped_wait_streak"][seat] = 0
                            recs[i]["cur_streak_start"][seat] = None
                        elif h_elixir is not None:
                            has_played = (recs[i]["card_plays"][seat] + recs[i]["ability_plays"][seat]) > 0
                            elixir_val = int(v.observations[i, seat, h_elixir])
                            pend_val = int(v.observations[i, seat, h_pending_count]) if h_pending_count is not None else 0
                            mask_end = min(first_ability, v.masks.shape[-1])
                            can_play_card = mask_end > 1 and bool(np.any(v.masks[i, seat, 1:mask_end] != 0))
                            if has_played and elixir_val >= STALL_ELIXIR_RAW and pend_val == 0 and can_play_card:
                                streak = recs[i]["capped_wait_streak"][seat] + 1
                                recs[i]["capped_wait_streak"][seat] = streak
                                recs[i]["capped_wait_decisions"][seat] += 1
                                # Exact Clash Royale elixir leak in elixir units (1x <2:00, 2x 2:00-4:00, 3x >=4:00)
                                t_bat_s = max(0.0, (int(ticks[i]) - 80) * 0.05)
                                e_mult = 1.0 if t_bat_s < 120.0 else (2.0 if t_bat_s < 240.0 else 3.0)
                                recs[i]["elixir_leaked"][seat] += (e_mult / 2.8) * (R.DECISION_TICKS * 0.05)
                                if streak == 1:
                                    recs[i]["cur_streak_start"][seat] = int(ticks[i])
                                if streak > recs[i]["max_capped_wait_streak"][seat]:
                                    recs[i]["max_capped_wait_streak"][seat] = streak
                                if streak == STALL_STREAK_THRESHOLD and recs[i]["stall_start_tick"][seat] is None:
                                    recs[i]["stall_start_tick"][seat] = recs[i]["cur_streak_start"][seat]
                                    obs_row = v.observations[i, seat]
                                    recs[i]["stall_event"][seat] = {
                                        "start_tick": recs[i]["cur_streak_start"][seat],
                                        "detect_tick": int(ticks[i]),
                                        "elixir": round(elixir_val / 10000.0, 2),
                                        "legal_tiles": int(np.count_nonzero(v.masks[i, seat, 1:mask_end])),
                                        "entity_count": int(obs_row[h_ent_count]) if h_ent_count is not None else None,
                                        "entity_overflow": int(obs_row[h_ent_overflow]) if h_ent_overflow is not None else None,
                                        "own_towers_hp": [int(obs_row[k]) for k in h_own_towers if k is not None],
                                        "enemy_towers_hp": [int(obs_row[k]) for k in h_enemy_towers if k is not None],
                                        "last_played_card": recs[i]["last_played_card"][seat],
                                        "prior_illegal": int(recs[i]["illegal"][seat]),
                                        "prior_run_refusals": int(recs[i]["run_refusals"][seat]),
                                        "prior_errors": int(recs[i]["bot_errors"][seat]),
                                    }
                            else:
                                recs[i]["capped_wait_streak"][seat] = 0
                                recs[i]["cur_streak_start"][seat] = None
                v.step(acts)
                steps += 1
                for i in live:
                    for seat in (0, 1):
                        ill = int(v.infos[i, info[f"illegal_{seat}"]])
                        if ill:
                            recs[i]["illegal"][seat] += ill
                            ref_name = "ILLEGAL"
                            if not v.dones[i] and h_last_refusal is not None:
                                code = int(v.observations[i, seat, h_last_refusal])
                                if code != 0:
                                    ref_name = refusal_names.get(code, f"code_{code}")
                            rc = recs[i]["refusal_counts"][seat]
                            rc[ref_name] = rc.get(ref_name, 0) + 1
                            if len(recs[i]["refusal_samples"][seat]) < 3:
                                act_v, card_n, slot_i, col_i, row_i = step_meta.get((i, seat), (int(acts[i, seat]), None, None, None, None))
                                recs[i]["refusal_samples"][seat].append({
                                    "tick": int(ticks[i]), "code": ref_name, "action": act_v,
                                    "slot": slot_i, "card": card_n, "col": col_i, "row": row_i,
                                })
                    hung_out = recs[i]["hang_fault"] is not None
                    if not v.dones[i] and steps < R.MAX_DECISIONS and not hung_out:
                        continue
                    active[i] = False
                    g = wave[i]
                    row = v.infos[i]
                    winner = int(row[info["winner"]])
                    if hung_out:
                        result, score = "none", None
                    elif winner in (0, 1):
                        result, score = f"seat{winner}", 1.0 - winner
                    elif winner == s.winner_draw:
                        result, score = "draw", 0.5
                    else:
                        result, score = "none", None
                    fault = v.fault(i)
                    fault_rec = ({"kind": fault.kind, "signature": fault.signature, "tick": fault.tick}
                                 if fault is not None else recs[i]["hang_fault"])
                    end_tick = int(row[info["tick"]])
                    r = recs[i]
                    r["hashes"].append([end_tick, obs_hash(v, i)])
                    record = {
                        "run": g.run, "game": g.game, "matchup": g.matchup, "seed": g.seed,
                        "seats": list(g.seats), "decks": list(g.decks),
                        "towers": [setups[0][i][2].towers, setups[1][i][2].towers],
                        "result": result, "score_seat0": score,
                        "crowns": [int(row[info["crowns_0"]]), int(row[info["crowns_1"]])],
                        "end_tick": end_tick,
                        "truncated": bool(row[info["truncated"]]) or not v.dones[i] or hung_out,
                        "fault": fault_rec,
                        "illegal": r["illegal"], "bot_errors": r["bot_errors"], "error_msgs": r["error_msgs"],
                        "refusal_counts": r["refusal_counts"],
                        "refusal_samples": r["refusal_samples"],
                        "run_refusals": r["run_refusals"],
                        "run_refusal_counts": r["run_refusal_counts"],
                        "run_refusal_samples": r["run_refusal_samples"],
                        "ability_run_refusals": r["ability_run_refusals"],
                        "ability_run_refusal_counts": r["ability_run_refusal_counts"],
                        "slot_plays": r["slot_plays"],
                        "tile_stats": r["tile_stats"],
                        "first_play_tick": r["first_play_tick"],
                        "capped_wait_decisions": r["capped_wait_decisions"],
                        "elixir_leaked": [round(float(r["elixir_leaked"][0]), 2), round(float(r["elixir_leaked"][1]), 2)],
                        "max_capped_wait_streak": r["max_capped_wait_streak"],
                        "capped_wait_tail": r["capped_wait_streak"],
                        "stall_start_tick": r["stall_start_tick"],
                        "stall_event": r["stall_event"],
                        "stalled": [st >= STALL_STREAK_THRESHOLD for st in r["max_capped_wait_streak"]],
                        "bot_stats": [bots[g.seats[seat]].game_stats(i, seat) for seat in (0, 1)],
                        "deadline_ms": deadline_ms,
                        "hang_watchdog_s": hang_watchdog_s,
                        "decisions": [len(r["ms"][0]), len(r["ms"][1])],
                        "non_wait_decisions": [len(r["non_wait_ms"][0]), len(r["non_wait_ms"][1])],
                        "card_plays": r["card_plays"],
                        "ability_windows": r["ability_windows"],
                        "ability_plays": r["ability_plays"],
                        "late": r["late"],
                        "hangs": r["hangs"], "hang_msgs": r["hang_msgs"],
                        "latency_ms": [latency_stats(r["ms"][0]), latency_stats(r["ms"][1])],
                        "non_wait_latency_ms": [latency_stats(r["non_wait_ms"][0]),
                                                latency_stats(r["non_wait_ms"][1])],
                        "warmup_ms": r["warmup_ms"], "hardware": hw,
                        "wall_s": round(time.time() - r["t0"], 1),
                        "pins": pin, "actions": r["actions"], "state_hashes": r["hashes"],
                    }
                    if out_ctx is not None:
                        out_ctx.write(json.dumps(record, separators=(",", ":")) + "\n")
                        out_ctx.flush()
                    if return_records:
                        collected.append(record)
                    for seat in (0, 1):
                        bots[g.seats[seat]].end(i, seat)
                        views[g.seats[seat]]._clear_row(i, seat)
                    played += 1
            el = time.time() - t_start
            if tty:
                end_nl = "\n" if played >= len(todo) else ""
                log.write(_render_tty_bar(played, len(todo), el) + end_nl)
                log.flush()
            else:
                rate = el / max(played, 1)
                rem = len(todo) - played
                pct = 100.0 * played / max(len(todo), 1)
                eta = f", ETA {_fmt_dur(rate * rem)}" if rem > 0 else ", done"
                log.write(f"[runner] wave {w // n + 1}/{n_waves}: {played}/{len(todo)} games ({pct:.0f}%), "
                          f"elapsed {_fmt_dur(el)}, {rate:.1f} s/game{eta}\n")
                log.flush()
    finally:
        if tty and played < len(todo):
            log.write("\n")
            log.flush()
        if out_ctx is not None:
            out_ctx.close()
        for oracle in oracles.values():
            oracle.close()
        v.close()
    bot_descs = {}
    for b in bots:
        desc = dict(bots[b].describe() or {})
        desc.setdefault("bot_class", type(bots[b]).__name__)
        desc.setdefault("needs_fields", bot_needs_fields[b])
        if bot_hidden_reads[b]:
            desc.setdefault("hidden_reads", list(bot_hidden_reads[b]))
        desc.setdefault("needs_oracle", bot_needs_oracle[b])
        if batch[b] is not None:
            desc.setdefault("max_batch", batch[b])
        bot_descs[b] = desc
    res = {"played": played, "seconds": time.time() - t_start, "hardware": hw,
           "bots": bot_descs}
    if return_records:
        res["records"] = collected
    return res
