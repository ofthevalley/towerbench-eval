"""8-point diagnostic & fair-play test suite (``towerbench test`` / ``tb.test``)."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import rules as R
from . import runner
from .bots import Bot, SingleGameBot, make
from .deck import Deck
from .schedule import GameSpec


def _merge_counts(dst: dict[str, int], src: dict[str, int] | None) -> None:
    if not src:
        return
    for k, v in src.items():
        dst[str(k)] = dst.get(str(k), 0) + int(v)


def build_diagnostic_analytics(
    records: list[dict[str, Any]],
    candidate_id: str,
    *,
    bot_name: str | None = None,
    bot_meta: dict[str, Any] | None = None,
    card_level: int | None = None,
) -> dict[str, Any]:
    """Aggregate paste-friendly adapter compatibility diagnostics from game records."""
    from . import __version__ as tb_version

    games_n = 0
    decisions_total = 0
    non_wait_total = 0
    card_plays_total = 0
    ability_plays_total = 0
    ability_windows_total = 0
    illegal_total = 0
    run_refusals_total = 0
    ability_run_refusals_total = 0
    bot_errors_total = 0
    hangs_total = 0
    faults_total = 0
    stalled_games = 0
    stalled_to_end = 0
    max_stall_streak = 0
    earliest_stall_tick: int | None = None

    slot_plays = [0, 0, 0, 0]
    first_play_ticks: list[int] = []
    refusal_counts: dict[str, int] = {}
    refusal_samples: list[dict[str, Any]] = []
    run_refusal_counts: dict[str, int] = {}
    run_refusal_samples: list[dict[str, Any]] = []
    ability_run_refusal_counts: dict[str, int] = {}
    stall_samples: list[dict[str, Any]] = []
    error_samples: list[dict[str, Any]] = []
    hang_samples: list[dict[str, Any]] = []
    fault_samples: list[dict[str, Any]] = []
    seen_error_keys: set[tuple[int, str]] = set()
    bot_stats_num: dict[str, list[float]] = {}

    seat_acc = [
        {"games": 0, "clean_games": 0, "wins": 0.0, "plays": 0, "illegal": 0,
         "run_refusals": 0, "errors": 0, "stalls": 0,
         "tile_n": 0, "sum_col": 0, "sum_row": 0, "own_half": 0, "left_half": 0}
        for _ in (0, 1)
    ]

    pins_out: dict[str, Any] = {}
    hw_out: dict[str, Any] = {}

    for rec in records:
        seats = rec.get("seats") or []
        if candidate_id not in seats:
            continue
        seat = 0 if seats[0] == candidate_id else 1
        games_n += 1
        if not pins_out and isinstance(rec.get("pins"), dict):
            pins_out = dict(rec["pins"])
        if not hw_out and isinstance(rec.get("hardware"), dict):
            hw = rec["hardware"]
            # Deliberately omit hostname and local paths so the report is safe to share publicly.
            hw_out = {"cpu": hw.get("cpu"), "gpu": hw.get("gpu")}

        sa = seat_acc[seat]
        sa["games"] += 1
        dec_n = int(rec.get("decisions", [0, 0])[seat])
        nw_n = int(rec.get("non_wait_decisions", [0, 0])[seat])
        cp = int(rec.get("card_plays", [0, 0])[seat])
        ap = int(rec.get("ability_plays", [0, 0])[seat])
        aw = int(rec.get("ability_windows", [0, 0])[seat])
        ill = int(rec.get("illegal", [0, 0])[seat])
        rr = int(rec.get("run_refusals", [0, 0])[seat])
        arr = int(rec.get("ability_run_refusals", [0, 0])[seat])
        errs = int(rec.get("bot_errors", [0, 0])[seat])
        hangs = int(rec.get("hangs", [0, 0])[seat])

        decisions_total += dec_n
        non_wait_total += nw_n
        card_plays_total += cp
        ability_plays_total += ap
        ability_windows_total += aw
        illegal_total += ill
        run_refusals_total += rr
        ability_run_refusals_total += arr
        bot_errors_total += errs
        hangs_total += hangs

        sa["plays"] += cp + ap
        sa["illegal"] += ill
        sa["run_refusals"] += rr
        sa["errors"] += errs

        score0 = rec.get("score_seat0")
        if score0 is not None and rec.get("fault") is None and not rec.get("truncated"):
            sa["clean_games"] += 1
            sa["wins"] += float(score0) if seat == 0 else (1.0 - float(score0))

        sp = rec.get("slot_plays")
        if isinstance(sp, list) and len(sp) > seat and len(sp[seat]) == 4:
            for k in range(4):
                slot_plays[k] += int(sp[seat][k])

        ts_list = rec.get("tile_stats")
        if isinstance(ts_list, list) and len(ts_list) > seat and isinstance(ts_list[seat], dict):
            ts = ts_list[seat]
            sa["tile_n"] += int(ts.get("n", 0))
            sa["sum_col"] += int(ts.get("sum_col", 0))
            sa["sum_row"] += int(ts.get("sum_row", 0))
            sa["own_half"] += int(ts.get("own_half", 0))
            sa["left_half"] += int(ts.get("left_half", 0))

        fpt = rec.get("first_play_tick")
        if isinstance(fpt, list) and len(fpt) > seat and fpt[seat] is not None:
            first_play_ticks.append(int(fpt[seat]))

        rc_list = rec.get("refusal_counts")
        if isinstance(rc_list, list) and len(rc_list) > seat:
            _merge_counts(refusal_counts, rc_list[seat])
        rs_list = rec.get("refusal_samples")
        if isinstance(rs_list, list) and len(rs_list) > seat:
            for item in rs_list[seat] or ():
                if len(refusal_samples) < 5:
                    refusal_samples.append({"game": rec.get("game"), "seat": seat, **item})

        rrc_list = rec.get("run_refusal_counts")
        if isinstance(rrc_list, list) and len(rrc_list) > seat:
            _merge_counts(run_refusal_counts, rrc_list[seat])
        rrs_list = rec.get("run_refusal_samples")
        if isinstance(rrs_list, list) and len(rrs_list) > seat:
            for item in rrs_list[seat] or ():
                if len(run_refusal_samples) < 5:
                    run_refusal_samples.append({"game": rec.get("game"), "seat": seat, **item})

        arc_list = rec.get("ability_run_refusal_counts")
        if isinstance(arc_list, list) and len(arc_list) > seat:
            _merge_counts(ability_run_refusal_counts, arc_list[seat])

        streak = int(rec.get("max_capped_wait_streak", [0, 0])[seat])
        tail = int(rec.get("capped_wait_tail", [0, 0])[seat])
        if streak > max_stall_streak:
            max_stall_streak = streak
        if rec.get("stalled", [False, False])[seat]:
            stalled_games += 1
            sa["stalls"] += 1
            to_end = tail >= runner.STALL_STREAK_THRESHOLD
            if to_end:
                stalled_to_end += 1
            st_tick = rec.get("stall_start_tick", [None, None])[seat]
            if st_tick is not None and (earliest_stall_tick is None or int(st_tick) < earliest_stall_tick):
                earliest_stall_tick = int(st_tick)
            if len(stall_samples) < 3:
                ev_list = rec.get("stall_event")
                ev = ev_list[seat] if (isinstance(ev_list, list) and len(ev_list) > seat and isinstance(ev_list[seat], dict)) else {}
                decks = rec.get("decks") or []
                stall_samples.append({
                    "game": rec.get("game"),
                    "seat": seat,
                    "deck": decks[seat] if len(decks) > seat else None,
                    "start_tick": st_tick,
                    "end_tick": rec.get("end_tick"),
                    "max_streak": streak,
                    "stalled_to_end": to_end,
                    **ev,
                })

        for item in rec.get("error_msgs") or ():
            if len(item) >= 3 and int(item[1]) == seat:
                key = (seat, str(item[2]))
                if key not in seen_error_keys and len(error_samples) < 5:
                    seen_error_keys.add(key)
                    error_samples.append({"game": rec.get("game"), "tick": int(item[0]), "seat": seat, "msg": str(item[2])})

        for item in rec.get("hang_msgs") or ():
            if len(item) >= 3 and int(item[1]) == seat and len(hang_samples) < 3:
                hang_samples.append({"game": rec.get("game"), "tick": int(item[0]), "seat": seat, "ms": float(item[2])})

        if rec.get("fault") is not None:
            faults_total += 1
            if len(fault_samples) < 3:
                fault_samples.append({"game": rec.get("game"), **rec["fault"]})

        bs_list = rec.get("bot_stats")
        if isinstance(bs_list, list) and len(bs_list) > seat and isinstance(bs_list[seat], dict):
            for k, v in bs_list[seat].items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    bot_stats_num.setdefault(str(k), []).append(float(v))

    seat_summary: dict[str, dict[str, Any]] = {}
    for s_idx in (0, 1):
        sa = seat_acc[s_idx]
        tn = sa["tile_n"]
        seat_summary[f"seat{s_idx}"] = {
            "games": sa["games"],
            "win_rate": round(sa["wins"] / sa["clean_games"], 4) if sa["clean_games"] > 0 else None,
            "plays_per_game": round(sa["plays"] / sa["games"], 2) if sa["games"] > 0 else 0.0,
            "mean_col": round(sa["sum_col"] / tn, 2) if tn > 0 else None,
            "mean_row": round(sa["sum_row"] / tn, 2) if tn > 0 else None,
            "own_half_pct": round(100.0 * sa["own_half"] / tn, 1) if tn > 0 else None,
            "left_half_pct": round(100.0 * sa["left_half"] / tn, 1) if tn > 0 else None,
            "illegal": sa["illegal"],
            "run_refusals": sa["run_refusals"],
            "errors": sa["errors"],
            "stalls": sa["stalls"],
        }

    total_plays = card_plays_total + ability_plays_total
    wait_pct = round(100.0 * max(0, decisions_total - non_wait_total) / max(decisions_total, 1), 1) if decisions_total > 0 else None

    bot_stats_summary = {
        k: {"sum": round(float(sum(vals)), 2), "mean": round(float(np.mean(vals)), 3), "n": len(vals)}
        for k, vals in sorted(bot_stats_num.items())
    }

    # Automated compatibility hints based on concrete signals
    hints: list[str] = []
    if bot_errors_total > 0:
        hints.append("Bot raised exceptions during act() (fell back to WAIT) — inspect error samples above.")
    if any(k in refusal_counts for k in ("NO_TILE", "MASKED")):
        hints.append("NO_TILE/MASKED refusals — crforge Mask Rule 2 only opens exact landing tiles; wrap placement with tb.snap_action(slot, col, row, mask, schema).")
    if "START_COOLDOWN" in refusal_counts:
        hints.append("START_COOLDOWN refusals — wait until obs.play_open_in_ticks == 0 (or check mask[a] != 0) before playing.")
    if "CARD_PENDING" in refusal_counts or "ABILITY_PENDING" in refusal_counts:
        hints.append("CARD_PENDING/ABILITY_PENDING refusals — respect the 20-tick command delay (obs.hand[slot].pending / mask[a]).")
    if "NOT_ENOUGH_ELIXIR" in refusal_counts:
        hints.append("NOT_ENOUGH_ELIXIR refusals — account for obs.elixir_reserved (in-flight plays) and check mask[a] != 0.")
    if any(k in refusal_counts for k in ("NO_CHAMPION", "COOLDOWN", "NO_CHARGES", "NOT_CHAMPION", "ABILITY_DISABLED")):
        hints.append("Champion ability refusals — gate ability actions on mask[schema.ability(slot)] != 0.")
    if stalled_games > 0:
        has_stall_with_prior_rr = any((s.get("prior_run_refusals") or 0) > 0 for s in stall_samples)
        if has_stall_with_prior_rr:
            hints.append(
                "Mid/late-game 10-elixir stalls coincided with run-time refusals (20-tick delay) — "
                "monitor obs.last_run_refusal (or own.plays.* via needs_fields=True) so shadow/tracker state never desyncs."
            )
        elif stalled_to_end > 0:
            hints.append(
                "Mid/late-game 10-elixir stalls to game end detected (bot stopped acting while legal plays existed) — "
                "check adapter state sync, coordinate/mask rejection fallbacks, or -1 sentinels via tb.parse_obs()."
            )
        else:
            hints.append(
                f"Brief 10-elixir wait streaks (>=10s) occurred in {stalled_games} game(s), though the bot resumed playing before game end — "
                "verify whether this is intentional patience or occasional WAIT-lock."
            )
    s0, s1 = seat_summary["seat0"], seat_summary["seat1"]
    if s0["mean_row"] is not None and s1["mean_row"] is not None and abs(s0["mean_row"] - s1["mean_row"]) >= 5.0:
        hints.append(
            f"Seat 0 vs Seat 1 mean row differs by {abs(s0['mean_row'] - s1['mean_row']):.1f} tiles — "
            "likely seat Y-axis flip (seat 0 mirrors X, seat 1 mirrors Y; use tb.seat_to_battle / tb.battle_to_seat)."
        )
    if s0["games"] > 0 and s1["games"] > 0:
        p0, p1 = s0["plays_per_game"], s1["plays_per_game"]
        if max(p0, p1) >= 4.0 and min(p0, p1) / max(p0, p1) < 0.45:
            hints.append(f"Large seat play-rate asymmetry (seat 0: {p0:.1f} vs seat 1: {p1:.1f} plays/g) — check seat coordinate/frame handling.")
        if (s0["illegal"] == 0) != (s1["illegal"] == 0) and max(s0["illegal"], s1["illegal"]) >= 3:
            hints.append(f"Illegal actions occur on only one seat (seat 0: {s0['illegal']}, seat 1: {s1['illegal']}) — likely seat-frame transform bug.")
    if card_plays_total >= 16 and any(c == 0 for c in slot_plays):
        hints.append(f"Hand slot distribution has an unused slot ({slot_plays}) — check 0..3 hand-slot indexing.")
    if ability_windows_total > 0 and ability_plays_total == 0:
        hints.append(f"0 / {ability_windows_total} legal Hero/Champion ability windows used — ensure adapter maps ability actions (schema.ability(0/1)).")
    if run_refusals_total > 0 and total_plays > 0 and (run_refusals_total / total_plays) >= 0.05 and stalled_games == 0:
        hints.append("High run-time refusal rate (>=5% of plays failed 20 ticks after submission) — check placement stability and building collisions.")

    has_issues = bool(
        bot_errors_total > 0
        or illegal_total > 0
        or hangs_total > 0
        or faults_total > 0
        or stalled_games > 0
        or (s0["mean_row"] is not None and s1["mean_row"] is not None and abs(s0["mean_row"] - s1["mean_row"]) >= 5.0)
        or (run_refusals_total > 0 and total_plays > 0 and (run_refusals_total / total_plays) >= 0.05)
    )

    clean_bot_meta: dict[str, Any] = {}
    if isinstance(bot_meta, dict):
        for k in ("bot_class", "kind", "name", "needs_fields", "hidden_reads", "needs_oracle", "max_batch", "vocabulary_remap"):
            if k in bot_meta and bot_meta[k] is not None:
                clean_bot_meta[k] = bot_meta[k]

    return {
        "towerbench_version": tb_version,
        "bot": bot_name or candidate_id,
        "bot_meta": clean_bot_meta,
        "pins": pins_out,
        "card_level": card_level if card_level is not None else R.CARD_LEVEL,
        "hardware": hw_out,
        "games": games_n,
        "decisions": decisions_total,
        "wait_pct": wait_pct,
        "card_plays": card_plays_total,
        "plays_per_game": round(total_plays / games_n, 2) if games_n > 0 else 0.0,
        "first_play_tick_median": int(round(float(np.median(first_play_ticks)))) if first_play_ticks else None,
        "slot_plays": slot_plays,
        "ability_plays": ability_plays_total,
        "ability_windows": ability_windows_total,
        "seats": seat_summary,
        "illegal_actions": illegal_total,
        "refusal_counts": dict(sorted(refusal_counts.items(), key=lambda kv: -kv[1])),
        "refusal_samples": refusal_samples,
        "run_refusals": run_refusals_total,
        "run_refusal_counts": dict(sorted(run_refusal_counts.items(), key=lambda kv: -kv[1])),
        "run_refusal_samples": run_refusal_samples,
        "ability_run_refusals": ability_run_refusals_total,
        "ability_run_refusal_counts": dict(sorted(ability_run_refusal_counts.items(), key=lambda kv: -kv[1])),
        "stalled_games": stalled_games,
        "stalled_to_end": stalled_to_end,
        "max_capped_wait_streak": max_stall_streak,
        "earliest_stall_tick": earliest_stall_tick,
        "stall_samples": stall_samples,
        "bot_errors": bot_errors_total,
        "error_samples": error_samples,
        "hangs": hangs_total,
        "hang_samples": hang_samples,
        "faults": faults_total,
        "fault_samples": fault_samples,
        "bot_stats": bot_stats_summary,
        "hints": hints,
        "has_issues": has_issues,
    }


def format_diagnostic_report(analytics: dict[str, Any]) -> str:
    """Format a compact, copy-paste-ready diagnostic block for debugging adapter incompatibilities."""
    pins = analytics.get("pins") or {}
    hw = analytics.get("hardware") or {}
    bm = analytics.get("bot_meta") or {}
    lines = ["--- TowerBench Adapter Diagnostic Report (paste when reporting issues) ---"]

    data_v = pins.get("data", "?")
    commit = pins.get("commit", "?")
    schema_v = pins.get("schema", "?")
    mask_v = pins.get("mask_version", "?")
    lines.append(
        f"Env:      towerbench {analytics.get('towerbench_version', '?')} | "
        f"crforge {data_v} (commit {commit}, schema {schema_v}, mask_v{mask_v}) | "
        f"Level {analytics.get('card_level', R.CARD_LEVEL)} | Games: {analytics.get('games', 0)}"
    )
    meta_bits = []
    if bm.get("bot_class"):
        meta_bits.append(f"class={bm['bot_class']}")
    if "needs_fields" in bm:
        meta_bits.append(f"needs_fields={bm['needs_fields']}")
    if bm.get("hidden_reads"):
        meta_bits.append(f"hidden_reads={len(bm['hidden_reads'])}")
    if bm.get("needs_oracle"):
        meta_bits.append("needs_oracle=True")
    if bm.get("max_batch") is not None:
        meta_bits.append(f"max_batch={bm['max_batch']}")
    if isinstance(bm.get("vocabulary_remap"), dict):
        vr = bm["vocabulary_remap"]
        meta_bits.append(f"vocab_remap={vr.get('from')}->{vr.get('to')}")
    meta_s = f" ({', '.join(meta_bits)})" if meta_bits else ""
    lines.append(f"Bot:      {analytics.get('bot', '?')}{meta_s}")
    if hw.get("cpu") or hw.get("gpu"):
        lines.append(f"Hardware: CPU={hw.get('cpu') or 'n/a'} | GPU={hw.get('gpu') or 'none'}")

    lines.append("Seats:")
    for s_key, label in (("seat0", "seat 0"), ("seat1", "seat 1")):
        st = (analytics.get("seats") or {}).get(s_key) or {}
        if not st.get("games"):
            continue
        wr_s = f"WR {100.0 * st['win_rate']:.1f}%" if st.get("win_rate") is not None else "WR n/a"
        if st.get("mean_col") is not None and st.get("mean_row") is not None:
            tile_s = (
                f"mean tile ({st['mean_col']:.1f},{st['mean_row']:.1f}) "
                f"[own_half {st['own_half_pct']:.0f}%, left {st['left_half_pct']:.0f}%]"
            )
        else:
            tile_s = "mean tile n/a"
        lines.append(
            f"  {label}: {st['games']}g | {wr_s} | {st['plays_per_game']:.1f} plays/g | {tile_s} | "
            f"ill {st['illegal']} | run_ref {st['run_refusals']} | err {st['errors']} | stalls {st['stalls']}"
        )

    wp = f"{analytics['wait_pct']:.1f}%" if analytics.get("wait_pct") is not None else "n/a"
    fpt = analytics.get("first_play_tick_median")
    fpt_s = str(fpt) if fpt is not None else "n/a"
    lines.append(
        f"Actions:  wait {wp} | {analytics.get('plays_per_game', 0.0):.1f} plays/g | "
        f"first play med tick {fpt_s} | slots {analytics.get('slot_plays', [0, 0, 0, 0])} | "
        f"abilities {analytics.get('ability_plays', 0)}/{analytics.get('ability_windows', 0)}"
    )

    ill_n = int(analytics.get("illegal_actions", 0))
    if ill_n > 0:
        rc_str = " | ".join(f"{k}: {v}" for k, v in (analytics.get("refusal_counts") or {}).items())
        lines.append(f"Refusals (decision-time illegal): {ill_n} total ({rc_str})")
        for smp in analytics.get("refusal_samples") or ():
            tile_s = f" tile=({smp['col']},{smp['row']})" if smp.get("col") is not None else ""
            card_s = f" card={smp['card']}" if smp.get("card") else ""
            slot_s = f" slot={smp['slot']}" if smp.get("slot") is not None else ""
            lines.append(f"  - {smp.get('game')} seat {smp.get('seat')} tick {smp.get('tick')}: {smp.get('code')} (act={smp.get('action')}{slot_s}{card_s}{tile_s})")

    rr_n = int(analytics.get("run_refusals", 0))
    arr_n = int(analytics.get("ability_run_refusals", 0))
    if rr_n > 0 or arr_n > 0:
        rrc_str = " | ".join(f"{k}: {v}" for k, v in (analytics.get("run_refusal_counts") or {}).items())
        ab_tail = f" | ability_run_refusals: {arr_n}" if arr_n > 0 else ""
        lines.append(f"Run refusals (20 ticks after play): {rr_n} total" + (f" ({rrc_str})" if rrc_str else "") + ab_tail)
        for smp in analytics.get("run_refusal_samples") or ():
            lc = f" last_card={smp['last_card']}" if smp.get("last_card") else ""
            lines.append(f"  - {smp.get('game')} seat {smp.get('seat')} tick {smp.get('tick')}: {smp.get('code')}{lc}")

    st_n = int(analytics.get("stalled_games", 0))
    if st_n > 0:
        tk = analytics.get("earliest_stall_tick")
        tk_s = f", earliest tick {tk}" if tk is not None else ""
        lines.append(
            f"Stalls (>=10s at >=9.8 elixir after first play): {st_n}/{analytics.get('games', 0)} games "
            f"({analytics.get('stalled_to_end', 0)} to game end{tk_s}, max streak {analytics.get('max_capped_wait_streak', 0)} waits)"
        )
        for smp in analytics.get("stall_samples") or ():
            dk = f" ({smp['deck']})" if smp.get("deck") else ""
            ow_t = smp.get("own_towers_hp")
            en_t = smp.get("enemy_towers_hp")
            tw_s = f" towers=own{ow_t}/opp{en_t}" if ow_t and en_t else ""
            ec = smp.get("entity_count")
            eo = smp.get("entity_overflow")
            ent_s = f" ents={ec}(ovf={eo})" if ec is not None else ""
            lt = smp.get("legal_tiles")
            lt_s = f" legal_tiles={lt}" if lt is not None else ""
            lc = f" last_card={smp['last_played_card']}" if smp.get("last_played_card") else ""
            pr = f" prior[ill={smp.get('prior_illegal', 0)},run_ref={smp.get('prior_run_refusals', 0)},err={smp.get('prior_errors', 0)}]"
            lines.append(
                f"  - {smp.get('game')} seat {smp.get('seat')}{dk} start_tick={smp.get('start_tick')} "
                f"streak={smp.get('max_streak')} to_end={'yes' if smp.get('stalled_to_end') else 'no'}"
                f"{lt_s}{ent_s}{tw_s}{lc}{pr}"
            )

    errs = int(analytics.get("bot_errors", 0))
    hangs = int(analytics.get("hangs", 0))
    faults = int(analytics.get("faults", 0))
    lines.append(f"Health:   {errs} bot errors | {hangs} hangs | {faults} engine faults")
    for smp in analytics.get("error_samples") or ():
        lines.append(f"  - error {smp.get('game')} seat {smp.get('seat')} tick {smp.get('tick')}: {smp.get('msg')}")
    for smp in analytics.get("hang_samples") or ():
        lines.append(f"  - hang {smp.get('game')} seat {smp.get('seat')} tick {smp.get('tick')}: {smp.get('ms'):.1f} ms")
    for smp in analytics.get("fault_samples") or ():
        lines.append(f"  - fault {smp.get('game')} tick {smp.get('tick')}: {smp.get('kind')} ({smp.get('signature')})")

    bstats = analytics.get("bot_stats") or {}
    if bstats:
        parts = [f"{k}={v['sum']:g}(mean {v['mean']:g}/g)" for k, v in list(bstats.items())[:8]]
        lines.append("Bot stats: " + ", ".join(parts))

    hints = analytics.get("hints") or []
    if hints:
        lines.append("Likely compatibility hints:")
        for h in hints:
            lines.append(f"  * {h}")

    lines.append("--- End Diagnostic Report ---")
    return "\n".join(lines)


@dataclass
class CheckItem:
    key: str
    label: str
    status: str  # "PASS" | "WARN" | "FAIL"
    detail: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class TestResult:
    bot_name: str
    game_data: str | None
    checks: list[CheckItem]
    records: list[dict[str, Any]] = field(default_factory=list, repr=False)
    card_level: int = R.CARD_LEVEL
    analytics: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(c.status != "FAIL" for c in self.checks)

    @property
    def warnings(self) -> list[CheckItem]:
        return [c for c in self.checks if c.status == "WARN"]

    @property
    def failures(self) -> list[CheckItem]:
        return [c for c in self.checks if c.status == "FAIL"]

    def passed_strict(self) -> bool:
        return all(c.status == "PASS" for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "bot": self.bot_name,
            "game_data": self.game_data,
            "card_level": self.card_level,
            "tower_level": self.card_level,
            "passed": self.passed,
            "passed_strict": self.passed_strict(),
            "warnings": len(self.warnings),
            "failures": len(self.failures),
            "checks": [
                {"key": c.key, "label": c.label, "status": c.status,
                 "detail": c.detail, "metrics": c.metrics}
                for c in self.checks
            ],
        }
        if self.analytics:
            out["diagnostics"] = self.analytics
        return out

    def format_diagnostic_report(self) -> str:
        """Return a self-contained, copy-paste-ready diagnostic log block."""
        if not self.analytics:
            return ""
        return format_diagnostic_report(self.analytics)

    def format_text(self, *, verbose: bool = False) -> str:
        lvl_tag = f"Level {self.card_level}" if self.card_level == R.CARD_LEVEL else f"Level {self.card_level} (custom)"
        meta_parts = ([f"crforge {self.game_data}"] if self.game_data else []) + [lvl_tag]
        header = f"TowerBench Test — {self.bot_name} ({' | '.join(meta_parts)})"
        lines = [header]
        for c in self.checks:
            lines.append(f"  [{c.status:<4s}] {c.label:<25s} {c.detail}")
        if not self.passed:
            verdict = f"FAIL ({len(self.failures)} failure(s), {len(self.warnings)} warning(s))"
        elif self.warnings:
            verdict = f"PASS ({len(self.warnings)} warning(s))"
        else:
            verdict = "PASS"
        lines.append(f"Result: {verdict}")
        if self.analytics and (verbose or not self.passed_strict()):
            lines.append("")
            lines.append(self.format_diagnostic_report())
        return "\n".join(lines)


class _PassiveWaitBot(SingleGameBot):
    """Quiet opponent that only waits, used for hidden-deck invariance probes."""

    def new_player(self, env, seat, game):
        return None

    def player_act(self, player, env, seat) -> int:
        return 0


def _pick_diagnostic_decks(snapshot_decks: list[dict[str, Any]], user_deck: Deck | None) -> tuple[dict[str, dict], list[str]]:
    """Select diagnostic pool entries covering Evolutions, Hero/Champion abilities, and non-Princess towers."""
    pool: dict[str, dict] = {}
    if user_deck is not None:
        entry = user_deck.to_pool_entry("user_deck")
        pool["user_deck"] = entry
        cand_ids = ["user_deck"]
    else:
        cand_ids = []
        # 1. Deck with Champion/Hero + Evo
        evo_hero = None
        alt_tower = None
        fallback = None
        for d in snapshot_decks:
            forms = d.get("slots", d.get("forms", d.get("crforge", {}).get("forms", [])))
            tower = d.get("tower", d.get("crforge", {}).get("tower", "King_PrincessTowers"))
            cards = d.get("cards", d.get("crforge", {}).get("cards", []))
            has_evo = "evo" in forms
            has_hero = "hero" in forms or any(
                c in ("ArcherQueen", "Archer Queen", "GoldenKnight", "Golden Knight",
                      "SkeletonKing", "Skeleton King", "MightyMiner", "Mighty Miner",
                      "Monk", "LittlePrince", "Little Prince", "Goblinstein", "BossBandit", "Boss Bandit")
                for c in cards
            )
            if fallback is None:
                fallback = d
            if evo_hero is None and has_evo and has_hero:
                evo_hero = d
            if alt_tower is None and tower not in ("Tower Princess", "King_PrincessTowers"):
                alt_tower = d
        chosen = []
        for item in (evo_hero, alt_tower, fallback):
            if item is not None and item not in chosen:
                chosen.append(item)
        # Ensure 2 distinct decks in generalist mode (e.g., Champion + Hero slot coverage)
        for item in snapshot_decks:
            if len(chosen) >= 2:
                break
            if item not in chosen:
                forms = item.get("slots", item.get("forms", item.get("crforge", {}).get("forms", [])))
                if "hero" in forms:
                    chosen.append(item)
        for item in snapshot_decks:
            if len(chosen) >= 2:
                break
            if item not in chosen:
                chosen.append(item)
        for idx, item in enumerate(chosen[:2]):
            deck = Deck.from_dict(item)
            key = f"diag_{idx}"
            pool[key] = deck.to_pool_entry(key)
            cand_ids.append(key)

    # Pick two distinct opponent decks with the same tower troop for hidden-deck invariance probe
    opp_keys: list[str] = []
    for idx, item in enumerate(snapshot_decks):
        deck = Deck.from_dict(item)
        if deck.tower != "King_PrincessTowers":
            continue
        k = f"opp_{idx}"
        if k not in pool:
            pool[k] = deck.to_pool_entry(k)
            opp_keys.append(k)
        if len(opp_keys) >= 2:
            break
    if len(opp_keys) < 2:
        # Fallback: duplicate with same deck if snapshot is minimal
        base = next(iter(pool.values()))
        while len(opp_keys) < 2:
            k = f"opp_fb_{len(opp_keys)}"
            pool[k] = base
            opp_keys.append(k)
    return pool, cand_ids


def run_diagnostics(
    bot: str | Bot | Any,
    *,
    deck: Deck | None = None,
    snapshot_decks: list[dict[str, Any]],
    install: str,
    tables: str,
    game_data: str | None = None,
    bot_name: str | None = None,
    hang_watchdog_s: float = R.HANG_WATCHDOG_S,
    jvm_args=(),
    level: int | None = None,
) -> TestResult:
    """Execute the 8-point TowerBench diagnostic and fair-play check suite."""
    card_level = R.CARD_LEVEL if level is None else int(level)
    label_name = bot_name or (bot if isinstance(bot, str) else type(bot).__name__)
    cand_bot = make(bot)
    pool, cand_deck_ids = _pick_diagnostic_decks(snapshot_decks, deck)
    opp_ids = [k for k in pool if k.startswith("opp_")]
    opp_a = opp_ids[0]
    opp_b = opp_ids[1] if len(opp_ids) > 1 else opp_ids[0]

    # 1. Core paired diagnostic games against crforge-scripted (seat 0 & seat 1)
    core_specs: list[GameSpec] = []
    for idx, dk in enumerate(cand_deck_ids):
        seed = 202601 + idx
        core_specs.append(GameSpec(run="diag", game=f"diag_{idx}_s0", matchup=f"diag_{idx}",
                                   pair=("cand", "scripted"), seed=seed,
                                   seats=("cand", "scripted"), decks=(dk, opp_a)))
        core_specs.append(GameSpec(run="diag", game=f"diag_{idx}_s1", matchup=f"diag_{idx}",
                                   pair=("cand", "scripted"), seed=seed,
                                   seats=("scripted", "cand"), decks=(opp_a, dk)))

    roster_core = {
        "bots": [
            {"id": "cand", "bot": cand_bot},
            {"id": "scripted", "factory": "towerbench.bots.scripted:make"},
        ]
    }
    buf = io.StringIO()
    res_core = runner.play(
        core_specs, roster_core, pool, install=install, tables=tables,
        out_path=None, envs=min(2, len(core_specs)), jvm_args=jvm_args, log=buf,
        deadline_ms=None, hang_watchdog_s=hang_watchdog_s,
        expected_data_version=None, return_records=True, level=card_level,
    )
    core_recs = res_core["records"]

    # 2. State-reset & hidden-deck invariance probe on the SAME bot instance
    dk0 = cand_deck_ids[0]
    probe_specs = [
        GameSpec(run="probe", game="probe_ep1", matchup="probe", pair=("cand", "passive"),
                 seed=909001, seats=("cand", "passive"), decks=(dk0, opp_a)),
        GameSpec(run="probe", game="probe_ep2_same", matchup="probe", pair=("cand", "passive"),
                 seed=909001, seats=("cand", "passive"), decks=(dk0, opp_a)),
        GameSpec(run="probe", game="probe_ep3_diff_opp", matchup="probe", pair=("cand", "passive"),
                 seed=909001, seats=("cand", "passive"), decks=(dk0, opp_b)),
    ]
    roster_probe = {
        "bots": [
            {"id": "cand", "bot": cand_bot},
            {"id": "passive", "bot": _PassiveWaitBot()},
        ]
    }
    # Run sequentially (envs=1) so ep1 -> ep2 tests back-to-back state reset on identical (env=0, seat=0)
    res_probe = runner.play(
        probe_specs, roster_probe, pool, install=install, tables=tables,
        out_path=None, envs=1, jvm_args=jvm_args, log=buf,
        deadline_ms=None, hang_watchdog_s=hang_watchdog_s,
        expected_data_version=None, return_records=True, level=card_level,
    )
    probe_recs = res_probe["records"]

    # Aggregate candidate stats across core games
    bot_errors = 0
    first_error_msg: str | None = None
    illegal_total = 0
    run_refusals_total = 0
    ability_run_refusals_total = 0
    decisions_total = 0
    plays_s0: list[int] = []
    plays_s1: list[int] = []
    ability_windows = 0
    ability_plays = 0
    hangs_total = 0
    stalled_games = 0
    max_stall_streak = 0
    earliest_stall_tick: int | None = None
    p50_all: list[float] = []
    p50_nw: list[float] = []
    faults = 0

    for rec in core_recs:
        seat = 0 if rec["seats"][0] == "cand" else 1
        bot_errors += int(rec["bot_errors"][seat])
        if first_error_msg is None:
            for item in rec.get("error_msgs") or ():
                if len(item) >= 3 and int(item[1]) == seat:
                    first_error_msg = f"tick {item[0]}: {item[2]}"
                    break
        illegal_total += int(rec["illegal"][seat])
        run_refusals_total += int(rec.get("run_refusals", [0, 0])[seat])
        ability_run_refusals_total += int(rec.get("ability_run_refusals", [0, 0])[seat])
        decisions_total += int(rec["decisions"][seat])
        cp = int(rec.get("card_plays", [0, 0])[seat])
        ap = int(rec.get("ability_plays", [0, 0])[seat])
        aw = int(rec.get("ability_windows", [0, 0])[seat])
        if seat == 0:
            plays_s0.append(cp + ap)
        else:
            plays_s1.append(cp + ap)
        ability_windows += aw
        ability_plays += ap
        hangs_total += int(rec["hangs"][seat])
        if rec.get("stalled", [False, False])[seat]:
            stalled_games += 1
            st_tick = rec.get("stall_start_tick", [None, None])[seat]
            if st_tick is not None and (earliest_stall_tick is None or int(st_tick) < earliest_stall_tick):
                earliest_stall_tick = int(st_tick)
        streak = int(rec.get("max_capped_wait_streak", [0, 0])[seat])
        if streak > max_stall_streak:
            max_stall_streak = streak
        if rec.get("fault") is not None:
            faults += 1
        lm = rec["latency_ms"][seat].get("p50")
        nw = rec["non_wait_latency_ms"][seat].get("p50")
        if lm is not None:
            p50_all.append(float(lm))
        if nw is not None:
            p50_nw.append(float(nw))

    checks: list[CheckItem] = []

    # Check 1: Interface & crashes
    if bot_errors == 0 and faults == 0 and len(core_recs) == len(core_specs):
        checks.append(CheckItem(
            "interface", "Interface & crashes", "PASS",
            f"0 errors across {len(core_recs)} games (seat 0 & seat 1)",
            {"games": len(core_recs), "bot_errors": 0, "faults": 0},
        ))
    else:
        err_hint = f" (first: {first_error_msg})" if first_error_msg else ""
        checks.append(CheckItem(
            "interface", "Interface & crashes", "FAIL",
            f"{bot_errors} bot error(s), {faults} fault(s) across {len(core_recs)}/{len(core_specs)} games{err_hint}",
            {"games": len(core_recs), "bot_errors": bot_errors, "faults": faults, "first_error": first_error_msg},
        ))

    # Check 2: Action mask & legality
    total_plays = sum(plays_s0) + sum(plays_s1)
    if illegal_total == 0:
        if run_refusals_total > 0 and total_plays > 0 and (run_refusals_total / total_plays) >= 0.05:
            checks.append(CheckItem(
                "legality", "Action mask & legality", "WARN",
                f"0 illegal actions, but {run_refusals_total} queued play(s) refused at execution (check 20-tick delay / placement)",
                {"illegal": 0, "decisions": decisions_total, "run_refusals": run_refusals_total,
                 "ability_run_refusals": ability_run_refusals_total},
            ))
        else:
            extra_rr = f", {run_refusals_total} run refusal(s)" if run_refusals_total > 0 else ""
            checks.append(CheckItem(
                "legality", "Action mask & legality", "PASS",
                f"0 illegal actions ({decisions_total:,} decisions{extra_rr})",
                {"illegal": 0, "decisions": decisions_total, "run_refusals": run_refusals_total,
                 "ability_run_refusals": ability_run_refusals_total},
            ))
    else:
        checks.append(CheckItem(
            "legality", "Action mask & legality", "FAIL",
            f"{illegal_total} illegal action(s) across {decisions_total:,} decisions",
            {"illegal": illegal_total, "decisions": decisions_total, "run_refusals": run_refusals_total,
             "ability_run_refusals": ability_run_refusals_total},
        ))

    # Check 3: Seat symmetry
    m0 = float(np.mean(plays_s0)) if plays_s0 else 0.0
    m1 = float(np.mean(plays_s1)) if plays_s1 else 0.0
    ratio = min(m0, m1) / max(m0, m1, 1e-9) if max(m0, m1) > 0 else 1.0
    sym_status = "PASS" if (max(m0, m1) == 0 or ratio >= 0.45) else "WARN"
    checks.append(CheckItem(
        "seat_symmetry", "Seat symmetry", sym_status,
        f"seat 0: {m0:.1f} plays/game | seat 1: {m1:.1f} plays/game",
        {"seat0_plays_per_game": round(m0, 2), "seat1_plays_per_game": round(m1, 2)},
    ))

    # Check 4: Activity & mid/late-game stall detection
    mean_plays = float(np.mean(plays_s0 + plays_s1)) if (plays_s0 or plays_s1) else 0.0
    if mean_plays <= 0.0:
        act_status, act_msg = "FAIL", "0 card plays across all diagnostic games (wait-locked)"
    elif stalled_games > 0:
        tick_note = f", earliest tick {earliest_stall_tick}" if earliest_stall_tick is not None else ""
        act_status = "WARN"
        act_msg = (
            f"{mean_plays:.1f} plays/game, but {stalled_games}/{len(core_recs)} game(s) stalled at 10 elixir "
            f"(max {max_stall_streak} waits{tick_note} — possible adapter desync)"
        )
    elif mean_plays < 4.0:
        act_status, act_msg = "WARN", f"low activity: {mean_plays:.1f} plays/game"
    else:
        act_status, act_msg = "PASS", f"{mean_plays:.1f} plays/game (no wait-lock / stall)"
    checks.append(CheckItem(
        "activity", "Activity", act_status, act_msg,
        {
            "plays_per_game": round(mean_plays, 2),
            "stalled_games": stalled_games,
            "max_capped_wait_streak": max_stall_streak,
            "earliest_stall_tick": earliest_stall_tick,
        },
    ))

    # Check 5: Evo / Hero readiness
    if ability_windows > 0 and ability_plays == 0:
        eh_status = "WARN"
        eh_msg = f"Hero/Champion abilities: 0 / {ability_windows} legal windows used"
    elif ability_windows > 0:
        eh_status = "PASS"
        eh_msg = f"Hero/Champion abilities: {ability_plays} / {ability_windows} legal windows used"
    else:
        eh_status = "PASS"
        eh_msg = "deck cards & forms processed cleanly (no Champion ability window occurred)"
    checks.append(CheckItem(
        "evo_hero_readiness", "Evo / Hero readiness", eh_status, eh_msg,
        {"ability_plays": ability_plays, "ability_windows": ability_windows},
    ))

    # Check 6: State reset hygiene (ep1 vs ep2_same)
    ep1_acts = probe_recs[0]["actions"][0] if len(probe_recs) >= 1 else []
    ep2_acts = probe_recs[1]["actions"][0] if len(probe_recs) >= 2 else []
    ep3_acts = probe_recs[2]["actions"][0] if len(probe_recs) >= 3 else []
    probe_errors = sum(int(r["bot_errors"][0]) for r in probe_recs)
    if probe_errors > 0:
        checks.append(CheckItem(
            "state_reset", "State reset hygiene", "FAIL",
            f"{probe_errors} error(s) during back-to-back episode resets",
            {"probe_errors": probe_errors},
        ))
    elif ep1_acts == ep2_acts:
        checks.append(CheckItem(
            "state_reset", "State reset hygiene", "PASS",
            "bit-identical replay across back-to-back episodes",
            {"deterministic_reset": True},
        ))
    else:
        checks.append(CheckItem(
            "state_reset", "State reset hygiene", "PASS",
            "clean reset across back-to-back episodes (stochastic or state-seeded policy)",
            {"deterministic_reset": False},
        ))

    # Check 7: Real-time eligibility
    med_all = float(np.median(p50_all)) if p50_all else 0.0
    med_nw = float(np.median(p50_nw)) if p50_nw else med_all
    if hangs_total > 0:
        rt_status = "FAIL"
        rt_msg = f"{hangs_total} hang abort(s) (>{hang_watchdog_s:.1f}s) | p50: {med_all:.1f} ms"
    elif med_all > R.DECISION_DEADLINE_MS:
        rt_status = "WARN"
        rt_msg = f"0 hangs (>{hang_watchdog_s:.1f}s) | p50: {med_all:.1f} ms (> {R.DECISION_DEADLINE_MS:g} ms target)"
    else:
        rt_status = "PASS"
        rt_msg = f"0 hangs (>{hang_watchdog_s:.1f}s) | p50: {med_all:.1f} ms overall, {med_nw:.1f} ms non-WAIT"
    checks.append(CheckItem(
        "realtime", "Real-time eligibility", rt_status, rt_msg,
        {"hangs": hangs_total, "p50_ms": round(med_all, 2), "non_wait_p50_ms": round(med_nw, 2)},
    ))

    # Check 8: Fair-play boundary & hidden-deck invariance
    # If deterministic across ep1==ep2 on opp_a, then ep1 MUST equal ep3 on opp_b (passive opponent never reveals cards!)
    if ep1_acts == ep2_acts and ep1_acts != ep3_acts and opp_a != opp_b:
        fp_status = "FAIL"
        fp_msg = "actions diverged against two unplayed opponent decks (possible hidden-state read)"
    else:
        fp_status = "PASS"
        fp_msg = "public state only; hidden-deck invariance passed"
    checks.append(CheckItem(
        "fair_play", "Fair-play boundary", fp_status, fp_msg,
        {"hidden_deck_invariant": fp_status == "PASS"},
    ))

    cand_meta = (res_core.get("bots") or {}).get("cand")
    analytics = build_diagnostic_analytics(
        core_recs,
        "cand",
        bot_name=label_name,
        bot_meta=cand_meta,
        card_level=card_level,
    )

    return TestResult(
        bot_name=label_name,
        game_data=game_data or (core_recs[0]["pins"]["data"] if core_recs else None),
        checks=checks,
        records=core_recs,
        card_level=card_level,
        analytics=analytics,
    )
