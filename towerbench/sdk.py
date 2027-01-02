"""Programmable Python SDK for TowerBench local evaluation, dashboards, and autoresearch loops."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import local_fit as LF
from . import references as REF
from . import rules as R
from . import runner
from .bots import Bot, make
from .bots.refs import build_reference_roster_entry
from .deck import Deck
from .diagnostics import TestResult, build_diagnostic_analytics, format_diagnostic_report, run_diagnostics
from .plotting import save_eval_plots
from .schedule import GameSpec

BUDGET_GAMES: dict[str, int] = {
    "fast": 60,
    "standard": 180,
    "thorough": 600,
}


def auto_detect_crforge(install: str | Path | None = None,
                        tables: str | Path | None = None) -> tuple[str, str]:
    """Resolve ``crforge`` ``install`` and ``tables`` paths from args, env vars, or standard locations."""
    inst = str(install) if install is not None else (
        os.environ.get("CRFORGE_INSTALL")
        or os.environ.get("TOWERBENCH_INSTALL")
        or os.environ.get("CLASHAI_CRFORGE_INSTALL")
    )
    if not inst:
        for cand in (
            Path.home() / "crfmain" / "env" / "build" / "install" / "env",
            Path.home() / "crforge" / "env" / "build" / "install" / "env",
            Path.home() / "crforge" / "crforge" / "env" / "build" / "install" / "env",
        ):
            if cand.exists():
                inst = str(cand)
                break
    if not inst:
        raise FileNotFoundError(
            "Could not locate crforge install directory. Pass `install=...` / `--install` or set CRFORGE_INSTALL."
        )

    tab = str(tables) if tables is not None else (
        os.environ.get("CRFORGE_TABLES")
        or os.environ.get("TOWERBENCH_TABLES")
        or os.environ.get("CLASHAI_TABLES")
    )
    if not tab:
        troot = Path.home() / ".crforge" / "tables"
        if troot.exists():
            dirs = sorted([p for p in troot.iterdir() if p.is_dir()])
            if dirs:
                tab = str(dirs[-1])
    if not tab:
        raise FileNotFoundError(
            "Could not locate crforge tables directory. Pass `tables=...` / `--tables` or set CRFORGE_TABLES."
        )
    return inst, tab


def _save_failure_replays(records: list[dict[str, Any]], candidate_id: str,
                          out_dir: Path, limit: int) -> list[str]:
    """Save compact JSONL traces of the top-K worst losses or faulted games."""
    if limit <= 0:
        return []
    scored: list[tuple[tuple, dict[str, Any]]] = []
    for rec in records:
        seats = rec["seats"]
        if candidate_id not in seats:
            continue
        seat = 0 if seats[0] == candidate_id else 1
        has_fault = int(rec.get("fault") is not None or rec.get("truncated", False))
        has_err = int(rec["bot_errors"][seat] > 0 or rec["illegal"][seat] > 0 or rec["hangs"][seat] > 0)
        score0 = rec.get("score_seat0")
        y = 0.0 if score0 is None else (float(score0) if seat == 0 else 1.0 - float(score0))
        c_diff = int(rec["crowns"][seat]) - int(rec["crowns"][1 - seat])
        if has_fault or has_err or y < 0.5:
            # Priority: faults/errors first, then largest crown deficit, then earliest end_tick
            key = (-has_fault, -has_err, y, c_diff, int(rec.get("end_tick", 0)))
            scored.append((key, rec))
    scored.sort(key=lambda x: x[0])
    chosen = [r for _, r in scored[:limit]]
    if not chosen:
        return []
    rdir = out_dir / "replays"
    rdir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for idx, rec in enumerate(chosen, 1):
        p = rdir / f"failure_{idx:02d}_{rec['game']}.jsonl"
        p.write_text(json.dumps(rec, separators=(",", ":")) + "\n", encoding="utf-8")
        paths.append(str(p))
    return paths


def _aggregate_runtime_stats(records: list[dict[str, Any]], candidate_id: str) -> dict[str, Any]:
    p50_all: list[float] = []
    p95_all: list[float] = []
    max_all: list[float] = []
    p50_nw: list[float] = []
    p95_nw: list[float] = []
    max_nw: list[float] = []
    illegal = 0
    run_refusals = 0
    ability_run_refusals = 0
    decisions = 0
    errors = 0
    hangs = 0
    faults = 0
    stalled_games = 0
    max_stall_streak = 0
    earliest_stall_tick: int | None = None
    ability_windows = 0
    ability_plays = 0
    card_plays = 0
    games_n = 0
    seat_wins = [0.0, 0.0]
    seat_games = [0, 0]
    seat_plays = [0, 0]
    hardware = None
    for rec in records:
        if hardware is None and isinstance(rec.get("hardware"), dict):
            hardware = rec["hardware"]
        seats = rec["seats"]
        if candidate_id not in seats:
            continue
        seat = 0 if seats[0] == candidate_id else 1
        games_n += 1
        illegal += int(rec["illegal"][seat])
        run_refusals += int(rec.get("run_refusals", [0, 0])[seat])
        ability_run_refusals += int(rec.get("ability_run_refusals", [0, 0])[seat])
        decisions += int(rec["decisions"][seat])
        errors += int(rec["bot_errors"][seat])
        hangs += int(rec["hangs"][seat])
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
        ability_windows += int(rec.get("ability_windows", [0, 0])[seat])
        ability_plays += int(rec.get("ability_plays", [0, 0])[seat])
        cp = int(rec.get("card_plays", [0, 0])[seat])
        card_plays += cp
        seat_plays[seat] += cp
        score0 = rec.get("score_seat0")
        if score0 is not None and rec.get("fault") is None and not rec.get("truncated"):
            seat_games[seat] += 1
            seat_wins[seat] += float(score0) if seat == 0 else (1.0 - float(score0))
        lm = rec["latency_ms"][seat]
        nw = rec["non_wait_latency_ms"][seat]
        if lm.get("p50") is not None:
            p50_all.append(float(lm["p50"]))
        if lm.get("p95") is not None:
            p95_all.append(float(lm["p95"]))
        if lm.get("max") is not None:
            max_all.append(float(lm["max"]))
        if nw.get("p50") is not None:
            p50_nw.append(float(nw["p50"]))
        if nw.get("p95") is not None:
            p95_nw.append(float(nw["p95"]))
        if nw.get("max") is not None:
            max_nw.append(float(nw["max"]))
    return {
        "latency_p50_ms": round(float(np.median(p50_all)), 2) if p50_all else None,
        "latency_p95_ms": round(float(np.median(p95_all)), 2) if p95_all else None,
        "latency_max_ms": round(float(max(max_all)), 2) if max_all else None,
        "non_wait_p50_ms": round(float(np.median(p50_nw)), 2) if p50_nw else None,
        "non_wait_p95_ms": round(float(np.median(p95_nw)), 2) if p95_nw else None,
        "non_wait_max_ms": round(float(max(max_nw)), 2) if max_nw else None,
        "illegal_actions": illegal,
        "illegal_rate": round(illegal / max(decisions, 1), 6),
        "run_refusals": run_refusals,
        "ability_run_refusals": ability_run_refusals,
        "bot_errors": errors,
        "hangs": hangs,
        "faults": faults,
        "stalled_games": stalled_games,
        "max_capped_wait_streak": max_stall_streak,
        "earliest_stall_tick": earliest_stall_tick,
        "decisions": decisions,
        "card_plays": card_plays,
        "plays_per_game": round(card_plays / games_n, 2) if games_n > 0 else None,
        "seat0_win_rate": round(seat_wins[0] / seat_games[0], 4) if seat_games[0] > 0 else None,
        "seat1_win_rate": round(seat_wins[1] / seat_games[1], 4) if seat_games[1] > 0 else None,
        "seat0_plays_per_game": round(seat_plays[0] / max(seat_games[0], 1), 2) if seat_games[0] > 0 else None,
        "seat1_plays_per_game": round(seat_plays[1] / max(seat_games[1], 1), 2) if seat_games[1] > 0 else None,
        "ability_windows": ability_windows,
        "ability_plays": ability_plays,
        "hero_ability_rate": round(ability_plays / ability_windows, 4) if ability_windows > 0 else None,
        "hardware": hardware,
    }


@dataclass
class EvalResult:
    data: dict[str, Any]
    records: list[dict[str, Any]] = field(default_factory=list, repr=False)
    plots: list[Path] = field(default_factory=list)
    failure_replays: list[str] = field(default_factory=list)

    @property
    def elo(self) -> float | None:
        return self.data.get("elo")

    @property
    def elo_se(self) -> float | None:
        return self.data.get("elo_se")

    @property
    def elo_ci95(self) -> list[float] | None:
        return self.data.get("elo_ci95")

    @property
    def win_rate(self) -> float | None:
        return self.data.get("meta_win_rate")

    @property
    def checks_passed(self) -> bool:
        rt = self.data.get("runtime", {})
        return int(rt.get("bot_errors", 0)) == 0 and int(rt.get("hangs", 0)) == 0 and int(rt.get("illegal_actions", 0)) == 0

    @property
    def has_adapter_issues(self) -> bool:
        diag = self.data.get("diagnostics") or {}
        if "has_issues" in diag:
            return bool(diag["has_issues"])
        rt = self.data.get("runtime", {})
        return (
            int(rt.get("bot_errors", 0)) > 0
            or int(rt.get("hangs", 0)) > 0
            or int(rt.get("illegal_actions", 0)) > 0
            or int(rt.get("stalled_games", 0)) > 0
        )

    def format_diagnostic_report(self) -> str:
        """Return a self-contained, copy-paste-ready diagnostic log block."""
        diag = self.data.get("diagnostics")
        if not diag:
            return ""
        return format_diagnostic_report(diag)

    def summary(self) -> dict[str, Any]:
        return dict(self.data)

    def metrics(self) -> dict[str, float]:
        """Flat, non-redundant scalar dictionary ready for ``wandb.log()`` / TensorBoard."""
        out: dict[str, float] = {}
        if self.data.get("elo") is not None:
            out["eval/elo"] = float(self.data["elo"])
        if self.data.get("elo_se") is not None:
            out["eval/elo_se"] = float(self.data["elo_se"])
        if self.data.get("elo_ci95"):
            out["eval/elo_ci95_lo"] = float(self.data["elo_ci95"][0])
            out["eval/elo_ci95_hi"] = float(self.data["elo_ci95"][1])
        per_opp = self.data.get("per_opponent") or {}
        tot_g = sum(int(st.get("games") or 0) for st in per_opp.values())
        tot_w = sum(float(st.get("wins") or 0.0) for st in per_opp.values())
        if tot_g > 0:
            out["eval/wins"] = round(tot_w, 2)
            out["eval/losses"] = round(max(0.0, tot_g - tot_w), 2)
        if self.data.get("meta_win_rate") is not None:
            out["eval/projected_field_win_rate"] = float(self.data["meta_win_rate"])
        rt = self.data.get("runtime", {})
        for src_k, dst_k in (
            ("illegal_rate", "eval/illegal_rate"),
            ("run_refusals", "eval/run_refusals"),
            ("hangs", "eval/hangs"),
            ("stalled_games", "eval/stalled_games"),
            ("latency_p50_ms", "eval/latency_p50_ms"),
            ("non_wait_p50_ms", "eval/non_wait_p50_ms"),
        ):
            if rt.get(src_k) is not None:
                out[dst_k] = float(rt[src_k])
        n_clean = int(self.data.get("total_clean_games") or tot_g or 0)
        if rt.get("ability_plays") is not None and n_clean > 0:
            out["eval/ability_plays_per_game"] = round(float(rt["ability_plays"]) / n_clean, 3)

        # Outcome-derived training signals (crown margin, median duration/plays, elixir leaked, seat balance)
        outcomes = self.data.get("outcomes") or []
        cdiffs = [
            int(g["cand_crowns"]) - int(g["opp_crowns"])
            for g in outcomes
            if g.get("cand_crowns") is not None and g.get("opp_crowns") is not None
        ]
        if cdiffs:
            out["eval/mean_crown_diff"] = round(float(np.mean(cdiffs)), 3)
        durs = [float(g["duration_s"]) for g in outcomes if g.get("duration_s") is not None]
        if durs:
            out["eval/median_duration_s"] = round(float(np.median(durs)), 1)
        cplays = [int(g["card_plays"]) for g in outcomes if g.get("card_plays") is not None]
        if cplays:
            out["eval/median_plays_per_game"] = round(float(np.median(cplays)), 1)
        elif rt.get("plays_per_game") is not None:
            out["eval/median_plays_per_game"] = float(rt["plays_per_game"])
        # Total elixir leaked per game (in Clash Royale elixir units)
        eleaks = [float(g["elixir_leaked"]) for g in outcomes if g.get("elixir_leaked") is not None]
        if eleaks:
            out["eval/elixir_leaked_per_game"] = round(float(np.mean(eleaks)), 2)
        else:
            cw_list = [int(g["capped_wait_decisions"]) for g in outcomes if g.get("capped_wait_decisions") is not None]
            if cw_list:
                # Fallback estimate for pre-v0.2.1 logs without per-tick phase-weighted elixir_leaked
                out["eval/elixir_leaked_per_game"] = round(float(np.mean(cw_list)) * (0.25 / 2.8), 2)
        for s_idx in (0, 1):
            sg = [g for g in outcomes if g.get("seat") == s_idx and g.get("y") is not None]
            if sg:
                sw = sum(float(g["y"]) for g in sg)
                out[f"eval/seat{s_idx}_wins"] = round(sw, 2)
                out[f"eval/seat{s_idx}_losses"] = round(max(0.0, len(sg) - sw), 2)

        # Per-opponent W/L counts (non-redundant; compute WR trivially as w / (w + l))
        for opp, st in sorted(per_opp.items()):
            og = int(st.get("games") or 0)
            if og > 0:
                ow = float(st.get("wins") or 0.0)
                safe = opp.replace("-", "_")
                out[f"eval/vs_{safe}_wins"] = round(ow, 2)
                out[f"eval/vs_{safe}_losses"] = round(max(0.0, og - ow), 2)
        # Per-deck W/L counts (your decks)
        for dk, st in sorted((self.data.get("per_deck") or {}).items()):
            g_dk = int(st.get("games") or 0)
            if g_dk > 0:
                w_dk = float(st.get("wins") or 0.0)
                safe_dk = dk.replace("-", "_")
                out[f"eval/deck/{safe_dk}_wins"] = round(w_dk, 2)
                out[f"eval/deck/{safe_dk}_losses"] = round(max(0.0, g_dk - w_dk), 2)
        # Per-opponent-deck W/L counts (matchups against opponent archetypes)
        opp_dk_acc: dict[str, list[float]] = {}
        for g in outcomes:
            odk = g.get("opp_deck")
            if odk and g.get("y") is not None:
                c = opp_dk_acc.setdefault(str(odk), [0.0, 0.0])
                c[0] += float(g["y"])
                c[1] += 1.0
        for odk, (ow, og) in sorted(opp_dk_acc.items()):
            if og > 0:
                safe_odk = odk.replace("-", "_")
                out[f"eval/vs_deck/{safe_odk}_wins"] = round(ow, 2)
                out[f"eval/vs_deck/{safe_odk}_losses"] = round(max(0.0, og - ow), 2)
        return out

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        return p

    def save_plots(self, out_dir: str | Path) -> list[Path]:
        self.plots = save_eval_plots(self.data, out_dir)
        return self.plots

    def format_text(self, *, verbose: bool = False) -> str:
        d = self.data
        lvl = d.get("card_level", R.CARD_LEVEL)
        per_opp = d.get("per_opponent") or {}

        def _fmt_wl(wins: float, games: int) -> str:
            if abs(wins - round(wins)) > 1e-6:
                w_i = int(wins)
                dr = int(round((wins - w_i) * 2))
                l_i = max(0, games - w_i - dr)
                return f"{w_i}W–{l_i}L–{dr}D"
            w_i = int(round(wins))
            l_i = max(0, games - w_i)
            return f"{w_i}W–{l_i}L"

        total_clean = int(d.get("total_clean_games") or 0)
        total_sched = int(d.get("total_games") or d.get("games_scheduled") or total_clean)
        total_wins = sum(float(st.get("wins", 0.0)) for st in per_opp.values())
        total_played = sum(int(st.get("games", 0)) for st in per_opp.values()) or total_clean
        wl_all = _fmt_wl(total_wins, total_played) if total_played > 0 else "0W–0L"
        games_str = (
            f"{total_clean}/{total_sched} clean ({wl_all})"
            if total_sched > total_clean
            else f"{total_clean} clean ({wl_all})"
        )

        la_tag = " [Lookahead]" if d.get("needs_oracle") else ""
        lines = [
            f"TowerBench Local Eval{la_tag} — snapshot {d['snapshot_id']}",
            f"Mode: {d['mode'].capitalize()} ({d['mode_detail']}) | Level {lvl} (cards & towers) | "
            f"Games: {games_str}",
        ]
        if d.get("frozen_notice"):
            lines.append(f"  {d['frozen_notice']}")
        sf = d.get("snapshot_freshness") or {}
        if sf.get("notice"):
            lines.append(f"  Note: {sf['notice']}")
        if d.get("version_mismatch_warning"):
            lines.append(f"  WARNING: {d['version_mismatch_warning']}")
        for ow in d.get("opponent_warnings") or ():
            lines.append(f"  Note: {ow}")
        if d.get("custom_deck_unadjusted_matchups"):
            lines.append("  Note: custom deck outside snapshot pool (deck counter-matchups unadjusted).")
        lines.append("")

        n_opps = len(per_opp) or len(d.get("opponents") or ())
        opp_s = f"{n_opps} opponent" + ("" if n_opps == 1 else "s")
        if total_played > 0:
            lines.append(f"  Win Rate:         {100.0*total_wins/total_played:.1f}%   ({wl_all} across {opp_s})")
        if d.get("meta_win_rate") is not None:
            lines.append(f"  Est. Field WR:    {100*d['meta_win_rate']:.1f}%   (projected vs full leaderboard)")

        if per_opp:
            lines.append("")
            lines.append("  Head-to-Head vs Opponents:")
            ref_elos_d = d.get("reference_elos") or {}
            for opp, st in per_opp.items():
                wr = 100.0 * st["win_rate"] if st.get("win_rate") is not None else 0.0
                wl = _fmt_wl(float(st.get("wins", 0.0)), int(st.get("games", 0)))
                rm = ref_elos_d.get(opp) or {}
                tag = " [local]" if rm.get("local") else (f" [{rm['locked_deck']}]" if rm.get("locked_deck") else "")
                lines.append(f"    vs {(opp + tag):<33s} {wl:<10s} {wr:5.1f}%")

        lines.append("")
        if d.get("elo") is not None and d.get("elo_ci95"):
            lines.append(
                f"  Estimated Elo:    ~{d['elo']:.0f}   "
                f"(95% CI: {d['elo_ci95'][0]:.0f} .. {d['elo_ci95'][1]:.0f})  [for reference only]"
            )
            lines.append(
                "    Local fixed-reference Elo & CIs may differ from the live leaderboard "
                "as the roster and game counts evolve."
            )
        else:
            lines.append("  Estimated Elo:    uncalibrated (no matched snapshot reference games)")

        lines.append("")
        rt = d.get("runtime", {})
        p50 = f"{rt['latency_p50_ms']:.1f} ms" if rt.get("latency_p50_ms") is not None else "n/a"
        nw = f"{rt['non_wait_p50_ms']:.1f} ms" if rt.get("non_wait_p50_ms") is not None else "n/a"
        lines.append(f"  Latency (p50):    {p50} overall | {nw} non-WAIT | {rt.get('hangs', 0)} hangs (>{R.HANG_WATCHDOG_S:.1f}s)")
        adapter_warns: list[str] = []
        if int(rt.get("bot_errors", 0)) > 0:
            adapter_warns.append(f"{rt['bot_errors']} bot error(s)")
        if int(rt.get("illegal_actions", 0)) > 0:
            adapter_warns.append(f"{rt['illegal_actions']} illegal action(s)")
        if int(rt.get("stalled_games", 0)) > 0:
            tk = rt.get("earliest_stall_tick")
            tk_s = f", earliest tick {tk}" if tk is not None else ""
            adapter_warns.append(f"{rt['stalled_games']}/{d.get('total_games', d['total_clean_games'])} game(s) stalled at 10 elixir{tk_s}")
        if adapter_warns:
            lines.append(f"  Adapter health:   WARNING — {'; '.join(adapter_warns)} (run `towerbench test`)")

        nc = d.get("no_contest") or {}
        if int(nc.get("count", 0)) > 0:
            lines.append("")
            lines.extend(_format_no_contest_cli_warning(nc))

        sat = [opp for opp, st in per_opp.items()
               if st.get("games", 0) >= 10 and st.get("win_rate") in (0.0, 1.0)]
        if sat and len(per_opp) > 1:
            non_sat = [o for o in per_opp if o not in sat]
            hint = f" (try --opponents {','.join(non_sat)} or a larger --budget)" if non_sat else ""
            lines.append(f"\n  Note: {len(sat)}/{len(per_opp)} opponents saturated at 0%/100%{hint}.")
        if sf and not sf.get("pinned") and d.get("snapshot_id"):
            lines.append(f"  Tip: Pin this snapshot across training checkpoints with: --snapshot {d['snapshot_id']}")
        if d.get("diagnostics") and (verbose or self.has_adapter_issues):
            lines.append("")
            lines.append(self.format_diagnostic_report())
        return "\n".join(lines)


@dataclass
class MultiEvalResult:
    """Structured result of evaluating multiple local bots/checkpoints together."""

    data: dict[str, Any]
    records: list[dict[str, Any]] = field(default_factory=list, repr=False)
    plots: list[Path] = field(default_factory=list)

    @property
    def bots(self) -> dict[str, dict[str, Any]]:
        return dict(self.data.get("bots") or {})

    @property
    def h2h(self) -> dict[str, dict[str, dict[str, Any]]]:
        return dict(self.data.get("h2h") or {})

    def summary(self) -> dict[str, Any]:
        return dict(self.data)

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        return p

    def save_plots(self, out_dir: str | Path) -> list[Path]:
        self.plots = save_eval_plots(self.data, out_dir)
        return self.plots

    def format_text(self) -> str:
        d = self.data
        bots = d.get("bots") or {}
        ordered = sorted(
            bots.keys(),
            key=lambda b: (bots[b].get("elo") is not None, float(bots[b].get("elo") or 0.0), float(bots[b].get("win_rate") or 0.0)),
            reverse=True,
        )
        cal = "anchored to snapshot refs" if d.get("calibrated") else "relative local scale (1200 center)"
        lines = [
            f"TowerBench Multi-Bot Eval — snapshot {d['snapshot_id']} ({cal})",
            f"Mode: {d['mode'].capitalize()} ({d['mode_detail']}) | Level {d.get('card_level', R.CARD_LEVEL)} | "
            f"Games: {d.get('total_clean_games', 0)} clean | Bots: {len(ordered)} local",
        ]
        if d.get("frozen_notice"):
            lines.append(f"  {d['frozen_notice']}")
        sf = d.get("snapshot_freshness") or {}
        if sf.get("notice"):
            lines.append(f"  Note: {sf['notice']}")
        if d.get("version_mismatch_warning"):
            lines.append(f"  WARNING: {d['version_mismatch_warning']}")
        lines.extend([
            "",
            f"  {'#':<3s} {'Bot':<28s} {'Est. Elo':>10s}  {'95% CI':<13s}  {'Overall W–L':<11s}  {'Win%':>6s}",
            "  " + "-" * 78,
        ])
        for idx, bid in enumerate(ordered, start=1):
            b = bots[bid]
            elo_s = f"~{float(b['elo']):.0f}" if b.get("elo") is not None else "—"
            ci = b.get("elo_ci95")
            ci_s = f"({float(ci[0]):.0f}..{float(ci[1]):.0f})" if ci else "—"
            g_n = int(b.get("games") or 0)
            w_n = float(b.get("wins") or 0.0)
            wr = 100.0 * float(b.get("win_rate") or 0.0)
            wl = f"{int(round(w_n))}W–{max(0, g_n - int(round(w_n)))}L"
            lines.append(f"  {idx:<3d} {bid:<28s} {elo_s:>10s}  {ci_s:<13s}  {wl:<11s}  {wr:5.1f}%")
        nc = d.get("no_contest") or {}
        if int(nc.get("count", 0)) > 0:
            lines.append("")
            lines.extend(_format_no_contest_cli_warning(nc))
        if sf and not sf.get("pinned") and d.get("snapshot_id"):
            lines.append(f"  Tip: Pin this snapshot across training checkpoints with: --snapshot {d['snapshot_id']}")
        return "\n".join(lines)


def _format_no_contest_cli_warning(nc: dict[str, Any]) -> list[str]:
    """Build a prominent CLI warning block when mutual-stall no-contest games occurred."""
    cnt = int(nc.get("count") or 0)
    if cnt <= 0:
        return []
    tot = int(nc.get("total_completed") or cnt)
    pct = 100.0 * cnt / max(tot, 1)
    by_opp = nc.get("by_opponent") or {}
    opp_parts = [f"{k} ({v})" for k, v in list(by_opp.items())[:5]]
    if len(by_opp) > 5:
        opp_parts.append(f"+{len(by_opp) - 5} more")
    bar = "  " + "=" * 74
    if nc.get("included_override"):
        out = [
            bar,
            f"  WARNING: {cnt}/{tot} games ({pct:.1f}%) were MUTUAL-STALL NO-CONTESTS",
            "  (neither side played a card before 180 s) — SCORED via --include-no-contest.",
        ]
        if opp_parts:
            out.append(f"  Affected matchups: {', '.join(opp_parts)}")
        out.append("  These games are excluded by default; Elo may be skewed.")
        out.append(bar)
        return out
    out = [
        bar,
        f"  WARNING: {cnt}/{tot} games ({pct:.1f}%) were MUTUAL-STALL NO-CONTESTS",
        "  (neither side played a card before 180 s) and were EXCLUDED from scoring & Elo!",
    ]
    if opp_parts:
        out.append(f"  Affected matchups: {', '.join(opp_parts)}")
    out.append("  This usually indicates a learned wait-deadlock or broken opening policy.")
    out.append("  To override and score these games anyway, re-run with: --include-no-contest")
    out.append(bar)
    return out


def _compute_play_style(
    records: list[dict[str, Any]],
    candidate_id: str,
    *,
    include_no_contest: bool = False,
) -> dict[str, Any]:
    """Compute website-matching play style metrics from completed games."""
    n = 0
    wins = 0
    c3_wins = 0
    ot_cnt = 0
    sum_dur_s = 0.0
    sum_dur_m = 0.0
    sum_cp = 0
    sum_fp_s = 0.0
    n_fp = 0
    tot_cards_act = 0
    bridge_cards = 0
    e1x_cards = 0
    e1x_min = 0.0
    sum_ts_n = 0
    sum_own = 0
    sum_left = 0
    for rec in records:
        if rec.get("fault") is not None or rec.get("truncated"):
            continue
        if not include_no_contest and LF.is_no_contest_record(rec):
            continue
        seats = rec.get("seats") or rec.get("bots")
        if not isinstance(seats, (list, tuple)) or len(seats) != 2:
            continue
        if seats[0] == candidate_id:
            si = 0
        elif seats[1] == candidate_id:
            si = 1
        else:
            continue
        score0 = rec.get("score_seat0")
        if score0 is None:
            continue
        y = float(score0) if si == 0 else (1.0 - float(score0))
        et = float(rec.get("end_tick") or 0)
        if et <= 0:
            continue
        n += 1
        dur_s = et / 20.0
        sum_dur_s += dur_s
        sum_dur_m += et / 1200.0
        if et > 3600:
            ot_cnt += 1
        crowns = rec.get("crowns")
        if y == 1.0:
            wins += 1
            if isinstance(crowns, (list, tuple)) and len(crowns) == 2 and int(crowns[si]) == 3:
                c3_wins += 1
        cps = rec.get("card_plays")
        if isinstance(cps, (list, tuple)) and len(cps) == 2 and cps[si] is not None:
            sum_cp += int(cps[si])
        fpt = rec.get("first_play_tick")
        if isinstance(fpt, (list, tuple)) and len(fpt) == 2 and fpt[si] is not None and int(fpt[si]) >= 0:
            sum_fp_s += float(fpt[si]) / 20.0
            n_fp += 1
        ts = rec.get("tile_stats")
        if isinstance(ts, (list, tuple)) and len(ts) == 2 and isinstance(ts[si], dict):
            sum_ts_n += int(ts[si].get("n", 0))
            sum_own += int(ts[si].get("own_half", 0))
            sum_left += int(ts[si].get("left_half", 0))
        acts = rec.get("actions")
        if isinstance(acts, (list, tuple)) and len(acts) == 2 and isinstance(acts[si], list):
            e1x_min += min(et, 2400.0) / 1200.0
            for item in acts[si]:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    tick, aid = int(item[0]), int(item[1])
                    if 0 <= aid < 2304:
                        tot_cards_act += 1
                        if ((aid % 576) // 18) >= 11:
                            bridge_cards += 1
                        if tick <= 2400:
                            e1x_cards += 1
    if n == 0:
        return {}
    dur_sec = int(round(sum_dur_s / n))
    out: dict[str, Any] = {
        "games": n,
        "duration": f"{dur_sec // 60}:{dur_sec % 60:02d}",
        "duration_sec": dur_sec,
        "ot_rate": int(round(100.0 * ot_cnt / n)),
    }
    if wins > 0:
        out["three_crown_pct"] = int(round(100.0 * c3_wins / wins))
    if n_fp > 0:
        out["first_play_s"] = round(sum_fp_s / n_fp, 1)
    if sum_dur_m > 0 and sum_cp > 0:
        out["cards_per_min"] = round(sum_cp / sum_dur_m, 1)
    if tot_cards_act > 0:
        out["bridge_pct"] = int(round(100.0 * bridge_cards / tot_cards_act))
    if e1x_min > 0 and tot_cards_act > 0:
        out["early_cards_1x"] = round(e1x_cards / e1x_min, 1)
    if sum_ts_n > 0:
        out["forward_pct"] = int(round(100.0 * (sum_ts_n - sum_own) / sum_ts_n))
        out["left_lane_pct"] = int(round(100.0 * sum_left / sum_ts_n))
    return out


def _parse_bot_spec(item: str) -> tuple[str, str]:
    """Parse ``alias=module:fn`` or ``module:fn`` into ``(alias, factory_spec)``."""
    s = item.strip()
    if "=" in s:
        alias, spec = s.split("=", 1)
        alias = alias.strip()
        spec = spec.strip()
        if alias and ":" in spec:
            return alias, spec
    return s, s


class _LevelAdaptedView:
    """Proxy BotView that exposes Level-normalized observations, fields, and metadata to a Level-11 bot."""

    def __init__(self, vector, *, target_level: int, scale: float) -> None:
        self._vector = vector
        self._target_level = int(target_level)
        self._scale = float(scale)
        self.observations = None
        self.fields = getattr(vector, "fields", None)
        self.card_level = self._target_level
        self.tower_level = self._target_level
        self._level = self._target_level
        meta = json.loads(json.dumps(getattr(vector, "metadata", None) or {}))
        cfg = meta.get("config")
        if isinstance(cfg, dict):
            cfg["level"] = self._target_level
            cfg["tower_level"] = self._target_level
        self.metadata = meta

    def _rescale_fact_val(self, val: int) -> int:
        if val <= 0:
            return val
        return max(1, int(round(val * self._scale)))

    def spell_facts(self, level: int | None = None) -> dict:
        if level is not None and level != self._target_level:
            raise ValueError(f"a bot's view has the facts at level {self._target_level} only, not {level}")
        raw = self._vector.spell_facts()
        if abs(self._scale - 1.0) < 1e-9:
            return raw
        from dataclasses import is_dataclass, replace as _dc_replace
        out = {}
        for k, sf in raw.items():
            if is_dataclass(sf):
                out[k] = _dc_replace(
                    sf,
                    damage=self._rescale_fact_val(int(getattr(sf, "damage", 0))),
                    tower_damage=self._rescale_fact_val(int(getattr(sf, "tower_damage", 0))),
                )
            else:
                out[k] = sf
        return out

    def unit_facts(self, level: int | None = None) -> dict:
        if level is not None and level != self._target_level:
            raise ValueError(f"a bot's view has the facts at level {self._target_level} only, not {level}")
        raw = self._vector.unit_facts()
        if abs(self._scale - 1.0) < 1e-9:
            return raw
        from dataclasses import is_dataclass, replace as _dc_replace
        out = {}
        for k, uf in raw.items():
            if is_dataclass(uf):
                out[k] = _dc_replace(
                    uf,
                    hitpoints=self._rescale_fact_val(int(getattr(uf, "hitpoints", 0))),
                )
            else:
                out[k] = uf
        return out

    def __getattr__(self, name: str):
        return getattr(self._vector, name)


class _LevelAdaptedBot(Bot):
    """Wrap a Level-11-trained reference bot so it plays at full strength in a different level (e.g. Level 16).

    The simulator and the candidate bot run at true ``sim_level`` (e.g. 16), while this wrapper scales
    observed positive HP / max_hp / shield values (in both ``observations`` and ``fields``) back to
    ``target_level`` (11) using Clash Royale's ``1.10 ** (target_level - sim_level)`` curve, preserving
    ``-1`` / ``0`` sentinels intact and leaving the simulator's buffers untouched.
    """

    def __init__(self, inner: Bot, *, sim_level: int, target_level: int = R.CARD_LEVEL) -> None:
        self.inner = inner
        self.sim_level = int(sim_level)
        self.target_level = int(target_level)
        self.scale = float(1.10 ** (self.target_level - self.sim_level))
        self.max_batch = getattr(inner, "max_batch", None)
        self.needs_fields = bool(getattr(inner, "needs_fields", False))
        self.hidden_reads = tuple(getattr(inner, "hidden_reads", ()) or ())
        self.needs_oracle = bool(getattr(inner, "needs_oracle", False))
        self.oracle_reseed = int(getattr(inner, "oracle_reseed", 20261217))
        self._hp_cols: np.ndarray = np.empty(0, dtype=np.intp)
        self._lvl_cols: np.ndarray = np.empty(0, dtype=np.intp)
        self._field_hp_cols: np.ndarray = np.empty(0, dtype=np.intp)
        self._field_lvl_cols: np.ndarray = np.empty(0, dtype=np.intp)
        self._real = None
        self._view: _LevelAdaptedView | None = None
        self._obs_buf: np.ndarray | None = None
        self._obs_buf_ro: np.ndarray | None = None
        self._fields_buf: np.ndarray | None = None
        self._fields_buf_ro: np.ndarray | None = None

    @staticmethod
    def _collect_obs_cols(vector) -> tuple[np.ndarray, np.ndarray]:
        hp_idx: list[int] = []
        lvl_idx: list[int] = []
        obs_w = int(vector.observations.shape[-1])
        s = getattr(vector, "schema", None)
        ms = ((getattr(vector, "metadata", None) or {}).get("schema")) if s is None else None

        # Header fields (schema.header maps name -> tuple/list of ints, or occasionally a single int)
        hdr = getattr(s, "header", None) if s is not None else None
        if isinstance(hdr, dict):
            for name, cols in hdr.items():
                nl = str(name).lower()
                idx_list = [int(cols)] if isinstance(cols, (int, np.integer)) else [int(c) for c in cols]
                if nl.endswith("_hp") or nl.endswith("_max_hp"):
                    hp_idx.extend(c for c in idx_list if 0 <= c < obs_w)
                elif nl.endswith("_level") or nl == "level":
                    lvl_idx.extend(c for c in idx_list if 0 <= c < obs_w)
        elif isinstance(ms, dict) and isinstance(ms.get("header_fields"), (list, tuple)):
            for i, name in enumerate(ms["header_fields"]):
                if i >= obs_w:
                    break
                nl = str(name).lower()
                if nl.endswith("_hp") or nl.endswith("_max_hp"):
                    hp_idx.append(i)
                elif nl.endswith("_level") or nl == "level":
                    lvl_idx.append(i)

        # Entity rows: start at header_ints (or entities_offset), stride entity_ints (or entity_stride)
        ent = getattr(s, "entity", None) if s is not None else None
        ent_off = getattr(s, "header_ints", None) if s is not None else None
        if ent_off is None and s is not None:
            ent_off = getattr(s, "entities_offset", None)
        ent_stride = getattr(s, "entity_ints", None) if s is not None else None
        if ent_stride is None and s is not None:
            ent_stride = getattr(s, "entity_stride", None)
        max_ent = getattr(s, "max_entities", 0) if s is not None else 0
        if ent is None and isinstance(ms, dict) and isinstance(ms.get("entity_fields"), (list, tuple)):
            ent = {str(f): i for i, f in enumerate(ms["entity_fields"]) if f != "reserved"}
            ent_off = ms.get("header_ints")
            ent_stride = ms.get("entity_ints")
            max_ent = ms.get("max_entities", 0)
        if isinstance(ent, dict) and ent_off is not None and ent_stride and max_ent:
            e_hp = [int(ent[k]) for k in ("hp", "max_hp", "shield") if k in ent]
            e_lv = [int(ent[k]) for k in ("level",) if k in ent]
            for slot in range(int(max_ent)):
                base = int(ent_off) + slot * int(ent_stride)
                if base >= obs_w:
                    break
                for c in e_hp:
                    if base + c < obs_w:
                        hp_idx.append(base + c)
                for c in e_lv:
                    if base + c < obs_w:
                        lvl_idx.append(base + c)

        return (
            np.asarray(sorted(set(hp_idx)), dtype=np.intp),
            np.asarray(sorted(set(lvl_idx)), dtype=np.intp),
        )

    @staticmethod
    def _collect_field_cols(vector, registry) -> tuple[np.ndarray, np.ndarray]:
        if getattr(vector, "fields", None) is None or registry is None:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
        fdict = registry._fields_dict() if hasattr(registry, "_fields_dict") else (getattr(registry, "fields", None) or {})
        width = int(vector.fields.shape[-1])
        hp_idx: list[int] = []
        lvl_idx: list[int] = []
        for name, f in fdict.items():
            if getattr(f, "alias_of", None) is not None:
                continue
            off = int(getattr(f, "offset", 0))
            sz = int(getattr(f, "size", 0))
            if sz <= 0 or off < 0 or off + sz > width:
                continue
            units = str(getattr(f, "units", "") or "").lower()
            nl = str(name).lower()
            base_nl = nl[:-5] if nl.endswith(".true") else nl
            if units == "hp" or base_nl.endswith(".hp") or base_nl.endswith(".max_hp") or base_nl.endswith(".shield"):
                hp_idx.extend(range(off, off + sz))
            elif units == "level" or base_nl.endswith(".level"):
                lvl_idx.extend(range(off, off + sz))
        return (
            np.asarray(sorted(set(hp_idx)), dtype=np.intp),
            np.asarray(sorted(set(lvl_idx)), dtype=np.intp),
        )

    def _apply_scale_inplace(self, arr: np.ndarray, hp_cols: np.ndarray, lvl_cols: np.ndarray) -> None:
        if self.sim_level == self.target_level:
            return
        if hp_cols.size:
            sub = arr[..., hp_cols]
            pos = sub > 0
            if np.any(pos):
                scaled = np.rint(sub[pos].astype(np.float64) * self.scale)
                sub[pos] = np.maximum(1, scaled).astype(arr.dtype)
                arr[..., hp_cols] = sub
        if lvl_cols.size:
            sub_l = arr[..., lvl_cols]
            pos_l = sub_l > 0
            if np.any(pos_l):
                sub_l[pos_l] = self.target_level
                arr[..., lvl_cols] = sub_l

    def _sync_rows(self, envs: np.ndarray, seats: np.ndarray) -> None:
        if self._real is None or self._obs_buf is None:
            return
        rows = np.array(self._real.observations[envs, seats], copy=True)
        self._apply_scale_inplace(rows, self._hp_cols, self._lvl_cols)
        self._obs_buf[envs, seats] = rows
        if self._fields_buf is not None and self._real.fields is not None:
            uniq_envs = np.unique(envs)
            frows = np.array(self._real.fields[uniq_envs], copy=True)
            self._apply_scale_inplace(frows, self._field_hp_cols, self._field_lvl_cols)
            self._fields_buf[uniq_envs] = frows

    def bind(self, vector, registry=None, oracle=None) -> None:
        self._real = vector
        self._hp_cols, self._lvl_cols = self._collect_obs_cols(vector)
        self._field_hp_cols, self._field_lvl_cols = self._collect_field_cols(vector, registry)
        self._view = _LevelAdaptedView(vector, target_level=self.target_level, scale=self.scale)
        self._obs_buf = np.zeros(vector.observations.shape, dtype=vector.observations.dtype)
        self._obs_buf_ro = self._obs_buf.view()
        self._obs_buf_ro.flags.writeable = False
        np.copyto(self._obs_buf, vector.observations)
        self._apply_scale_inplace(self._obs_buf, self._hp_cols, self._lvl_cols)
        self._view.observations = self._obs_buf_ro
        if getattr(vector, "fields", None) is not None:
            self._fields_buf = np.zeros(vector.fields.shape, dtype=vector.fields.dtype)
            self._fields_buf_ro = self._fields_buf.view()
            self._fields_buf_ro.flags.writeable = False
            np.copyto(self._fields_buf, vector.fields)
            self._apply_scale_inplace(self._fields_buf, self._field_hp_cols, self._field_lvl_cols)
            self._view.fields = self._fields_buf_ro
        if oracle is not None:
            self.inner.bind(self._view, registry, oracle)
        else:
            self.inner.bind(self._view, registry)

    def begin(self, env: int, seat: int, game) -> None:
        from dataclasses import replace as _dc_replace
        self._sync_rows(np.array([env], dtype=np.int32), np.array([seat], dtype=np.int32))
        g_norm = _dc_replace(game, card_level=self.target_level, tower_level=self.target_level)
        self.inner.begin(env, seat, g_norm)

    def act(self, envs: np.ndarray, seats: np.ndarray) -> np.ndarray:
        self._sync_rows(envs, seats)
        out = self.inner.act(envs, seats)
        self.row_errors = getattr(self.inner, "row_errors", [])
        return out

    def end(self, env: int, seat: int) -> None:
        if self._obs_buf is not None:
            self._obs_buf[env, seat] = 0
        self.inner.end(env, seat)

    def game_stats(self, env: int, seat: int) -> dict | None:
        return self.inner.game_stats(env, seat)

    def describe(self) -> dict[str, Any]:
        d = dict(self.inner.describe() or {})
        d["level_adapted"] = {"sim_level": self.sim_level, "target_level": self.target_level, "scale": round(self.scale, 6)}
        return d


def _snapshot_ref_h2h_pct(snapshot: dict[str, Any], opponent_ids: list[str]) -> dict[str, dict[str, int]]:
    """Extract exact integer-rounded ref-vs-ref win-rate % from ``snapshot['ref_h2h_pct']``."""
    if LF._independent(snapshot):
        return {a: {b: round(100 * p) for b, p in row.items()}
                for a, row in LF.ref_pairwise_winrates(snapshot, opponent_ids).items()}
    raw = snapshot.get("ref_h2h_pct")
    if not isinstance(raw, dict):
        return {}
    wanted = set(opponent_ids)
    out: dict[str, dict[str, int]] = {}
    for a, row in raw.items():
        if a not in wanted or not isinstance(row, dict):
            continue
        for b, val in row.items():
            if b in wanted and b != a and val is not None:
                v = float(val)
                pct = int(round(v * 100.0)) if 0 < v < 1.0 else int(round(v))
                out.setdefault(str(a), {})[str(b)] = max(0, min(100, pct))
    return out


@dataclass
class CompareResult:
    data: dict[str, Any]
    candidate: EvalResult | None = None

    @property
    def improved(self) -> bool:
        return bool(self.data.get("improved", False))

    @property
    def checks_passed(self) -> bool:
        return bool(self.data.get("checks_passed", True))

    @property
    def delta_elo(self) -> float | None:
        return self.data.get("delta_elo")

    @property
    def delta_ci95(self) -> list[float] | None:
        return self.data.get("delta_ci95")

    @property
    def p_value(self) -> float:
        return float(self.data.get("p_value", 1.0))

    def to_dict(self) -> dict[str, Any]:
        return dict(self.data)

    def format_text(self) -> str:
        d = self.data
        verdict = "IMPROVED" if (self.improved and self.checks_passed) else "NOT IMPROVED"
        de = f"{d['delta_elo']:+.1f}" if d.get("delta_elo") is not None else "n/a"
        ci = f"[{d['delta_ci95'][0]:+.1f}, {d['delta_ci95'][1]:+.1f}]" if d.get("delta_ci95") else "n/a"
        lvl = d.get("card_level")
        lvl_note = f"  Card/tower level: Level {lvl}\n" if lvl is not None else ""
        return (
            f"TowerBench Compare ({d.get('kind', 'paired')}) — {verdict}\n"
            f"{lvl_note}"
            f"  Delta Elo:     {de}  (95% CI: {ci})\n"
            f"  p-value:       {d.get('p_value', 1.0):.4g}\n"
            f"  Checks passed: {self.checks_passed}"
        )


DECK_POOL_CHOICES = ("auto", "full", "top10", "top15")


def _resolve_cand_deck_pool(
    deck_pool: str,
    n_games: int,
    snapshot: dict[str, Any],
    deck_slugs: list[str],
    deck_probs: np.ndarray,
) -> tuple[str, list[str], str]:
    """Resolve candidate deck pool mode, selected deck slugs, and human-readable label.

    ``auto`` scales the representative subset size with budget:
      - <= 100 games (e.g. ``--budget fast`` 60g): 10 representative decks
      - <= 300 games (e.g. ``--budget standard`` 180g): 15 representative decks
      - > 300 games (e.g. ``--budget thorough`` 600g): full meta pool
    """
    mode = str(deck_pool or "auto").strip().lower()
    if mode not in DECK_POOL_CHOICES:
        raise ValueError(f"unknown deck_pool {deck_pool!r}; choose from {list(DECK_POOL_CHOICES)}")
    total = len(deck_slugs)
    if mode == "full" or total <= 10:
        return "full", list(deck_slugs), f"{total} meta decks (full)"
    if mode == "top10":
        k = min(10, total)
    elif mode == "top15":
        k = min(15, total)
    else:  # auto
        if n_games <= 100:
            k = min(10, total)
        elif n_games <= 300:
            k = min(15, total)
        else:
            return "full", list(deck_slugs), f"{total} meta decks (full)"
    if k >= total:
        return "full", list(deck_slugs), f"{total} meta decks (full)"
    subset = LF.select_representative_decks(snapshot, deck_slugs, deck_probs, k)
    gpd = n_games // max(len(subset), 1)
    lbl = f"{len(subset)} / {total} representative meta decks (~{gpd}g/deck)" if gpd >= 2 else f"{len(subset)} / {total} representative meta decks"
    return f"rep{len(subset)}", subset, lbl


def _specialist_slug(deck: Deck, canonical: dict, snapshot: dict, tables) -> str | None:
    key = deck.canonical_key()
    if key in canonical:
        return canonical[key]
    variants = snapshot.get("registered_variants")
    if variants is None:
        # Published archives are immutable. Only backfill explicitly verified snapshots.
        path = Path(__file__).with_name("data") / "legacy_variants.json"
        variants = json.loads(path.read_text(encoding="utf-8")).get(snapshot.get("snapshot_id"), {})
    active = set(canonical.values())
    matches = {
        slug for slug, lists in variants.items() if slug in active
        for variant in lists
        if Deck.from_dict({"crforge": variant}, tables=tables).canonical_key() == key
    }
    return next(iter(matches)) if len(matches) == 1 else None


class Evaluator:
    """Reusable local evaluator caching reference opponents, decks, and a fixed seed schedule."""

    def __init__(
        self,
        *,
        deck: Deck | str | Path | dict[str, Any] | None = None,
        opponent_deck: Deck | str | Path | dict[str, Any] | None = None,
        opponents: str | list[str] | dict[str, Any] = "auto",
        deck_pool: str = "auto",
        budget: str = "standard",
        games: int | None = None,
        seed: int = 42,
        snapshot: str = "auto",
        level: int | None = None,
        install: str | Path | None = None,
        tables: str | Path | None = None,
        envs: int = 8,
        save_failures: int = 5,
        weights_dir: str | Path | None = None,
        cache_dir: Path | None = None,
        offline: bool = False,
        allow_mismatch: bool = False,
        include_no_contest: bool = False,
        hang_watchdog_s: float = R.HANG_WATCHDOG_S,
        jvm_args=(),
    ) -> None:
        self.install, self.tables = auto_detect_crforge(install, tables)
        self.envs = max(1, int(envs))
        self.seed = int(seed)
        self.card_level = R.CARD_LEVEL if level is None else int(level)
        self.save_failures = int(save_failures)
        self.weights_dir = Path(weights_dir) if weights_dir is not None else None
        self.cache_dir = cache_dir
        self.offline = bool(offline)
        self.allow_mismatch = bool(allow_mismatch)
        self.include_no_contest = bool(include_no_contest)
        self.deck_pool_requested = str(deck_pool or "auto").strip().lower()
        if self.deck_pool_requested not in DECK_POOL_CHOICES:
            raise ValueError(f"unknown deck_pool {deck_pool!r}; choose from {list(DECK_POOL_CHOICES)}")
        self.hang_watchdog_s = float(hang_watchdog_s)
        self.jvm_args = tuple(jvm_args)

        if games is not None:
            self.n_games = max(2, int(games))
        else:
            if budget not in BUDGET_GAMES:
                raise ValueError(f"unknown budget {budget!r}; choose from {list(BUDGET_GAMES)} or pass games=N")
            self.n_games = BUDGET_GAMES[budget]
        if self.n_games % 2 == 1:
            self.n_games += 1  # paired games require an even count

        self.snapshot_requested = str(snapshot)
        self.resolved = REF.resolve_snapshot(
            snapshot=snapshot,
            tables=self.tables,
            offline=self.offline,
            allow_mismatch=self.allow_mismatch,
            cache_dir=self.cache_dir,
        )
        self.snapshot = self.resolved.data
        self.snapshot_freshness = REF.snapshot_freshness_notice(
            self.resolved,
            requested=self.snapshot_requested,
        )

        # Build deck pool from snapshot
        self.pool: dict[str, dict[str, Any]] = {}
        self.deck_slugs: list[str] = []
        self.deck_weights: list[float] = []
        self._deck_canon_to_slug: dict[Any, str] = {}
        for d in self.resolved.decks:
            dk = Deck.from_dict(d, tables=self.tables)
            slug = str(d.get("slug") or dk.name)
            self.pool[slug] = dk.to_pool_entry(slug)
            self.deck_slugs.append(slug)
            self.deck_weights.append(float(d.get("weight", 1.0)))
            self._deck_canon_to_slug[dk.canonical_key()] = slug
        w_arr = np.asarray(self.deck_weights, dtype=float)
        self.deck_probs = w_arr / np.sum(w_arr)

        # Specialist vs Generalist deck setup
        self.user_deck: Deck | None = None
        self.matched_pool_slug: str | None = None
        if deck is not None:
            self.user_deck = Deck.parse(deck, tables=self.tables, pool_decks=self.resolved.decks)
            self.matched_pool_slug = _specialist_slug(
                self.user_deck, self._deck_canon_to_slug, self.snapshot, self.tables
            )
            self.pool["__user_deck__"] = self.user_deck.to_pool_entry("__user_deck__")
            self.deck_pool_resolved = "specialist"
            self.cand_deck_subset = ["__user_deck__"]
            self.deck_pool_label = self.user_deck.name
        else:
            self.deck_pool_resolved, self.cand_deck_subset, self.deck_pool_label = _resolve_cand_deck_pool(
                self.deck_pool_requested,
                self.n_games,
                self.snapshot,
                self.deck_slugs,
                self.deck_probs,
            )

        self.opponent_deck: Deck | None = None
        if opponent_deck is not None:
            self.opponent_deck = Deck.parse(opponent_deck, tables=self.tables, pool_decks=self.resolved.decks)
            self.pool["__opp_deck__"] = self.opponent_deck.to_pool_entry("__opp_deck__")

        # Resolve and cache opponent roster entries once (with graceful fallback on withdrawn/404 models)
        self.opponent_warnings: list[str] = []
        self.custom_opponent_ids: set[str] = set()
        self.opponent_locked_decks: dict[str, str] = {}
        self.opponent_entries: list[dict[str, Any]] = self._init_opponents(opponents)
        self.opponent_ids: list[str] = [e["id"] for e in self.opponent_entries]
        for r in self.resolved.reference_opponents:
            rid = str(r.get("id") or "")
            if rid in self.opponent_ids and r.get("locked_deck"):
                ld = str(r["locked_deck"])
                if ld in self.pool:
                    self.opponent_locked_decks[rid] = ld
        self._schedule_specs: list[GameSpec] = self._build_schedule() if self.opponent_ids else []

    def _init_opponents(self, opponents: str | list[str] | dict[str, Any]) -> list[dict[str, Any]]:
        if isinstance(opponents, dict):
            self.custom_opponent_ids.update(str(k) for k in opponents.keys())
            return [{"id": str(name), "bot": make(bot)} for name, bot in opponents.items()]

        refs = self.resolved.reference_opponents
        by_id = {r["id"]: r for r in refs}
        selected_specs: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        is_preset = False
        onnx_only = False

        def _add_preset(preset_name: str) -> None:
            nonlocal is_preset, onnx_only
            is_preset = True
            if preset_name == "onnx":
                onnx_only = True
            sel, sel_warns = REF.select_reference_opponents(
                refs,
                preset_name,
                cache_dir=self.cache_dir,
                weights_dir=self.weights_dir,
            )
            self.opponent_warnings.extend(sel_warns)
            for s in sel:
                sid = str(s["id"])
                if sid not in seen_ids:
                    seen_ids.add(sid)
                    selected_specs.append(s)

        if isinstance(opponents, str):
            sel_low = opponents.strip().lower()
            if sel_low in ("none", ""):
                return []
            if sel_low in REF.OPPONENT_PRESETS:
                _add_preset(sel_low)
            else:
                wanted = [x.strip() for x in opponents.split(",") if x.strip()]
                for w in wanted:
                    w_low = w.lower()
                    if w_low == "none":
                        continue
                    if w_low in REF.OPPONENT_PRESETS:
                        _add_preset(w_low)
                    elif w in by_id:
                        if w not in seen_ids:
                            seen_ids.add(w)
                            selected_specs.append(by_id[w])
                    elif ":" in w:
                        alias, spec = _parse_bot_spec(w)
                        if alias not in seen_ids:
                            seen_ids.add(alias)
                            self.custom_opponent_ids.add(alias)
                            selected_specs.append({"_custom_id": alias, "_custom_bot": make(spec)})
                    else:
                        raise KeyError(f"unknown reference opponent {w!r}; available: {sorted(by_id)}")
        else:
            for item in opponents:
                if isinstance(item, str) and item.strip().lower() in REF.OPPONENT_PRESETS:
                    _add_preset(item.strip().lower())
                elif isinstance(item, str) and item in by_id:
                    if item not in seen_ids:
                        seen_ids.add(item)
                        selected_specs.append(by_id[item])
                elif isinstance(item, str) and ":" in item:
                    alias, spec = _parse_bot_spec(item)
                    if alias not in seen_ids:
                        seen_ids.add(alias)
                        self.custom_opponent_ids.add(alias)
                        selected_specs.append({"_custom_id": alias, "_custom_bot": make(spec)})
                elif isinstance(item, Bot) or callable(item):
                    cid = f"opp_{len(selected_specs)}"
                    seen_ids.add(cid)
                    self.custom_opponent_ids.add(cid)
                    selected_specs.append({"_custom_id": cid, "_custom_bot": make(item)})
                else:
                    raise KeyError(f"unknown opponent {item!r}")

        if not selected_specs:
            raise ValueError(f"no runnable opponents matched {opponents!r}")

        entries: list[dict[str, Any]] = []
        tried_ids: set[str] = {str(s["id"]) for s in selected_specs if "id" in s}
        loaded_ids: set[str] = set()
        load_errors: list[str] = []

        for spec in selected_specs:
            if "_custom_bot" in spec:
                entries.append({"id": spec["_custom_id"], "bot": spec["_custom_bot"]})
                continue
            try:
                entry = build_reference_roster_entry(
                    spec,
                    tables=self.tables,
                    cache_dir=self.cache_dir,
                    weights_dir=self.weights_dir,
                    offline=self.offline,
                )
                if getattr(self, "card_level", R.CARD_LEVEL) != R.CARD_LEVEL:
                    entry = {**entry, "bot": _LevelAdaptedBot(entry["bot"], sim_level=self.card_level)}
                entries.append(entry)
                loaded_ids.add(str(spec["id"]))
                continue
            except Exception as exc:
                if not is_preset:
                    raise
                err_msg = f"{type(exc).__name__}: {exc}"
                load_errors.append(f"{spec['id']}: {err_msg}")
                # Gracefully substitute nearest-Elo active runnable opponent from snapshot
                substituted = False
                for cand in REF.nearest_fallback_candidates(
                    refs,
                    spec,
                    excluded_ids=tried_ids | loaded_ids,
                    onnx_only=onnx_only,
                    cache_dir=self.cache_dir,
                    weights_dir=self.weights_dir,
                ):
                    tried_ids.add(str(cand["id"]))
                    try:
                        sub_entry = build_reference_roster_entry(
                            cand,
                            tables=self.tables,
                            cache_dir=self.cache_dir,
                            weights_dir=self.weights_dir,
                            offline=self.offline,
                        )
                        if getattr(self, "card_level", R.CARD_LEVEL) != R.CARD_LEVEL:
                            sub_entry = {**sub_entry, "bot": _LevelAdaptedBot(sub_entry["bot"], sim_level=self.card_level)}
                        entries.append(sub_entry)
                        loaded_ids.add(str(cand["id"]))
                        self.opponent_warnings.append(
                            f"Opponent {spec['id']!r} unavailable ({err_msg}); substituted {cand['id']!r}."
                        )
                        substituted = True
                        break
                    except Exception as sub_exc:
                        load_errors.append(f"{cand['id']}: {type(sub_exc).__name__}: {sub_exc}")
                if not substituted:
                    self.opponent_warnings.append(f"Skipped unavailable opponent {spec['id']!r} ({err_msg}).")

        if not entries:
            raise RuntimeError(
                f"failed to load any reference opponents for {opponents!r}: {'; '.join(load_errors)}"
            )
        return entries

    def _build_schedule(self) -> list[GameSpec]:
        """Deterministic Common-Random-Numbers paired schedule across selected opponents."""
        n_pairs = self.n_games // 2
        rng = np.random.default_rng(self.seed)
        specs: list[GameSpec] = []
        n_opp = len(self.opponent_ids)

        # Build candidate deck assignment per pair
        cand_decks_plan: list[str] = []
        if self.user_deck is not None:
            cand_decks_plan = ["__user_deck__"] * n_pairs
        elif self.deck_pool_resolved != "full" and self.cand_deck_subset:
            k_sub = len(self.cand_deck_subset)
            # Round-robin across (deck, opponent) so every cell gets balanced paired games
            cand_decks_plan = [self.cand_deck_subset[(p_idx // n_opp) % k_sub] for p_idx in range(n_pairs)]
        elif n_pairs >= len(self.deck_slugs):
            # Full pool with enough pairs: stratified largest-remainder proportional to meta weights
            exact = n_pairs * self.deck_probs
            counts = np.floor(exact).astype(int)
            # Guarantee every deck appears at least once when n_pairs >= D
            counts = np.maximum(counts, 1)
            while int(counts.sum()) > n_pairs:
                # Trim from highest-count deck with smallest fractional excess
                cands_trim = [i for i in range(len(counts)) if counts[i] > 1]
                j = min(cands_trim, key=lambda i: (exact[i] - counts[i], -counts[i]))
                counts[j] -= 1
            rem = n_pairs - int(counts.sum())
            if rem > 0:
                order = np.lexsort((-self.deck_probs, -(exact - counts)))
                for i in order[:rem]:
                    counts[i] += 1
            cand_decks_plan = [self.deck_slugs[i] for i in range(len(counts)) for _ in range(int(counts[i]))]
            rng.shuffle(cand_decks_plan)
        else:
            cand_decks_plan = [str(rng.choice(self.deck_slugs, p=self.deck_probs)) for _ in range(n_pairs)]

        locked_map = getattr(self, "opponent_locked_decks", None) or {}
        for p_idx in range(n_pairs):
            opp_id = self.opponent_ids[p_idx % n_opp]
            if self.opponent_deck is not None:
                opp_deck = "__opp_deck__"
            elif opp_id in locked_map:
                opp_deck = locked_map[opp_id]
            else:
                opp_deck = str(rng.choice(self.deck_slugs, p=self.deck_probs))
            cand_deck = cand_decks_plan[p_idx]
            seed_bytes = hashlib.sha256(f"tb-local:{self.seed}:{p_idx}:{opp_id}:{cand_deck}:{opp_deck}".encode()).digest()
            bseed = int.from_bytes(seed_bytes[:8], "big") & 0x7FFFFFFF
            m_id = f"p{p_idx:04d}_{opp_id}"
            specs.append(GameSpec(run="local", game=f"{m_id}_s0", matchup=m_id, pair=("__cand__", opp_id),
                                  seed=bseed, seats=("__cand__", opp_id), decks=(cand_deck, opp_deck)))
            specs.append(GameSpec(run="local", game=f"{m_id}_s1", matchup=m_id, pair=("__cand__", opp_id),
                                  seed=bseed, seats=(opp_id, "__cand__"), decks=(opp_deck, cand_deck)))
        return specs

    def evaluate(
        self,
        bot: str | Bot | Any,
        *,
        name: str | None = None,
        out_dir: str | Path | None = None,
        plots: bool = False,
        resume: bool = False,
        log=None,
    ) -> EvalResult:
        """Evaluate ``bot`` (live instance, callable, or ``module:fn`` string) on the fixed schedule."""
        bot_name = name or (bot if isinstance(bot, str) else getattr(bot, "__name__", type(bot).__name__))
        cand_bot = make(bot)
        roster = {"bots": [{"id": "__cand__", "bot": cand_bot}, *self.opponent_entries]}
        out_jsonl = (Path(out_dir) / "games.jsonl") if out_dir is not None else None
        if out_jsonl is not None and out_jsonl.exists() and not resume:
            out_jsonl.unlink()
        log_stream = log if log is not None else io.StringIO()

        run_out = runner.play(
            self._schedule_specs,
            roster,
            self.pool,
            install=self.install,
            tables=self.tables,
            out_path=out_jsonl,
            envs=self.envs,
            jvm_args=self.jvm_args,
            log=log_stream,
            deadline_ms=None,
            hang_watchdog_s=self.hang_watchdog_s,
            expected_data_version=None,
            return_records=True,
            level=self.card_level,
        )
        if resume and out_jsonl is not None and out_jsonl.exists():
            scheduled_ids = {g.game for g in self._schedule_specs}
            records = []
            for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    if rec.get("game") in scheduled_ids:
                        records.append(rec)
                except json.JSONDecodeError:
                    continue
        else:
            records = run_out["records"]
        runtime = _aggregate_runtime_stats(records, "__cand__")

        if self.user_deck is not None:
            fit = LF.fit_specialist_local(
                records, "__cand__", self.snapshot, matched_pool_slug=self.matched_pool_slug,
                include_no_contest=self.include_no_contest,
            )
            mode_detail = self.user_deck.name
        else:
            fit = LF.fit_generalist_local(
                records, "__cand__", self.snapshot,
                include_no_contest=self.include_no_contest,
            )
            mode_detail = self.deck_pool_label

        if self.opponent_deck is not None:
            mode_detail = f"{mode_detail} vs opponent: {self.opponent_deck.name}"

        # Disable calibrated Elo when version mismatch warning is active or opponent is pinned to a fixed deck
        if self.resolved.version_mismatch_warning or self.opponent_deck is not None:
            fit["calibrated"] = False
            fit["elo"] = None
            fit["elo_se"] = None
            fit["elo_ci95"] = None
            for row in fit.get("per_deck", {}).values():
                if "elo" in row:
                    row.update(elo=None, elo_se=None, elo_ci95=None)

        ref_elos = {
            r["id"]: {
                "elo": r.get("snapshot_elo"),
                "elo_se": r.get("snapshot_elo_se"),
                **({"specialist_only": True} if r.get("specialist_only") else {}),
                **({"locked_deck": str(r["locked_deck"])} if r.get("locked_deck") else {}),
            }
            for r in self.resolved.reference_opponents
            if r["id"] in self.opponent_ids
        }
        # Estimate anchored Elo ± CI for any custom/local opponents played alongside official refs
        if self.custom_opponent_ids and not self.resolved.version_mismatch_warning and self.opponent_deck is None:
            mfit = LF.fit_multi_local(
                records, ["__cand__", *sorted(self.custom_opponent_ids)], self.snapshot,
                include_no_contest=self.include_no_contest,
            )
            for cid in sorted(self.custom_opponent_ids):
                cb = (mfit.get("bots") or {}).get(cid)
                if cb and cb.get("anchored") and cb.get("elo") is not None:
                    ref_elos[cid] = {
                        "elo": cb["elo"],
                        "elo_se": cb.get("elo_se"),
                        "elo_ci95": cb.get("elo_ci95"),
                        "local": True,
                    }
                else:
                    ref_elos.setdefault(cid, {"elo": None, "elo_se": None, "local": True})

        deck_weights_map = {slug: round(float(p), 5) for slug, p in zip(self.deck_slugs, self.deck_probs)}
        ref_h2h_pct = _snapshot_ref_h2h_pct(self.snapshot, self.opponent_ids)
        compact_outcomes = LF._extract_cand_games(
            records, "__cand__", include_no_contest=self.include_no_contest,
            open_tick=int(LF._snapshot_fit_policy(self.snapshot).get("no_contest_open_tick", LF.NO_CONTEST_OPEN_TICK)),
        )
        play_style = _compute_play_style(records, "__cand__", include_no_contest=self.include_no_contest)
        cand_meta = (run_out.get("bots") or {}).get("__cand__") or {}
        uses_lookahead = bool(cand_meta.get("needs_oracle", False))
        runtime["needs_oracle"] = uses_lookahead
        diag = build_diagnostic_analytics(
            records,
            "__cand__",
            bot_name=bot_name,
            bot_meta=cand_meta,
            card_level=self.card_level,
        )

        summary_data: dict[str, Any] = {
            "unofficial_elo_estimate": True,
            "bot": bot_name,
            "needs_oracle": uses_lookahead,
            "snapshot_id": self.resolved.snapshot_id,
            "snapshot_source": self.resolved.source,
            "snapshot_requested": self.snapshot_requested,
            "snapshot_pinned": bool(self.snapshot_freshness["pinned"]),
            "snapshot_freshness": dict(self.snapshot_freshness),
            "game_data": self.resolved.game_data,
            "card_level": self.card_level,
            "tower_level": self.card_level,
            "decision_ticks": R.DECISION_TICKS,
            "frozen_notice": self.resolved.frozen_notice,
            "version_mismatch_warning": self.resolved.version_mismatch_warning,
            "opponent_warnings": list(self.opponent_warnings),
            "seed": self.seed,
            "games_scheduled": len(self._schedule_specs),
            "opponents": list(self.opponent_ids),
            "reference_elos": ref_elos,
            "ref_h2h_pct": ref_h2h_pct,
            "deck_weights": deck_weights_map,
            "deck_pool": self.deck_pool_resolved,
            "deck_pool_requested": self.deck_pool_requested,
            "candidate_decks": list(self.cand_deck_subset) if self.user_deck is None else None,
            "mode_detail": mode_detail,
            "deck": self.user_deck.to_crforge_json() if self.user_deck is not None else None,
            "opponent_deck": self.opponent_deck.to_crforge_json() if self.opponent_deck is not None else None,
            "runtime": runtime,
            "play_style": play_style,
            "diagnostics": diag,
            "outcomes": compact_outcomes,
            **fit,
        }

        res = EvalResult(data=summary_data, records=records)
        if out_dir is not None:
            odir = Path(out_dir)
            odir.mkdir(parents=True, exist_ok=True)
            res.failure_replays = _save_failure_replays(records, "__cand__", odir, self.save_failures)
            summary_data["failure_replays"] = res.failure_replays
            res.save_json(odir / "summary.json")
            (odir / "diagnostics.txt").write_text(res.format_diagnostic_report() + "\n", encoding="utf-8")
            if plots:
                res.save_plots(odir)
        return res

    def evaluate_many(
        self,
        bots: dict[str, Any] | list[str | tuple[str, Any]],
        *,
        round_robin: bool = True,
        games_per_pair: int | None = None,
        out_dir: str | Path | None = None,
        plots: bool = False,
        resume: bool = False,
        log=None,
    ) -> MultiEvalResult:
        """Evaluate multiple local bots/checkpoints jointly against reference anchors and/or each other.

        Generates a joint Bradley-Terry Elo ladder and a 100% locally measured Bot x Bot H2H W/L matrix.
        """
        local_entries: list[dict[str, Any]] = []
        local_ids: list[str] = []
        if isinstance(bots, dict):
            for name, obj in bots.items():
                bid = str(name)
                local_ids.append(bid)
                local_entries.append({"id": bid, "bot": make(obj)})
        else:
            for item in bots:
                if isinstance(item, tuple) and len(item) == 2:
                    bid, obj = str(item[0]), item[1]
                    local_ids.append(bid)
                    local_entries.append({"id": bid, "bot": make(obj)})
                elif isinstance(item, str):
                    bid, spec = _parse_bot_spec(item)
                    local_ids.append(bid)
                    local_entries.append({"id": bid, "bot": make(spec)})
                else:
                    bid = getattr(item, "__name__", f"bot_{len(local_ids)}")
                    local_ids.append(bid)
                    local_entries.append({"id": bid, "bot": make(item)})

        if len(local_ids) < 2 and not self.opponent_ids:
            raise ValueError("evaluate_many requires at least 2 local bots or >=1 reference opponent")

        # Build list of unordered pairs to play
        matchup_pairs: list[tuple[str, str]] = []
        if round_robin:
            for i in range(len(local_ids)):
                for j in range(i + 1, len(local_ids)):
                    matchup_pairs.append((local_ids[i], local_ids[j]))
        for bid in local_ids:
            for oid in self.opponent_ids:
                if oid != bid:
                    matchup_pairs.append((bid, oid))
        if not matchup_pairs:
            raise ValueError("no matchups scheduled (enable round_robin or provide opponents)")

        # Pair count per matchup: explicit games_per_pair, or divide self.n_games across matchups cleanly
        if games_per_pair is not None:
            gpp = max(2, int(games_per_pair))
            if gpp % 2 == 1:
                gpp += 1
        else:
            # Default: treat self.n_games as per-bot budget divided across each bot's opponents
            n_opps_per_bot = max(1, (len(local_ids) - 1 if round_robin else 0) + len(self.opponent_ids))
            gpp = max(2, (self.n_games // n_opps_per_bot // 2) * 2)
        pairs_per_matchup = gpp // 2

        opp_id_set = set(self.opponent_ids)
        rng = np.random.default_rng(self.seed)
        specs: list[GameSpec] = []
        use_rep_subset = (self.user_deck is None and self.deck_pool_resolved != "full" and bool(self.cand_deck_subset))
        k_sub = len(self.cand_deck_subset) if use_rep_subset else 0
        for m_idx, (a_id, b_id) in enumerate(matchup_pairs):
            for p_idx in range(pairs_per_matchup):
                if self.user_deck is not None:
                    d_a = "__user_deck__"
                elif use_rep_subset:
                    d_a = self.cand_deck_subset[p_idx % k_sub]
                else:
                    d_a = str(rng.choice(self.deck_slugs, p=self.deck_probs))
                if self.opponent_deck is not None and b_id in opp_id_set:
                    d_b = "__opp_deck__"
                elif b_id in (getattr(self, "opponent_locked_decks", None) or {}):
                    d_b = self.opponent_locked_decks[b_id]
                else:
                    d_b = str(rng.choice(self.deck_slugs, p=self.deck_probs))
                sb = hashlib.sha256(f"tb-multi:{self.seed}:{m_idx}:{p_idx}:{a_id}:{b_id}:{d_a}:{d_b}".encode()).digest()
                bseed = int.from_bytes(sb[:8], "big") & 0x7FFFFFFF
                mid = f"m{m_idx:03d}_p{p_idx:04d}"
                specs.append(GameSpec(run="local_multi", game=f"{mid}_s0", matchup=mid, pair=(a_id, b_id),
                                      seed=bseed, seats=(a_id, b_id), decks=(d_a, d_b)))
                specs.append(GameSpec(run="local_multi", game=f"{mid}_s1", matchup=mid, pair=(a_id, b_id),
                                      seed=bseed, seats=(b_id, a_id), decks=(d_b, d_a)))

        seen_roster: set[str] = set()
        roster_bots: list[dict[str, Any]] = []
        for entry in [*local_entries, *self.opponent_entries]:
            if entry["id"] not in seen_roster:
                seen_roster.add(entry["id"])
                roster_bots.append(entry)
        roster = {"bots": roster_bots}

        out_jsonl = (Path(out_dir) / "games.jsonl") if out_dir is not None else None
        if out_jsonl is not None and out_jsonl.exists() and not resume:
            out_jsonl.unlink()
        log_stream = log if log is not None else io.StringIO()

        run_out = runner.play(
            specs,
            roster,
            self.pool,
            install=self.install,
            tables=self.tables,
            out_path=out_jsonl,
            envs=self.envs,
            jvm_args=self.jvm_args,
            log=log_stream,
            deadline_ms=None,
            hang_watchdog_s=self.hang_watchdog_s,
            expected_data_version=None,
            return_records=True,
            level=self.card_level,
        )
        if resume and out_jsonl is not None and out_jsonl.exists():
            scheduled_ids = {g.game for g in specs}
            records = []
            for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    if rec.get("game") in scheduled_ids:
                        records.append(rec)
                except json.JSONDecodeError:
                    continue
        else:
            records = run_out["records"]

        all_local = list(dict.fromkeys([*local_ids, *sorted(self.custom_opponent_ids)]))
        mfit = LF.fit_multi_local(records, all_local, self.snapshot, include_no_contest=self.include_no_contest)

        if self.resolved.version_mismatch_warning or self.opponent_deck is not None:
            mfit["calibrated"] = False
            for bot in mfit["bots"].values():
                bot.update(anchored=False, elo=None, elo_se=None, elo_ci95=None)
                for row in bot.get("per_deck", {}).values():
                    row.update(elo=None, elo_se=None, elo_ci95=None)

        ref_elos = {
            r["id"]: {
                "elo": r.get("snapshot_elo"),
                "elo_se": r.get("snapshot_elo_se"),
                **({"specialist_only": True} if r.get("specialist_only") else {}),
                **({"locked_deck": str(r["locked_deck"])} if r.get("locked_deck") else {}),
            }
            for r in self.resolved.reference_opponents
            if r["id"] in self.opponent_ids
        }
        per_bot_runtime = {bid: _aggregate_runtime_stats(records, bid) for bid in all_local}
        per_bot_diag = {
            bid: build_diagnostic_analytics(
                records,
                bid,
                bot_name=bid,
                bot_meta=(run_out.get("bots") or {}).get(bid),
                card_level=self.card_level,
            )
            for bid in all_local
        }

        mode_str = "specialist" if self.user_deck is not None else "generalist"
        mode_detail = self.user_deck.name if self.user_deck is not None else self.deck_pool_label
        if self.opponent_deck is not None:
            mode_detail = f"{mode_detail} vs opponent: {self.opponent_deck.name}"
        summary_data: dict[str, Any] = {
            "kind": "multi_bot",
            "unofficial_elo_estimate": True,
            "mode": mode_str,
            "mode_detail": mode_detail,
            "deck_pool": self.deck_pool_resolved,
            "deck_pool_requested": self.deck_pool_requested,
            "candidate_decks": list(self.cand_deck_subset) if self.user_deck is None else None,
            "opponent_deck": self.opponent_deck.to_crforge_json() if self.opponent_deck is not None else None,
            "snapshot_id": self.resolved.snapshot_id,
            "snapshot_source": self.resolved.source,
            "snapshot_requested": self.snapshot_requested,
            "snapshot_pinned": bool(self.snapshot_freshness["pinned"]),
            "snapshot_freshness": dict(self.snapshot_freshness),
            "frozen_notice": self.resolved.frozen_notice,
            "version_mismatch_warning": self.resolved.version_mismatch_warning,
            "game_data": self.resolved.game_data,
            "card_level": self.card_level,
            "tower_level": self.card_level,
            "decision_ticks": R.DECISION_TICKS,
            "seed": self.seed,
            "round_robin": bool(round_robin),
            "games_scheduled": len(specs),
            "local_bots": all_local,
            "opponents": list(self.opponent_ids),
            "reference_elos": ref_elos,
            "ref_h2h_pct": _snapshot_ref_h2h_pct(self.snapshot, self.opponent_ids),
            "deck_weights": {slug: round(float(p), 5) for slug, p in zip(self.deck_slugs, self.deck_probs)},
            "per_bot_runtime": per_bot_runtime,
            "per_bot_diagnostics": per_bot_diag,
            **mfit,
        }

        res = MultiEvalResult(data=summary_data, records=records)
        if out_dir is not None:
            odir = Path(out_dir)
            odir.mkdir(parents=True, exist_ok=True)
            res.save_json(odir / "summary.json")
            if plots:
                res.save_plots(odir)
        return res

    def compare(
        self,
        candidate: str | Bot | Any | EvalResult,
        baseline: str | Path | dict[str, Any] | EvalResult | Bot,
        *,
        min_delta_elo: float = 0.0,
        alpha: float = 0.05,
    ) -> CompareResult:
        """Compare ``candidate`` against a saved baseline result (or live baseline bot) on matched seeds."""
        if isinstance(baseline, EvalResult):
            base_data = baseline.summary()
        elif isinstance(baseline, dict):
            base_data = baseline
        elif isinstance(baseline, (str, Path)) and Path(baseline).exists():
            base_data = json.loads(Path(baseline).read_text(encoding="utf-8"))
        else:
            base_data = self.evaluate(baseline).summary()

        cand_res = candidate if isinstance(candidate, EvalResult) else self.evaluate(candidate)
        cand_data = cand_res.summary()

        stats = LF.paired_compare_outcomes(
            cand_data.get("outcomes", []),
            base_data.get("outcomes", []),
            cand_elo=cand_data.get("elo"),
            base_elo=base_data.get("elo"),
            min_delta_elo=min_delta_elo,
            alpha=alpha,
        )
        out = {
            "kind": "matched_seed_reference",
            "candidate_bot": cand_data.get("bot"),
            "baseline_bot": base_data.get("bot"),
            "candidate_elo": cand_data.get("elo"),
            "baseline_elo": base_data.get("elo"),
            "checks_passed": cand_res.checks_passed,
            **stats,
        }
        return CompareResult(data=out, candidate=cand_res)


def test(
    bot: str | Bot | Any,
    *,
    deck: Deck | str | Path | dict[str, Any] | None = None,
    snapshot: str = "auto",
    install: str | Path | None = None,
    tables: str | Path | None = None,
    offline: bool = False,
    allow_mismatch: bool = True,
    include_no_contest: bool = False,
    hang_watchdog_s: float = R.HANG_WATCHDOG_S,
    jvm_args=(),
    name: str | None = None,
    level: int | None = None,
) -> TestResult:
    """Run the 8-point ``towerbench test`` diagnostic & fair-play suite on ``bot``."""
    inst, tab = auto_detect_crforge(install, tables)
    resolved = REF.resolve_snapshot(snapshot=snapshot, tables=tab, offline=offline, allow_mismatch=allow_mismatch)
    parsed_deck = Deck.parse(deck, tables=tab, pool_decks=resolved.decks) if deck is not None else None
    return run_diagnostics(
        bot,
        deck=parsed_deck,
        snapshot_decks=resolved.decks,
        install=inst,
        tables=tab,
        game_data=REF.detect_tables_info(tab)["game_data"],
        bot_name=name,
        hang_watchdog_s=hang_watchdog_s,
        jvm_args=jvm_args,
        level=level,
    )


def compare(
    candidate: str | Path | dict[str, Any] | EvalResult,
    baseline: str | Path | dict[str, Any] | EvalResult,
    *,
    min_delta_elo: float = 0.0,
    alpha: float = 0.05,
) -> CompareResult:
    """Compare two already-computed evaluation results (``summary.json`` paths, dicts, or ``EvalResult``s)."""
    def _load(x):
        if isinstance(x, EvalResult):
            return x.summary(), x.checks_passed
        if isinstance(x, dict):
            rt = x.get("runtime", {})
            ok = int(rt.get("bot_errors", 0)) == 0 and int(rt.get("hangs", 0)) == 0 and int(rt.get("illegal_actions", 0)) == 0
            return x, ok
        d = json.loads(Path(x).read_text(encoding="utf-8"))
        rt = d.get("runtime", {})
        ok = int(rt.get("bot_errors", 0)) == 0 and int(rt.get("hangs", 0)) == 0 and int(rt.get("illegal_actions", 0)) == 0
        return d, ok

    cand_d, cand_ok = _load(candidate)
    base_d, _ = _load(baseline)
    stats = LF.paired_compare_outcomes(
        cand_d.get("outcomes", []),
        base_d.get("outcomes", []),
        cand_elo=cand_d.get("elo"),
        base_elo=base_d.get("elo"),
        min_delta_elo=min_delta_elo,
        alpha=alpha,
    )
    return CompareResult(data={
        "kind": "matched_seed_reference",
        "candidate_bot": cand_d.get("bot"),
        "baseline_bot": base_d.get("bot"),
        "candidate_elo": cand_d.get("elo"),
        "baseline_elo": base_d.get("elo"),
        "checks_passed": cand_ok,
        **stats,
    })


def head_to_head(
    candidate: str | Bot | Any,
    baseline: str | Bot | Any,
    *,
    deck: Deck | str | Path | dict[str, Any] | None = None,
    opponent_deck: Deck | str | Path | dict[str, Any] | None = None,
    games: int = 100,
    seed: int = 42,
    min_delta_elo: float = 0.0,
    alpha: float = 0.05,
    snapshot: str = "auto",
    install: str | Path | None = None,
    tables: str | Path | None = None,
    envs: int = 8,
    offline: bool = False,
    allow_mismatch: bool = True,
    include_no_contest: bool = False,
    hang_watchdog_s: float = R.HANG_WATCHDOG_S,
    jvm_args=(),
    level: int | None = None,
) -> CompareResult:
    """Run direct seat-swapped head-to-head games between ``candidate`` and ``baseline``."""
    card_level = R.CARD_LEVEL if level is None else int(level)
    inst, tab = auto_detect_crforge(install, tables)
    resolved = REF.resolve_snapshot(snapshot=snapshot, tables=tab, offline=offline, allow_mismatch=allow_mismatch)
    pool: dict[str, dict[str, Any]] = {}
    slugs: list[str] = []
    weights: list[float] = []
    for d in resolved.decks:
        dk = Deck.from_dict(d, tables=tab)
        slug = str(d.get("slug") or dk.name)
        pool[slug] = dk.to_pool_entry(slug)
        slugs.append(slug)
        weights.append(float(d.get("weight", 1.0)))
    probs = np.asarray(weights, dtype=float)
    probs = probs / np.sum(probs)

    user_deck = Deck.parse(deck, tables=tab, pool_decks=resolved.decks) if deck is not None else None
    if user_deck is not None:
        pool["__user_deck__"] = user_deck.to_pool_entry("__user_deck__")
    opp_deck = Deck.parse(opponent_deck, tables=tab, pool_decks=resolved.decks) if opponent_deck is not None else None
    if opp_deck is not None:
        pool["__opp_deck__"] = opp_deck.to_pool_entry("__opp_deck__")

    n_pairs = max(1, int(games) // 2)
    rng = np.random.default_rng(seed)
    specs: list[GameSpec] = []
    for p_idx in range(n_pairs):
        d_b = "__opp_deck__" if opp_deck is not None else str(rng.choice(slugs, p=probs))
        d_c = "__user_deck__" if user_deck is not None else str(rng.choice(slugs, p=probs))
        bseed = int.from_bytes(hashlib.sha256(f"tb-h2h:{seed}:{p_idx}:{d_c}:{d_b}".encode()).digest()[:8], "big") & 0x7FFFFFFF
        mid = f"h2h_{p_idx:04d}"
        specs.append(GameSpec(run="h2h", game=f"{mid}_s0", matchup=mid, pair=("__cand__", "__base__"),
                              seed=bseed, seats=("__cand__", "__base__"), decks=(d_c, d_b)))
        specs.append(GameSpec(run="h2h", game=f"{mid}_s1", matchup=mid, pair=("__cand__", "__base__"),
                              seed=bseed, seats=("__base__", "__cand__"), decks=(d_b, d_c)))

    roster = {
        "bots": [
            {"id": "__cand__", "bot": make(candidate)},
            {"id": "__base__", "bot": make(baseline)},
        ]
    }
    res = runner.play(
        specs, roster, pool, install=inst, tables=tab, out_path=None, envs=envs,
        jvm_args=jvm_args, log=io.StringIO(), deadline_ms=None,
        hang_watchdog_s=hang_watchdog_s, expected_data_version=None, return_records=True,
        level=card_level,
    )
    recs = res["records"]
    rt = _aggregate_runtime_stats(recs, "__cand__")
    checks_ok = rt["bot_errors"] == 0 and rt["hangs"] == 0 and rt["illegal_actions"] == 0
    stats = LF.head_to_head_stats(
        recs, "__cand__", "__base__",
        min_delta_elo=min_delta_elo, alpha=alpha, include_no_contest=include_no_contest,
    )
    cand_label = candidate if isinstance(candidate, str) else getattr(candidate, "__name__", type(candidate).__name__)
    diag = build_diagnostic_analytics(
        recs,
        "__cand__",
        bot_name=cand_label,
        bot_meta=(res.get("bots") or {}).get("__cand__"),
        card_level=card_level,
    )
    return CompareResult(data={
        "kind": "head_to_head",
        "seed": seed,
        "card_level": card_level,
        "tower_level": card_level,
        "deck": user_deck.to_crforge_json() if user_deck is not None else None,
        "opponent_deck": opp_deck.to_crforge_json() if opp_deck is not None else None,
        "checks_passed": checks_ok,
        "runtime": rt,
        "diagnostics": diag,
        **stats,
    })


def list_decks(
    *,
    snapshot: str = "auto",
    tables: str | Path | None = None,
    offline: bool = False,
) -> list[dict[str, Any]]:
    """Return the exact decks and meta weights of the resolved TowerBench snapshot."""
    resolved = REF.resolve_snapshot(snapshot=snapshot, tables=tables, offline=offline, allow_mismatch=True)
    return list(resolved.decks)


def list_opponents(
    *,
    snapshot: str = "auto",
    tables: str | Path | None = None,
    cache_dir: Path | None = None,
    weights_dir: str | Path | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Return reference opponents in the resolved TowerBench snapshot with availability & cache status."""
    resolved = REF.resolve_snapshot(
        snapshot=snapshot, tables=tables, offline=offline, allow_mismatch=True, cache_dir=cache_dir
    )
    rows: list[dict[str, Any]] = []
    for r in sorted(
        resolved.reference_opponents,
        key=lambda x: float(x.get("snapshot_elo") or 0.0),
        reverse=True,
    ):
        runnable, reason = REF.is_reference_runnable(
            r, allow_withdrawn=False, cache_dir=cache_dir, weights_dir=weights_dir
        )
        rows.append({
            "id": r["id"],
            "snapshot_elo": r.get("snapshot_elo"),
            "runtime": r.get("runtime"),
            "license": r.get("license"),
            "default": bool(r.get("default", False)),
            "status": str(r.get("status") or "active"),
            "specialist_only": bool(r.get("specialist_only", False)),
            "locked_deck": r.get("locked_deck"),
            "cached": REF.is_reference_cached(r, cache_dir=cache_dir, weights_dir=weights_dir),
            "runnable": runnable,
            "unavailable_reason": reason,
        })
    return {
        "snapshot_id": resolved.snapshot_id,
        "game_data": resolved.game_data,
        "source": resolved.source,
        "opponents": rows,
    }


def list_snapshots(*, offline: bool = False) -> dict[str, Any]:
    """Return all available active and frozen TowerBench editions."""
    return REF.list_snapshots(offline=offline)
