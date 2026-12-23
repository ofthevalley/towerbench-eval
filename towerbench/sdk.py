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
        """Flat scalar dictionary ready for ``wandb.log()`` / TensorBoard."""
        out: dict[str, float] = {}
        if self.data.get("elo") is not None:
            out["eval/elo"] = float(self.data["elo"])
        if self.data.get("elo_se") is not None:
            out["eval/elo_se"] = float(self.data["elo_se"])
        if self.data.get("elo_ci95"):
            out["eval/elo_lo"] = float(self.data["elo_ci95"][0])
            out["eval/elo_hi"] = float(self.data["elo_ci95"][1])
        if self.data.get("meta_win_rate") is not None:
            out["eval/win_rate"] = float(self.data["meta_win_rate"])
        rt = self.data.get("runtime", {})
        for src_k, dst_k in (
            ("illegal_rate", "eval/illegal_rate"),
            ("latency_p50_ms", "eval/latency_p50_ms"),
            ("non_wait_p50_ms", "eval/non_wait_p50_ms"),
            ("hero_ability_rate", "eval/hero_ability_rate"),
        ):
            if rt.get(src_k) is not None:
                out[dst_k] = float(rt[src_k])
        for opp, st in (self.data.get("per_opponent") or {}).items():
            if st.get("win_rate") is not None:
                safe = opp.replace("-", "_")
                out[f"eval/vs_{safe}_wr"] = float(st["win_rate"])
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

        lines = [
            f"TowerBench Local Eval — snapshot {d['snapshot_id']}",
            f"Mode: {d['mode'].capitalize()} ({d['mode_detail']}) | Level {lvl} (cards & towers) | "
            f"Games: {games_str}",
        ]
        if d.get("frozen_notice"):
            lines.append(f"  {d['frozen_notice']}")
        if d.get("version_mismatch_warning"):
            lines.append(f"  WARNING: {d['version_mismatch_warning']}")
        for ow in d.get("opponent_warnings") or ():
            lines.append(f"  Note: {ow}")
        if d.get("custom_deck_unadjusted_matchups"):
            lines.append("  Note: custom deck outside snapshot pool (deck counter-matchups unadjusted).")
        lines.append("")

        if d.get("meta_win_rate") is not None:
            n_opps = len(per_opp) or len(d.get("opponents") or ())
            opp_s = f"{n_opps} reference opponent" + ("" if n_opps == 1 else "s")
            lines.append(f"  Meta Win Rate:    {100*d['meta_win_rate']:.1f}%   ({wl_all} across {opp_s})")
        elif total_played > 0:
            lines.append(f"  Win Rate:         {100.0*total_wins/total_played:.1f}%   ({wl_all})")

        if per_opp:
            lines.append("")
            lines.append("  Head-to-Head vs Reference Opponents:")
            for opp, st in per_opp.items():
                wr = 100.0 * st["win_rate"] if st.get("win_rate") is not None else 0.0
                wl = _fmt_wl(float(st.get("wins", 0.0)), int(st.get("games", 0)))
                lines.append(f"    vs {opp:<33s} {wl:<10s} {wr:5.1f}%")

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

        sat = [opp for opp, st in per_opp.items()
               if st.get("games", 0) >= 10 and st.get("win_rate") in (0.0, 1.0)]
        if sat and len(per_opp) > 1:
            non_sat = [o for o in per_opp if o not in sat]
            hint = f" (try --opponents {','.join(non_sat)} or a larger --budget)" if non_sat else ""
            lines.append(f"\n  Note: {len(sat)}/{len(per_opp)} opponents saturated at 0%/100%{hint}.")
        if d.get("diagnostics") and (verbose or self.has_adapter_issues):
            lines.append("")
            lines.append(self.format_diagnostic_report())
        return "\n".join(lines)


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


class Evaluator:
    """Reusable local evaluator caching reference opponents, decks, and a fixed seed schedule."""

    def __init__(
        self,
        *,
        deck: Deck | str | Path | dict[str, Any] | None = None,
        opponents: str | list[str] | dict[str, Any] = "auto",
        budget: str = "standard",
        games: int | None = None,
        seed: int = 42,
        snapshot: str = "auto",
        install: str | Path | None = None,
        tables: str | Path | None = None,
        envs: int = 8,
        save_failures: int = 5,
        weights_dir: str | Path | None = None,
        cache_dir: Path | None = None,
        offline: bool = False,
        allow_mismatch: bool = False,
        hang_watchdog_s: float = R.HANG_WATCHDOG_S,
        jvm_args=(),
    ) -> None:
        self.install, self.tables = auto_detect_crforge(install, tables)
        self.envs = max(1, int(envs))
        self.seed = int(seed)
        self.save_failures = int(save_failures)
        self.weights_dir = Path(weights_dir) if weights_dir is not None else None
        self.cache_dir = cache_dir
        self.offline = bool(offline)
        self.allow_mismatch = bool(allow_mismatch)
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

        self.resolved = REF.resolve_snapshot(
            snapshot=snapshot,
            tables=self.tables,
            offline=self.offline,
            allow_mismatch=self.allow_mismatch,
            cache_dir=self.cache_dir,
        )
        self.snapshot = self.resolved.data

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
            self.matched_pool_slug = self._deck_canon_to_slug.get(self.user_deck.canonical_key())
            self.pool["__user_deck__"] = self.user_deck.to_pool_entry("__user_deck__")

        # Resolve and cache opponent roster entries once (with graceful fallback on withdrawn/404 models)
        self.opponent_warnings: list[str] = []
        self.opponent_entries: list[dict[str, Any]] = self._init_opponents(opponents)
        self.opponent_ids: list[str] = [e["id"] for e in self.opponent_entries]
        self._schedule_specs: list[GameSpec] = self._build_schedule()

    def _init_opponents(self, opponents: str | list[str] | dict[str, Any]) -> list[dict[str, Any]]:
        if isinstance(opponents, dict):
            return [{"id": str(name), "bot": make(bot)} for name, bot in opponents.items()]

        refs = self.resolved.reference_opponents
        selected_specs: list[dict[str, Any]] = []
        is_preset = False
        onnx_only = False
        if isinstance(opponents, str):
            sel_low = opponents.strip().lower()
            if sel_low in REF.OPPONENT_PRESETS:
                is_preset = True
                onnx_only = (sel_low == "onnx")
                selected_specs, sel_warns = REF.select_reference_opponents(
                    refs,
                    sel_low,
                    cache_dir=self.cache_dir,
                    weights_dir=self.weights_dir,
                )
                self.opponent_warnings.extend(sel_warns)
            else:
                wanted = [x.strip() for x in opponents.split(",") if x.strip()]
                by_id = {r["id"]: r for r in refs}
                for w in wanted:
                    if w in by_id:
                        selected_specs.append(by_id[w])
                    elif ":" in w:
                        return [{"id": w, "bot": make(w)}]
                    else:
                        raise KeyError(f"unknown reference opponent {w!r}; available: {sorted(by_id)}")
        else:
            by_id = {r["id"]: r for r in refs}
            for item in opponents:
                if isinstance(item, str) and item in by_id:
                    selected_specs.append(by_id[item])
                elif isinstance(item, str) and ":" in item:
                    selected_specs.append({"_custom_id": item, "_custom_bot": make(item)})
                elif isinstance(item, Bot) or callable(item):
                    selected_specs.append({"_custom_id": f"opp_{len(selected_specs)}", "_custom_bot": make(item)})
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
        for p_idx in range(n_pairs):
            opp_id = self.opponent_ids[p_idx % n_opp]
            opp_deck = str(rng.choice(self.deck_slugs, p=self.deck_probs))
            if self.user_deck is not None:
                cand_deck = "__user_deck__"
            else:
                cand_deck = str(rng.choice(self.deck_slugs, p=self.deck_probs))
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
            )
            mode_detail = self.user_deck.name
        else:
            fit = LF.fit_generalist_local(records, "__cand__", self.snapshot)
            mode_detail = f"{len(self.deck_slugs)} meta decks"

        # Disable calibrated Elo when version mismatch warning is active
        if self.resolved.version_mismatch_warning:
            fit["calibrated"] = False
            fit["elo"] = None
            fit["elo_se"] = None
            fit["elo_ci95"] = None

        ref_elos = {
            r["id"]: {"elo": r.get("snapshot_elo"), "elo_se": r.get("snapshot_elo_se")}
            for r in self.resolved.reference_opponents
            if r["id"] in self.opponent_ids
        }
        compact_outcomes = LF._extract_cand_games(records, "__cand__")
        diag = build_diagnostic_analytics(
            records,
            "__cand__",
            bot_name=bot_name,
            bot_meta=(run_out.get("bots") or {}).get("__cand__"),
            card_level=R.CARD_LEVEL,
        )

        summary_data: dict[str, Any] = {
            "unofficial_elo_estimate": True,
            "bot": bot_name,
            "snapshot_id": self.resolved.snapshot_id,
            "snapshot_source": self.resolved.source,
            "game_data": self.resolved.game_data,
            "card_level": R.CARD_LEVEL,
            "tower_level": R.TOWER_LEVEL,
            "decision_ticks": R.DECISION_TICKS,
            "frozen_notice": self.resolved.frozen_notice,
            "version_mismatch_warning": self.resolved.version_mismatch_warning,
            "opponent_warnings": list(self.opponent_warnings),
            "seed": self.seed,
            "games_scheduled": len(self._schedule_specs),
            "opponents": list(self.opponent_ids),
            "reference_elos": ref_elos,
            "mode_detail": mode_detail,
            "deck": self.user_deck.to_crforge_json() if self.user_deck is not None else None,
            "runtime": runtime,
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

    n_pairs = max(1, int(games) // 2)
    rng = np.random.default_rng(seed)
    specs: list[GameSpec] = []
    for p_idx in range(n_pairs):
        d_b = str(rng.choice(slugs, p=probs))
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
    stats = LF.head_to_head_stats(recs, "__cand__", "__base__", min_delta_elo=min_delta_elo, alpha=alpha)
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
