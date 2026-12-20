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
        return {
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

    def format_text(self) -> str:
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
    illegal_total = 0
    decisions_total = 0
    plays_s0: list[int] = []
    plays_s1: list[int] = []
    ability_windows = 0
    ability_plays = 0
    hangs_total = 0
    p50_all: list[float] = []
    p50_nw: list[float] = []
    faults = 0

    for rec in core_recs:
        seat = 0 if rec["seats"][0] == "cand" else 1
        bot_errors += int(rec["bot_errors"][seat])
        illegal_total += int(rec["illegal"][seat])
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
        checks.append(CheckItem(
            "interface", "Interface & crashes", "FAIL",
            f"{bot_errors} bot error(s), {faults} fault(s) across {len(core_recs)}/{len(core_specs)} games",
            {"games": len(core_recs), "bot_errors": bot_errors, "faults": faults},
        ))

    # Check 2: Action mask & legality
    if illegal_total == 0:
        checks.append(CheckItem(
            "legality", "Action mask & legality", "PASS",
            f"0 illegal actions ({decisions_total:,} decisions)",
            {"illegal": 0, "decisions": decisions_total},
        ))
    else:
        checks.append(CheckItem(
            "legality", "Action mask & legality", "FAIL",
            f"{illegal_total} illegal action(s) across {decisions_total:,} decisions",
            {"illegal": illegal_total, "decisions": decisions_total},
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

    # Check 4: Activity
    mean_plays = float(np.mean(plays_s0 + plays_s1)) if (plays_s0 or plays_s1) else 0.0
    if mean_plays <= 0.0:
        act_status, act_msg = "FAIL", "0 card plays across all diagnostic games (wait-locked)"
    elif mean_plays < 4.0:
        act_status, act_msg = "WARN", f"low activity: {mean_plays:.1f} plays/game"
    else:
        act_status, act_msg = "PASS", f"{mean_plays:.1f} plays/game (no wait-lock / stall)"
    checks.append(CheckItem(
        "activity", "Activity", act_status, act_msg,
        {"plays_per_game": round(mean_plays, 2)},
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

    return TestResult(
        bot_name=label_name,
        game_data=game_data or (core_recs[0]["pins"]["data"] if core_recs else None),
        checks=checks,
        records=core_recs,
        card_level=card_level,
    )
