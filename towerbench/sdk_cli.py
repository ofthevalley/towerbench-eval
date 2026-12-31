"""Author-facing CLI for ``towerbench-eval`` (``test``, ``eval``, ``compare``, ``decks``, ``snapshots``)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import references as REF
from . import sdk


def _render_selector_table(info: dict, selected: set[str], out) -> None:
    opps = info.get("opponents") or []
    out.write(
        f"\nTowerBench Opponent Selector — snapshot {info['snapshot_id']} "
        f"(source: {info['source']})\n"
    )
    out.write(
        f"  {'#':>2s}  {'Sel':<3s}  {'ID':<34s} {'Elo':>5s}  {'Runtime':<11s}  {'Status':<10s}  {'Cached'}\n"
    )
    for idx, r in enumerate(opps, 1):
        rid = str(r["id"])
        runnable = bool(r.get("runnable", True))
        mark = "[x]" if rid in selected else ("[ ]" if runnable else "[-]")
        elo_s = f"{float(r['snapshot_elo']):.0f}" if r.get("snapshot_elo") is not None else "—"
        status_s = str(r.get("status") or "active") + ("*" if r.get("default") else "")
        cac_s = "yes" if r.get("cached") else "no"
        note = ""
        if not runnable and r.get("status") != "withdrawn" and r.get("unavailable_reason"):
            note = f"  ({r['unavailable_reason']})"
        out.write(
            f"  {idx:>2d}  {mark:<3s}  {rid:<34s} {elo_s:>5s}  "
            f"{str(r.get('runtime') or ''):<11s}  {status_s:<10s}  {cac_s}{note}\n"
        )
    ordered_sel = [str(r["id"]) for r in opps if str(r["id"]) in selected]
    sel_txt = ", ".join(ordered_sel) if ordered_sel else "(none)"
    out.write(f"\n  Selected ({len(ordered_sel)}): {sel_txt}   (* = snapshot default anchor)\n")
    out.flush()


def _preset_pick_from_info(runnable: list[dict], preset: str) -> list[dict]:
    ordered = sorted(runnable, key=lambda r: float(r.get("snapshot_elo") or 1200.0), reverse=True)
    if preset in ("auto", "default"):
        return REF._pick_balanced_bracket(ordered, k=3)
    if preset == "top":
        return ordered[:3]
    if preset == "mid":
        if len(ordered) <= 3:
            return ordered
        mid = len(ordered) // 2
        start = max(0, min(len(ordered) - 3, mid - 1))
        return ordered[start : start + 3]
    if preset == "entry":
        return ordered[-3:]
    if preset == "onnx":
        return [r for r in ordered if str(r.get("runtime") or "").lower() == "onnxruntime"]
    if preset == "all":
        return ordered
    return []


def select_opponents_interactive(info: dict, *, stdin=None, stdout=None) -> list[str] | None:
    """Interactive terminal selector over the live snapshot's reference opponents.

    Returns the selected opponent IDs in Elo order, or ``None`` if cancelled.
    """
    inp = stdin if stdin is not None else sys.stdin
    out = stdout if stdout is not None else sys.stdout
    opps = list(info.get("opponents") or [])
    runnable = [r for r in opps if r.get("runnable", True)]
    runnable_ids = {str(r["id"]) for r in runnable}

    # Pre-select the snapshot's live auto bracket
    selected: set[str] = {str(r["id"]) for r in _preset_pick_from_info(runnable, "auto")}

    while True:
        _render_selector_table(info, selected, out)
        out.write(
            "  Toggle #s (e.g. '1 2', '1-3'), preset (auto/top/onnx/all/none), "
            "Enter to confirm, 'q' to cancel: "
        )
        out.flush()
        raw = inp.readline()
        if raw == "":
            break
        cmd = raw.strip()
        if not cmd:
            break
        low = cmd.lower()
        if low in ("q", "quit", "cancel"):
            return None
        if low in ("none", "clear"):
            selected.clear()
            continue
        preset_map = {"a": "auto", "t": "top", "o": "onnx"}
        preset = preset_map.get(low, low)
        if preset in REF.OPPONENT_PRESETS:
            selected = {str(r["id"]) for r in _preset_pick_from_info(runnable, preset)}
            continue

        tokens = cmd.replace(",", " ").split()
        bad = []
        for tok in tokens:
            if "-" in tok and all(p.isdigit() for p in tok.split("-", 1)):
                lo, hi = (int(p) for p in tok.split("-", 1))
                idxs = list(range(min(lo, hi), max(lo, hi) + 1))
            elif tok.isdigit():
                idxs = [int(tok)]
            else:
                bad.append(tok)
                continue
            for num in idxs:
                if not (1 <= num <= len(opps)):
                    bad.append(str(num))
                    continue
                row = opps[num - 1]
                rid = str(row["id"])
                if rid not in runnable_ids:
                    out.write(f"  ! Cannot select {rid}: unavailable ({row.get('unavailable_reason') or row.get('status')})\n")
                    continue
                if rid in selected:
                    selected.remove(rid)
                else:
                    selected.add(rid)
        if bad:
            out.write(f"  ! Unrecognized input: {', '.join(bad)}\n")

    return [str(r["id"]) for r in opps if str(r["id"]) in selected]


def _emit_json(data: dict | list, dest: str | None) -> None:
    if not dest:
        return
    txt = json.dumps(data, indent=2)
    if dest == "-":
        sys.stdout.write(txt + "\n")
    else:
        p = Path(dest)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")


def cmd_test(a) -> int:
    res = sdk.test(
        a.bot,
        deck=a.deck,
        snapshot=a.snapshot,
        install=a.install,
        tables=a.tables,
        offline=a.offline,
        jvm_args=a.jvm_arg or [],
        name=a.bot,
        level=a.level,
    )
    if a.json == "-":
        _emit_json(res.to_dict(), "-")
    else:
        if not a.quiet:
            print(res.format_text(verbose=bool(a.diagnostics)))
        if a.json:
            _emit_json(res.to_dict(), a.json)
    ok = res.passed_strict() if a.strict else res.passed
    return 0 if ok else 1


def cmd_eval(a) -> int:
    if not a.bot and not a.bots:
        print("error: one of --bot or --bots is required", file=sys.stderr)
        return 2
    opps = a.opponent if a.opponent else a.opponents
    if not a.opponent and (getattr(a, "interactive", False) or str(opps).strip().lower() == "select"):
        info = sdk.list_opponents(
            snapshot=a.snapshot,
            tables=a.tables,
            weights_dir=a.weights_dir,
            offline=a.offline,
        )
        picked = select_opponents_interactive(info)
        if picked is None:
            print("Cancelled.", file=sys.stderr)
            return 130
        if not picked and not a.bots:
            print("error: at least one opponent must be selected for --bot evaluation", file=sys.stderr)
            return 2
        opps = ",".join(picked) if picked else "none"
    log_stream = sys.stderr if (not a.quiet and a.json != "-") else None
    ev = sdk.Evaluator(
        deck=a.deck,
        opponent_deck=a.opponent_deck,
        opponents=opps,
        deck_pool=a.deck_pool,
        budget=a.budget,
        games=a.games,
        seed=a.seed,
        snapshot=a.snapshot,
        level=a.level,
        install=a.install,
        tables=a.tables,
        envs=a.envs,
        save_failures=a.save_failures,
        weights_dir=a.weights_dir,
        offline=a.offline,
        allow_mismatch=a.allow_mismatch,
        include_no_contest=a.include_no_contest,
        jvm_args=a.jvm_arg or [],
    )
    if a.bots:
        bot_list = [x.strip() for x in a.bots.split(",") if x.strip()]
        res = ev.evaluate_many(
            bot_list,
            round_robin=not a.no_round_robin,
            games_per_pair=a.games_per_pair,
            out_dir=a.out,
            plots=a.plots,
            resume=a.resume,
            log=log_stream,
        )
        if a.json == "-":
            _emit_json(res.summary(), "-")
        else:
            if not a.quiet:
                print(res.format_text())
                if a.out:
                    extras = []
                    if a.plots:
                        extras.append(f"{a.out}/report.html")
                        pdfs = [p for p in res.plots if p.suffix == ".pdf" and p.exists()]
                        for pf in pdfs:
                            extras.append(f"{a.out}/{pf.name}")
                    tail = (", " + ", ".join(extras)) if extras else ""
                    print(f"\nSaved {a.out}/summary.json{tail}")
            if a.json:
                _emit_json(res.summary(), a.json)
        return 0

    bot_display = a.name or a.bot
    res = ev.evaluate(a.bot, name=bot_display, out_dir=a.out, plots=a.plots, resume=a.resume, log=log_stream)
    if a.json == "-":
        _emit_json(res.summary(), "-")
    else:
        if not a.quiet:
            print(res.format_text(verbose=bool(a.diagnostics)))
            if a.out:
                extras = []
                if (Path(a.out) / "diagnostics.txt").exists():
                    extras.append(f"{a.out}/diagnostics.txt")
                if a.plots:
                    extras.append(f"{a.out}/report.html")
                    pdfs = [p for p in res.plots if p.suffix == ".pdf" and p.exists()]
                    for pf in pdfs:
                        extras.append(f"{a.out}/{pf.name}")
                if res.failure_replays:
                    n_rep = len(res.failure_replays)
                    noun = "replay" if n_rep == 1 else "replays"
                    extras.append(f"{n_rep} JSONL {noun} in {a.out}/replays/")
                tail = (", " + ", ".join(extras)) if extras else ""
                print(f"\nSaved {a.out}/summary.json{tail}")
        if a.json:
            _emit_json(res.summary(), a.json)
    return 0


def cmd_compare(a) -> int:
    res = sdk.compare(
        a.candidate,
        a.baseline,
        min_delta_elo=a.min_delta_elo,
        alpha=a.alpha,
    )
    if a.json == "-":
        _emit_json(res.to_dict(), "-")
    else:
        if not a.quiet:
            print(res.format_text())
        if a.json:
            _emit_json(res.to_dict(), a.json)
    return 0 if (res.improved and res.checks_passed) else 1


def cmd_decks(a) -> int:
    decks = sdk.list_decks(snapshot=a.snapshot, tables=a.tables, offline=a.offline)
    if a.json == "-":
        _emit_json(decks, "-")
        return 0
    if a.json:
        _emit_json(decks, a.json)
    if not a.quiet:
        print(f"{'Slug':<20s} {'Weight':>7s}  {'Tower':<16s}  Cards (Evo/Hero tagged)")
        print("-" * 96)
        for d in decks:
            w = 100.0 * float(d.get("weight", 0.0))
            cards = d.get("cards", [])
            slots = d.get("slots", d.get("forms", ["normal"] * len(cards)))
            tagged = [
                f"{c} ({s.upper()})" if s in ("evo", "hero") else str(c)
                for c, s in zip(cards, slots)
            ]
            print(f"{str(d.get('slug', '')):<20s} {w:6.2f}%  {str(d.get('tower', '')):<16s}  {', '.join(tagged)}")
    return 0


def cmd_opponents(a) -> int:
    info = sdk.list_opponents(
        snapshot=a.snapshot,
        tables=a.tables,
        weights_dir=a.weights_dir,
        offline=a.offline,
    )
    if getattr(a, "select", False):
        picked = select_opponents_interactive(info)
        if picked is None:
            return 130
        if a.json == "-":
            _emit_json({"snapshot_id": info["snapshot_id"], "selected": picked}, "-")
            return 0
        if a.json:
            _emit_json({"snapshot_id": info["snapshot_id"], "selected": picked}, a.json)
        if not a.quiet:
            flag = ",".join(picked) if picked else "none"
            print(f"\nSelected opponents: {flag}")
            print(f"Run: towerbench eval --bot <module:make> --opponents {flag}")
        return 0
    if a.json == "-":
        _emit_json(info, "-")
        return 0
    if a.json:
        _emit_json(info, a.json)
    if not a.quiet:
        print(f"TowerBench Reference Opponents — snapshot {info['snapshot_id']} (source: {info['source']})")
        print(f"  {'ID':<34s} {'Elo':>5s}  {'Runtime':<11s}  {'Status':<9s}  {'Default':<7s}  {'Cached'}")
        for r in info["opponents"]:
            elo_s = f"{float(r['snapshot_elo']):.0f}" if r.get("snapshot_elo") is not None else "—"
            def_s = "yes" if r.get("default") else "no"
            cac_s = "yes" if r.get("cached") else "no"
            note = f"  ({r['unavailable_reason']})" if (not r["runnable"] and r["status"] != "withdrawn") else ""
            print(f"  {r['id']:<34s} {elo_s:>5s}  {str(r.get('runtime') or ''):<11s}  {r['status']:<9s}  {def_s:<7s}  {cac_s}{note}")
    return 0


def cmd_snapshots(a) -> int:
    info = sdk.list_snapshots(offline=a.offline)
    if a.json == "-":
        _emit_json(info, "-")
        return 0
    if a.json:
        _emit_json(info, a.json)
    if not a.quiet:
        print(f"TowerBench Snapshots (source: {info.get('source')}, active: {info.get('active_game_data')})")
        for ver, ed in sorted((info.get("editions") or {}).items(), reverse=True):
            status = ed.get("status", "unknown")
            sid = ed.get("latest_snapshot_id", "")
            cutoff = f" cutoff={ed['cutoff_at']}" if ed.get("cutoff_at") else ""
            print(f"  {ver:<16s} [{status:<6s}] latest={sid}{cutoff}")
    return 0


def add_sdk_subcommands(sub) -> None:
    """Attach the 5 author SDK subcommands to an argparse subparsers object."""
    p_test = sub.add_parser("test", help="run 8-point diagnostic & fair-play checks on a bot")
    p_test.add_argument("--bot", required=True, help="bot factory in module:function syntax")
    p_test.add_argument("--deck", default=None, help="optional specialist deck (crforge JSON, Supercell URL, or API JSON)")
    p_test.add_argument("--level", type=int, default=None, help="card and tower level override (default: 11, Tournament Standard)")
    p_test.add_argument("--strict", action="store_true", help="treat warnings as exit code 1")
    p_test.add_argument("-v", "--diagnostics", action="store_true",
                        help="always print the copy-paste diagnostic analytics report (printed automatically on warnings/failures)")
    p_test.add_argument("--snapshot", default="auto")
    p_test.add_argument("--offline", action="store_true")
    p_test.add_argument("--install", default=None)
    p_test.add_argument("--tables", default=None)
    p_test.add_argument("--jvm-arg", action="append")
    p_test.add_argument("--json", default=None, help="write JSON report to PATH or '-' for stdout")
    p_test.add_argument("--quiet", action="store_true")
    p_test.set_defaults(fn=cmd_test)

    p_eval = sub.add_parser("eval", help="evaluate one or more bots as Specialist or Generalist against reference opponents")
    p_eval.add_argument("--bot", default=None, help="single bot factory in module:function syntax")
    p_eval.add_argument("--name", default=None, help="display name for --bot in reports and PDF filename")
    p_eval.add_argument("--bots", default=None,
                        help="comma-separated local bots for multi-bot eval (module:fn or alias=module:fn)")
    p_eval.add_argument("--no-round-robin", action="store_true",
                        help="in --bots mode, play local bots only against --opponents (skip local-vs-local games)")
    p_eval.add_argument("--games-per-pair", type=int, default=None,
                        help="in --bots mode, exact paired games per matchup (must be even)")
    p_eval.add_argument("--deck", default=None, help="specialist deck (crforge JSON, Supercell URL, or API JSON)")
    p_eval.add_argument("--opponent-deck", default=None,
                        help="fixed deck for the opponent (crforge JSON, Supercell URL, API JSON, or pool slug) while keeping your bot generalist (or paired with --deck)")
    p_eval.add_argument("--level", type=int, default=None,
                        help="card and tower level (default: 11 Tournament Standard; e.g. 16 for Path of Legends; Level-11 refs auto-adapt)")
    p_eval.add_argument("--budget", choices=list(sdk.BUDGET_GAMES), default="standard",
                        help="preset game count: fast (60), standard (180), thorough (600)")
    p_eval.add_argument("--deck-pool", choices=list(sdk.DECK_POOL_CHOICES), default="auto",
                        help="generalist candidate deck pool: auto (budget-scaled: 10 at fast, 15 at standard, full at thorough), full (all meta decks), top10, or top15")
    p_eval.add_argument("--games", type=int, default=None, help="exact game count override (takes precedence over --budget)")
    p_eval.add_argument("--opponents", default="auto",
                        help="auto | top | mid | entry | onnx | all | none | select | comma-separated refs and/or alias=module:fn")
    p_eval.add_argument("-i", "--interactive", action="store_true",
                        help="interactively pick reference opponents from the live snapshot roster before evaluating")
    p_eval.add_argument("--opponent", default=None, help="custom local opponent factory (module:function) for head-to-head")
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--snapshot", default="auto", help="auto | <game_data> | <snapshot_id> | path/to/snapshot.json")
    p_eval.add_argument("--offline", action="store_true")
    p_eval.add_argument("--weights-dir", default=None, help="local directory containing pre-downloaded reference weights")
    p_eval.add_argument("--allow-mismatch", action="store_true", help="allow running uncalibrated if crforge version differs")
    p_eval.add_argument("--include-no-contest", action="store_true",
                        help="override default exclusion and score mutual-stall no-contest games (no card by either side before 180 s)")
    p_eval.add_argument("--install", default=None)
    p_eval.add_argument("--tables", default=None)
    p_eval.add_argument("--envs", type=int, default=8)
    p_eval.add_argument("--out", default=None, help="output directory for summary.json, plots, and failure replays")
    p_eval.add_argument("--resume", action="store_true", help="resume an interrupted run in --out by skipping completed games")
    p_eval.add_argument("--plots", action="store_true", help="write HTML dashboard, self-identifying PDF, and PNG charts into --out")
    p_eval.add_argument("--save-failures", type=int, default=5, help="number of worst-loss/fault JSONL replays to save")
    p_eval.add_argument("-v", "--diagnostics", action="store_true",
                        help="always print the copy-paste diagnostic analytics report (printed automatically when adapter issues are detected)")
    p_eval.add_argument("--jvm-arg", action="append")
    p_eval.add_argument("--json", default=None, help="write JSON summary to PATH or '-' for stdout")
    p_eval.add_argument("--quiet", action="store_true")
    p_eval.set_defaults(fn=cmd_eval)

    p_cmp = sub.add_parser("compare", help="paired comparison between candidate and baseline summary JSONs")
    p_cmp.add_argument("--candidate", required=True, help="candidate summary.json path")
    p_cmp.add_argument("--baseline", required=True, help="baseline summary.json path")
    p_cmp.add_argument("--min-delta-elo", type=float, default=0.0)
    p_cmp.add_argument("--alpha", type=float, default=0.05)
    p_cmp.add_argument("--json", default=None)
    p_cmp.add_argument("--quiet", action="store_true")
    p_cmp.set_defaults(fn=cmd_compare)

    p_decks = sub.add_parser("decks", help="list the exact cards, Evo/Hero slots, towers, and weights of the meta pool")
    p_decks.add_argument("--snapshot", default="auto")
    p_decks.add_argument("--tables", default=None)
    p_decks.add_argument("--offline", action="store_true")
    p_decks.add_argument("--json", default=None)
    p_decks.add_argument("--quiet", action="store_true")
    p_decks.set_defaults(fn=cmd_decks)

    p_opps = sub.add_parser("opponents", help="list or interactively select reference opponents in the active snapshot")
    p_opps.add_argument("--select", "-i", action="store_true",
                        help="interactively toggle opponents and print a ready-to-use --opponents flag")
    p_opps.add_argument("--snapshot", default="auto")
    p_opps.add_argument("--tables", default=None)
    p_opps.add_argument("--weights-dir", default=None)
    p_opps.add_argument("--offline", action="store_true")
    p_opps.add_argument("--json", default=None)
    p_opps.add_argument("--quiet", action="store_true")
    p_opps.set_defaults(fn=cmd_opponents)

    p_snaps = sub.add_parser("snapshots", help="list available active and frozen TowerBench editions")
    p_snaps.add_argument("--offline", action="store_true")
    p_snaps.add_argument("--json", default=None)
    p_snaps.add_argument("--quiet", action="store_true")
    p_snaps.set_defaults(fn=cmd_snapshots)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="towerbench", description="TowerBench local evaluation SDK & CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_sdk_subcommands(sub)
    a = ap.parse_args(argv)
    rc = a.fn(a)
    return int(rc) if isinstance(rc, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
