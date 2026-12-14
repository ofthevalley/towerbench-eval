"""The cell-rating evaluation loop: plan a batch, play it, report.

An evaluation set (``pool/cells/*.json``) names the models, the archetype decks, the engine and
data version, the Baseline, the prior scales and the scheduler settings. The decks' meta shares
are your own data, passed with ``--shares``.
One step of the loop::

    python -m towerbench cells-plan   --set SET --games DIR --step K --budget N --out plan.json
    python -m towerbench cells-play   --set SET --roster roster.json --plan plan.json --task T
                                      --out DIR/bK-tT.jsonl --install <env install> --tables <tables>
    python -m towerbench cells-report --set SET --games DIR --out report.json

``cells-plan`` fits every recorded game, tests every board, and writes the next batch: a seed
pass while some cell has fewer than ``G0`` games, then adaptive batches for the boards that are
still open. It exits with status 3 when there is nothing left to play (every board settled, or
the budget spent). ``cells-report`` writes the win rates against the field, their intervals, the
Elo display and each board's proposed top ``P`` with its support.
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import cellfit as CF
from . import topp as TP


def load_set(path, shares=None) -> dict:
    """An evaluation set, with ``ids``, ``w`` (normalised meta shares), ``cfg`` and ``hyper``
    filled in from the defaults. The meta shares are not part of the repository: ``shares`` is a
    JSON file ``{deck slug: share}`` (any positive scale) from your own usage data. A deck's own
    ``share`` field is used when no file is given; with neither, every deck weighs the same."""
    S = json.loads(Path(path).read_text(encoding="utf-8"))
    S["ids"] = [m["id"] for m in S["models"]]
    if shares:
        table = json.loads(Path(shares).read_text(encoding="utf-8"))
        missing = [d["slug"] for d in S["decks"] if d["slug"] not in table]
        if missing:
            raise ValueError(f"no share for {missing}")
        S["w"] = np.array([table[d["slug"]] for d in S["decks"]], float)
    else:
        S["w"] = np.array([d.get("share", 1.0) for d in S["decks"]], float)
    if S["w"].min() <= 0:
        raise ValueError("shares must be positive")
    S["w"] /= S["w"].sum()
    S["cfg"] = {**TP.CFG, **S.get("cfg", {})}
    S["hyper"] = {**TP.HYPER, **S.get("hyper", {})}
    if S["baseline"] not in S["ids"]:
        raise ValueError(f"baseline {S['baseline']} is not in the set")
    if [d["id"] for d in S["decks"]] != list(range(1, len(S["decks"]) + 1)):
        raise ValueError("deck ids must be 1..D in order")
    return S


def load_games(S: dict, sources: list[str]) -> tuple[list[tuple], int, int]:
    """Game records ``(i, d, j, e, y)`` from ``.jsonl`` files (one game per line, as the runner
    writes them). A source is a file or a directory (searched recursively), optionally followed by
    ``@MAP.json``: a ``{deck reference in the records: deck id in the set}`` table for records
    that number the same decks differently. Games between other models or decks are skipped;
    faulted or truncated games are counted and left out. Returns the records, the number left out
    for a fault, and the number of lines read."""
    mi = {m: k for k, m in enumerate(S["ids"])}
    recs, faults, total = [], 0, 0
    for src in sources:
        path, _, mp = src.partition("@")
        dm = {d["id"]: k for k, d in enumerate(S["decks"])}
        if mp:
            raw = json.loads(Path(mp).read_text(encoding="utf-8"))
            dm = {(int(k) if str(k).lstrip("-").isdigit() else k): dm[int(v)] for k, v in raw.items()}
        p = Path(path)
        files = sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
        for f in files:
            for ln in f.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                g = json.loads(ln)
                total += 1
                a, b = g["seats"]
                d0, d1 = g["decks"]
                if a not in mi or b not in mi or d0 not in dm or d1 not in dm:
                    continue
                if g.get("fault") or g.get("truncated"):
                    faults += 1
                    continue
                recs.append((mi[a], dm[d0], mi[b], dm[d1], float(g["score_seat0"])))
    return recs, faults, total


def counts(S: dict, recs) -> tuple[np.ndarray, np.ndarray]:
    """Games and wins (a draw is half) per cell."""
    N, D = len(S["ids"]), len(S["decks"])
    n, w = np.zeros((N, D)), np.zeros((N, D))
    for i, d, j, e, y in recs:
        n[i, d] += 1
        n[j, e] += 1
        w[i, d] += y
        w[j, e] += 1 - y
    return n, w


def board_name(S: dict, k) -> str:
    return {"overall": "Overall", "best": "Best Deck"}.get(k) or S["decks"][k]["name"]


def plan_step(S: dict, recs, step: int, budget: int) -> tuple[dict, list[tuple]]:
    """One step: fit, test, and plan up to ``budget`` games. Returns the status and the planned
    pairs ``(i, d, j, e)``, each two games. ``status["kind"]`` is ``seed``, ``adaptive``, ``done``
    (every board settled) or ``budget`` (nothing left to spend)."""
    N, D, w, cfg = len(S["ids"]), len(S["decks"]), S["w"], S["cfg"]
    rng = np.random.default_rng([int(S.get("salt", 0)), step])
    cnt, _ = counts(S, recs)
    status = {"step": step, "games": len(recs), "min_cell": int(cnt.min()), "cfg": cfg}
    post = tests = None
    if recs:
        post = TP.posterior(N, D, w, list(zip(*recs)), cfg["S"], rng, S["hyper"])
        tests = TP.test_all(post, w, cfg)
        O, Os = post["W0"] @ w, post["W"] @ w
        status["overall"] = [{"model": S["ids"][k], "pct": round(100 * O[k], 2),
                              "lo": round(100 * np.percentile(Os[:, k], 2.5), 2),
                              "hi": round(100 * np.percentile(Os[:, k], 97.5), 2)} for k in np.argsort(-O)]
        status["boards"] = {board_name(S, k): {"top": [S["ids"][x] for x in t["entries"]], "pi": round(t["pi"], 4)}
                            for k, t in tests.items()}
    seeded = cnt.min() >= cfg["G0"]
    open_b = [k for k, t in (tests or {}).items() if t["pi"] < 1 - cfg["delta"]]
    plan: list[tuple] = []
    if not seeded:
        kind = "seed"
        plan = TP.seed_plan(N, D, w, cnt, rng, cfg, strength=(post["W0"] @ w) if post else None)[:max(0, budget // 2)]
    elif not open_b:
        kind = "done"
    elif budget < 2:
        kind = "budget"
    else:
        kind = "adaptive"
        plan, why = TP.adaptive_plan(N, D, w, post, tests, min(cfg["batch"], budget) // 2, rng, cfg)
        status["why"] = why
    if not seeded and not plan:
        kind = "budget"
    status.update(kind=kind, open=[board_name(S, k) for k in open_b], planned_games=2 * len(plan))
    return status, plan


def tasks(S: dict, plan, step: int, per_task: int = 6, seed: int = 0) -> list[dict]:
    """Group planned pairs into tasks, a few pairings of one model pair each, so a task loads two
    models once. A task is ``{"tag", "seed", "pairs": [[a, deck_a, b, deck_b, n], ...]}`` with
    model ids and deck ids; ``n`` seeds of the pairing are played, each twice with seats swapped."""
    rng = np.random.default_rng([int(S.get("salt", 0)), step, 1 + seed])
    G: dict = collections.defaultdict(collections.Counter)
    for i, d, j, h in plan:
        G[(i, j)][(d, h)] += 1
    groups = []
    for (i, j), cnt in G.items():
        cur, n = [], 0
        for (d, h), c in cnt.items():
            while c > 0:
                take = min(c, per_task - n)
                cur.append([S["ids"][i], S["decks"][d]["id"], S["ids"][j], S["decks"][h]["id"], take])
                n += take
                c -= take
                if n >= per_task:
                    groups.append(cur)
                    cur, n = [], 0
        if cur:
            groups.append(cur)
    rng.shuffle(groups)
    return [{"tag": f"b{step}t{k}_", "seed": int(rng.integers(1, 2 ** 31)), "pairs": g} for k, g in enumerate(groups)]


def game_specs(pairs, run: str, tag: str, seed: int) -> list:
    """The games of one task: for each pairing ``[a, deck_a, b, deck_b, n]``, ``n`` seeds, each
    played twice with the bots swapping seats together with their decks."""
    from .schedule import GameSpec

    rng = np.random.default_rng(seed)
    games = []
    for x, d0, y, d1, n in pairs:
        d0, d1 = int(d0), int(d1)
        for k in range(int(n)):
            s = int(rng.integers(1, 2 ** 31))
            for sw in (0, 1):
                seats = (x, y) if sw == 0 else (y, x)
                decks = (d0, d1) if sw == 0 else (d1, d0)
                m = f"{x}@{d0}~{y}@{d1}#{tag}{k}"
                games.append(GameSpec(run=run, game=f"{m}/g{sw}", matchup=m, pair=(x, y), seed=s,
                                      seats=seats, decks=decks))
    return games


def report(S: dict, recs, faults: int = 0, draws: int = 4000, seed: int = 77, eps=(0.05, 0.10)) -> dict:
    """The results of a fit: per model the Overall win rate against the field with a 95% interval
    and its Elo display; per cell the win rate with that deck, its interval, games and wins; per
    board the proposed top ``P`` and the share of posterior draws in which it holds at each
    tolerance in ``eps``. ``cells`` and ``ratings`` are the same numbers on the Elo display."""
    N, D, w, cfg = len(S["ids"]), len(S["decks"]), S["w"], S["cfg"]
    rng = np.random.default_rng(seed)
    cnt, win = counts(S, recs)
    post = TP.posterior(N, D, w, list(zip(*recs)), draws, rng, S["hyper"])
    B = TP.boards(post, w)
    W0 = post["W0"]
    O, Os = W0 @ w, post["W"] @ w
    base = S["ids"].index(S["baseline"])
    rating = float(S.get("baseline_rating", 1200))

    def elo(x):
        return CF.elo(np.clip(x, 0.001, 0.999), float(O[base]), rating)

    Wr = (100 * W0).round(2) / 100            # ratings are taken from the win rates as reported
    keys = ["overall", "best"] + sorted(range(D), key=lambda k: -w[k])
    order = [int(k) for k in np.argsort(-O)]
    boards = []
    for k in keys:
        Sm, m0 = B[k]
        t = {f"{e:g}": TP.joint(Sm, m0, cfg["P"], e) for e in eps}
        first = next(iter(t.values()))
        boards.append({"board": board_name(S, k), "top": [S["ids"][x] for x in first["entries"]],
                       "support": {e: round(x["pi"], 4) for e, x in t.items()}})
    return {
        "set": S.get("name"), "time": time.strftime("%Y-%m-%d %H:%M"), "games": len(recs), "faults": faults,
        "baseline": S["baseline"], "baseline_rating": rating,
        "models": S["ids"], "names": [m.get("name", m["id"]) for m in S["models"]],
        "decks": [d["slug"] for d in S["decks"]], "deck_names": [d["name"] for d in S["decks"]],
        "share": np.round(w, 6).tolist(),
        "overall": [{"model": S["ids"][k], "pct": round(100 * float(O[k]), 3),
                     "lo": round(100 * float(np.percentile(Os[:, k], 2.5)), 3),
                     "hi": round(100 * float(np.percentile(Os[:, k], 97.5)), 3),
                     "rating": int(round(float(elo(O[k])))), "games": int(cnt[k].sum()),
                     "wins": float(win[k].sum())} for k in order],
        "W": (100 * W0).round(2).tolist(),
        "W_lo": (100 * np.percentile(post["W"], 2.5, 0)).round(2).tolist(),
        "W_hi": (100 * np.percentile(post["W"], 97.5, 0)).round(2).tolist(),
        "n": cnt.astype(int).tolist(), "wins": win.tolist(),
        "ratings": np.round(elo(Wr)).astype(int).tolist(),
        "cells": [{"model": S["ids"][i], "deck": S["decks"][d]["slug"], "rating": int(round(float(elo(Wr[i, d])))),
                   "games": int(cnt[i, d]), "wins": float(win[i, d])} for i in order for d in range(D)],
        "boards": boards,
    }


# ----------------------------------------------------------------------------------------- commands

def cmd_plan(a):
    S = load_set(a.set, a.shares)
    recs, faults, total = load_games(S, a.games or [])
    status, plan = plan_step(S, recs, a.step, a.budget)
    ts = tasks(S, plan, a.step, a.per_task) if plan else []
    status.update(faults=faults, records_read=total, tasks=len(ts), time=time.strftime("%Y-%m-%d %H:%M"))
    if ts:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"set": S.get("name"), "step": a.step, "tasks": ts}, indent=1) + "\n",
                               encoding="utf-8", newline="\n")
    if a.status:
        Path(a.status).write_text(json.dumps(status, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"step {a.step}: {status['kind']}; {len(recs)} games in the fit ({faults} faulted left out); "
          f"smallest cell {status['min_cell']}; open boards {len(status['open'])}: {status['open']}; "
          f"planned {status['planned_games']} games in {len(ts)} tasks")
    sys.exit(0 if ts else 3)


def cmd_play(a):
    S = load_set(a.set, a.shares)
    from . import rules as R

    R.GAME_DATA = S["game_data"]                      # the set pins its own engine and data version
    R.ENGINE_TAG, R.ENGINE_COMMIT = S["engine"]["tag"], S["engine"]["commit"]
    from .runner import play
    from .schedule import Decks

    roster = json.loads(Path(a.roster).read_text(encoding="utf-8"))
    for sp in roster.get("sys_path", []):
        if sp not in sys.path:
            sys.path.append(sp)
    if a.plan:
        t = json.loads(Path(a.plan).read_text(encoding="utf-8"))["tasks"][a.task]
        pairs, tag, seed = t["pairs"], t["tag"], t["seed"]
    else:
        pairs, tag, seed = json.loads(a.pairs), a.tag, a.seed
    games = game_specs(pairs, a.run, tag, seed)
    deadline = None if a.no_deadline else (a.deadline_ms if a.deadline_ms else R.CPU_DECISION_DEADLINE_MS)
    res = play(games, roster, Decks(S["decks"]), a.install, a.tables, a.out, envs=a.envs,
               jvm_args=a.jvm_arg or [], deadline_ms=deadline)
    print(json.dumps({k: v for k, v in res.items() if k != "bots"}))


def cmd_report(a):
    S = load_set(a.set, a.shares)
    recs, faults, _ = load_games(S, a.games)
    rep = report(S, recs, faults, a.draws, a.seed, tuple(a.eps))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    names = dict(zip(rep["models"], rep["names"]))
    for o in rep["overall"]:
        print(f"{names[o['model']]:24s} {o['pct']:5.1f}%  [{o['lo']:.1f}, {o['hi']:.1f}]  {o['rating']}")
    for b in rep["boards"]:
        sup = "  ".join(f"{e}: {100 * p:.0f}%" for e, p in b["support"].items())
        print(f"{b['board']:18s} {', '.join(names[m] for m in b['top']):58s} {sup}")


def add_commands(sub) -> None:
    here = Path(__file__).resolve().parent.parent
    set_default = str(here / "pool" / "cells" / "season90.json")

    c = sub.add_parser("cells-plan", help="fit, test every board, write the next batch")
    c.add_argument("--set", default=set_default)
    c.add_argument("--shares", help="your meta shares, JSON {deck slug: share}; default: equal weights")
    c.add_argument("--games", action="append", help="game records: a .jsonl file or a directory; repeatable; "
                                                    "PATH@MAPFILE renumbers the records' decks")
    c.add_argument("--step", type=int, required=True)
    c.add_argument("--budget", type=int, required=True, help="the most games this step may plan")
    c.add_argument("--per-task", type=int, default=6, help="deck pairings of one model pair per task")
    c.add_argument("--out", required=True, help="the plan: tasks of pairings")
    c.add_argument("--status", help="also write the fit's status here")
    c.set_defaults(fn=cmd_plan)

    c = sub.add_parser("cells-play", help="play one task of a plan")
    c.add_argument("--set", default=set_default)
    c.add_argument("--shares", help="your meta shares, JSON {deck slug: share}; default: equal weights")
    c.add_argument("--roster", required=True)
    c.add_argument("--plan")
    c.add_argument("--task", type=int, default=0)
    c.add_argument("--pairs", help='without --plan: JSON list of [a, deck_a, b, deck_b, n]')
    c.add_argument("--tag", default="")
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--run", default="cells")
    c.add_argument("--out", required=True)
    c.add_argument("--install", required=True)
    c.add_argument("--tables", required=True)
    c.add_argument("--envs", type=int, default=2)
    c.add_argument("--jvm-arg", action="append")
    c.add_argument("--deadline-ms", type=float, help="default: rules.CPU_DECISION_DEADLINE_MS")
    c.add_argument("--no-deadline", action="store_true", help="time the decisions, forfeit none")
    c.set_defaults(fn=cmd_play)

    c = sub.add_parser("cells-report", help="win rates against the field, Elo display, board support")
    c.add_argument("--set", default=set_default)
    c.add_argument("--shares", help="your meta shares, JSON {deck slug: share}; default: equal weights")
    c.add_argument("--games", action="append", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--draws", type=int, default=4000)
    c.add_argument("--seed", type=int, default=77)
    c.add_argument("--eps", type=float, nargs="+", default=[0.05, 0.10])
    c.set_defaults(fn=cmd_report)
