"""Command line: ``python -m towerbench <command> ...``.

    commit    draw the salt, pick a future drand round, write the run manifest (salt hash)
    schedule  fetch the drand round, derive every game, write schedule.jsonl
    play      play one shard of the schedule
    merge     collect the shards into games.jsonl
    allocate  placement: split a new bot's (or entry's) remaining matchups by information
    rate      fit the ratings over one or more runs
    rate-specialists  rate specialist entries against frozen generalist ratings
    reveal    publish the salt and check it against the commitment and the schedule
    verify    re-derive a revealed run's schedule and check it against its games
    replay    replay games without the bots and check them bit for bit
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

from . import rules as R
from . import schedule as SC
from . import seeds as S


def _sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


POOL_DIR = Path(__file__).resolve().parent.parent / "pool"


def _run_pool(m: dict, given=None) -> str:
    """The pool file a run committed. ``--pool`` when given (checked against the manifest by
    verify); otherwise the file in ``pool/`` whose sha256 the manifest recorded. The manifest pins
    the file by hash, so every run finds its own pool: runs 1-51 committed what is now
    ``pool/decks-v1.json`` (it was ``pool/decks.json`` until 10 Dec 2026), later runs the
    ``pool/decks.json`` of their day."""
    if given:
        return given
    want = m["pool"]["sha256"]
    for p in [POOL_DIR / Path(m["pool"]["file"]).name, *sorted(POOL_DIR.glob("decks*.json"))]:
        if p.exists() and _sha256_file(p) == want:
            return str(p)
    sys.exit(f"no pool file in {POOL_DIR} has the run's committed sha256 {want[:16]}")


def _read_jsonl(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def _write_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _roster(path) -> dict:
    roster = json.loads(Path(path).read_text(encoding="utf-8"))
    for p in roster.get("sys_path", []):
        if p not in sys.path:
            sys.path.append(p)
    for k, v in roster.get("env", {}).items():
        os.environ.setdefault(k, str(v))
    return roster


def _git_head() -> str | None:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - not a checkout
        return None


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _played_pairs(dirs: list[str]) -> set[tuple[str, str]]:
    out = set()
    for d in dirs:
        m = json.loads((Path(d) / "manifest.json").read_text(encoding="utf-8"))
        out |= {tuple(p) for p in m["pairs"]}
    return out


def cmd_commit(a):
    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "manifest.json").exists():
        sys.exit("manifest exists: a run is committed once")
    roster = json.loads(Path(a.roster).read_text(encoding="utf-8"))
    bots = [b["id"] for b in roster["bots"]]
    fixed = {b["id"]: b["deck"] for b in roster["bots"] if b.get("deck") is not None}
    plan = None
    if a.plan:
        plan = [[x, y, int(k)] for x, y, k in json.loads(Path(a.plan).read_text(encoding="utf-8"))]
        unknown = {b for x, y, _ in plan for b in (x, y)} - set(bots)
        if unknown:
            sys.exit(f"plan bots not in the roster: {sorted(unknown)}")
    exclude = _played_pairs(a.after) if a.after else set()
    pairs = SC.pairs_of(bots, exclude)
    if plan is not None:
        pairs = [(x, y) for x, y, _ in plan]
    if a.pairs:
        want = {tuple(sorted(x.split("~"))) for x in a.pairs}
        unknown = want - set(SC.pairs_of(bots))
        if unknown:
            sys.exit(f"pairs not in the roster: {sorted(unknown)}")
        pairs = [p for p in pairs if p in want]
        if plan is not None:
            plan = [x for x in plan if (x[0], x[1]) in want]
    replaces = None
    if a.replaces:
        if not a.replaces_bots:
            sys.exit("--replaces needs --replaces-bots")
        replaces = {"runs": [json.loads((Path(d) / "manifest.json").read_text(encoding="utf-8"))["run"]
                             for d in a.replaces],
                    "bots": sorted(a.replaces_bots),
                    "reason": a.replaces_reason}
    if a.deck_draw == "usage":
        SC.load_weights(a.weights, len(SC.load_pool(a.pool)))
    pool_size = len(SC.load_pool(a.pool))
    playing = {x for p in pairs for x in p}
    fixed = {k: v for k, v in fixed.items() if k in playing}
    if fixed:
        if plan is None:
            plan = [[x, y, a.matchups] for x, y in pairs]
        spec = SC.load_specialist_decks(a.specialist_decks, SC.load_pool(a.pool))
        bad = {k: d for k, d in fixed.items() if not isinstance(d, str) or d not in spec}
        if bad:
            sys.exit(f"specialist entries need a deck from {a.specialist_decks}: {bad}")
    mirror = None
    if a.mirror:
        loose = sorted(playing - set(fixed))
        if loose:
            sys.exit(f"a mirror run fixes every entry's deck; no deck for {loose}")
        arch = {k: (spec[d]["archetype"], spec[d].get("subarchetype")) for k, d in fixed.items()}
        off = {k: v for k, v in arch.items() if a.mirror not in v}
        if off:
            sys.exit(f"mirror {a.mirror}: decks of another archetype {off}")
        mirror = {"archetype": a.mirror,
                  "rule": "every entry plays its own deck of this archetype (its own variant allowed); "
                          "both games of a matchup keep each entry on its deck, the seats swap"}
    if plan is not None:
        SC.build_plan(a.run, b"\0" * 32, "none", [tuple(x) for x in plan], pool_size, None, fixed,
                      mirror=mirror is not None)  # checks
    salt = S.new_salt()
    salt_path = Path(a.salt_out)
    if salt_path.exists():
        sys.exit(f"{salt_path} exists")
    salt_path.parent.mkdir(parents=True, exist_ok=True)
    salt_path.write_text(salt.hex() + "\n", encoding="utf-8")
    drand = None
    if not a.no_drand:
        round_, info = S.drand_future_round(a.drand_lead)
        drand = {"url": S.DRAND_URL, "chain_hash": info["hash"], "public_key": info["public_key"],
                 "period": info["period"], "genesis_time": info["genesis_time"], "round": round_,
                 "round_time_utc": dt.datetime.fromtimestamp(
                     info["genesis_time"] + (round_ - 1) * info["period"], dt.timezone.utc
                 ).strftime("%Y-%m-%dT%H:%M:%SZ")}
    manifest = {
        "run": a.run, "committed_utc": _now(),
        "salt_sha256": S.commitment(salt),
        "drand": drand,
        "derivation": ("towerbench/seeds.py v1 (HMAC-SHA256 keyed with the salt)" if a.deck_draw == "uniform" else
                       "towerbench/seeds.py v1 seeds, v2 usage-weighted deck draws (HMAC-SHA256 keyed with the salt)"),
        "engine": {"repo": R.ENGINE_REPO, "tag": R.ENGINE_TAG, "commit": R.ENGINE_COMMIT,
                   "game_data": R.GAME_DATA, "env": "crforge-env 0.1.0"},
        "rules": {"decision_ticks": R.DECISION_TICKS, "card_level": R.CARD_LEVEL,
                  "tower_level": R.TOWER_LEVEL, "command_delay_ticks": R.COMMAND_DELAY_TICKS,
                  "mask_version": R.MASK_VERSION, "length": "180 s, then up to 120 s overtime (engine default)",
                  "matchups_per_pair": None if plan is not None else a.matchups,
                  "deck_draw": ("each bot uniformly from the pool, per matchup" if a.deck_draw == "uniform" else
                                "each bot from the pool in proportion to the deck weights (how often each deck was "
                                "played in the replay set), per matchup"),
                  "deck_swap": ("game 1 keeps the decks on their seats and swaps the bots" if not fixed else
                                "game 1 keeps the decks on their seats and swaps the bots; in a pair with a "
                                "specialist entry (fixed deck), game 1 swaps the bots with their decks"),
                  "decision_deadline_ms": None if a.no_deadline else (a.deadline_ms or R.DECISION_DEADLINE_MS),
                  "deadline_enforced": not a.no_deadline,
                  **({"hardware": a.hardware} if a.hardware else {}),
                  "max_late_share": R.MAX_LATE_SHARE},
        "pool": {"file": f"pool/{Path(a.pool).name}", "sha256": _sha256_file(a.pool),
                 "size": len(SC.load_pool(a.pool)),
                 **({"weights": {"file": "pool/deck_weights.json", "sha256": _sha256_file(a.weights)}}
                    if a.deck_draw == "usage" else {})},
        "bots": [{k: b[k] for k in ("id", "name", "public", "vocabulary", "hidden_reads") if k in b} for b in roster["bots"]],
        "pairs": [list(p) for p in pairs],
        **({"plan": plan} if plan is not None else {}),
        **({"fixed_decks": fixed} if fixed else {}),
        **({"mirror": mirror} if mirror else {}),
        **({"specialist_decks": {"file": "pool/specialist_decks.json",
                                 "decks": {k: spec[k] for k in sorted(set(fixed.values()))}}}
           if fixed else {}),
        "after_runs": [Path(d).name for d in (a.after or [])],
        "replaces": replaces,
        "code_commit": _git_head(),
    }
    _write_json(run_dir / "manifest.json", manifest)
    print(json.dumps({"salt_sha256": manifest["salt_sha256"], "drand": drand, "pairs": len(pairs)}, indent=2))


def _run_weights(m: dict, weights_path, pool_size: int) -> tuple[list[int] | None, str | None]:
    """The run's deck weights (None for a v1 uniform run), or an error message when the weights
    file differs from the committed one."""
    committed = m["pool"].get("weights")
    if committed is None:
        return None, None
    if _sha256_file(weights_path) != committed["sha256"]:
        return None, "deck weights file differs from the committed one"
    return SC.load_weights(weights_path, pool_size), None


def _derive(m: dict, salt: bytes, drand: str, pool_size: int, weights) -> list:
    """Every game of a run, from its manifest: a plan (per-pair matchup counts, fixed decks) when it
    has one, else the round robin over its pairs."""
    if "plan" in m:
        return SC.build_plan(m["run"], salt, drand, [tuple(x) for x in m["plan"]], pool_size, weights,
                             {k: (v if isinstance(v, str) else int(v))
                              for k, v in (m.get("fixed_decks") or {}).items()},
                             mirror=m.get("mirror") is not None)
    bots = sorted({b for p in m["pairs"] for b in p})
    games = SC.build(m["run"], salt, drand, bots, pool_size, m["rules"]["matchups_per_pair"], weights=weights)
    return [g for g in games if list(g.pair) in m["pairs"]]


def _spec_check(m: dict, spec_path) -> str | None:
    """None when every specialist deck the run committed (in its manifest) is unchanged in the
    specialist decks file (the file may have gained decks since), else what differs."""
    committed = m.get("specialist_decks")
    if committed is None:
        return None
    have = json.loads(Path(spec_path).read_text(encoding="utf-8"))["decks"]
    for k, d in committed["decks"].items():
        if have.get(k) != d:
            return f"specialist deck {k} differs from the committed one"
    return None


def _decks(m: dict, pool_path, spec_path) -> "SC.Decks":
    """The decks a run plays: the pool, plus the specialist decks the run committed."""
    pool = SC.load_pool(_run_pool(m, pool_path))
    if m.get("specialist_decks") is None:
        return SC.Decks(pool)
    err = _spec_check(m, spec_path)
    if err:
        sys.exit(err)
    return SC.Decks(pool, m["specialist_decks"]["decks"])


def cmd_schedule(a):
    run_dir = Path(a.run_dir)
    m = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    salt = bytes.fromhex(Path(a.salt).read_text(encoding="utf-8").strip())
    if S.commitment(salt) != m["salt_sha256"]:
        sys.exit("salt does not match the commitment")
    if m["drand"]:
        beacon = S.drand_fetch(m["drand"]["round"], wait=True)
        _write_json(run_dir / "drand.json", beacon)
        drand = beacon["randomness"]
    else:
        drand = "none"
    pool = SC.load_pool(_run_pool(m, a.pool))
    weights, err = _run_weights(m, a.weights, len(pool))
    if err:
        sys.exit(err)
    games = _derive(m, salt, drand, len(pool), weights)
    with open(run_dir / "schedule.jsonl", "w", encoding="utf-8") as f:
        for g in games:
            f.write(json.dumps(g.to_json(), separators=(",", ":")) + "\n")
    print(f"{len(games)} games written; drand randomness {drand[:16]}...")


def _deadline(manifest: dict, off: bool) -> float | None:
    """The run's decision deadline: the manifest's (a run committed before the deadline existed
    has none), or none with ``--no-deadline``."""
    if off:
        return None
    return manifest["rules"].get("decision_deadline_ms")


def cmd_play(a):
    roster = _roster(a.roster)
    run_dir = Path(a.run_dir)
    m = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    deadline = _deadline(m, a.no_deadline)
    if deadline is None and not a.no_deadline:
        print("note: the manifest sets no decision deadline (committed before it existed, or with "
              "--no-deadline); decisions are timed, none is forfeited", file=sys.stderr)
    games = [SC.GameSpec.from_json(d) for d in _read_jsonl(run_dir / "schedule.jsonl")]
    if a.pairs:
        keep = set(a.pairs)
        games = [g for g in games if "~".join(g.pair) in keep]
    if a.limit_per_pair:
        seen: dict = {}
        out = []
        for g in games:
            k = "~".join(g.pair)
            if seen.get(k, 0) < 2 * a.limit_per_pair:
                out.append(g)
                seen[k] = seen.get(k, 0) + 1
        games = out
    cost = {b["id"]: float(b.get("cost", 1.0)) for b in roster["bots"]}
    part = SC.shard(games, a.shards, cost)[a.shard]
    pool = _decks(m, a.pool, a.specialist_decks)
    from .runner import play

    res = play(part, roster, pool, a.install, a.tables, run_dir / "games" / f"{a.tag}-shard-{a.shard:03d}.jsonl",
               envs=a.envs, jvm_args=a.jvm_arg or [], deadline_ms=deadline)
    if res.get("bots"):
        hw = res.get("hardware") or {}
        for d in res["bots"].values():  # the evaluation hardware each bot ran on
            if isinstance(d, dict):
                d.setdefault("hardware", {"cpu": hw.get("cpu"), "gpu": hw.get("gpu")})
        _write_json(run_dir / "games" / f"{a.tag}-shard-{a.shard:03d}.bots.json", res["bots"])
    print(json.dumps({k: v for k, v in res.items() if k != "bots"}))


def cmd_merge(a):
    run_dir = Path(a.run_dir)
    sched = [d["game"] for d in _read_jsonl(run_dir / "schedule.jsonl")]
    found = {}
    for p in sorted((run_dir / "games").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            found.setdefault(r["game"], r)
    order = {g: i for i, g in enumerate(sched)}
    recs = sorted(found.values(), key=lambda r: order.get(r["game"], 1 << 30))
    with open(run_dir / "games.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    bots: dict = {}
    for p in sorted((run_dir / "games").glob("*.bots.json")):
        for k, v in json.loads(p.read_text(encoding="utf-8")).items():
            bots.setdefault(k, []).append(v)
    if bots:
        # one entry per bot; a bot described differently by two workers (e.g. GPU and CPU) keeps both
        _write_json(run_dir / "bots.json",
                    {k: (v[0] if all(x == v[0] for x in v) else
                         [json.loads(y) for y in sorted({json.dumps(x, sort_keys=True) for x in v})])
                     for k, v in sorted(bots.items())})
    missing = [g for g in sched if g not in found]
    print(f"{len(recs)} games merged, {len(missing)} of {len(sched)} scheduled missing")
    m = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    want = m["rules"].get("decision_deadline_ms")
    odd = [r["game"] for r in recs if "deadline_ms" in r and r["deadline_ms"] != want]
    if odd:
        print(f"WARNING: {len(odd)} games were played with a decision deadline other than the "
              f"manifest's ({want}), e.g. {odd[0]}")


def _load_records(run_dirs, exclude=()) -> tuple[list[dict], dict, int, dict]:
    """Games of the runs (minus games a later run replaces, and games of the ``exclude`` bots, such
    as a retired version), bot names, the count left out, and the replacement map."""
    records = []
    names = {}
    drop: dict[str, set] = {}
    for d in run_dirs:
        m = json.loads((Path(d) / "manifest.json").read_text(encoding="utf-8"))
        names.update({b["id"]: b.get("name", b["id"]) for b in m["bots"]})
        rep = m.get("replaces")
        if rep:
            for run in rep["runs"]:
                drop.setdefault(run, set()).update(rep["bots"])
    replaced = 0
    for d in run_dirs:
        recs = _read_jsonl(Path(d) / "games.jsonl")
        gone = drop.get(recs[0]["run"] if recs else None, set())
        keep = [r for r in recs if not (set(r["seats"]) & gone)]
        replaced += len(recs) - len(keep)
        if exclude:
            kept = [r for r in keep if not (set(r["seats"]) & set(exclude))]
            if len(kept) < len(keep):
                print(f"{Path(d).name}: {len(keep) - len(kept)} games of excluded bots left out")
            keep = kept
        records += keep
    return records, names, replaced, drop


def _opt(x: str) -> float | None:
    return None if str(x).lower() == "none" else float(x)


def _model_text(prior_sd, pair_cap) -> str:
    t = "Bradley-Terry, maximum likelihood over all games"
    if prior_sd is not None:
        t += f"; weak prior N(mean, {prior_sd:g}^2) on every rating"
    if pair_cap is not None:
        t += f"; pair cap: a pair with n games counts as min(n, {pair_cap:g}) games"
    return t


def _names(names: dict, path) -> dict:
    """Display names from the runs' manifests, overridden by ``--names`` (a JSON map of bot id to
    name), so a renamed bot shows its current name without touching committed manifests."""
    if path:
        names = {**names, **json.loads(Path(path).read_text(encoding="utf-8"))}
    return names


def cmd_rate(a):
    from . import rating as RT

    records, names, replaced, drop = _load_records(a.runs, a.exclude or ())
    names = _names(names, a.names)
    if replaced:
        print(f"{replaced} games left out: replaced by a later run ({json.dumps({k: sorted(v) for k, v in drop.items()})})")
    anchor = None if a.anchor == "none" else a.anchor
    prior_sd, pair_cap = _opt(a.prior_sd), _opt(a.pair_cap)
    ratings = RT.fit(RT.outcomes(records), anchor=anchor, anchor_rating=a.anchor_rating,
                     prior_sd=prior_sd, pair_cap=pair_cap)
    rows = RT.summary(records, ratings)
    for r in rows:
        r["name"] = names.get(r["bot"], r["bot"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "ratings.json", {
        "model": _model_text(prior_sd, pair_cap), "prior_sd": prior_sd, "pair_cap": pair_cap,
        "scale": R.ELO_SCALE, "base": 10, "draw": 0.5, "mean": None if anchor else R.ELO_MEAN,
        "anchor": {"bot": anchor, "rating": a.anchor_rating} if anchor else None,
        "runs": [Path(d).name for d in a.runs], "excluded_bots": sorted(a.exclude or ()),
        "fitted_utc": _now(), "replaced_games_left_out": replaced,
        "games_with_result": len(RT.outcomes(records)), "games": len(records),
        "ratings": {r["bot"]: r["rating"] for r in rows}})
    _write_json(out / "summary.json", rows)
    lines = _summary_lines(rows)
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if a.bootstrap:
        ci = RT.bootstrap(records, a.bootstrap, anchor=anchor, anchor_rating=a.anchor_rating,
                          prior_sd=prior_sd, pair_cap=pair_cap)
        h2h = RT.head_to_head(records)
        _write_json(Path(a.notes_out or out / "notes_ci.json"), {"bootstrap_95": ci, "head_to_head": h2h})
        print(json.dumps(ci, indent=1))


def _summary_lines(rows: list[dict], deck_col: bool = False) -> list[str]:
    head = "| bot | " + ("archetype | deck | " if deck_col else "") + "rating | games | wins | draws | losses | no result | score | late % |"
    lines = [head, "|---|" + ("---|---|" if deck_col else "") + "---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        late = "n/a" if r["late_share"] is None else f"{100 * r['late_share']:.2f}"
        if r["over_late_limit"]:
            late += " (over)"
        prov = " (provisional)" if r.get("provisional") else ""
        deck = f"{r.get('archetype', '')} | {r.get('deck_name', '')} | " if deck_col else ""
        lines.append(f"| {r['name']}{prov} | {deck}{r['rating']:.0f} | {r['games']} | {r['wins']} | {r['draws']} | "
                     f"{r['losses']} | {r['no_result']} | {r['score']:.3f} | {late} |")
    over = [r["name"] for r in rows if r["over_late_limit"]]
    lines.append("")
    lines.append(f"late %: decisions forfeited for missing the run's deadline ({R.DECISION_DEADLINE_MS:g} ms on GPU "
                 f"hardware; {R.CPU_DECISION_DEADLINE_MS:g} ms on the reference core in CPU-only runs), "
                 f"in games played with it enforced (n/a: none). Over {100 * R.MAX_LATE_SHARE:g}%: "
                 f"not listed. Over: {', '.join(over) if over else 'none'}. Provisional: under "
                 f"{R.PLACEMENT_GAMES} games with a result.")
    return lines


def cmd_rate_specialists(a):
    """Specialist entries rated against the frozen generalist ratings (``--frozen``)."""
    from . import rating as RT

    frozen_doc = json.loads(Path(a.frozen).read_text(encoding="utf-8"))
    frozen = {k: float(v) for k, v in frozen_doc["ratings"].items()}
    records, names, replaced, _ = _load_records(a.runs, a.exclude or ())
    names = _names(names, a.names)
    spec = SC.load_specialist_decks(a.specialist_decks, SC.load_pool(a.pool))
    by_pool = {}
    for k, d in spec.items():
        if d.get("pool_deck") is not None:
            by_pool.setdefault(int(d["pool_deck"]), []).append(k)
    fixed = {}
    for d in a.runs:
        m = json.loads((Path(d) / "manifest.json").read_text(encoding="utf-8"))
        err = _spec_check(m, a.specialist_decks)
        if err:
            sys.exit(f"{Path(d).name}: {err}")
        for k, v in (m.get("fixed_decks") or {}).items():
            if not isinstance(v, str):  # runs before 6 Dec 2026 named a pool deck by its id
                match = by_pool.get(int(v), [])
                if len(match) != 1:
                    sys.exit(f"{k}: pool deck {v} matches {len(match)} specialist decks")
                v = match[0]
            if k in (a.exclude or ()):
                continue
            if fixed.get(k, v) != v:
                sys.exit(f"{k} played two decks: {fixed[k]}, {v}")
            fixed[k] = v
    prior_sd, pair_cap = _opt(a.prior_sd), _opt(a.pair_cap)
    entries = sorted(fixed)
    ratings = RT.fit_fixed(RT.outcomes(records), frozen, entries, prior_sd=prior_sd, pair_cap=pair_cap)
    # the games the fit uses: an entry against a frozen bot (games with retired or unrated bots are not counted)
    mine = [r for r in records if any(x in entries and y in frozen for x, y in (r["seats"], r["seats"][::-1]))]
    rows = RT.summary(mine, ratings)
    ci = (RT.bootstrap_fixed(mine, frozen, entries, a.bootstrap, prior_sd=prior_sd, pair_cap=pair_cap)
          if a.bootstrap else {})
    for r in rows:
        r["name"] = names.get(r["bot"], r["bot"])
        r["ci_95"] = ci.get(r["bot"])
        dk = spec[fixed[r["bot"]]]
        r["deck_name"] = fixed[r["bot"]]
        r["archetype"] = dk["archetype"]
        r["subarchetype"] = dk.get("subarchetype")
        r["deck"] = dk
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "specialist_ratings.json", {
        "model": _model_text(prior_sd, pair_cap) + "; each entry fitted against the frozen ratings, which do not move",
        "frozen": {"file": f"{Path(a.frozen).parent.name}/{Path(a.frozen).name}",
                   "sha256": _sha256_file(a.frozen), "ratings": frozen},
        "runs": [Path(d).name for d in a.runs], "fitted_utc": _now(),
        "ratings": {r["bot"]: r["rating"] for r in rows},
        **({"bootstrap_95": {"iters": a.bootstrap, "note": "matchups resampled within each pair; the "
                             "frozen ratings held fixed", "ci": ci}} if ci else {})})
    _write_json(out / "specialist_summary.json", rows)
    lines = _summary_lines(rows, deck_col=True)
    (out / "specialist_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def cmd_allocate(a):
    """Placement round 2: split ``--matchups`` matchups of ``--bot`` over ``--opponents`` in
    proportion to p(1 - p) at the current estimate (largest remainder). The estimate is the fit over
    ``--runs`` (with ``--frozen``: the entry's fit against those frozen ratings). Writes a plan file
    for ``commit --plan``."""
    from . import rating as RT

    records, _, _, _ = _load_records(a.runs)
    games = RT.outcomes(records)
    if a.frozen:
        frozen = {k: float(v) for k, v in json.loads(Path(a.frozen).read_text(encoding="utf-8"))["ratings"].items()}
        est = RT.fit_fixed(games, frozen, [a.bot])[a.bot]
        opp = {o: frozen[o] for o in a.opponents}
    else:
        r = RT.fit(games)
        est, opp = r[a.bot], {o: r[o] for o in a.opponents}
    info = {}
    for o, ro in opp.items():
        p = 1 / (1 + 10 ** ((ro - est) / R.ELO_SCALE))
        info[o] = p * (1 - p)
    alloc = SC.allocate(a.matchups, info)
    plan = [[*sorted((a.bot, o)), n] for o, n in sorted(alloc.items()) if n > 0]
    _write_json(a.out, plan)
    print(json.dumps({"estimate": round(est, 1), "opponents": {o: round(v, 1) for o, v in opp.items()},
                      "matchups": alloc}, indent=1))


def _check_schedule(run_dir: Path, salt: bytes, pool_path, weights_path=None,
                    spec_path=None) -> tuple[bool, str]:
    m = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if S.commitment(salt) != m["salt_sha256"]:
        return False, "salt does not match the commitment"
    drand = "none"
    if m["drand"]:
        beacon = json.loads((run_dir / "drand.json").read_text(encoding="utf-8"))
        if beacon["round"] != m["drand"]["round"]:
            return False, "drand round differs from the committed one"
        if hashlib.sha256(bytes.fromhex(beacon["signature"])).hexdigest() != beacon["randomness"]:
            return False, "drand randomness is not sha256(signature)"
        drand = beacon["randomness"]
    pool_path = _run_pool(m, pool_path)
    pool = SC.load_pool(pool_path)
    if _sha256_file(pool_path) != m["pool"]["sha256"]:
        return False, "pool file differs from the committed one"
    weights, err = _run_weights(m, weights_path, len(pool))
    if err:
        return False, err
    if "specialist_decks" in m:
        err = "no specialist decks file given" if spec_path is None else _spec_check(m, spec_path)
        if err:
            return False, err
    want = {g.game: g.to_json() for g in _derive(m, salt, drand, len(pool), weights)}
    sched = {d["game"]: d for d in _read_jsonl(run_dir / "schedule.jsonl")}
    if sched != want:
        return False, "schedule.jsonl differs from the derivation"
    games_path = run_dir / "games.jsonl"
    if games_path.exists():
        for r in _read_jsonl(games_path):
            w = want.get(r["game"])
            if w is None or [w["seed"], w["seats"], w["decks"]] != [r["seed"], r["seats"], r["decks"]]:
                return False, f"game {r['game']} does not match its derivation"
    return True, f"{len(want)} scheduled games re-derived and matched"


def cmd_reveal(a):
    run_dir = Path(a.run_dir)
    salt = bytes.fromhex(Path(a.salt).read_text(encoding="utf-8").strip())
    ok, msg = _check_schedule(run_dir, salt, a.pool, a.weights, a.specialist_decks)
    if not ok:
        sys.exit(msg)
    (run_dir / "salt.txt").write_text(salt.hex() + "\n", encoding="utf-8")
    print("revealed;", msg)


def cmd_verify(a):
    run_dir = Path(a.run_dir)
    salt = bytes.fromhex((run_dir / "salt.txt").read_text(encoding="utf-8").strip())
    ok, msg = _check_schedule(run_dir, salt, a.pool, a.weights, a.specialist_decks)
    print(("OK: " if ok else "FAIL: ") + msg)
    sys.exit(0 if ok else 1)


def cmd_replay(a):
    import random

    from .replay import check

    recs = _read_jsonl(Path(a.run_dir) / "games.jsonl")
    m = json.loads((Path(a.run_dir) / "manifest.json").read_text(encoding="utf-8"))
    if a.games and a.games < len(recs):
        recs = random.Random(a.sample_seed).sample(recs, a.games)
    res = check(recs, _decks(m, a.pool, a.specialist_decks), a.install, a.tables, a.jvm_arg or [])
    bad = [r for r in res if not r["ok"]]
    print(json.dumps({"checked": len(res), "mismatched": len(bad), "examples": bad[:5]}, indent=1))
    sys.exit(1 if bad else 0)


def main(argv=None):
    p = argparse.ArgumentParser(prog="towerbench")
    sub = p.add_subparsers(dest="cmd", required=True)
    here = Path(__file__).resolve().parent.parent
    pool_default = str(here / "pool" / "decks.json")
    weights_default = str(here / "pool" / "deck_weights.json")
    spec_default = str(here / "pool" / "specialist_decks.json")

    c = sub.add_parser("commit")
    c.add_argument("--run", required=True)
    c.add_argument("--run-dir", required=True)
    c.add_argument("--roster", required=True)
    c.add_argument("--pool", default=pool_default)
    c.add_argument("--salt-out", required=True, help="where the secret salt is kept until the reveal")
    c.add_argument("--matchups", type=int, default=SC.MATCHUPS_PER_PAIR)
    c.add_argument("--after", nargs="*", help="earlier run dirs: their pairs are not played again")
    c.add_argument("--drand-lead", type=int, default=120)
    c.add_argument("--no-drand", action="store_true")
    c.add_argument("--no-deadline", action="store_true",
                   help="tests only: commit a run with no per-decision deadline (recorded in the manifest)")
    c.add_argument("--deadline-ms", type=float, default=None,
                   help="the run's decision deadline in ms (default rules.DECISION_DEADLINE_MS, 250); CPU-only "
                        "runs use rules.CPU_DECISION_DEADLINE_MS scaled by rules.CPU_SPEED of the machine")
    c.add_argument("--hardware", default=None,
                   help="the run's hardware rule as stated in the manifest, e.g. 'CPU only: one core per seat'")
    c.add_argument("--pairs", nargs="*", help="only these pairs (a~b) of the roster's bots")
    c.add_argument("--replaces", nargs="*",
                   help="earlier run dirs whose games of --replaces-bots this run replays (rate drops them)")
    c.add_argument("--replaces-bots", nargs="*")
    c.add_argument("--replaces-reason", default="played again with the decision deadline enforced")
    c.add_argument("--deck-draw", choices=("usage", "uniform"), default="usage",
                   help="usage (default since 5 Dec 2026): decks in proportion to how often they were played; "
                        "uniform: every deck equally (runs 1-4)")
    c.add_argument("--weights", default=weights_default, help="deck weights for --deck-draw usage")
    c.add_argument("--plan", help="JSON list of [a, b, matchups] (a < b): play exactly these")
    c.add_argument("--specialist-decks", default=spec_default,
                   help="decks of specialist entries, by name, with their archetypes")
    c.add_argument("--mirror", metavar="ARCHETYPE",
                   help="a mirror-leaderboard run: every entry has a fixed deck of this archetype or "
                        "subarchetype (e.g. 'Hog 2.6'), and fixed entries may meet")
    c.set_defaults(fn=cmd_commit)

    c = sub.add_parser("schedule")
    c.add_argument("--run-dir", required=True)
    c.add_argument("--salt", required=True)
    c.add_argument("--pool", default=None,
                       help="default: the file in pool/ with the sha256 the run committed")
    c.add_argument("--weights", default=weights_default, help="used only if the run committed deck weights")
    c.set_defaults(fn=cmd_schedule)

    c = sub.add_parser("play")
    c.add_argument("--run-dir", required=True)
    c.add_argument("--roster", required=True)
    c.add_argument("--pool", default=None,
                       help="default: the file in pool/ with the sha256 the run committed")
    c.add_argument("--install", required=True)
    c.add_argument("--tables", required=True)
    c.add_argument("--shard", type=int, default=0)
    c.add_argument("--shards", type=int, default=1)
    c.add_argument("--envs", type=int, default=16)
    c.add_argument("--tag", default="w", help="output file prefix, so worker groups do not collide")
    c.add_argument("--pairs", nargs="*", help="only these pairs (a~b)")
    c.add_argument("--limit-per-pair", type=int, default=0, help="smoke tests: first N matchups of each pair")
    c.add_argument("--jvm-arg", action="append")
    c.add_argument("--no-deadline", action="store_true",
                   help="tests and checks only: time decisions but forfeit none (recorded per game)")
    c.add_argument("--specialist-decks", default=spec_default)
    c.set_defaults(fn=cmd_play)

    c = sub.add_parser("merge")
    c.add_argument("--run-dir", required=True)
    c.set_defaults(fn=cmd_merge)

    c = sub.add_parser("rate")
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--bootstrap", type=int, default=0)
    c.add_argument("--notes-out")
    c.add_argument("--anchor", default=R.ANCHOR_BOT, help='bot id fixed at --anchor-rating, or "none" for mean 1000')
    c.add_argument("--anchor-rating", type=float, default=R.ANCHOR_RATING)
    c.add_argument("--prior-sd", default=str(R.PRIOR_SD), help='prior sd in Elo, or "none" (runs 1-4 fit)')
    c.add_argument("--pair-cap", default=str(R.PAIR_CAP), help='games per pair counted at most, or "none"')
    c.add_argument("--names", help="JSON map of bot id to display name, over the manifests' names")
    c.add_argument("--exclude", nargs="*", help="bot ids whose games are left out (e.g. a retired version)")
    c.set_defaults(fn=cmd_rate)

    c = sub.add_parser("rate-specialists")
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--frozen", required=True, help="ratings.json of the frozen generalist board")
    c.add_argument("--out", required=True)
    c.add_argument("--pool", default=pool_default)
    c.add_argument("--specialist-decks", default=spec_default)
    c.add_argument("--prior-sd", default=str(R.PRIOR_SD))
    c.add_argument("--pair-cap", default=str(R.PAIR_CAP))
    c.add_argument("--bootstrap", type=int, default=0, help="resamples for 95%% intervals (0: none)")
    c.add_argument("--names", help="JSON map of bot id to display name, over the manifests' names")
    c.add_argument("--exclude", nargs="*", help="bot ids whose games are left out (e.g. a retired version)")
    c.set_defaults(fn=cmd_rate_specialists)

    c = sub.add_parser("allocate")
    c.add_argument("--runs", nargs="+", required=True, help="every run with games so far (board + sweep)")
    c.add_argument("--bot", required=True)
    c.add_argument("--opponents", nargs="+", required=True)
    c.add_argument("--matchups", type=int, required=True)
    c.add_argument("--frozen", help="for a specialist entry: ratings.json of the frozen board")
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_allocate)

    for name, fn in (("reveal", cmd_reveal), ("verify", cmd_verify)):
        c = sub.add_parser(name)
        c.add_argument("--run-dir", required=True)
        if name == "reveal":
            c.add_argument("--salt", required=True)
        c.add_argument("--pool", default=None,
                           help="default: the file in pool/ with the sha256 the run committed")
        c.add_argument("--weights", default=weights_default, help="used only if the run committed deck weights")
        c.add_argument("--specialist-decks", default=spec_default,
                   help="used only if the run committed specialist decks")
        c.set_defaults(fn=fn)

    c = sub.add_parser("replay")
    c.add_argument("--run-dir", required=True)
    c.add_argument("--pool", default=None,
                       help="default: the file in pool/ with the sha256 the run committed")
    c.add_argument("--install", required=True)
    c.add_argument("--tables", required=True)
    c.add_argument("--games", type=int, default=0)
    c.add_argument("--sample-seed", type=int, default=0)
    c.add_argument("--specialist-decks", default=spec_default)
    c.add_argument("--jvm-arg", action="append")
    c.set_defaults(fn=cmd_replay)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
