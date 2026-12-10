"""The round-robin schedule: every pair of bots, ``MATCHUPS_PER_PAIR`` matchups each.

A matchup is two games on one battle seed. Each bot draws one deck (with its tower troop) from the
pool: uniformly in runs that predate deck weights (v1), or in proportion to how often each deck
was played in the replay set (v2, ``weights``; see ``seeds.py``). Game 0 puts the pair's first bot
(by id order) on seat 0 with its own deck and the other bot on seat 1 with its deck; game 1 keeps
the decks on their seats and swaps the bots, so each bot plays both decks from both seats against
the same battle luck.

Ids are stable, so bots can be added later: a new run schedules only the pairs that include a new
bot (``exclude_pairs``), with its own salt and drand round, and the rating is refit over the games
of every run.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from . import seeds as S

MATCHUPS_PER_PAIR = 50


@dataclass(frozen=True)
class GameSpec:
    run: str
    game: str
    """``{a}~{b}#{k}/g{0,1}``"""
    matchup: str
    pair: tuple[str, str]
    seed: int
    seats: tuple[str, str]
    """bot id on seat 0 and seat 1"""
    decks: tuple[int | str, int | str]
    """deck on seat 0 and seat 1: a pool deck id (1-based, as in the pool file), or the name of a
    specialist entry's deck (``pool/specialist_decks.json``)"""

    def to_json(self) -> dict:
        d = asdict(self)
        d["pair"], d["seats"], d["decks"] = list(self.pair), list(self.seats), list(self.decks)
        return d

    @staticmethod
    def from_json(d: dict) -> "GameSpec":
        return GameSpec(d["run"], d["game"], d["matchup"], tuple(d["pair"]), int(d["seed"]),
                        tuple(d["seats"]), tuple(d["decks"]))


def load_pool(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    decks = data["decks"] if isinstance(data, dict) else data
    ids = [d["id"] for d in decks]
    if ids != list(range(1, len(decks) + 1)):
        raise ValueError("pool deck ids must be 1..N in order")
    return [_engine_deck(d) for d in decks]


def _engine_deck(d: dict) -> dict:
    """A pool deck with everything crforge needs in ``d["crforge"]``: card rows, forms, tower.
    ``pool/decks.json`` (since 10 Dec 2026) keeps the forms once, beside the plain card names;
    ``pool/decks-v1.json`` (runs 1-51) folded the form into the display names ("Battle Ram (Evo)")
    and kept the forms in the crforge block."""
    cf = d["crforge"]
    if "forms" in cf:
        return d
    return {**d, "crforge": {"cards": cf["cards"], "forms": d["forms"], "tower": cf["tower"]}}


def pairs_of(bots: list[str], exclude_pairs: set[tuple[str, str]] = frozenset()) -> list[tuple[str, str]]:
    out = []
    for a, b in itertools.combinations(sorted(bots), 2):
        if (a, b) not in exclude_pairs:
            out.append((a, b))
    return out


def load_weights(path: str | Path, pool_size: int) -> list[int]:
    """The integer deck weights of ``pool/deck_weights.json``, one per pool deck in id order."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    weights = data["weights"]
    if len(weights) != pool_size:
        raise ValueError(f"{len(weights)} deck weights for a pool of {pool_size}")
    if any(not isinstance(w, int) or w <= 0 for w in weights):
        raise ValueError("deck weights must be positive integers")
    return weights


def build(run: str, salt: bytes, drand: str, bots: list[str], pool_size: int,
          matchups: int = MATCHUPS_PER_PAIR,
          exclude_pairs: set[tuple[str, str]] = frozenset(),
          weights: list[int] | None = None) -> list[GameSpec]:
    """``weights`` None: v1 uniform deck draws; else v2 draws in proportion to the weights."""
    if weights is not None and len(weights) != pool_size:
        raise ValueError("one weight per pool deck")

    def deck(m: str, bot: str) -> int:
        if weights is None:
            return S.deck_index(salt, run, drand, m, bot, pool_size) + 1
        return S.deck_index_weighted(salt, run, drand, m, bot, weights) + 1

    games = []
    for a, b in pairs_of(bots, exclude_pairs):
        for k in range(matchups):
            m = f"{a}~{b}#{k:03d}"
            seed = S.game_seed(salt, run, drand, m)
            da, db = deck(m, a), deck(m, b)
            games.append(GameSpec(run, f"{m}/g0", m, (a, b), seed, (a, b), (da, db)))
            games.append(GameSpec(run, f"{m}/g1", m, (a, b), seed, (b, a), (da, db)))
    return games


def load_specialist_decks(path: str | Path, pool: list[dict] | None = None) -> dict[str, dict]:
    """The specialist decks of ``pool/specialist_decks.json``, by name. They are kept apart from the
    pool: the pool is the fixed set generalists draw from, numbered 1..N; a specialist deck belongs
    to the entries fixed to it, and there is no limit to how many there are. Each has an
    ``archetype`` (the label the specialist board shows) and an optional ``subarchetype``; when
    ``pool_deck`` is set, the deck must equal that pool deck (checked when ``pool`` is given)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    decks = data["decks"]
    for name, d in decks.items():
        if not d.get("archetype"):
            raise ValueError(f"specialist deck {name} has no archetype")
        cf = d["crforge"]
        if len(cf["cards"]) != 8 or len(cf["forms"]) != 8:
            raise ValueError(f"specialist deck {name} does not have 8 cards")
        if pool is not None and d.get("pool_deck") is not None:
            if pool[d["pool_deck"] - 1]["crforge"] != cf:
                raise ValueError(f"specialist deck {name} differs from pool deck {d['pool_deck']}")
    return decks


class Decks:
    """The decks a run plays, by the reference a game records: an int is a pool deck id (1-based),
    a str names a specialist deck."""

    def __init__(self, pool: list[dict], specialist: dict[str, dict] | None = None):
        self.pool = pool
        self.specialist = specialist or {}

    def __getitem__(self, ref) -> dict:
        if isinstance(ref, str):
            return self.specialist[ref]
        return self.pool[int(ref) - 1]


def build_plan(run: str, salt: bytes, drand: str, plan: list[tuple[str, str, int]], pool_size: int,
               weights: list[int] | None = None, fixed: dict[str, int | str] | None = None,
               mirror: bool = False) -> list[GameSpec]:
    """Games for an explicit plan: ``(a, b, n)`` plays ``n`` matchups of the pair ``a < b``.

    ``fixed`` maps a specialist entry to its one deck (a specialist deck name; runs committed before
    6 Dec 2026 used a pool deck id); that entry always plays it, and
    in its matchups game 1 swaps the bots *with* their decks, so the entry keeps its deck on both
    seats while the opponent keeps the deck it drew. Matchups without a fixed entry are as in
    ``build``: decks drawn per matchup (v1 uniform when ``weights`` is None, else v2 by usage) and
    kept on their seats in game 1. Two fixed entries never meet, except in a ``mirror`` run (a mirror
    leaderboard: every entry plays its own deck of one archetype, and both games of a matchup keep each
    entry on its deck)."""
    fixed = fixed or {}
    if weights is not None and len(weights) != pool_size:
        raise ValueError("one weight per pool deck")

    def deck(m: str, bot: str) -> int:
        if bot in fixed:
            return fixed[bot]
        if weights is None:
            return S.deck_index(salt, run, drand, m, bot, pool_size) + 1
        return S.deck_index_weighted(salt, run, drand, m, bot, weights) + 1

    games = []
    seen = set()
    for a, b, n in plan:
        if not a < b:
            raise ValueError(f"plan pair {a}, {b} is not in id order")
        if (a, b) in seen:
            raise ValueError(f"plan pair {a}~{b} given twice")
        seen.add((a, b))
        if a in fixed and b in fixed and not mirror:
            raise ValueError(f"two fixed-deck entries in one pair: {a}~{b}")
        follow = a in fixed or b in fixed
        for k in range(int(n)):
            m = f"{a}~{b}#{k:03d}"
            seed = S.game_seed(salt, run, drand, m)
            da, db = deck(m, a), deck(m, b)
            games.append(GameSpec(run, f"{m}/g0", m, (a, b), seed, (a, b), (da, db)))
            games.append(GameSpec(run, f"{m}/g1", m, (a, b), seed, (b, a), (db, da) if follow else (da, db)))
    return games


def allocate(total: int, info: dict[str, float]) -> dict[str, int]:
    """Splits ``total`` matchups over opponents in proportion to ``info`` (largest remainder, ties
    by id), so no opponent is played to the exclusion of the others."""
    s = sum(info.values())
    if total <= 0 or s <= 0:
        return {k: 0 for k in info}
    exact = {k: total * v / s for k, v in info.items()}
    out = {k: int(x) for k, x in exact.items()}
    rest = total - sum(out.values())
    for k in sorted(exact, key=lambda k: (-(exact[k] - out[k]), k))[:rest]:
        out[k] += 1
    return out


def shard(games: list[GameSpec], n: int, cost: dict[str, float] | None = None) -> list[list[GameSpec]]:
    """Splits the games into ``n`` shards of about equal estimated cost (a game costs the sum of
    its two bots' ``cost``, 1 each by default), keeping both games of a matchup together."""
    cost = cost or {}
    by_matchup: dict[str, list[GameSpec]] = {}
    for g in games:
        by_matchup.setdefault(g.matchup, []).append(g)
    items = sorted(by_matchup.values(),
                   key=lambda gs: -sum(cost.get(b, 1.0) for g in gs for b in g.seats))
    shards: list[list[GameSpec]] = [[] for _ in range(n)]
    load = [0.0] * n
    for gs in items:
        i = min(range(n), key=lambda j: load[j])
        shards[i].extend(gs)
        load[i] += sum(cost.get(b, 1.0) for g in gs for b in g.seats)
    return shards
