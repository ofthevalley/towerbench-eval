"""The decision deadline, on a toy engine standing in for crforge (no JVM needed).

The toy battle's state is a hash chain of both seats' applied actions, so a replay matches only if
it applies exactly the actions the game applied.
"""

import io
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from towerbench import rating as RT
from towerbench import replay as RP
from towerbench import runner as RN
from towerbench.bots import Bot, PerSeatBot
from towerbench.schedule import GameSpec

END_TICK = 100  # 20 decisions per game
SLOW_TICKS = (10, 50)  # the slow bot oversleeps on these decisions
TIMED = END_TICK // 5 - 1  # the first decision of each seat is warm-up, not timed
DEADLINE = 100.0  # ms; the slow bot sleeps 200 ms, the others answer at once


class Schema:
    wait = 0
    winner_draw = 2
    version = "toy"
    play_delay_ticks = 20
    info = {"tick": 0, "winner": 1, "crowns_0": 2, "crowns_1": 3, "truncated": 4,
            "illegal_0": 5, "illegal_1": 6}


class ToyVector:
    data_version = "16.635.8"
    content_sha = "toy"
    vocabulary_hash = "toy"
    mask_version = 2

    def __init__(self, n):
        self.n = n
        self.schema = Schema()
        self.infos = np.zeros((n, 7), np.int64)
        self.observations = np.zeros((n, 2, 4), np.int64)
        self.masks = np.ones((n, 2, 8), bool)
        self.dones = np.zeros(n, bool)
        self.state = np.zeros(n, np.int64)

    def _obs(self):
        for i in range(self.n):
            for seat in (0, 1):
                self.observations[i, seat] = [self.state[i], self.infos[i, 0], seat, 7]

    def reset(self, seeds, *setup):
        self.state[:] = np.asarray(seeds, np.int64) & 0x7FFFFFFF
        self.infos[:] = 0
        self.infos[:, 1] = -1
        self.dones[:] = False
        self._obs()

    def step(self, acts):
        for i in range(self.n):
            a0, a1 = int(acts[i, 0]), int(acts[i, 1])
            self.state[i] = (self.state[i] * 1000003 + a0 * 31 + a1 * 17 + 1) % (1 << 31)
            self.infos[i, 0] += 5
            self.dones[i] = self.infos[i, 0] >= END_TICK
            if self.dones[i]:
                self.infos[i, 1] = int(self.state[i] % 3)
                self.infos[i, 2] = int(self.infos[i, 1] == 0)
                self.infos[i, 3] = int(self.infos[i, 1] == 1)
        self._obs()

    def fault(self, i):
        return None

    def close(self):
        pass


class Timed(Bot):
    """Plays action 1 + (tick / 5) % 3 on every row; sleeps ``sleep`` s per call on SLOW_TICKS and
    ``per_row`` s per row on every call."""

    def __init__(self, sleep=0.0, per_row=0.0):
        self.sleep, self.per_row = sleep, per_row

    def act(self, envs, seats):
        ticks = self.vector.observations[envs, seats, 1]  # the toy observation holds the tick
        if self.sleep and int(ticks[0]) in SLOW_TICKS:
            time.sleep(self.sleep)
        if self.per_row:
            time.sleep(self.per_row * len(envs))
        return (1 + (ticks // 5) % 3).astype(np.int32)


def make_slow():
    return Timed(sleep=0.2)


def make_fast():
    return Timed()


def make_per_row(max_batch=None):
    b = Timed(per_row=0.04)
    b.max_batch = max_batch
    return b


@pytest.fixture
def toy(monkeypatch):
    for mod in (RN, RP):
        monkeypatch.setattr(mod, "make_vector", lambda n, *a, **k: ToyVector(n))
        monkeypatch.setattr(mod, "deck_setup", lambda v, deck: ([deck["id"]], [0], SimpleNamespace(towers="T")))
    yield


def spec(game, seats, seed):
    return GameSpec("t", game, game, tuple(sorted(seats)), seed, tuple(seats), (1, 2))


def roster(**factories):
    return {"bots": [{"id": k, "factory": f"{__name__}:{v}"} for k, v in factories.items()]}


POOL = [{"id": 1}, {"id": 2}]


def play(tmp_path, games, ros, deadline_ms=DEADLINE, envs=2):
    out = tmp_path / "games.jsonl"
    RN.play(games, ros, POOL, "", "", out, envs=envs, log=io.StringIO(), deadline_ms=deadline_ms)
    return {r["game"]: r for r in map(json.loads, out.read_text().splitlines())}


def test_late_decisions_are_waits_and_replay(toy, tmp_path):
    games = [spec("g0", ("slow", "fast"), 11), spec("g1", ("fast", "slow"), 12)]
    recs = play(tmp_path, games, roster(slow="make_slow", fast="make_fast"))
    for g in games:
        r = recs[g.game]
        s = g.seats.index("slow")
        f = 1 - s
        assert r["deadline_ms"] == DEADLINE
        assert r["decisions"] == [TIMED, TIMED]
        assert r["late"][s] == len(SLOW_TICKS) and r["late"][f] == 0
        assert r["latency_ms"][s]["max"] > DEADLINE >= r["latency_ms"][f]["max"]
        # the late decisions were waits: no action at those ticks; every other tick has one
        slow_ticks = [t for t, _ in r["actions"][s]]
        assert not set(SLOW_TICKS) & set(slow_ticks)
        assert len(slow_ticks) == END_TICK // 5 - len(SLOW_TICKS)
        assert len(r["actions"][f]) == END_TICK // 5
    # the records replay bit for bit
    assert all(x["ok"] for x in RP.check(list(recs.values()), POOL, "", ""))
    # and would not, had the late answers been applied
    bad = json.loads(json.dumps(recs["g0"]))
    bad["actions"][0] = sorted(bad["actions"][0] + [[t, 1 + (t // 5) % 3] for t in SLOW_TICKS])
    assert not RP.check([bad], POOL, "", "")[0]["ok"]


def test_no_deadline_forfeits_nothing(toy, tmp_path):
    recs = play(tmp_path, [spec("g0", ("slow", "fast"), 11)], roster(slow="make_slow", fast="make_fast"),
                deadline_ms=None)
    r = recs["g0"]
    assert r["deadline_ms"] is None and r["late"] == [0, 0]
    assert r["latency_ms"][0]["max"] > DEADLINE
    assert len(r["actions"][0]) == END_TICK // 5
    assert RP.check([r], POOL, "", "")[0]["ok"]


def test_batch_is_charged_whole_call(toy, tmp_path):
    """Four games of one bot in one call of 4 x 40 ms: each decision took at least 160 ms and is
    late (deadline 150 ms). With max_batch 1 each game is its own call of about 40 ms, in time."""
    games = [spec(f"g{k}", ("rows", "fast"), k) for k in range(4)]
    ros = roster(rows="make_per_row", fast="make_fast")
    batched = play(tmp_path / "a", games, ros, deadline_ms=150.0, envs=4)
    # every call is late except the first (warm-up), whose answer stands
    assert all(r["late"][0] == TIMED and [t for t, _ in r["actions"][0]] == [0] for r in batched.values())
    assert all(r["late"][1] == 0 for r in batched.values())
    ros["bots"][0]["max_batch"] = 1  # roster override
    single = play(tmp_path / "b", games, ros, deadline_ms=150.0, envs=4)
    assert all(r["late"][0] == 0 and len(r["actions"][0]) == END_TICK // 5 for r in single.values())


def test_per_seat_bot_is_batch_one():
    assert PerSeatBot.max_batch == 1 and Bot.max_batch is None


def test_summary_late_share():
    def rec(late0, dl=250.0):
        return {"seats": ["a", "b"], "result": "seat0", "score_seat0": 1.0, "crowns": [1, 0],
                "deadline_ms": dl, "decisions": [100, 100], "late": [late0, 0],
                "latency_ms": [{"mean": 10.0, "p95": 20.0, "max": 300.0},
                               {"mean": 5.0, "p95": 6.0, "max": 7.0}]}

    old = {"seats": ["b", "a"], "result": "seat0", "score_seat0": 1.0, "crowns": [1, 0]}
    rows = {r["bot"]: r for r in RT.summary([rec(6), rec(5), old, rec(50, None)], {"a": 1000, "b": 1000})}
    assert rows["a"]["decisions_timed"] == 200 and rows["a"]["late"] == 11
    assert rows["a"]["late_share"] == 0.055 and rows["a"]["over_late_limit"]
    assert rows["b"]["late_share"] == 0 and not rows["b"]["over_late_limit"]
    assert rows["a"]["latency_ms_max"] == 300.0
    none = RT.summary([old], {"a": 1000, "b": 1000})
    assert none[0]["late_share"] is None and not none[0]["over_late_limit"]


def make_slow_first():
    class SlowFirst(Timed):
        def act(self, envs, seats):
            if int(self.vector.observations[envs[0], seats[0], 1]) == 0:
                time.sleep(0.3)
            return super().act(envs, seats)
    return SlowFirst()


def test_first_decision_is_warmup(toy, tmp_path):
    """A slow first call (model load) is neither forfeited nor counted; it is recorded apart."""
    recs = play(tmp_path, [spec("g0", ("cold", "fast"), 11)], roster(cold="make_slow_first", fast="make_fast"))
    r = recs["g0"]
    c = r["seats"].index("cold")
    assert r["late"] == [0, 0] and r["decisions"] == [TIMED, TIMED]
    assert r["warmup_ms"][c] > DEADLINE and r["latency_ms"][c]["max"] < DEADLINE
    assert [t for t, _ in r["actions"][c]][0] == 0
    assert "hardware" in r and "cpu" in r["hardware"]
    assert all(x["ok"] for x in RP.check([r], POOL, "", ""))


def test_rate_leaves_out_replaced_games(tmp_path):
    from towerbench import cli

    def run(name, recs, replaces=None):
        d = tmp_path / name
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps(
            {"run": name, "bots": [{"id": b} for b in "abc"], "replaces": replaces}))
        (d / "games.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        return str(d)

    def rec(run, s0, s1, res):
        return {"run": run, "seats": [s0, s1], "result": res, "score_seat0": {"seat0": 1.0, "seat1": 0.0}[res],
                "crowns": [1, 0] if res == "seat0" else [0, 1]}

    old = run("r1", [rec("r1", "a", "b", "seat0"), rec("r1", "b", "a", "seat1"), rec("r1", "a", "c", "seat1"),
                     rec("r1", "c", "a", "seat0"), rec("r1", "b", "c", "seat0"), rec("r1", "c", "b", "seat0")])
    new = run("r2", [rec("r2", "a", "b", "seat1"), rec("r2", "b", "a", "seat0"), rec("r2", "a", "c", "seat0"),
                     rec("r2", "c", "a", "seat1")], replaces={"runs": ["r1"], "bots": ["a"]})
    out = tmp_path / "out"
    cli.main(["rate", "--runs", old, new, "--out", str(out), "--anchor", "none"])
    r = json.loads((out / "ratings.json").read_text())
    assert r["replaced_games_left_out"] == 4 and r["games"] == 6


_SEEN_BEGIN = []


def make_recorder():
    class Recorder(Timed):
        def begin(self, env, seat, game):
            _SEEN_BEGIN.append((seat, game.game, game.decks, game.slots))
    return Recorder()


def test_begin_hides_opponent_deck_and_schedule_id(toy, tmp_path):
    """begin() must never expose opponent deck/slot flags or a schedule ID that encodes deck IDs."""
    _SEEN_BEGIN.clear()
    play(tmp_path, [spec("botA@1~botB@2#t0/g0", ("a", "b"), 17)],
         roster(a="make_recorder", b="make_recorder"))
    assert len(_SEEN_BEGIN) == 2
    by_seat = {seat: (gid, decks, slots) for seat, gid, decks, slots in _SEEN_BEGIN}
    assert by_seat[0][1] == ([1], []) and by_seat[0][2] == ([0], [])
    assert by_seat[1][1] == ([], [2]) and by_seat[1][2] == ([], [0])
    assert "@1" not in by_seat[0][0] and "@2" not in by_seat[0][0]
    assert "@1" not in by_seat[1][0] and "@2" not in by_seat[1][0]
