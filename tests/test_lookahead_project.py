"""Tests for chainable PublicLookahead.project() correctness, lifecycle, and anti-leak guarantees."""
from __future__ import annotations

import numpy as np
import pytest

import towerbench as tb
from towerbench.lookahead import (
    MAX_LIVE_FORKS,
    MAX_PROJECT_BATCH,
    MAX_PROJECT_TICKS,
    ProjectionBatch,
    PublicLookahead,
    PublicState,
)
from towerbench.runner import play
from towerbench.schedule import Decks, GameSpec
from towerbench.sdk import auto_detect_crforge


# ---------------------------------------------------------------------------
# Fast unit tests (no JVM / crforge required)
# ---------------------------------------------------------------------------


class _FakeSchema:
    wait = 0
    seat_ints = 6
    actions = 16
    info = {"tick": 0, "fault": 1}

    @staticmethod
    def play(slot, x, y):
        return 1 + slot * 4 + x

    @staticmethod
    def ability(slot):
        return 14 + slot


class _FakeForkVec:
    """Minimal in-memory fake supporting fork_from() + step() for unit testing."""

    schema = _FakeSchema()

    def __init__(self, count: int = 2):
        self.count = count
        self.observations = np.zeros((count, 2, self.schema.seat_ints), dtype=np.int32)
        self.masks = np.zeros((count, 2, self.schema.actions), dtype=np.uint8)
        self.masks[:, :, 0] = 1  # WAIT always legal
        self.infos = np.zeros((count, 2), dtype=np.int32)
        self.dones = np.zeros(count, dtype=np.uint8)
        self.vocabulary = [f"Card{i}" for i in range(10)]
        self.reseed = None
        self.closed = False
        self.step_calls = 0
        self._state = np.zeros((count, 3), dtype=np.int32)  # [tick, last_act_s0, last_act_s1]
        self._done_at: list[int | None] = [None] * count
        self._fault_at: list[int | None] = [None] * count
        self._sync_buffers()

    def _sync_buffers(self):
        for i in range(self.count):
            t, a0, a1 = self._state[i]
            self.infos[i, 0] = t
            self.observations[i, 0, :3] = [t, a0, 100 + i * 0]
            self.observations[i, 1, :3] = [t, a1, 200]
            # Action 2 becomes legal once tick >= 5; action 3 always legal
            self.masks[i, :, 0] = 1
            self.masks[i, :, 2] = 1 if t >= 5 else 0
            self.masks[i, :, 3] = 1

    def card_types(self):
        return {i: "troop" for i in range(8)}

    def set_lookahead_reseed(self, seed):
        self.reseed = seed

    def reset(self, seeds, deck0, deck1):
        self._state[:] = 0
        self.dones[:] = 0
        self.infos[:, 1] = 0
        self._sync_buffers()

    def fork_from(self, source, index, seat, targets, shuffles=None, seeds=None, **_kw):
        assert seeds is not None and len(seeds) == len(targets)
        assert not source.dones[index], "cannot fork done env"
        for tgt in targets:
            self._state[tgt] = source._state[index].copy()
            self._done_at[tgt] = source._done_at[index]
            self._fault_at[tgt] = source._fault_at[index]
            self.dones[tgt] = 0
            self.infos[tgt, 1] = 0
        self._sync_buffers()

    def step(self, actions):
        self.step_calls += 1
        acts = np.asarray(actions, dtype=np.int32).reshape(self.count, 2)
        for i in range(self.count):
            if self.dones[i]:
                # Simulate autoreset back to tick 0 (must never leak into snapshots!)
                self._state[i] = [0, 999, 999]
                self.dones[i] = 0
                continue
            self._state[i, 0] += 5
            if acts[i, 0] != 0:
                self._state[i, 1] = int(acts[i, 0])
            if acts[i, 1] != 0:
                self._state[i, 2] = int(acts[i, 1])
            t = int(self._state[i, 0])
            if self._fault_at[i] is not None and t >= self._fault_at[i]:
                self.infos[i, 1] = 2
                self.dones[i] = 1
            elif self._done_at[i] is not None and t >= self._done_at[i]:
                self.dones[i] = 1
        self._sync_buffers()

    def close(self):
        self.closed = True


def test_unit_project_chaining_lifecycle_and_limits():
    v = _FakeForkVec(count=2)
    created: list[_FakeForkVec] = []

    def make_scratch(count, threads):
        s = _FakeForkVec(count=count)
        created.append(s)
        return s

    oracle = PublicLookahead(
        v,
        reseed=123,
        max_live_forks=4,
        max_batch=8,
        max_ticks=200,
        scratch_factory=make_scratch,
    )
    oracle._set_allowed([(0, 0)])

    # Empty action list -> empty batch without allocating scratch vectors
    empty = oracle.project(0, 0, [], ticks=5)
    assert isinstance(empty, ProjectionBatch)
    assert len(empty) == 0
    assert empty.obs.shape == (0, v.schema.seat_ints)
    assert not created

    # Step 1: actions=None defaults to WAIT for 5 ticks; action 2 unlocks at tick 5
    assert v.masks[0, 0, 2] == 0
    step1 = oracle.project(0, 0, ticks=5)
    assert len(step1) == 1
    s1 = step1[0]
    assert isinstance(s1, PublicState)
    assert s1.valid and not s1.done and s1.tick == 5 and s1.chainable
    assert s1.mask[2] == 1
    assert not s1.obs.flags.writeable and not s1.mask.flags.writeable
    with pytest.raises(ValueError):
        s1.obs[0] = 999
    with pytest.raises(AttributeError):
        s1.tick = 999  # type: ignore[misc]

    # Step 2: branch mix of newly-legal action (2), legal (3), and illegal (9, -1, 999)
    res = s1.project([2, 3, 9, -1, 999], ticks=15, chainable=False)
    assert len(res) == 5
    assert res.valid.tolist() == [True, True, False, False, False]
    assert res[0].tick == 20 and res[0].obs[1] == 2
    assert res[1].tick == 20 and res[1].obs[1] == 3
    assert not res[2].valid and res[2].done and not res[2].obs.any()
    with pytest.raises(ValueError, match="invalid"):
        res[2].project([0], ticks=5)
    with pytest.raises(ValueError, match="chainable=False"):
        res[0].project([0], ticks=5)

    # s1 was NOT mutated by branching: branching again yields identical results
    res_again = s1.project([2, 3], ticks=15, chainable=False)
    assert np.array_equal(res_again.obs, res.obs[:2])

    # Validation checks: ticks, batch size, seat ownership, live fork cap
    with pytest.raises(ValueError):
        oracle.project(0, 0, [0], ticks=0)
    with pytest.raises(ValueError):
        oracle.project(0, 0, [0], ticks=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        oracle.project(0, 0, [0], ticks=201)
    with pytest.raises(ValueError):
        oracle.project(0, 0, [0] * 9, ticks=5)
    with pytest.raises(PermissionError):
        oracle.project(0, 1, [0], ticks=5)
    with pytest.raises(PermissionError):
        oracle.project(1, 0, [0], ticks=5)

    # Exceeding max_live_forks=4 (1 already used by s1 -> +4 fails)
    with pytest.raises(ValueError, match="live fork limit"):
        s1.project([0, 0, 0, 0], ticks=5, chainable=True)

    # Ending the turn immediately invalidates saved s1
    oracle._set_allowed(())
    assert not s1.chainable
    with pytest.raises(PermissionError, match="stale"):
        s1.project([0], ticks=5)
    with pytest.raises(PermissionError):
        oracle.project(0, 0, [0], ticks=5)

    # Early done captures terminal obs (never autoreset tick 0) and blocks further chaining
    oracle._set_allowed([(0, 0)])
    v._done_at[0] = 10
    term = oracle.project(0, 0, [0, 3], ticks=30)[0]
    assert term.done and term.tick == 10 and term.obs[0] == 10 and not term.chainable
    with pytest.raises(ValueError, match="finished"):
        term.project([0], ticks=5)

    oracle.close()
    assert all(s.closed for s in created)
    with pytest.raises(RuntimeError, match="closed"):
        oracle.project(0, 0, [0], ticks=5)


# ---------------------------------------------------------------------------
# Real crforge integration & anti-exploit / anti-leak tests
# ---------------------------------------------------------------------------


def _crforge_paths():
    try:
        import crforge_env  # noqa: F401

        return auto_detect_crforge()
    except Exception:
        return None


_CRFORGE = _crforge_paths()
requires_crforge = pytest.mark.skipif(
    _CRFORGE is None, reason="crforge_env or local crforge install/tables unavailable"
)

DECK_HOG26 = [
    "HogRider",
    "Musketeer",
    "IceGolemite",
    "Skeletons",
    "IceSpirits",
    "Cannon",
    "Fireball",
    "Log",
]
DECK_ALT_A = [
    "Golem",
    "DarkWitch",
    "BabyDragon",
    "MegaMinion",
    "MiniPekka",
    "Lightning",
    "Tornado",
    "Zap",
]
DECK_ALT_B = [
    "GoblinBarrel",
    "Princess",
    "Knight",
    "GoblinGang",
    "InfernoTower",
    "Rocket",
    "IceSpirits",
    "Log",
]


def _make_live_vector(count: int = 1, max_ticks: int | None = None):
    from crforge_env import LadderConfig, VectorBattle

    install, tables = _CRFORGE
    cfg = LadderConfig(
        decision_ticks=5,
        level=11,
        tower_level=11,
        mask_version=2,
        max_ticks=max_ticks,
    )
    return VectorBattle(count, 1, install=install, tables=tables, config=cfg), install, tables


def _first_legal_play(v, env: int, seat: int, card_name: str | None = None) -> int | None:
    s = v.schema
    obs = v.observations[env, seat]
    mask = v.masks[env, seat]
    hand_idxs = s.header["hand_card"]
    for slot in range(4):
        cid = int(obs[hand_idxs[slot]])
        if card_name is not None and (cid < 0 or v.vocabulary[cid] != card_name):
            continue
        base = int(s.play(slot, 0, 0))
        rel = np.flatnonzero(mask[base : base + 576])
        if rel.size:
            return int(base + rel[len(rel) // 2])
    return None


def _legal_tiles_for_any_slot(v_or_obs, mask, schema, k: int = 8) -> list[int]:
    for slot in range(4):
        base = int(schema.play(slot, 0, 0))
        rel = np.flatnonzero(mask[base : base + 576])
        if rel.size >= k:
            # Spread across the legal tiles so placements are distinct
            picks = np.linspace(0, rel.size - 1, k, dtype=int)
            return [int(base + rel[p]) for p in picks]
    return []


@requires_crforge
def test_crforge_inflight_own_move_lands_in_projection():
    """Requirement 1: an already-sent own move still mid-deploy lands at its normal tick."""
    v_play, install, tables = _make_live_vector(1)
    v_wait, _, _ = _make_live_vector(1)
    try:
        v_play.reset([101], DECK_HOG26, DECK_HOG26)
        v_wait.reset([101], DECK_HOG26, DECK_HOG26)
        # Advance until seat 0 has a legal card play
        play_act = None
        for _ in range(40):
            play_act = _first_legal_play(v_play, 0, 0)
            if play_act is not None:
                break
            v_play.step(np.zeros((1, 2), dtype=np.int32))
            v_wait.step(np.zeros((1, 2), dtype=np.int32))
        assert play_act is not None

        # Seat 0 sends `play_act` in v_play (enters 20-tick command delay queue); WAIT in v_wait
        v_play.step(np.array([[play_act, 0]], dtype=np.int32))
        v_wait.step(np.zeros((1, 2), dtype=np.int32))

        # Verify own move is still pending (in-flight) at t + 5
        pend_idx = v_play.schema.header["pending_count"][0]
        assert int(v_play.observations[0, 0, pend_idx]) >= 1

        # Project WAIT for 30 ticks (1.5 s): own in-flight move must land during projection
        oracle_play = PublicLookahead(v_play, reseed=777, install=install, tables=tables)
        oracle_wait = PublicLookahead(v_wait, reseed=777, install=install, tables=tables)
        try:
            s_play = oracle_play.project(0, 0, ticks=30)[0]
            s_wait = oracle_wait.project(0, 0, ticks=30)[0]
            assert s_play.valid and not s_play.done
            assert int(s_play.obs[pend_idx]) == 0
            # The landed card must change the arena compared to never playing it
            assert not np.array_equal(s_play.obs, s_wait.obs)

            # And must match advancing the ground-truth v_play with WAIT for 30 ticks
            # (with matching seed/no RNG card played — compare entity count & elixir)
            elixir_idx = v_play.schema.header["elixir"][0]
            ent_idx = v_play.schema.header["entity_count"][0]
            for _ in range(6):
                v_play.step(np.zeros((1, 2), dtype=np.int32))
            assert int(s_play.obs[elixir_idx]) == int(v_play.observations[0, 0, elixir_idx])
            assert int(s_play.obs[ent_idx]) == int(v_play.observations[0, 0, ent_idx])
        finally:
            oracle_play.close()
            oracle_wait.close()
    finally:
        v_play.close()
        v_wait.close()


@requires_crforge
def test_crforge_post_delay_legality_and_independent_8x_batch_and_immutability():
    """Requirements 2, 3, 4: no-action rollout, legality checked at s1, 8x independent batching."""
    v, install, tables = _make_live_vector(1)
    try:
        v.reset([202], DECK_HOG26, DECK_HOG26)
        s = v.schema
        # Advance until seat 0 can play a card (spends elixir) so a 4-cost card becomes
        # temporarily unaffordable right before crossing back over its cost.
        play_act = None
        for _ in range(40):
            play_act = _first_legal_play(v, 0, 0)
            if play_act is not None:
                break
            v.step(np.zeros((1, 2), dtype=np.int32))
        assert play_act is not None
        v.step(np.array([[play_act, 0]], dtype=np.int32))

        # Step until there is a slot that is ILLEGAL now (t=0) but becomes LEGAL within 20 ticks
        target_act = None
        delay_ticks = None
        for _ in range(120):
            cur_mask = v.masks[0, 0]
            # Find an action currently illegal in one of the 4 hand slots
            oracle_probe = PublicLookahead(v, reseed=555, install=install, tables=tables)
            try:
                s_future = oracle_probe.project(0, 0, ticks=20, chainable=False)[0]
                newly_legal = np.flatnonzero((cur_mask == 0) & (s_future.mask != 0))
                if newly_legal.size:
                    target_act = int(newly_legal[0])
                    delay_ticks = 20
                    break
            finally:
                oracle_probe.close()
            v.step(np.zeros((1, 2), dtype=np.int32))

        assert target_act is not None and delay_ticks is not None
        assert v.masks[0, 0, target_act] == 0  # illegal at t=0

        oracle = PublicLookahead(v, reseed=888, install=install, tables=tables)
        try:
            # At t=0, target_act is flagged invalid
            at_t0 = oracle.project(0, 0, [target_act], ticks=20, chainable=False)
            assert at_t0.valid.tolist() == [False]

            # Step 1: advance delay_ticks with WAIT -> target_act becomes legal at s1!
            s1 = oracle.project(0, 0, ticks=delay_ticks)[0]
            assert s1.valid and not s1.done
            assert s1.obs.shape == (s.seat_ints,)
            assert s1.mask.shape == (s.actions,)
            assert s1.mask[target_act] == 1

            # Step 2: test target_act + 7 more distinct tiles (8 total) over 8 s (160 ticks)
            cands = [target_act]
            more = _legal_tiles_for_any_slot(s1.obs, s1.mask, s, k=16)
            for a in more:
                if a not in cands:
                    cands.append(a)
                if len(cands) == 8:
                    break
            assert len(cands) == 8

            batch = s1.project(cands, ticks=160, chainable=False)
            assert len(batch) == 8
            assert batch.valid.all()
            assert all(st.tick == s1.tick + 160 for st in batch)

            # Confirm distinct placements produce distinct resulting board states
            unique_hashes = {st.obs.tobytes() for st in batch}
            assert len(unique_hashes) >= 4

            # Confirm independence & s1 immutability: running candidate 0 and candidate 7 alone
            # from s1 matches their batched results (with same RNG seed reset via fresh oracle)
            o_single = PublicLookahead(v, reseed=888, install=install, tables=tables)
            try:
                s1_b = o_single.project(0, 0, ticks=delay_ticks)[0]
                assert np.array_equal(s1_b.obs, s1.obs)
                assert np.array_equal(s1_b.mask, s1.mask)
                solo0 = s1_b.project([cands[0]], ticks=160, chainable=False)[0]
                assert np.array_equal(solo0.obs, batch[0].obs)
                assert np.array_equal(solo0.mask, batch[0].mask)
            finally:
                o_single.close()
        finally:
            oracle.close()
    finally:
        v.close()


@requires_crforge
def test_crforge_parity_with_ground_truth_battle():
    """2-step chain (WAIT 5 ticks -> play -> 160 ticks) matches an independent crforge battle."""
    v_src, install, tables = _make_live_vector(1)
    v_ref, _, _ = _make_live_vector(1)
    try:
        v_src.reset([303], DECK_HOG26, DECK_HOG26)
        v_ref.reset([303], DECK_HOG26, DECK_HOG26)
        for _ in range(35):
            v_src.step(np.zeros((1, 2), dtype=np.int32))
            v_ref.step(np.zeros((1, 2), dtype=np.int32))

        oracle = PublicLookahead(v_src, reseed=999, install=install, tables=tables)
        try:
            s1 = oracle.project(0, 0, ticks=5)[0]
            act = _legal_tiles_for_any_slot(s1.obs, s1.mask, v_src.schema, k=1)[0]
            s2 = s1.project([act], ticks=160, chainable=False)[0]

            # Drive v_ref with exact same sequence: WAIT (5 ticks), then act, then 155 ticks WAIT
            v_ref.step(np.zeros((1, 2), dtype=np.int32))
            assert np.array_equal(s1.obs, v_ref.observations[0, 0])
            assert np.array_equal(s1.mask, v_ref.masks[0, 0])

            v_ref.step(np.array([[act, 0]], dtype=np.int32))
            for _ in range(31):
                v_ref.step(np.zeros((1, 2), dtype=np.int32))

            assert s2.tick == int(v_ref.infos[0, v_ref.schema.info["tick"]])
            assert np.array_equal(s2.obs, v_ref.observations[0, 0])
            assert np.array_equal(s2.mask, v_ref.masks[0, 0])
        finally:
            oracle.close()
    finally:
        v_src.close()
        v_ref.close()


@requires_crforge
def test_crforge_early_done_captures_terminal_state_without_autoreset_leak():
    """Projecting past match end returns done=True terminal obs and never leaks an autoreset."""
    # Short max_ticks=60 guarantees the match ends mid-projection during a 100-tick rollout
    v, install, tables = _make_live_vector(1, max_ticks=60)
    try:
        v.reset([404], DECK_HOG26, DECK_ALT_A)
        for _ in range(6):  # tick = 30
            v.step(np.zeros((1, 2), dtype=np.int32))
        assert not v.dones[0]

        oracle = PublicLookahead(v, reseed=42, install=install, tables=tables)
        try:
            res = oracle.project(0, 0, [0], ticks=100)
            st = res[0]
            assert st.valid and st.done and not st.chainable
            assert st.tick == 60  # terminal tick preserved (NOT autoreset back to 0!)
            with pytest.raises(ValueError, match="finished"):
                st.project([0], ticks=5)
        finally:
            oracle.close()
    finally:
        v.close()


@requires_crforge
def test_antileak_hidden_enemy_inflight_command_invariance():
    """CRITICAL ANTI-LEAK TEST: enemy's unseen in-flight command must NOT affect projection."""
    v_a, install, tables = _make_live_vector(1)
    v_b, _, _ = _make_live_vector(1)
    try:
        v_a.reset([505], DECK_HOG26, DECK_HOG26)
        v_b.reset([505], DECK_HOG26, DECK_HOG26)

        # Advance identically until seat 1 (enemy) has a legal card play
        enemy_act = None
        for _ in range(40):
            enemy_act = _first_legal_play(v_b, 0, 1)
            if enemy_act is not None:
                break
            v_a.step(np.zeros((1, 2), dtype=np.int32))
            v_b.step(np.zeros((1, 2), dtype=np.int32))
        assert enemy_act is not None

        # On this decision: in v_a enemy plays WAIT; in v_b enemy queues `enemy_act`
        # (enters 20-tick server/deploy queue -> completely hidden from seat 0 at t + 5!)
        v_a.step(np.zeros((1, 2), dtype=np.int32))
        v_b.step(np.array([[0, enemy_act]], dtype=np.int32))

        # Precondition 1: seat 0's live observation and mask are genuinely identical right now
        assert np.array_equal(v_a.observations[0, 0], v_b.observations[0, 0])
        assert np.array_equal(v_a.masks[0, 0], v_b.masks[0, 0])

        # Run identical 2-step chained projections from seat 0 on both battles
        oracle_a = PublicLookahead(v_a, reseed=1337, install=install, tables=tables)
        oracle_b = PublicLookahead(v_b, reseed=1337, install=install, tables=tables)
        try:
            s1_a = oracle_a.project(0, 0, ticks=5)[0]
            s1_b = oracle_b.project(0, 0, ticks=5)[0]
            assert np.array_equal(s1_a.obs, s1_b.obs)
            assert np.array_equal(s1_a.mask, s1_b.mask)

            cands = _legal_tiles_for_any_slot(s1_a.obs, s1_a.mask, v_a.schema, k=8)
            assert len(cands) == 8
            r_a = s1_a.project(cands, ticks=160, chainable=False)
            r_b = s1_b.project(cands, ticks=160, chainable=False)

            assert np.array_equal(r_a.obs, r_b.obs)
            assert np.array_equal(r_a.mask, r_b.mask)
            assert np.array_equal(r_a.done, r_b.done)
        finally:
            oracle_a.close()
            oracle_b.close()

        # Precondition 2 (sanity check that enemy_act really WAS queued in v_b):
        # Stepping the real battles 30 ticks forward makes them diverge once enemy_act lands!
        for _ in range(6):
            v_a.step(np.zeros((1, 2), dtype=np.int32))
            v_b.step(np.zeros((1, 2), dtype=np.int32))
        assert not np.array_equal(v_a.observations[0, 0], v_b.observations[0, 0])
    finally:
        v_a.close()
        v_b.close()


@requires_crforge
def test_antileak_hidden_enemy_hand_and_deck_invariance():
    """CRITICAL ANTI-LEAK TEST: completely different unseen enemy decks produce identical projections."""
    v_a, install, tables = _make_live_vector(1)
    v_b, _, _ = _make_live_vector(1)
    try:
        # Seat 0 has identical deck & seed; Seat 1 has completely different unseen decks
        v_a.reset([606], DECK_HOG26, DECK_ALT_A)
        v_b.reset([606], DECK_HOG26, DECK_ALT_B)

        for _ in range(35):
            v_a.step(np.zeros((1, 2), dtype=np.int32))
            v_b.step(np.zeros((1, 2), dtype=np.int32))

        assert np.array_equal(v_a.observations[0, 0], v_b.observations[0, 0])
        assert np.array_equal(v_a.masks[0, 0], v_b.masks[0, 0])

        oracle_a = PublicLookahead(v_a, reseed=2468, install=install, tables=tables)
        oracle_b = PublicLookahead(v_b, reseed=2468, install=install, tables=tables)
        try:
            s1_a = oracle_a.project(0, 0, ticks=5)[0]
            s1_b = oracle_b.project(0, 0, ticks=5)[0]
            assert np.array_equal(s1_a.obs, s1_b.obs)
            assert np.array_equal(s1_a.mask, s1_b.mask)

            cands = _legal_tiles_for_any_slot(s1_a.obs, s1_a.mask, v_a.schema, k=8)
            r_a = s1_a.project(cands, ticks=160, chainable=False)
            r_b = s1_b.project(cands, ticks=160, chainable=False)

            assert np.array_equal(r_a.obs, r_b.obs)
            assert np.array_equal(r_a.mask, r_b.mask)
            assert np.array_equal(r_a.done, r_b.done)
        finally:
            oracle_a.close()
            oracle_b.close()
    finally:
        v_a.close()
        v_b.close()


@requires_crforge
def test_antileak_live_battle_and_rng_isolation():
    """CRITICAL ANTI-LEAK TEST: projecting never mutates live battle or peeks at live RNG."""
    # Part 1: zero mutation / zero RNG perturbation on live battle
    v_clean, install, tables = _make_live_vector(1)
    v_probed, _, _ = _make_live_vector(1)
    try:
        v_clean.reset([707], DECK_HOG26, DECK_ALT_A)
        v_probed.reset([707], DECK_HOG26, DECK_ALT_A)
        oracle = PublicLookahead(v_probed, reseed=31415, install=install, tables=tables)
        try:
            for step_i in range(40):
                if step_i in (15, 25, 35):
                    s1 = oracle.project(0, 0, ticks=5)[0]
                    cands = _legal_tiles_for_any_slot(s1.obs, s1.mask, v_probed.schema, k=4)
                    if cands:
                        s1.project(cands, ticks=80, chainable=False)
                a0 = _first_legal_play(v_clean, 0, 0) if step_i == 20 else 0
                a1 = _first_legal_play(v_clean, 0, 1) if step_i == 22 else 0
                acts = np.array([[a0 or 0, a1 or 0]], dtype=np.int32)
                v_clean.step(acts)
                v_probed.step(acts)
                assert np.array_equal(v_clean.observations, v_probed.observations)
                assert np.array_equal(v_clean.masks, v_probed.masks)
                assert np.array_equal(v_clean.infos, v_probed.infos)
        finally:
            oracle.close()
    finally:
        v_clean.close()
        v_probed.close()

    # Part 2: zero peeking into real battle's future RNG (verify battle RNG state directly!)
    v_s1, install, tables = _make_live_vector(1)
    try:
        v_s1.reset([11111], DECK_HOG26, DECK_HOG26)
        for _ in range(25):
            v_s1.step(np.zeros((1, 2), dtype=np.int32))

        live_rng_before = int(v_s1._env.env(0).battle().getWorld().getRandom().getState())

        o1 = PublicLookahead(v_s1, reseed=1001, install=install, tables=tables)
        o1_dup = PublicLookahead(v_s1, reseed=1001, install=install, tables=tables)
        o2 = PublicLookahead(v_s1, reseed=2002, install=install, tables=tables)
        try:
            s1_a = o1.project(0, 0, ticks=5)[0]
            s1_a_dup = o1_dup.project(0, 0, ticks=5)[0]
            s1_b = o2.project(0, 0, ticks=5)[0]
            assert np.array_equal(s1_a.obs, s1_a_dup.obs)

            # Inspect each held fork's battle RNG state: must match for identical reseeds,
            # differ for different reseeds, and differ from the live battle's own RNG state!
            rng_a = int(o1._PublicLookahead__holders._env.env(0).battle().getWorld().getRandom().getState())
            rng_a_dup = int(o1_dup._PublicLookahead__holders._env.env(0).battle().getWorld().getRandom().getState())
            rng_b = int(o2._PublicLookahead__holders._env.env(0).battle().getWorld().getRandom().getState())
            live_rng_after = int(v_s1._env.env(0).battle().getWorld().getRandom().getState())

            assert live_rng_after == live_rng_before  # live RNG untouched
            assert rng_a == rng_a_dup                 # deterministic for same reseed
            assert rng_a != rng_b                     # reseed drives fork RNG
            assert rng_a != live_rng_before           # isolated from live battle RNG
            assert rng_b != live_rng_before
        finally:
            o1.close()
            o1_dup.close()
            o2.close()
    finally:
        v_s1.close()


@requires_crforge
def test_runner_lookahead_bot_stale_handle_and_deadline_metering():
    """Runner integration: project() works in SingleGameBot, enforces stale-handle & deadline_ms."""
    install, tables = _CRFORGE
    stale_errors: list[str] = []

    class _TwoStepPlannerBot(tb.SingleGameBot):
        needs_oracle = True

        def __init__(self, ticks_step2: int = 80):
            super().__init__()
            self.ticks_step2 = ticks_step2
            self.saved_handle = None
            self.step_count = 0

        def new_player(self, env, seat, game):
            return {"steps": 0}

        def player_act(self, player, env, seat) -> int:
            player["steps"] += 1
            self.step_count += 1
            # Verify any handle saved from the previous decision is now rejected
            if self.saved_handle is not None:
                try:
                    self.saved_handle.project([0], ticks=5, chainable=False)
                except PermissionError as exc:
                    stale_errors.append(str(exc))
                else:
                    raise AssertionError("stale PublicState was NOT rejected on next turn!")
                self.saved_handle = None

            # Only run heavy lookahead on a few decisions (after start cooldown) so test stays fast
            if player["steps"] in (25, 26, 27):
                s1 = self.oracle.project(env, seat, ticks=5)[0]
                self.saved_handle = s1
                cands = _legal_tiles_for_any_slot(s1.obs, s1.mask, self.vector.schema, k=4)
                if cands:
                    batch = s1.project(cands, ticks=self.ticks_step2, chainable=False)
                    assert batch.valid.all()
                    return int(cands[0])
            return 0

    class _WaitBot(tb.SingleGameBot):
        def new_player(self, env, seat, game):
            return None

        def player_act(self, player, env, seat) -> int:
            return 0

    deck_entry = {
        "id": 1,
        "crforge": {"cards": DECK_HOG26, "forms": ["normal"] * 8, "tower": "King_PrincessTowers"},
    }
    pool = Decks([deck_entry])
    roster = {
        "bots": [
            {"id": "planner", "bot": _TwoStepPlannerBot(ticks_step2=160)},
            {"id": "waiter", "bot": _WaitBot()},
        ]
    }
    specs = [
        GameSpec(
            run="test_la",
            game="planner~waiter#0/g0",
            matchup="planner~waiter#0",
            pair=("planner", "waiter"),
            seed=909,
            seats=("planner", "waiter"),
            decks=(1, 1),
        )
    ]

    # Tight deadline_ms=1.0 guarantees the 4 x 160-tick lookahead trips `late` forfeit
    res = play(
        specs,
        roster,
        pool,
        install=install,
        tables=tables,
        out_path=None,
        envs=1,
        deadline_ms=1.0,
        return_records=True,
    )
    assert res["played"] == 1
    rec = res["records"][0]
    assert rec["bot_errors"] == [0, 0]
    assert len(stale_errors) >= 1  # saved handle from previous decision was rejected
    assert rec["late"][0] >= 1     # lookahead wall-clock time counted against deadline_ms
    assert rec["latency_ms"][0]["max"] > 1.0
    assert res["bots"]["planner"]["needs_oracle"] is True


def test_lookahead_badge_in_html_report_and_adapter_kwargs(tmp_path):
    from towerbench.bots.refs import build_reference_roster_entry
    from towerbench.plotting import build_report_html

    base_summary = {
        "bot": "my_planner:make",
        "snapshot_id": "17.456.261213-test",
        "game_data": "17.456.261213",
        "card_level": 11,
        "mode": "generalist",
        "mode_detail": "20 meta decks",
        "total_clean_games": 10,
        "elo": 1550.0,
        "meta_win_rate": 0.6,
        "per_opponent": {},
        "reference_elos": {},
        "runtime": {"latency_p50_ms": 42.0, "hangs": 0, "illegal_actions": 0, "bot_errors": 0, "faults": 0},
    }
    html_plain = build_report_html({**base_summary, "needs_oracle": False}, tmp_path)
    html_la = build_report_html({**base_summary, "needs_oracle": True}, tmp_path)
    assert 'class="badge-lookahead"' not in html_plain
    assert 'class="badge-lookahead">Lookahead<' in html_la
    assert "PublicLookahead" in html_la

    # Verify adapter_kwargs forwarding in build_reference_roster_entry
    seen = {}

    def _dummy_make(**kw):
        seen.update(kw)
        return tb.from_fn(lambda obs, mask: 0)

    import sys
    import types

    mod = types.ModuleType("_tb_dummy_ref_mod")
    mod.make = _dummy_make
    sys.modules["_tb_dummy_ref_mod"] = mod
    try:
        build_reference_roster_entry(
            {
                "id": "future-model",
                "adapter": "_tb_dummy_ref_mod:make",
                "weights_url": "https://example.invalid/model.onnx",
                "weights_sha256": "abc",
                "adapter_kwargs": {"scale_mode": "king_ratio", "delay_decisions": 1},
            },
            tables=tmp_path,
        )
    finally:
        sys.modules.pop("_tb_dummy_ref_mod", None)
    assert seen["scale_mode"] == "king_ratio"
    assert seen["delay_decisions"] == 1

    # Verify interactive CLI opponent selector pre-selects auto bracket, toggles, and supports presets
    import io
    from towerbench.sdk_cli import select_opponents_interactive

    roster_info = {
        "snapshot_id": "17.456.261213-test",
        "source": "live",
        "opponents": [
            {"id": "cr-general-model", "snapshot_elo": 1681.0, "runtime": "onnxruntime", "status": "active", "default": True, "cached": True, "runnable": True},
            {"id": "golemsmash-v3", "snapshot_elo": 1610.0, "runtime": "onnxruntime", "status": "active", "default": False, "cached": True, "runnable": True},
            {"id": "golemsmash-v1", "snapshot_elo": 1529.0, "runtime": "onnxruntime", "status": "active", "default": True, "cached": True, "runnable": True},
            {"id": "kylmaro-u280", "snapshot_elo": 1415.0, "runtime": "torch", "status": "active", "default": True, "cached": True, "runnable": True},
            {"id": "crrl-ppo-724m-v1", "snapshot_elo": 1339.0, "runtime": "torch", "status": "withdrawn", "default": False, "cached": True, "runnable": False},
        ],
    }
    picked = select_opponents_interactive(roster_info, stdin=io.StringIO("2\n\n"), stdout=io.StringIO())
    assert picked == ["cr-general-model", "golemsmash-v3", "golemsmash-v1", "kylmaro-u280"]
    picked_onnx = select_opponents_interactive(roster_info, stdin=io.StringIO("onnx\n\n"), stdout=io.StringIO())
    assert picked_onnx == ["cr-general-model", "golemsmash-v3", "golemsmash-v1"]
    assert select_opponents_interactive(roster_info, stdin=io.StringIO("q\n"), stdout=io.StringIO()) is None


@requires_crforge
def test_opponent_deck_generalist_vs_specialist():
    """Evaluator and head_to_head support pinning opponent_deck while keeping candidate generalist."""
    import argparse
    from towerbench.sdk_cli import add_sdk_subcommands

    install, tables = _CRFORGE
    # 1. CLI parser accepts --opponent-deck
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_sdk_subcommands(sub)
    parsed = ap.parse_args(["eval", "--bot", "a:b", "--opponent-deck", "golem"])
    assert parsed.opponent_deck == "golem"

    # 2. Evaluator with candidate generalist (deck=None) and opponent specialist (pool slug "golem")
    waiter = tb.from_fn(lambda obs, mask: 0)
    ev = tb.Evaluator(
        deck=None,
        opponent_deck="golem",
        opponents={"opp_spec": waiter},
        games=6,
        seed=42,
        install=install,
        tables=tables,
        envs=2,
        offline=True,
    )
    assert ev.user_deck is None
    assert ev.opponent_deck is not None
    assert "__opp_deck__" in ev.pool
    # Every paired game pins opp_spec to __opp_deck__ while __cand__ draws from the meta deck pool
    cand_decks_seen = set()
    for sp in ev._schedule_specs:
        if sp.seats == ("__cand__", "opp_spec"):
            assert sp.decks[1] == "__opp_deck__"
            assert sp.decks[0] != "__opp_deck__"
            cand_decks_seen.add(sp.decks[0])
        else:
            assert sp.seats == ("opp_spec", "__cand__")
            assert sp.decks[0] == "__opp_deck__"
            assert sp.decks[1] != "__opp_deck__"
            cand_decks_seen.add(sp.decks[1])
    assert len(cand_decks_seen) >= 2

    res = ev.evaluate(waiter, name="gen_cand")
    assert res.data["mode"] == "generalist"
    assert "vs opponent:" in res.data["mode_detail"]
    assert res.data["opponent_deck"] is not None
    assert res.data["calibrated"] is False
    assert res.data["elo"] is None

    # 3. head_to_head also supports opponent_deck (custom dict) while candidate stays generalist
    h2h = tb.head_to_head(
        waiter,
        waiter,
        opponent_deck={"name": "hog26", "cards": list(DECK_HOG26)},
        games=2,
        seed=42,
        install=install,
        tables=tables,
        envs=2,
        offline=True,
        include_no_contest=True,
    )
    assert h2h.data["deck"] is None
    assert h2h.data["opponent_deck"] is not None
    assert h2h.data["games"] == 2


@requires_crforge
def test_crforge_standalone_oracle_fallback_and_backwards_compat():
    """PublicLookahead(v) works without install/tables kwargs and keeps sweep()/idle() intact."""
    v, _, _ = _make_live_vector(1)
    try:
        v.reset([1212], DECK_HOG26, DECK_HOG26)
        for _ in range(35):
            v.step(np.zeros((1, 2), dtype=np.int32))
        oracle = PublicLookahead(v, reseed=55)
        try:
            idle_p = oracle.idle(0, 0)
            assert idle_p.after20.shape == (1, v.schema.seat_ints)
            assert idle_p.after60.shape == (1, v.schema.seat_ints)
            s1 = oracle.project(0, 0, ticks=5)[0]
            assert s1.valid and not s1.done and s1.tick == int(v.infos[0, v.schema.info["tick"]]) + 5
            s2 = s1.project([0], ticks=20, chainable=False)[0]
            assert s2.valid and s2.tick == s1.tick + 20
        finally:
            oracle.close()
    finally:
        v.close()
