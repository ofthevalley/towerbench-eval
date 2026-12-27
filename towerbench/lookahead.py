"""Restricted public-state projections for models that require short-horizon effects.

A bot receives candidate observations only: never a battle handle, the original battle seed,
or the real battle's future random stream. crforge withdraws unseen opponent commands on every
seat fork and reseeds every projection fork.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
from time import perf_counter

import numpy as np


MAX_PROJECT_TICKS = 7200
"""Hard upper bound on ticks per project() call (6 minutes = regulation + max overtime)."""
MAX_PROJECT_BATCH = 64
"""Maximum candidate actions per project() call."""
MAX_LIVE_FORKS = 128
"""Maximum chainable PublicState forks held alive in a single decision turn."""
_WORKER_CACHE_MAX = 12
"""Maximum distinct worker batch sizes kept open per PublicLookahead instance."""


@dataclass(frozen=True)
class Projection:
    before: np.ndarray
    after20: np.ndarray
    after60: np.ndarray
    actions: np.ndarray
    seconds20: float
    seconds60: float

    @property
    def seconds(self) -> float:
        return self.seconds20 + self.seconds60


def _ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def _default_oracle_threads() -> int:
    """Resolve safe JVM thread count for lookahead rollouts without oversubscribing allocated cores."""
    env_val = os.environ.get("TB_ORACLE_THREADS")
    if env_val is not None and env_val.strip():
        return max(1, int(env_val))
    avail: int | None = None
    nslots = os.environ.get("NSLOTS")
    if nslots and nslots.strip().isdigit():
        avail = max(1, int(nslots))
    if avail is None:
        try:
            avail = max(1, len(os.sched_getaffinity(0)))
        except AttributeError:
            avail = max(1, os.cpu_count() or 1)
    return max(1, min(avail, 4))


def _dummy_deck(v) -> list[str]:
    """Return 8 deterministic valid deck card names from ``v`` to initialize scratch worker RNGs."""
    vocab = getattr(v, "vocabulary", None) or []
    card_types = v.card_types() if hasattr(v, "card_types") else {}
    ids = sorted(card_types.keys())
    if len(ids) >= 8 and vocab:
        return [vocab[cid] for cid in ids[:8]]
    if len(vocab) >= 8:
        return list(vocab[:8])
    raise RuntimeError("cannot determine a dummy deck from vector vocabulary")


def _build_sibling_vector(v, count: int, threads: int, install=None, tables=None):
    """Build a private Ladder VectorBattle on the exact same tables and config as ``v``."""
    from crforge_env import LadderConfig, VectorBattle

    cfg_d = (getattr(v, "metadata", None) or {}).get("config") or {}
    cfg = LadderConfig(
        decision_ticks=cfg_d.get("decision_ticks"),
        level=cfg_d.get("level"),
        tower_level=cfg_d.get("tower_level"),
        max_ticks=cfg_d.get("max_ticks"),
        mask_version=getattr(v, "mask_version", None),
        arena=cfg_d.get("arena"),
    )
    if install is not None and tables is not None:
        return VectorBattle(count, threads, install=install, tables=tables, config=cfg, fields=False)

    # Fallback when PublicLookahead(v) was created directly on a live VectorBattle without paths:
    # construct a sibling VectorBattle bound to v's already-loaded Java GameTables.
    game_tables = getattr(v, "_tables", None)
    if game_tables is None:
        raise RuntimeError(
            "PublicLookahead.project() requires a ladder crforge VectorBattle (or install/tables paths)"
        )
    import json
    from crforge_env import _jvm
    from crforge_env.schema import Codes, Schema
    from crforge_env.vector import _view

    vector_env = _jvm.java_class("org.crforge.env.VectorEnv")
    out = VectorBattle.__new__(VectorBattle)
    out._illegal_argument = _jvm.java_class("java.lang.IllegalArgumentException")
    out._tables = game_tables
    out._vocabulary = vector_env.vocabulary(game_tables)
    out._env = vector_env.ladder(game_tables, VectorBattle._java_config(cfg), int(count), int(threads), False)
    out.engine = "ladder"
    out.count = int(count)
    out.threads = int(out._env.threads())
    out.metadata = json.loads(str(out._env.metadataJson()))
    out.schema = Schema(out.metadata, Codes.from_java())
    mv = out.metadata.get("mask_version")
    out.mask_version = None if mv is None else int(mv)
    iv = out.metadata.get("id_version")
    out.id_version = None if iv is None else int(iv)
    vocab = out.metadata["vocabulary"]
    out.vocabulary = list(vocab["names"])
    out.data_version = vocab["data_version"]
    out.content_sha = vocab["content_sha"]
    out.vocabulary_hash = vocab["hash"]
    out.vocabulary_size = len(out.vocabulary)
    out.buff_names = list(vocab["buff_names"])
    out.max_elixir = int(vocab["max_elixir"])
    out._ids = {name: i for i, name in enumerate(out.vocabulary)}
    s = out.schema
    out.observations = _view(out._env.observations(), np.int32).reshape(count, 2, s.seat_ints)
    out.masks = _view(out._env.masks(), np.uint8).reshape(count, 2, s.actions)
    out.actions = _view(out._env.actions(), np.int32).reshape(count, 2)
    out.rewards = _view(out._env.rewards(), np.float32).reshape(count, 2)
    out.dones = _view(out._env.dones(), np.uint8)
    out.infos = _view(out._env.infos(), np.int32).reshape(count, s.info_ints)
    out.fields = None
    out._closed = False
    return out


class PublicState:
    """Immutable, turn-scoped handle to a sanitized projected state.

    Exposes read-only ``obs`` and ``mask`` for the calling seat only, and supports chaining
    further projections via :meth:`project` within the same decision turn.
    """

    __slots__ = (
        "obs",
        "mask",
        "action",
        "valid",
        "done",
        "tick",
        "ticks",
        "seconds",
        "__oracle",
        "__gen",
        "__slot",
        "__seat",
    )

    def __init__(
        self,
        *,
        obs: np.ndarray,
        mask: np.ndarray,
        action: int,
        valid: bool,
        done: bool,
        tick: int,
        ticks: int,
        seconds: float,
        oracle: PublicLookahead,
        gen: int,
        slot: int | None,
        seat: int,
    ):
        object.__setattr__(self, "obs", _ro(obs))
        object.__setattr__(self, "mask", _ro(mask))
        object.__setattr__(self, "action", int(action))
        object.__setattr__(self, "valid", bool(valid))
        object.__setattr__(self, "done", bool(done))
        object.__setattr__(self, "tick", int(tick))
        object.__setattr__(self, "ticks", int(ticks))
        object.__setattr__(self, "seconds", float(seconds))
        object.__setattr__(self, "_PublicState__oracle", oracle)
        object.__setattr__(self, "_PublicState__gen", int(gen))
        object.__setattr__(self, "_PublicState__slot", slot)
        object.__setattr__(self, "_PublicState__seat", int(seat))

    def __setattr__(self, name: str, value) -> None:
        raise AttributeError(f"PublicState is immutable: cannot set {name!r}")

    @property
    def chainable(self) -> bool:
        """Whether this state can still be branched with :meth:`project`."""
        return (
            self.valid
            and not self.done
            and self.__slot is not None
            and self.__oracle._is_gen_live(self.__gen)
        )

    def project(
        self,
        actions: Sequence[int] | None = None,
        ticks: int = 20,
        *,
        chainable: bool = True,
    ) -> ProjectionBatch:
        """Branch one or more candidate actions in parallel from this projected state.

        Each action runs in an independent copy with the opponent always playing ``WAIT``.
        Legality is checked against ``self.mask`` (at this state, not at ``t = 0``).
        Pass ``actions=None`` (or ``[schema.wait]``) for a single no-action rollout.
        """
        return self.__oracle._project_from_state(
            gen=self.__gen,
            slot=self.__slot,
            seat=self.__seat,
            valid=self.valid,
            done=self.done,
            src_mask=self.mask,
            src_tick=self.tick,
            actions=actions,
            ticks=ticks,
            chainable=chainable,
        )

    def __repr__(self) -> str:
        return (
            f"PublicState(action={self.action}, valid={self.valid}, done={self.done}, "
            f"tick={self.tick}, ticks={self.ticks}, chainable={self.chainable})"
        )


class ProjectionBatch:
    """Sequence of independent :class:`PublicState` results from one batched ``project()`` call."""

    __slots__ = ("states", "obs", "mask", "actions", "valid", "done", "ticks", "seconds")

    def __init__(
        self,
        states: Sequence[PublicState],
        *,
        seat_ints: int,
        action_count: int,
        ticks: int,
        seconds: float,
    ):
        st = tuple(states)
        object.__setattr__(self, "states", st)
        if st:
            obs = np.stack([s.obs for s in st], axis=0).astype(np.int32, copy=False)
            mask = np.stack([s.mask for s in st], axis=0).astype(np.uint8, copy=False)
            actions = np.asarray([s.action for s in st], dtype=np.int32)
            valid = np.asarray([s.valid for s in st], dtype=bool)
            done = np.asarray([s.done for s in st], dtype=bool)
        else:
            obs = np.zeros((0, seat_ints), dtype=np.int32)
            mask = np.zeros((0, action_count), dtype=np.uint8)
            actions = np.zeros(0, dtype=np.int32)
            valid = np.zeros(0, dtype=bool)
            done = np.zeros(0, dtype=bool)
        object.__setattr__(self, "obs", _ro(obs))
        object.__setattr__(self, "mask", _ro(mask))
        object.__setattr__(self, "actions", _ro(actions))
        object.__setattr__(self, "valid", _ro(valid))
        object.__setattr__(self, "done", _ro(done))
        object.__setattr__(self, "ticks", int(ticks))
        object.__setattr__(self, "seconds", float(seconds))

    def __setattr__(self, name: str, value) -> None:
        raise AttributeError(f"ProjectionBatch is immutable: cannot set {name!r}")

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx):
        return self.states[idx]

    def __iter__(self) -> Iterator[PublicState]:
        return iter(self.states)

    def __repr__(self) -> str:
        return (
            f"ProjectionBatch(n={len(self.states)}, valid={int(self.valid.sum())}, "
            f"ticks={self.ticks}, ms={self.seconds * 1000.0:.2f})"
        )


class PublicLookahead:
    """Batched public lookahead restricted to the calling bot's own seats and legal actions."""

    def __init__(
        self,
        vector,
        *,
        reseed: int = 20261217,
        install: str | Path | None = None,
        tables: str | Path | None = None,
        threads: int | None = None,
        max_live_forks: int = MAX_LIVE_FORKS,
        max_batch: int = MAX_PROJECT_BATCH,
        max_ticks: int = MAX_PROJECT_TICKS,
        scratch_factory=None,
    ):
        self.__vector = vector
        self.__reseed = int(reseed)
        self.__vector.set_lookahead_reseed(self.__reseed)
        self.__allowed: set[tuple[int, int]] | None = None
        self.__install = install
        self.__tables = tables
        self.__threads = max(1, int(threads)) if threads is not None else _default_oracle_threads()
        self.__max_live_forks = max(1, int(max_live_forks))
        self.__max_batch = max(1, int(max_batch))
        self.__max_ticks = max(1, int(max_ticks))
        self.__scratch_factory = scratch_factory
        self.__rng = np.random.default_rng(self.__reseed & 0xFFFFFFFFFFFFFFFF)
        self.__gen = 0
        self.__closed = False
        self.__holders = None
        self.__holders_used = 0
        self.__workers: OrderedDict[int, object] = OrderedDict()

    def _set_allowed(self, pairs) -> None:
        """Restrict lookahead queries to the calling bot's currently active (env, seat) rows.

        Bumps the turn generation and clears all held chainable forks so handles saved from an
        earlier turn cannot be reused.
        """
        self.__allowed = {(int(e), int(s)) for e, s in pairs}
        self.__gen += 1
        self.__holders_used = 0

    def _is_gen_live(self, gen: int) -> bool:
        return (not self.__closed) and (gen == self.__gen)

    def _check_seat(self, index: int, seat: int) -> tuple[int, int]:
        if self.__closed:
            raise RuntimeError("PublicLookahead is closed")
        idx, st = int(index), int(seat)
        if st not in (0, 1):
            raise ValueError(f"seat must be 0 or 1, got {st}")
        if self.__allowed is not None and (idx, st) not in self.__allowed:
            raise PermissionError(
                f"lookahead denied for (env={idx}, seat={st}): bot may only query its own active seats"
            )
        return idx, st

    def close(self) -> None:
        """Close any lazily allocated scratch vectors and invalidate all live handles."""
        self.__closed = True
        self.__gen += 1
        self.__holders_used = 0
        if self.__holders is not None:
            close_fn = getattr(self.__holders, "close", None)
            if callable(close_fn):
                close_fn()
            self.__holders = None
        while self.__workers:
            _, w = self.__workers.popitem(last=False)
            close_fn = getattr(w, "close", None)
            if callable(close_fn):
                close_fn()

    def __make_scratch(self, count: int, threads: int, *, init_reset: bool):
        if self.__scratch_factory is not None:
            vec = self.__scratch_factory(count, threads)
        else:
            vec = _build_sibling_vector(
                self.__vector, count, threads, install=self.__install, tables=self.__tables
            )
        if init_reset and hasattr(vec, "reset"):
            deck = _dummy_deck(self.__vector)
            vec.reset(list(range(count)), deck, deck)
        return vec

    def __get_holders(self):
        if self.__holders is None:
            self.__holders = self.__make_scratch(self.__max_live_forks, 1, init_reset=False)
        return self.__holders

    def __get_worker(self, batch_size: int):
        w = self.__workers.get(batch_size)
        if w is not None:
            self.__workers.move_to_end(batch_size)
            return w
        while len(self.__workers) >= _WORKER_CACHE_MAX:
            _, old = self.__workers.popitem(last=False)
            close_fn = getattr(old, "close", None)
            if callable(close_fn):
                close_fn()
        threads = min(self.__threads, batch_size)
        w = self.__make_scratch(batch_size, threads, init_reset=True)
        self.__workers[batch_size] = w
        return w

    def __next_seeds(self, n: int) -> list[int]:
        return [int(x) for x in self.__rng.integers(1, 1 << 62, size=n, dtype=np.int64)]

    def _project_from_state(
        self,
        *,
        gen: int,
        slot: int | None,
        seat: int,
        valid: bool,
        done: bool,
        src_mask: np.ndarray,
        src_tick: int,
        actions: Sequence[int] | None,
        ticks: int,
        chainable: bool,
    ) -> ProjectionBatch:
        if self.__closed:
            raise RuntimeError("PublicLookahead is closed")
        if gen != self.__gen:
            raise PermissionError(
                "stale PublicState: projected states cannot be reused after the decision turn ends"
            )
        if not valid:
            raise ValueError("cannot project from an invalid PublicState")
        if done:
            raise ValueError("cannot project from a finished (done=True) PublicState")
        if slot is None or self.__holders is None:
            raise ValueError("PublicState is not chainable (created with chainable=False)")
        return self.__run_project(
            source=self.__holders,
            source_index=slot,
            seat=seat,
            src_mask=src_mask,
            src_tick=src_tick,
            actions=actions,
            ticks=ticks,
            chainable=chainable,
        )

    def project(
        self,
        index: int,
        seat: int,
        actions: Sequence[int] | None = None,
        ticks: int = 20,
        *,
        chainable: bool = True,
    ) -> ProjectionBatch:
        """Project one or more independent candidate actions forward by ``ticks`` ticks.

        - Each entry in ``actions`` runs in its own sanitized copy of battle ``index`` as ``seat``
          knows it (unseen enemy in-flight commands withdrawn, RNG reseeded).
        - The opponent always plays ``WAIT``; ``actions=None`` projects a single ``WAIT`` rollout.
        - Passing ``actions=[]`` returns an empty :class:`ProjectionBatch`.
        - Each returned :class:`PublicState` exposes read-only ``obs`` and ``mask`` for ``seat``
          and supports chaining ``state.project(...)`` within the same decision turn.
        """
        index, seat = self._check_seat(index, seat)
        v = self.__vector
        if hasattr(v, "dones") and int(v.dones[index]):
            raise ValueError(f"cannot project finished battle (env={index})")
        src_mask = np.asarray(v.masks[index, seat], dtype=np.uint8)
        tick_col = v.schema.info.get("tick") if hasattr(v.schema, "info") else None
        src_tick = int(v.infos[index, tick_col]) if (tick_col is not None and hasattr(v, "infos")) else 0
        return self.__run_project(
            source=v,
            source_index=index,
            seat=seat,
            src_mask=src_mask,
            src_tick=src_tick,
            actions=actions,
            ticks=ticks,
            chainable=chainable,
        )

    def __run_project(
        self,
        *,
        source,
        source_index: int,
        seat: int,
        src_mask: np.ndarray,
        src_tick: int,
        actions: Sequence[int] | None,
        ticks: int,
        chainable: bool,
    ) -> ProjectionBatch:
        if isinstance(ticks, bool) or not isinstance(ticks, (int, np.integer)):
            raise ValueError(f"ticks must be an integer, got {ticks!r}")
        ticks_i = int(ticks)
        if ticks_i < 1 or ticks_i > self.__max_ticks:
            raise ValueError(f"ticks must be in 1..{self.__max_ticks}, got {ticks_i}")

        v = self.__vector
        schema = v.schema
        wait_id = int(schema.wait)
        seat_ints = int(schema.seat_ints)
        n_actions = int(src_mask.shape[0])

        if actions is None:
            action_list = [wait_id]
        else:
            action_list = [int(a) for a in actions]

        if len(action_list) > self.__max_batch:
            raise ValueError(
                f"project() batch size {len(action_list)} exceeds limit {self.__max_batch}"
            )
        if not action_list:
            return ProjectionBatch(
                (), seat_ints=seat_ints, action_count=n_actions, ticks=ticks_i, seconds=0.0
            )

        valid_positions: list[int] = []
        valid_actions: list[int] = []
        for pos, act in enumerate(action_list):
            if 0 <= act < n_actions and int(src_mask[act]) != 0:
                valid_positions.append(pos)
                valid_actions.append(act)

        t0 = perf_counter()
        valid_results: dict[int, tuple[np.ndarray, np.ndarray, bool, int, int | None]] = {}

        if valid_actions:
            k_count = len(valid_actions)
            worker = self.__get_worker(k_count)
            targets = list(range(k_count))
            fork_seeds = self.__next_seeds(k_count)
            # Seat-scoped fork with fresh seeds strips unseen enemy in-flight commands and
            # isolates the fork from the live battle's future random draws.
            worker.fork_from(source, source_index, seat, targets, seeds=fork_seeds)

            info_map = schema.info
            tick_col = info_map["tick"]
            fault_col = info_map["fault"]
            start_tick = int(worker.infos[0, tick_col])
            until = start_tick + ticks_i

            done_flags = [False] * k_count
            fault_flags = [0] * k_count
            out_obs: list[np.ndarray | None] = [None] * k_count
            out_mask: list[np.ndarray | None] = [None] * k_count
            out_tick = [start_tick] * k_count

            # First decision applies the candidate action for `seat` and WAIT for opponent.
            step_acts = np.full((k_count, 2), wait_id, dtype=np.int32)
            step_acts[:, seat] = np.asarray(valid_actions, dtype=np.int32)
            worker.step(step_acts)

            def _capture_finished() -> bool:
                any_active = False
                for k in range(k_count):
                    if done_flags[k]:
                        continue
                    f_code = int(worker.infos[k, fault_col])
                    is_done = bool(worker.dones[k]) or (f_code != 0)
                    if is_done:
                        out_obs[k] = worker.observations[k, seat].copy()
                        out_mask[k] = worker.masks[k, seat].copy()
                        out_tick[k] = int(worker.infos[k, tick_col])
                        done_flags[k] = True
                        fault_flags[k] = f_code
                    else:
                        if int(worker.infos[k, tick_col]) < until:
                            any_active = True
                return any_active

            need_more = _capture_finished()
            wait_acts = np.full((k_count, 2), wait_id, dtype=np.int32)
            while need_more:
                worker.step(wait_acts)
                need_more = _capture_finished()

            for k in range(k_count):
                if not done_flags[k]:
                    out_obs[k] = worker.observations[k, seat].copy()
                    out_mask[k] = worker.masks[k, seat].copy()
                    out_tick[k] = int(worker.infos[k, tick_col])

            faults = sum(1 for fc in fault_flags if fc != 0)
            if faults:
                raise RuntimeError(f"crforge public lookahead reported {faults} faults")

            live_ks = [k for k in range(k_count) if not done_flags[k]]
            holder_slots: dict[int, int] = {}
            if chainable and live_ks:
                if self.__holders_used + len(live_ks) > self.__max_live_forks:
                    raise ValueError(
                        f"live fork limit exceeded ({self.__holders_used} + {len(live_ks)} > "
                        f"{self.__max_live_forks}); pass chainable=False for leaf projections"
                    )
                holders = self.__get_holders()
                archive_seeds = self.__next_seeds(len(live_ks))
                for k, a_seed in zip(live_ks, archive_seeds):
                    h_slot = self.__holders_used
                    self.__holders_used += 1
                    holders.fork_from(worker, k, seat, [h_slot], seeds=[a_seed])
                    holder_slots[k] = h_slot

            for k, pos in enumerate(valid_positions):
                valid_results[pos] = (
                    out_obs[k],  # type: ignore[arg-type]
                    out_mask[k],  # type: ignore[arg-type]
                    done_flags[k],
                    out_tick[k],
                    holder_slots.get(k),
                )

        elapsed = perf_counter() - t0
        gen = self.__gen
        states: list[PublicState] = []
        for pos, act in enumerate(action_list):
            if pos in valid_results:
                obs_k, mask_k, done_k, tick_k, slot_k = valid_results[pos]
                states.append(
                    PublicState(
                        obs=obs_k,
                        mask=mask_k,
                        action=act,
                        valid=True,
                        done=done_k,
                        tick=tick_k,
                        ticks=ticks_i,
                        seconds=elapsed,
                        oracle=self,
                        gen=gen,
                        slot=slot_k,
                        seat=seat,
                    )
                )
            else:
                states.append(
                    PublicState(
                        obs=np.zeros(seat_ints, dtype=np.int32),
                        mask=np.zeros(n_actions, dtype=np.uint8),
                        action=act,
                        valid=False,
                        done=True,
                        tick=src_tick,
                        ticks=ticks_i,
                        seconds=elapsed,
                        oracle=self,
                        gen=gen,
                        slot=None,
                        seat=seat,
                    )
                )

        return ProjectionBatch(
            states,
            seat_ints=seat_ints,
            action_count=n_actions,
            ticks=ticks_i,
            seconds=elapsed,
        )

    def sweep(self, index: int, seat: int, card_slots=(0, 1, 2, 3), mask=None) -> Projection:
        index, seat = self._check_seat(index, seat)
        v = self.__vector
        schema = v.schema
        before = _ro(v.observations[index, seat].copy())
        true_mask = np.asarray(v.masks[index, seat], dtype=bool)
        eff_mask = true_mask if mask is None else (true_mask & np.asarray(mask, dtype=bool))
        chunks = []
        for slot in card_slots:
            slot_i = int(slot)
            if not (0 <= slot_i < 4):
                raise ValueError(f"card slot must be in 0..3, got {slot_i}")
            base = int(schema.play(slot_i, 0, 0))
            rel = np.flatnonzero(eff_mask[base:base + 576])
            if rel.size:
                chunks.append(rel.astype(np.int32) + base)
        actions = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int32)
        if not len(actions):
            empty = _ro(np.zeros((0, schema.seat_ints), dtype=np.int32))
            return Projection(before, empty, empty, _ro(actions), 0.0, 0.0)
        indices = np.full(len(actions), index, dtype=np.int32)
        seats = np.full(len(actions), seat, dtype=np.int32)
        t0 = perf_counter()
        after20, info20 = v.lookahead(indices, seats, actions, 20)
        seconds20 = perf_counter() - t0
        t0 = perf_counter()
        after60, info60 = v.lookahead(indices, seats, actions, 60)
        seconds60 = perf_counter() - t0
        fault = schema.info["fault"]
        faults = int(np.count_nonzero(info20[:, fault])) + int(np.count_nonzero(info60[:, fault]))
        if faults:
            raise RuntimeError(f"crforge public lookahead reported {faults} faults")
        return Projection(before, _ro(after20.copy()), _ro(after60.copy()), _ro(actions), seconds20, seconds60)

    def idle(self, index: int, seat: int) -> Projection:
        """Project the WAIT action, used for the packet's idle-ghost metadata."""
        index, seat = self._check_seat(index, seat)
        v = self.__vector
        before = _ro(v.observations[index, seat].copy())
        actions = np.asarray([v.schema.wait], dtype=np.int32)
        indices = np.asarray([index], dtype=np.int32)
        seats = np.asarray([seat], dtype=np.int32)
        t0 = perf_counter()
        after20, info20 = v.lookahead(indices, seats, actions, 20)
        seconds20 = perf_counter() - t0
        t0 = perf_counter()
        after60, info60 = v.lookahead(indices, seats, actions, 60)
        seconds60 = perf_counter() - t0
        fault = v.schema.info["fault"]
        if int(info20[0, fault]) or int(info60[0, fault]):
            raise RuntimeError("crforge idle lookahead reported a fault")
        return Projection(before, _ro(after20.copy()), _ro(after60.copy()), _ro(actions), seconds20, seconds60)

    def ability(self, index: int, seat: int, slots) -> tuple[np.ndarray, dict[int, np.ndarray], float]:
        """Project WAIT and legal champion ability slots over 30 ticks."""
        index, seat = self._check_seat(index, seat)
        v = self.__vector
        slots = [int(s) for s in slots]
        for s in slots:
            if s not in (0, 1):
                raise ValueError(f"ability slot must be 0 or 1, got {s}")
        if not slots:
            return _ro(v.observations[index, seat].copy()), {}, 0.0
        true_mask = v.masks[index, seat]
        legal = [s for s in slots if int(true_mask[v.schema.ability(s)])]
        if not legal:
            return _ro(v.observations[index, seat].copy()), {}, 0.0
        actions = np.asarray([v.schema.wait] + [v.schema.ability(s) for s in legal], dtype=np.int32)
        indices = np.full(len(actions), index, dtype=np.int32)
        seats = np.full(len(actions), seat, dtype=np.int32)
        t0 = perf_counter()
        after30, info30 = v.lookahead(indices, seats, actions, 30)
        elapsed = perf_counter() - t0
        fault = v.schema.info["fault"]
        if int(np.count_nonzero(info30[:, fault])):
            raise RuntimeError("crforge ability lookahead reported a fault")
        return _ro(after30[0].copy()), {s: _ro(after30[1 + i].copy()) for i, s in enumerate(legal)}, elapsed
