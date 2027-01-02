"""Generic, model-agnostic ONNX Runtime adapter for crforge Schema-4 policy checkpoints.

Zero hardcoded model names, URLs, or ratings: all checkpoint parameters (download URL, SHA-256,
and optional ``adapter_kwargs``) come from the live TowerBench snapshot manifest, while model
operating conditions (``crforge.level``, ``crforge.tower_level``, ``crforge.metadata`` vocabulary
and buff tables, and ``model.command_delay_ticks``) are read directly from ONNX metadata.

Supports any crforge Schema-4 ONNX policy following the standard contract
(``observations: int32[B, 7024]``, ``masks: bool[B, 2307]`` -> ``first_logp``, ``tile_logp``),
including models trained at different card/tower levels, different data-version vocabularies, or
25-tick staged command delays.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import urllib.request
from typing import Any

import numpy as np

from ...references import ensure_artifact, sha256_file
from .. import Bot, Game

# crforge Schema-4 layout constants
_HEADER_INTS = 224
_ENTITY_INTS = 34
_MAX_ENTITIES = 200
_SEAT_INTS = _HEADER_INTS + _ENTITY_INTS * _MAX_ENTITIES  # 7024
_HAND_SLOTS = 4
_TILES = 18 * 32  # 576
_FIRST_ABILITY = 1 + _HAND_SLOTS * _TILES  # 2305
_ABILITY_SLOTS = 2
_N_ACTIONS = _FIRST_ABILITY + _ABILITY_SLOTS  # 2307
_ELIXIR_SCALE = 10_000
_DECISION_TICKS = 5

# Header offsets (Schema 4)
_H_ELIXIR = 2
_H_ELIXIR_RESERVED = 3
_H_HAND_CARD = 7
_H_HAND_COST = 11
_H_HAND_PENDING = 15
_H_NEXT_CARD = 19
_H_DECK = 20
_H_ENEMY_SEEN = 28
_H_TOWERS = 36
_H_ENTITY_COUNT = 48
_H_PENDING_COUNT = 53
_H_PENDING = 65  # 4 rows x 4 ints: (card, x, y, ticks)
_PENDING_ROWS = 4
_PENDING_INTS = 4
_H_ABILITY = 101  # 2 rows x 6 ints: (champion, unit, state, cooldown_ms, charges, command_ticks)
_ABILITY_INTS = 6
_H_ENEMY_PLAYS = 116  # 8 rows x 9 ints
_ENEMY_PLAY_ROWS = 8
_ENEMY_PLAY_INTS = 9
_H_QUEUE = 188
_H_DECK_LEVEL = 192

# Entity column offsets (Schema 4)
_E_KIND = 1
_E_ROW = 3
_E_HP = 6
_E_MAX_HP = 7
_E_SHIELD = 8
_E_FLAGS = 10
_E_LEVEL = 11
_E_BUFF_COLS = (23, 25, 27)
_KIND_TOWER = 2
_FLAG_KING = 1 << 6

_VOCAB_HEADER_IDX = np.array(
    list(range(_H_HAND_CARD, _H_HAND_CARD + _HAND_SLOTS))
    + [_H_NEXT_CARD]
    + list(range(_H_DECK, _H_DECK + 8))
    + list(range(_H_ENEMY_SEEN, _H_ENEMY_SEEN + 8))
    + [_H_PENDING + r * _PENDING_INTS for r in range(_PENDING_ROWS)]
    + [_H_ABILITY + k * _ABILITY_INTS for k in range(_ABILITY_SLOTS)]
    + [_H_ENEMY_PLAYS + r * _ENEMY_PLAY_INTS + off for r in range(_ENEMY_PLAY_ROWS) for off in (0, 1)]
    + list(range(_H_QUEUE, _H_QUEUE + 4)),
    dtype=np.int64,
)

# Champion/hero character row name -> ability elixir cost (used for staged command reservation)
_ABILITY_COSTS_BY_CHAMPION: dict[str, int] = {
    "ArcherQueen": 1,
    "ArcherQueen_EV1": 1,
    "GoldenKnight": 1,
    "MightyMiner": 1,
    "Monk": 1,
    "BossBandit": 1,
    "MiniPekkaHero": 1,
    "WizardHero": 1,
    "WizardHero_air": 1,
    "GoblinHero_Flag_Building": 1,
    "BarbLogBarbarianHero": 1,
    "SkeletonKing": 2,
    "goblinstein_doctor": 2,
    "KnightHero": 2,
    "GiantHero": 2,
    "IceGolemiteHero": 2,
    "MegaMinionHero": 2,
    "EliteArcherHero": 2,
    "BalloonHero": 2,
    "BowlerHero": 2,
    "ElectroWizardHero": 2,
    "IceWizardHero": 2,
    "LittlePrince": 3,
    "BarbarianKing": 3,
    "MusketeerHero": 3,
    "BerserkerHero": 3,
    "BerserkerHero_BearForm": 3,
    "DarkPrinceHero": 3,
    "DarkPrinceHero_Walking": 3,
    "ValkyrieHero": 3,
    "TombstoneHero_Monster_Passive": 5,
}


def _growth(level: int, early: int, late: int) -> int:
    mult = 100
    for step in range(max(0, int(level) - 1)):
        mult = (100 + (late if step >= 8 else early)) * mult // 100
    return mult


def _king_max_hp(level: int) -> int:
    return 2400 * _growth(level, 7, 10) // 100


def _scale_hp_array(arr: np.ndarray, scale: float) -> np.ndarray:
    out = np.rint(arr.astype(np.float64) * scale).astype(np.int32)
    return np.where(arr > 0, np.maximum(out, 1), arr)


def _draw(probs: np.ndarray, u: float) -> int:
    cdf = np.cumsum(probs, dtype=np.float64)
    total = float(cdf[-1])
    if total <= 0.0 or not np.isfinite(total):
        return int(np.argmax(probs))
    return min(int(np.searchsorted(cdf, max(float(u), 1e-12) * total, side="right")), len(probs) - 1)


def _softmax_masked(logp: np.ndarray, legal: np.ndarray, inv_temp: float) -> np.ndarray:
    vals = logp.astype(np.float64, copy=False)
    finite_legal = legal & np.isfinite(vals)
    if not finite_legal.any():
        return legal.astype(np.float64)
    scaled = np.where(finite_legal, vals * inv_temp, -np.inf)
    peak = float(np.max(scaled))
    shifted = np.where(finite_legal, scaled - peak, -np.inf)
    return np.where(finite_legal, np.exp(shifted), 0.0)


def _sample_actions(
    first_logp: np.ndarray,
    tile_logp: np.ndarray,
    masks: np.ndarray,
    rngs: list[np.random.Generator],
    temperature: float,
) -> np.ndarray:
    b = int(first_logp.shape[0])
    out = np.zeros(b, dtype=np.int32)
    inv_t = 1.0 / max(float(temperature), 1e-6)
    for i in range(b):
        m = masks[i]
        slot_open = [bool(m[1 + s * _TILES : 1 + (s + 1) * _TILES].any()) for s in range(_HAND_SLOTS)]
        ab_open = [bool(m[_FIRST_ABILITY + a]) for a in range(_ABILITY_SLOTS)]
        if not (any(slot_open) or any(ab_open)):
            continue
        flp = first_logp[i].astype(np.float64, copy=False)
        p_wait = 0.0 if not np.isfinite(flp[0]) else float(np.clip(np.exp(flp[0]), 0.0, 1.0))
        if float(rngs[i].random()) < p_wait:
            continue
        act_open = np.array(slot_open + ab_open, dtype=bool)
        probs = _softmax_masked(flp[1:], act_open, inv_t)
        choice = 1 + _draw(probs, float(rngs[i].random()))
        if 1 <= choice <= _HAND_SLOTS:
            slot = choice - 1
            tmask = m[1 + slot * _TILES : 1 + (slot + 1) * _TILES]
            if not tmask.any():
                continue
            t_probs = _softmax_masked(tile_logp[i, slot], tmask, inv_t)
            tile = _draw(t_probs, float(rngs[i].random()))
            act = 1 + slot * _TILES + tile
            out[i] = act if m[act] else 0
        else:
            ab = choice - 1 - _HAND_SLOTS
            act = _FIRST_ABILITY + ab
            out[i] = act if (0 <= ab < _ABILITY_SLOTS and m[act]) else 0
    return out


@dataclass
class _StagedCommand:
    action: int
    is_ability: bool
    slot: int
    card_id: int
    cost: int
    x: int
    y: int


@dataclass
class _SeatState:
    rng: np.random.Generator
    card_level: int
    tower_level: int
    staged: _StagedCommand | None = None


class CrforgeOnnxBot(Bot):
    """Generic ONNX Runtime policy bot for crforge Schema-4 checkpoints."""

    needs_fields: bool = False
    hidden_reads: tuple[str, ...] = ()
    needs_oracle: bool = False
    max_batch: int | None = 1

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        ref_id: str = "crforge-onnx",
        weights_url: str | None = None,
        fallback_urls: tuple[str, ...] = (),
        sha256: str | None = None,
        device: str = "cpu",
        temperature: float = 0.25,
        intra_threads: int = 1,
        delay_decisions: int | None = None,
        pending_mode: str = "shift",
        scale_mode: str = "exact",
        close_pending_ability_mask: bool = True,
        cache_dir: Path | None = None,
        weights_dir: str | Path | None = None,
        offline: bool = False,
    ) -> None:
        if pending_mode not in ("shift", "remaining"):
            raise ValueError(f"pending_mode must be 'shift' or 'remaining', got {pending_mode!r}")
        if scale_mode not in ("exact", "king_ratio"):
            raise ValueError(f"scale_mode must be 'exact' or 'king_ratio', got {scale_mode!r}")
        if model_path is not None:
            self.model_path = Path(model_path)
            if sha256 and sha256_file(self.model_path) != sha256:
                raise ValueError(f"model sha256 mismatch for {self.model_path}")
        else:
            if not weights_url:
                raise ValueError("CrforgeOnnxBot requires either model_path or weights_url")
            fname = Path(urllib.request.url2pathname(weights_url.split("?", 1)[0])).name or f"{ref_id}.onnx"
            self.model_path = ensure_artifact(
                weights_url,
                fallback_urls=fallback_urls,
                sha256=sha256,
                ref_id=ref_id,
                filename=fname,
                cache_dir=cache_dir,
                weights_dir=weights_dir,
                offline=offline,
            )
        self.ref_id = str(ref_id)
        self.model_sha256 = sha256 or sha256_file(self.model_path)
        self.device = str(device)
        self.temperature = float(temperature)
        self.intra_threads = max(1, int(intra_threads))
        self._explicit_delay = None if delay_decisions is None else int(delay_decisions)
        self.delay_decisions: int = 0
        self.pending_mode = str(pending_mode)
        self.scale_mode = str(scale_mode)
        self.close_pending_ability_mask = bool(close_pending_ability_mask)

        self.sess: Any = None
        self.provider: str = ""
        self.model_level: int = 0
        self.model_tower_level: int = 0
        self.command_delay_ticks: int = 20
        self.model_data_version: str = ""
        self._model_vocab: list[str] = []
        self._model_buffs: list[str] = []
        self._vocab_lut: np.ndarray | None = None
        self._buff_lut: np.ndarray | None = None
        self._ability_cost_by_id: dict[int, int] = {}
        self._states: dict[tuple[int, int], _SeatState] = {}

    def _ensure_session(self) -> None:
        if self.sess is not None:
            return
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = self.intra_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        avail = ort.get_available_providers()
        want_cuda = self.device == "cuda" or (self.device == "auto" and "CUDAExecutionProvider" in avail)
        if want_cuda and "CUDAExecutionProvider" in avail:
            dev_env = os.environ.get("TOWERBENCH_TORCH_DEVICE", "")
            dev_id = int(dev_env.split(":")[1]) if ":" in dev_env else 0
            cuda_opts = {"use_tf32": 0, "device_id": dev_id, "cudnn_conv_algo_search": "HEURISTIC"}
            try:
                self.sess = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=so,
                    providers=[("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"],
                )
            except RuntimeError:
                self.sess = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=so,
                    providers=["CPUExecutionProvider"],
                )
        else:
            self.sess = ort.InferenceSession(
                str(self.model_path),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
        self.provider = self.sess.get_providers()[0]
        # Keep batch=1 for broad compatibility with ONNX models containing batch-1 deck-routing If nodes.
        self.max_batch = 1

        meta = self.sess.get_modelmeta().custom_metadata_map
        lvl_s = (meta.get("crforge.level") or "").strip()
        self.model_level = int(lvl_s) if lvl_s.isdigit() else 0
        tlvl_s = (meta.get("crforge.tower_level") or "").strip()
        self.model_tower_level = int(tlvl_s) if tlvl_s.isdigit() else self.model_level
        cd_s = (meta.get("model.command_delay_ticks") or "").strip()
        self.command_delay_ticks = int(cd_s) if cd_s.isdigit() else 20
        if self._explicit_delay is not None:
            self.delay_decisions = self._explicit_delay
        else:
            self.delay_decisions = 1 if self.command_delay_ticks >= 25 else 0

        raw_md = meta.get("crforge.metadata")
        if raw_md:
            md = json.loads(raw_md)
            sc = md.get("schema") or {}
            if sc and (sc.get("version"), sc.get("seat_ints"), sc.get("actions")) != (4, _SEAT_INTS, _N_ACTIONS):
                raise ValueError(f"unsupported crforge schema in ONNX metadata: {sc}")
            voc = md.get("vocabulary") or {}
            self.model_data_version = str(voc.get("data_version") or "")
            self._model_vocab = list(voc.get("names") or ())
            self._model_buffs = list(voc.get("buff_names") or ())

    def _build_remaps(self, vector: Any) -> None:
        battle_vocab = list(getattr(vector, "vocabulary", None) or ())
        if not battle_vocab:
            meta = getattr(vector, "metadata", None) or {}
            battle_vocab = list((meta.get("vocabulary") or {}).get("names") or ())
        if battle_vocab and self._model_vocab and battle_vocab != self._model_vocab:
            m_idx = {name: idx for idx, name in enumerate(self._model_vocab)}
            self._vocab_lut = np.array([m_idx.get(name, -1) for name in battle_vocab], dtype=np.int32)
        else:
            self._vocab_lut = None

        meta = getattr(vector, "metadata", None) or {}
        battle_buffs = list((meta.get("vocabulary") or {}).get("buff_names") or ())
        if battle_buffs and self._model_buffs and battle_buffs != self._model_buffs:
            b_idx = {name: idx for idx, name in enumerate(self._model_buffs)}
            self._buff_lut = np.array([b_idx.get(name, -1) for name in battle_buffs], dtype=np.int32)
        else:
            self._buff_lut = None

        vocab_for_costs = battle_vocab or self._model_vocab
        self._ability_cost_by_id = {
            idx: _ABILITY_COSTS_BY_CHAMPION[name]
            for idx, name in enumerate(vocab_for_costs)
            if name in _ABILITY_COSTS_BY_CHAMPION
        }

    def bind(self, vector: Any, registry: Any = None, oracle: Any = None) -> None:
        self.vector = vector
        self.oracle = oracle
        self._ensure_session()
        self._build_remaps(vector)

    def begin(self, env: int, seat: int, game: Game) -> None:
        card_lvl = int(getattr(game, "card_level", 11))
        tower_lvl = int(getattr(game, "tower_level", card_lvl))
        self._states[(int(env), int(seat))] = _SeatState(
            rng=game.rng, card_level=card_lvl, tower_level=tower_lvl, staged=None
        )

    def end(self, env: int, seat: int) -> None:
        self._states.pop((int(env), int(seat)), None)

    def _ability_cost(self, raw_obs: np.ndarray, ab_slot: int) -> int:
        champ_id = int(raw_obs[_H_ABILITY + ab_slot * _ABILITY_INTS])
        return self._ability_cost_by_id.get(champ_id, 1)

    def _make_staged(self, action: int, raw_obs: np.ndarray) -> _StagedCommand | None:
        if action <= 0:
            return None
        if action >= _FIRST_ABILITY:
            ab_slot = action - _FIRST_ABILITY
            if not (0 <= ab_slot < _ABILITY_SLOTS):
                return None
            return _StagedCommand(action, True, ab_slot, -1, self._ability_cost(raw_obs, ab_slot), 0, 0)
        slot, tile = divmod(action - 1, _TILES)
        if not (0 <= slot < _HAND_SLOTS):
            return None
        row, col = divmod(tile, 18)
        card_id = int(raw_obs[_H_HAND_CARD + slot])
        cost = max(0, int(raw_obs[_H_HAND_COST + slot]))
        return _StagedCommand(action, False, slot, card_id, cost, col * 1000 + 500, row * 1000 + 500)

    def _apply_staging_and_mask_rules(
        self, obs_row: np.ndarray, mask_row: np.ndarray, staged: _StagedCommand | None
    ) -> tuple[int, np.ndarray, np.ndarray]:
        o = obs_row.copy()
        m = mask_row.copy()
        orig_ab_ticks = [int(o[_H_ABILITY + k * _ABILITY_INTS + 5]) for k in range(_ABILITY_SLOTS)]
        if self.close_pending_ability_mask:
            for k in range(_ABILITY_SLOTS):
                if orig_ab_ticks[k] > 0:
                    m[_FIRST_ABILITY + k] = False

        orig_pcnt = min(max(int(o[_H_PENDING_COUNT]), 0), _PENDING_ROWS)
        if self.delay_decisions == 1 and self.pending_mode == "shift":
            for r in range(orig_pcnt):
                t_idx = _H_PENDING + r * _PENDING_INTS + 3
                o[t_idx] = max(0, int(o[t_idx]) - _DECISION_TICKS)
            for k in range(_ABILITY_SLOTS):
                if orig_ab_ticks[k] > 0:
                    o[_H_ABILITY + k * _ABILITY_INTS + 5] = max(0, orig_ab_ticks[k] - _DECISION_TICKS)

        emit_action = 0
        if staged is not None:
            still_legal = bool(m[staged.action])
            if still_legal and not staged.is_ability:
                still_legal = (
                    int(o[_H_HAND_CARD + staged.slot]) == staged.card_id
                    and int(o[_H_HAND_PENDING + staged.slot]) == 0
                )
            if still_legal:
                emit_action = staged.action
                staged_pt = 15 if self.pending_mode == "shift" else 20
                o[_H_ELIXIR_RESERVED] = int(o[_H_ELIXIR_RESERVED]) + staged.cost * _ELIXIR_SCALE
                if staged.is_ability:
                    ab_idx = _H_ABILITY + staged.slot * _ABILITY_INTS + 5
                    o[ab_idx] = max(int(o[ab_idx]), staged_pt)
                    m[_FIRST_ABILITY + staged.slot] = False
                else:
                    o[_H_HAND_PENDING + staged.slot] = 1
                    m[1 + staged.slot * _TILES : 1 + (staged.slot + 1) * _TILES] = False
                    if orig_pcnt < _PENDING_ROWS:
                        base = _H_PENDING + orig_pcnt * _PENDING_INTS
                        o[base] = staged.card_id
                        o[base + 1] = staged.x
                        o[base + 2] = staged.y
                        o[base + 3] = staged_pt
                        o[_H_PENDING_COUNT] = orig_pcnt + 1

                avail = int(o[_H_ELIXIR]) - int(o[_H_ELIXIR_RESERVED])
                for s in range(_HAND_SLOTS):
                    if int(o[_H_HAND_COST + s]) * _ELIXIR_SCALE > avail:
                        m[1 + s * _TILES : 1 + (s + 1) * _TILES] = False
                for k in range(_ABILITY_SLOTS):
                    if m[_FIRST_ABILITY + k] and self._ability_cost(o, k) * _ELIXIR_SCALE > avail:
                        m[_FIRST_ABILITY + k] = False

        return emit_action, o, m

    def _remap_and_scale(self, obs_row: np.ndarray, st: _SeatState) -> np.ndarray:
        o = obs_row
        n_ent = min(max(int(o[_H_ENTITY_COUNT]), 0), _MAX_ENTITIES)
        ents = o[_HEADER_INTS:].reshape(_MAX_ENTITIES, _ENTITY_INTS)

        if self._vocab_lut is not None:
            lut = self._vocab_lut
            n_lut = len(lut)
            hvals = o[_VOCAB_HEADER_IDX]
            valid = (hvals >= 0) & (hvals < n_lut)
            o[_VOCAB_HEADER_IDX] = np.where(valid, lut[np.where(valid, hvals, 0)], -1)
            if n_ent > 0:
                rvals = ents[:n_ent, _E_ROW]
                rvalid = (rvals >= 0) & (rvals < n_lut)
                ents[:n_ent, _E_ROW] = np.where(rvalid, lut[np.where(rvalid, rvals, 0)], -1)

        if self._buff_lut is not None and n_ent > 0:
            blut = self._buff_lut
            n_blut = len(blut)
            for col in _E_BUFF_COLS:
                bvals = ents[:n_ent, col]
                bvalid = (bvals >= 0) & (bvals < n_blut)
                ents[:n_ent, col] = np.where(bvalid, blut[np.where(bvalid, bvals, 0)], -1)

        if self.model_level > 0 and (st.card_level != self.model_level or st.tower_level != self.model_tower_level):
            if self.scale_mode == "king_ratio":
                card_scale = _king_max_hp(self.model_level) / _king_max_hp(st.card_level)
                tower_scale = _king_max_hp(self.model_tower_level) / _king_max_hp(st.tower_level)
                if st.card_level != self.model_level:
                    dl = o[_H_DECK_LEVEL : _H_DECK_LEVEL + 8]
                    o[_H_DECK_LEVEL : _H_DECK_LEVEL + 8] = np.where(dl > 0, self.model_level, dl)
                    if n_ent > 0:
                        live = ents[:n_ent]
                        for col in (_E_HP, _E_MAX_HP, _E_SHIELD):
                            live[:, col] = _scale_hp_array(live[:, col], card_scale)
                        lv = live[:, _E_LEVEL]
                        live[:, _E_LEVEL] = np.where(lv > 0, self.model_level, lv)
                if st.tower_level != self.model_tower_level:
                    o[_H_TOWERS : _H_TOWERS + 12] = _scale_hp_array(o[_H_TOWERS : _H_TOWERS + 12], tower_scale)
            else:
                f_king = _king_max_hp(self.model_tower_level) / _king_max_hp(st.tower_level)
                f_side = _growth(self.model_tower_level, 8, 10) / _growth(st.tower_level, 8, 10)
                f_card = _growth(self.model_level, 10, 10) / _growth(st.card_level, 10, 10)
                for k in range(12):
                    at = _H_TOWERS + k
                    if o[at] > 0:
                        o[at] = max(1, int(round(int(o[at]) * (f_king if k // 2 in (0, 3) else f_side))))
                dl = o[_H_DECK_LEVEL : _H_DECK_LEVEL + 8]
                o[_H_DECK_LEVEL : _H_DECK_LEVEL + 8] = np.where(dl > 0, self.model_level, dl)
                if n_ent > 0:
                    live = ents[:n_ent]
                    tower = live[:, _E_KIND] == _KIND_TOWER
                    is_king = tower & ((live[:, _E_FLAGS] & _FLAG_KING) != 0)
                    factor = np.where(is_king, f_king, np.where(tower, f_side, f_card))
                    for col in (_E_HP, _E_MAX_HP, _E_SHIELD):
                        on = live[:, col] > 0
                        live[on, col] = np.maximum(1, np.rint(live[on, col] * factor[on]).astype(np.int32))
                    live[live[:, _E_LEVEL] > 0, _E_LEVEL] = self.model_level

        return o

    def _run_sess(self, obs: np.ndarray, masks: np.ndarray) -> list[np.ndarray]:
        names = ["first_logp", "tile_logp"]
        if len(obs) == 1:
            return self.sess.run(names, {"observations": obs, "masks": masks})
        parts = [
            self.sess.run(names, {"observations": obs[i : i + 1], "masks": masks[i : i + 1]})
            for i in range(len(obs))
        ]
        return [np.concatenate(p, axis=0) for p in zip(*parts)]

    def act(self, envs: np.ndarray, seats: np.ndarray) -> np.ndarray:
        self._ensure_session()
        raw_obs = np.ascontiguousarray(self.vector.observations[envs, seats], dtype=np.int32)
        raw_masks = np.ascontiguousarray(self.vector.masks[envs, seats], dtype=bool)
        b = int(raw_obs.shape[0])
        out = np.zeros(b, dtype=np.int32)

        eval_indices: list[int] = []
        eval_obs: list[np.ndarray] = []
        eval_masks: list[np.ndarray] = []
        eval_rngs: list[np.random.Generator] = []
        row_states: list[_SeatState] = []

        for i, (e, s) in enumerate(zip(envs.tolist(), seats.tolist())):
            st = self._states[(int(e), int(s))]
            row_states.append(st)
            if self.delay_decisions == 1:
                emit_act, mod_obs, mod_mask = self._apply_staging_and_mask_rules(
                    raw_obs[i], raw_masks[i], st.staged
                )
                out[i] = emit_act
                st.staged = None
            else:
                mod_obs = raw_obs[i].copy()
                mod_mask = raw_masks[i].copy()
                if self.close_pending_ability_mask:
                    for k in range(_ABILITY_SLOTS):
                        if int(mod_obs[_H_ABILITY + k * _ABILITY_INTS + 5]) > 0:
                            mod_mask[_FIRST_ABILITY + k] = False

            if not mod_mask[1:].any():
                continue

            mod_obs = self._remap_and_scale(mod_obs, st)
            eval_indices.append(i)
            eval_obs.append(mod_obs)
            eval_masks.append(mod_mask)
            eval_rngs.append(st.rng)

        if eval_indices:
            obs_batch = np.ascontiguousarray(np.stack(eval_obs, axis=0), dtype=np.int32)
            mask_batch = np.ascontiguousarray(np.stack(eval_masks, axis=0), dtype=bool)
            first_logp, tile_logp = self._run_sess(obs_batch, mask_batch)
            chosen = _sample_actions(first_logp, tile_logp, mask_batch, eval_rngs, self.temperature)
            for j, row_i in enumerate(eval_indices):
                act_i = int(chosen[j])
                if self.delay_decisions == 1:
                    row_states[row_i].staged = self._make_staged(act_i, raw_obs[row_i])
                else:
                    out[row_i] = act_i

        return out

    def describe(self) -> dict[str, Any]:
        return {
            "kind": "onnx-policy crforge-schema4",
            "ref_id": self.ref_id,
            "model_sha256": self.model_sha256,
            "model_level": self.model_level,
            "command_delay_ticks": self.command_delay_ticks,
            "delay_decisions": self.delay_decisions,
            "provider": self.provider or self.device,
        }


def make(**kwargs: Any) -> CrforgeOnnxBot:
    return CrforgeOnnxBot(**kwargs)
