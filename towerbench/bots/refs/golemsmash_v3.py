"""Self-contained ONNX reference opponent wrapper for GolemSmash v3+ (MIT, willyy5/GolemSmash).

Zero bundled weights: downloads the ONNX checkpoint (default ``golemsmash_s90.onnx``) directly
from Hugging Face and verifies its SHA-256 digest before loading via ``onnxruntime``.

Works for any crforge schema-v4 ONNX checkpoint following the GolemSmash v3 contract
(``observations: int32[B, 7024]``, ``masks: bool[B, 2307]`` -> ``first_logp``, ``tile_logp``),
reading ``crforge.level`` dynamically from ONNX metadata and scaling observations across battle
levels via exact King/Princess/card growth curves.
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from ...references import ensure_artifact, sha256_file
from .. import Bot

DEFAULT_URL = "https://huggingface.co/willyy5/GolemSmash/resolve/main/golemsmash_s90.onnx"
DEFAULT_SHA256 = "36f75c62d2ff4cbf57b8fb54e49582d0c135916ccdc56264004c8431056f6da6"

_HAND_SLOTS = 4
_TILES = 18 * 32
_FIRST_ABILITY = 1 + _HAND_SLOTS * _TILES
_ABILITY_SLOTS = 2

# Observation layout (crforge schema version 4)
_HEADER_INTS, _ENTITY_INTS, _MAX_ENTITIES = 224, 34, 200
_H_TOWERS, _H_ENTITY_COUNT, _H_DECK_LEVEL = 36, 48, 192
_E_KIND, _E_HP, _E_MAX_HP, _E_SHIELD, _E_FLAGS, _E_LEVEL = 1, 6, 7, 8, 10, 11
_KIND_TOWER, _FLAG_KING = 2, 1 << 6


def _draw(probs: np.ndarray, u: float) -> int:
    cdf = np.cumsum(probs, dtype=np.float64)
    total = float(cdf[-1])
    if total <= 0.0 or not np.isfinite(total):
        return int(np.argmax(probs))
    return min(int(np.searchsorted(cdf, max(float(u), 1e-12) * total, side="right")), len(probs) - 1)


def _growth(level: int, early: int, late: int) -> int:
    """HP in percent of level 1: ``early``% per level up to level 9, ``late``% after."""
    mult = 100
    for step in range(max(0, int(level) - 1)):
        mult = (100 + (late if step >= 8 else early)) * mult // 100
    return mult


def _king_hp(level: int) -> int:
    return 2400 * _growth(level, 7, 10) // 100


def _game_level(king_max_hp: int) -> int | None:
    level = min(range(1, 20), key=lambda n: abs(_king_hp(n) - king_max_hp))
    return level if abs(_king_hp(level) - king_max_hp) < 25 else None


def _to_level(observations: np.ndarray, level: int) -> np.ndarray:
    """Convert crforge schema-v4 seat observations to ``level`` (matching willyy5/GolemSmash/bot.py)."""
    out = np.array(observations, dtype=np.int32, copy=True)
    for row in out if level > 0 else ():
        king = int(row[_H_TOWERS + 1]) if row[_H_TOWERS + 1] > 0 else int(row[_H_TOWERS + 7])
        now = _game_level(king) if king > 0 else None
        if now is None or now == level:
            continue
        f_king = _king_hp(level) / _king_hp(now)
        f_side = _growth(level, 8, 10) / _growth(now, 8, 10)
        f_card = _growth(level, 10, 10) / _growth(now, 10, 10)
        for k in range(12):  # king, left, right of both sides: HP and max HP
            at = _H_TOWERS + k
            if row[at] > 0:
                row[at] = max(1, int(round(int(row[at]) * (f_king if k // 2 in (0, 3) else f_side))))
        deck = row[_H_DECK_LEVEL : _H_DECK_LEVEL + 8]
        deck[deck > 0] = level
        n = min(max(int(row[_H_ENTITY_COUNT]), 0), _MAX_ENTITIES)
        units = row[_HEADER_INTS : _HEADER_INTS + n * _ENTITY_INTS].reshape(n, _ENTITY_INTS)
        tower = units[:, _E_KIND] == _KIND_TOWER
        is_king = tower & ((units[:, _E_FLAGS] & _FLAG_KING) != 0)
        factor = np.where(is_king, f_king, np.where(tower, f_side, f_card))
        for col in (_E_HP, _E_MAX_HP, _E_SHIELD):
            on = units[:, col] > 0
            units[on, col] = np.maximum(1, np.rint(units[on, col] * factor[on]).astype(np.int32))
        units[units[:, _E_LEVEL] > 0, _E_LEVEL] = level
    return out


def _sample_actions(
    first_logp: np.ndarray,
    tile_logp: np.ndarray,
    masks: np.ndarray,
    rngs: list[np.random.Generator],
    temp: float,
) -> np.ndarray:
    b = int(first_logp.shape[0])
    out = np.zeros(b, dtype=np.int32)
    inv_t = 1.0 / max(float(temp), 1e-6)
    for i in range(b):
        m = masks[i]
        flp = first_logp[i].astype(np.float64, copy=False)
        slot_open = [bool(m[1 + s * _TILES : 1 + (s + 1) * _TILES].any()) for s in range(_HAND_SLOTS)]
        ab_open = [bool(m[_FIRST_ABILITY + a] != 0) for a in range(_ABILITY_SLOTS)]
        if not (any(slot_open) or any(ab_open)):
            continue
        p_wait = float(np.clip(np.exp(flp[0]), 0.0, 1.0))
        if float(rngs[i].random()) < p_wait:
            continue
        act_open = np.array(slot_open + ab_open, dtype=bool)
        logits = np.where(act_open, flp[1:] * inv_t, -1e18)
        logits -= float(np.max(logits))
        probs = np.where(act_open, np.exp(logits), 0.0)
        choice = 1 + _draw(probs, float(rngs[i].random()))
        if 1 <= choice <= _HAND_SLOTS:
            slot = choice - 1
            tmask = m[1 + slot * _TILES : 1 + (slot + 1) * _TILES] != 0
            if not tmask.any():
                continue
            tl = tile_logp[i, slot].astype(np.float64, copy=False)
            t_logits = np.where(tmask, tl * inv_t, -1e18)
            t_logits -= float(np.max(t_logits))
            t_probs = np.where(tmask, np.exp(t_logits), 0.0)
            tile = _draw(t_probs, float(rngs[i].random()))
            act = 1 + slot * _TILES + tile
            out[i] = act if m[act] != 0 else 0
        else:
            ab = choice - 5
            act = _FIRST_ABILITY + ab
            out[i] = act if (0 <= ab < _ABILITY_SLOTS and m[act] != 0) else 0
    return out


class GolemSmashV3Bot(Bot):
    """Self-contained ONNX Runtime bot for GolemSmash v3+ (MIT)."""

    needs_fields: bool = False
    hidden_reads: tuple[str, ...] = ()
    needs_oracle: bool = False
    max_batch: int | None = 1

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        ref_id: str = "golemsmash-v3",
        weights_url: str = DEFAULT_URL,
        fallback_urls: tuple[str, ...] = (),
        sha256: str | None = DEFAULT_SHA256,
        device: str = "cpu",
        temperature: float = 0.25,
        intra_threads: int = 1,
        cache_dir: Path | None = None,
        weights_dir: str | Path | None = None,
        offline: bool = False,
    ) -> None:
        if model_path is not None:
            self.model_path = Path(model_path)
            if sha256 and sha256_file(self.model_path) != sha256:
                raise ValueError(f"model sha256 mismatch for {self.model_path}")
        else:
            fname = Path(urllib.request.url2pathname(weights_url.split("?", 1)[0])).name or "golemsmash_s90.onnx"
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
        self.model_sha256 = sha256 or sha256_file(self.model_path)
        self.device = str(device)
        self.temperature = float(temperature)
        self.intra_threads = max(1, int(intra_threads))
        self.sess: Any = None
        self.provider: str = ""
        self.model_level: int = 0
        self.rngs: dict[tuple[int, int], np.random.Generator] = {}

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
            self.sess = ort.InferenceSession(
                str(self.model_path),
                sess_options=so,
                providers=[("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"],
            )
        else:
            self.sess = ort.InferenceSession(
                str(self.model_path),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
        self.provider = self.sess.get_providers()[0]
        # Deck-routing `If` node requires batch == 1 (reshapes deck IDs to {8}).
        self.max_batch = 1
        meta = self.sess.get_modelmeta().custom_metadata_map
        level = meta.get("crforge.level", "")
        self.model_level = int(level) if level.strip().isdigit() else 0
        raw_md = meta.get("crforge.metadata")
        if raw_md:
            sc = json.loads(raw_md).get("schema", {})
            if (sc.get("version"), sc.get("seat_ints"), sc.get("actions")) != (
                4,
                _HEADER_INTS + _ENTITY_INTS * _MAX_ENTITIES,
                2307,
            ):
                raise ValueError(f"unsupported crforge schema in ONNX metadata: {sc}")

    def _run(self, obs: np.ndarray, masks: np.ndarray) -> list[np.ndarray]:
        names = ["first_logp", "tile_logp"]
        if len(obs) == 1:
            return self.sess.run(names, {"observations": obs, "masks": masks})
        parts = [
            self.sess.run(names, {"observations": obs[i : i + 1], "masks": masks[i : i + 1]})
            for i in range(len(obs))
        ]
        return [np.concatenate(p, axis=0) for p in zip(*parts)]

    def bind(self, vector: Any, registry: Any = None) -> None:
        self.vector = vector
        self._ensure_session()

    def begin(self, env: int, seat: int, game: Any) -> None:
        self.rngs[(int(env), int(seat))] = game.rng

    def end(self, env: int, seat: int) -> None:
        self.rngs.pop((int(env), int(seat)), None)

    def act(self, envs: np.ndarray, seats: np.ndarray) -> np.ndarray:
        self._ensure_session()
        obs = _to_level(self.vector.observations[envs, seats], self.model_level)
        masks = np.ascontiguousarray(self.vector.masks[envs, seats], dtype=np.bool_)
        first_logp, tile_logp = self._run(obs, masks)
        rngs = [self.rngs[(int(e), int(s))] for e, s in zip(envs, seats)]
        return _sample_actions(first_logp, tile_logp, masks, rngs, self.temperature)


def make(
    model_path: str | Path | None = None,
    *,
    ref_id: str = "golemsmash-v3",
    weights_url: str = DEFAULT_URL,
    fallback_urls: tuple[str, ...] = (),
    sha256: str | None = DEFAULT_SHA256,
    device: str = "cpu",
    temperature: float = 0.25,
    intra_threads: int = 1,
    cache_dir: Path | None = None,
    weights_dir: str | Path | None = None,
    offline: bool = False,
) -> GolemSmashV3Bot:
    return GolemSmashV3Bot(
        model_path=model_path,
        ref_id=ref_id,
        weights_url=weights_url,
        fallback_urls=fallback_urls,
        sha256=sha256,
        device=device,
        temperature=temperature,
        intra_threads=intra_threads,
        cache_dir=cache_dir,
        weights_dir=weights_dir,
        offline=offline,
    )
