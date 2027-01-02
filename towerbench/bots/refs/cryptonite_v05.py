"""Self-contained ONNX reference opponent wrapper for CRYPtonite v0.5 (CC BY-NC 4.0, crip-torium).

Zero bundled weights: downloads ``CRYPtonite-v0.5.onnx`` directly from Hugging Face and verifies
its SHA-256 digest before loading via ``onnxruntime``.

Follows the author's sampling rule:
- Wait with probability ``exp(first_logp[0])`` without temperature scaling.
- Otherwise sample hand slot (0-3) or ability (0-1) from ``first_logp[1:]`` at temperature 0.1.
- For a hand slot, sample tile from ``tile_logp[slot]`` at temperature 0.1.
- Runs at every decision (including wait-only steps) to maintain per-(env, seat) recurrent
  ``memory`` (``int32[2902]``) and ``last_action`` (``int64``).
- Scales Tournament Standard (Level 11) crforge seat observations to the model's trained level
  (``crforge.level = 16``) via exact King/Princess/card growth ratios.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from ...references import ensure_artifact, sha256_file
from .. import Bot

DEFAULT_URL = "https://huggingface.co/crip-torium/CRYPtonite/resolve/main/CRYPtonite-v0.5.onnx"
DEFAULT_SHA256 = "8d2cb3658615f3edbee77e044957ae5ea7029a9363f58a1c6c3f6623f2b5f44a"
MODEL_FILENAME = "CRYPtonite-v0.5.onnx"
V06_URL = "https://huggingface.co/crip-torium/CRYPtonite/resolve/main/CRYPtonite-v0.6.onnx"
V06_SHA256 = "7e237ef08dac2227ea7584c965257794314b90d7a912cd54c4a360ad7abfad08"
V06_FILENAME = "CRYPtonite-v0.6.onnx"

_HAND_SLOTS = 4
_TILES = 18 * 32
_FIRST_ABILITY = 1 + _HAND_SLOTS * _TILES
_ABILITY_SLOTS = 2
_MEMORY_INTS = 2902

# Observation layout (crforge schema 4/5: 224 header + 200 * 34 entities = 7024)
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
    out = np.array(observations, dtype=np.int32, copy=True)
    for row in out if level > 0 else ():
        king = int(row[_H_TOWERS + 1]) if row[_H_TOWERS + 1] > 0 else int(row[_H_TOWERS + 7])
        now = _game_level(king) if king > 0 else None
        if now is None or now == level:
            continue
        f_king = _king_hp(level) / _king_hp(now)
        f_side = _growth(level, 8, 10) / _growth(now, 8, 10)
        f_card = _growth(level, 10, 10) / _growth(now, 10, 10)
        for k in range(12):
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
        if float(np.max(flp[1:])) < -1e8:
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


class CRYPtoniteV05Bot(Bot):
    """Recurrent ONNX Runtime reference bot for CRYPtonite v0.5 (CC BY-NC 4.0)."""

    max_batch: int | None = None
    needs_fields: bool = False
    hidden_reads: list[str] = []

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        ref_id: str = "cryptonite-v0-5",
        weights_url: str = DEFAULT_URL,
        fallback_urls: tuple[str, ...] = (),
        sha256: str | None = DEFAULT_SHA256,
        device: str = "cpu",
        temperature: float = 0.1,
        intra_threads: int = 1,
        scale_level: bool = True,
        cache_dir: Path | None = None,
        weights_dir: str | Path | None = None,
        offline: bool = False,
    ) -> None:
        self.ref_id = str(ref_id)
        if model_path is not None:
            self.model_path = Path(model_path).expanduser()
            if not self.model_path.is_file():
                raise FileNotFoundError(f"CRYPtonite weights not found at {self.model_path}")
            if sha256 and sha256_file(self.model_path) != sha256:
                raise ValueError(f"model sha256 mismatch for {self.model_path}")
        else:
            url_name = Path(str(weights_url).split("?", 1)[0]).name
            artifact_name = url_name if url_name.endswith(".onnx") else (V06_FILENAME if self.ref_id == "cryptonite-v0-6" else MODEL_FILENAME)
            self.model_path = ensure_artifact(
                weights_url,
                fallback_urls=fallback_urls,
                sha256=sha256,
                ref_id=ref_id,
                filename=artifact_name,
                cache_dir=cache_dir,
                weights_dir=weights_dir,
                offline=offline,
            )
        self.model_sha256 = sha256_file(self.model_path)
        self.device = device
        self.temperature = float(temperature)
        self.intra_threads = int(intra_threads)
        self.scale_level = bool(scale_level)
        self.model_level: int = 16
        self.memory_ints: int = _MEMORY_INTS
        self.sess: Any = None
        self.provider: str = ""
        self.rngs: dict[tuple[int, int], np.random.Generator] = {}
        self.memories: dict[tuple[int, int], np.ndarray] = {}
        self.last_actions: dict[tuple[int, int], int] = {}

    def _ensure_session(self) -> None:
        if self.sess is not None:
            return
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "CRYPtonite v0.5 requires `onnxruntime` (pip install onnxruntime)."
            ) from exc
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
            except Exception:
                self.sess = ort.InferenceSession(str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"])
        else:
            self.sess = ort.InferenceSession(str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.provider = self.sess.get_providers()[0]
        if self.provider == "CUDAExecutionProvider":
            options = self.sess.get_provider_options().get(self.provider, {})
            if str(options.get("use_tf32")).lower() not in ("0", "false"):
                self.sess = None
                raise RuntimeError("CRYPtonite CUDA precision could not be verified")
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.model_level = int(meta.get("crforge.level") or 16)
        self.memory_ints = int(meta.get("model.memory_ints") or _MEMORY_INTS)

    def bind(self, vector: Any, registry: Any = None) -> None:
        self.vector = vector
        self._ensure_session()

    def begin(self, env: int, seat: int, game: Any) -> None:
        key = (int(env), int(seat))
        self.rngs[key] = game.rng
        self.memories[key] = np.zeros(self.memory_ints, dtype=np.int32)
        self.last_actions[key] = 0

    def end(self, env: int, seat: int) -> None:
        key = (int(env), int(seat))
        self.rngs.pop(key, None)
        self.memories.pop(key, None)
        self.last_actions.pop(key, None)

    def act(self, envs: np.ndarray, seats: np.ndarray) -> np.ndarray:
        self._ensure_session()
        assert self.sess is not None
        keys = [(int(e), int(s)) for e, s in zip(envs.tolist(), seats.tolist())]
        obs = np.ascontiguousarray(self.vector.observations[envs, seats], dtype=np.int32)
        if self.scale_level:
            obs = _to_level(obs, self.model_level)
        masks = np.ascontiguousarray(self.vector.masks[envs, seats], dtype=bool)
        mem = np.stack([self.memories[k] for k in keys], axis=0)
        last_act = np.array([self.last_actions[k] for k in keys], dtype=np.int64)
        first_logp, tile_logp, mem_out = self.sess.run(
            ["first_logp", "tile_logp", "memory_out"],
            {
                "observations": obs,
                "masks": masks,
                "memory": mem,
                "last_action": last_act,
            },
        )
        rngs = [self.rngs[k] for k in keys]
        actions = _sample_actions(first_logp, tile_logp, masks, rngs, self.temperature)
        for i, k in enumerate(keys):
            self.memories[k] = np.array(mem_out[i], dtype=np.int32, copy=True)
            self.last_actions[k] = int(actions[i])
        return actions

    def describe(self) -> dict[str, Any]:
        return {
            "kind": f"onnx-recurrent-policy {self.ref_id}",
            "model_sha256": self.model_sha256,
            "provider": self.provider,
            "use_tf32": False if self.provider == "CUDAExecutionProvider" else None,
            "temperature": self.temperature,
            "model_level": self.model_level,
            "scale_level": self.scale_level,
            "memory_ints": self.memory_ints,
        }


def make_v06(
    *,
    model_path: str | Path | None = None,
    ref_id: str = "cryptonite-v0-6",
    weights_url: str = V06_URL,
    fallback_urls: tuple[str, ...] = (),
    sha256: str | None = V06_SHA256,
    device: str = "cpu",
    temperature: float = 0.1,
    intra_threads: int = 1,
    scale_level: bool = True,
    cache_dir: Path | None = None,
    weights_dir: str | Path | None = None,
    offline: bool = False,
    **_unused: Any,
) -> CRYPtoniteV05Bot:
    return CRYPtoniteV05Bot(
        model_path=model_path,
        ref_id=ref_id,
        weights_url=weights_url,
        fallback_urls=fallback_urls,
        sha256=sha256,
        device=device,
        temperature=temperature,
        intra_threads=intra_threads,
        scale_level=scale_level,
        cache_dir=cache_dir,
        weights_dir=weights_dir,
        offline=offline,
    )


def make(
    *,
    model_path: str | Path | None = None,
    ref_id: str = "cryptonite-v0-5",
    weights_url: str = DEFAULT_URL,
    fallback_urls: tuple[str, ...] = (),
    sha256: str | None = DEFAULT_SHA256,
    device: str = "cpu",
    temperature: float = 0.1,
    intra_threads: int = 1,
    scale_level: bool = True,
    cache_dir: Path | None = None,
    weights_dir: str | Path | None = None,
    offline: bool = False,
    **_unused: Any,
) -> CRYPtoniteV05Bot:
    return CRYPtoniteV05Bot(
        model_path=model_path,
        ref_id=ref_id,
        weights_url=weights_url,
        fallback_urls=fallback_urls,
        sha256=sha256,
        device=device,
        temperature=temperature,
        intra_threads=intra_threads,
        scale_level=scale_level,
        cache_dir=cache_dir,
        weights_dir=weights_dir,
        offline=offline,
    )
