"""Self-contained ONNX reference opponent wrapper for GolemSmash v1 (MIT, willyy5/GolemSmash).

Zero bundled weights: downloads ``model.onnx`` directly from Hugging Face and verifies its
SHA-256 digest before loading via ``onnxruntime``.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ...references import ensure_artifact, sha256_file
from .. import Bot

DEFAULT_URL = "https://huggingface.co/willyy5/GolemSmash/resolve/main/model.onnx"
DEFAULT_SHA256 = "8553771c3d9bf231cba6f3b5c396ee3f4988f56d858e7ad414d32f3da4031514"

_HAND_SLOTS = 4
_TILES = 18 * 32
_FIRST_ABILITY = 1 + _HAND_SLOTS * _TILES
_ABILITY_SLOTS = 2


def _draw(probs: np.ndarray, u: float) -> int:
    cdf = np.cumsum(probs, dtype=np.float64)
    total = float(cdf[-1])
    if total <= 0.0 or not np.isfinite(total):
        return int(np.argmax(probs))
    return min(int(np.searchsorted(cdf, max(float(u), 1e-12) * total, side="right")), len(probs) - 1)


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


class GolemSmashV1Bot(Bot):
    """ONNX Runtime bot for GolemSmash v1 (MIT)."""

    max_batch = 1

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        ref_id: str = "golemsmash-v1",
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
            self.model_path = ensure_artifact(
                weights_url,
                fallback_urls=fallback_urls,
                sha256=sha256,
                ref_id=ref_id,
                filename="model.onnx",
                cache_dir=cache_dir,
                weights_dir=weights_dir,
                offline=offline,
            )
        self.model_sha256 = sha256 or sha256_file(self.model_path)
        self.device = device
        self.temperature = float(temperature)
        self.intra_threads = int(intra_threads)
        self.sess = None
        self.provider = ""
        self.rngs: dict[tuple[int, int], np.random.Generator] = {}

    def _ensure_session(self) -> None:
        if self.sess is not None:
            return
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for reference opponent 'golemsmash-v1'. "
                "Install it with `pip install onnxruntime`."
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
                self.sess = ort.InferenceSession(str(self.model_path), sess_options=so,
                                                 providers=["CPUExecutionProvider"])
        else:
            self.sess = ort.InferenceSession(str(self.model_path), sess_options=so,
                                             providers=["CPUExecutionProvider"])
        self.provider = self.sess.get_providers()[0]
        self.max_batch = 16 if "CUDA" in self.provider else 1

    def bind(self, vector, registry=None) -> None:
        self.vector = vector
        self._ensure_session()

    def begin(self, env: int, seat: int, game) -> None:
        self.rngs[(int(env), int(seat))] = game.rng

    def end(self, env: int, seat: int) -> None:
        self.rngs.pop((int(env), int(seat)), None)

    def act(self, envs: np.ndarray, seats: np.ndarray) -> np.ndarray:
        self._ensure_session()
        obs = np.ascontiguousarray(self.vector.observations[envs, seats], dtype=np.int32)
        masks = np.ascontiguousarray(self.vector.masks[envs, seats], dtype=bool)
        rngs = [self.rngs[(int(e), int(s))] for e, s in zip(envs.tolist(), seats.tolist())]
        outs = self.sess.run(["first_logp", "tile_logp"], {"observations": obs, "masks": masks})
        return _sample_actions(outs[0], outs[1], masks, rngs, self.temperature)

    def describe(self) -> dict:
        return {
            "kind": "golemsmash-v1",
            "license": "MIT",
            "runtime": "onnxruntime",
            "provider": self.provider or self.device,
            "weights_sha256": self.model_sha256,
        }


def make(**kwargs) -> GolemSmashV1Bot:
    return GolemSmashV1Bot(**kwargs)
