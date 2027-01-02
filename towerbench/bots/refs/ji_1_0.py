"""Self-contained ONNX reference opponent wrapper for JI-1.0 (MIT, Francis Ji).

Zero bundled weights: downloads ``JI-1.0.onnx`` directly from GitHub Releases and verifies its
SHA-256 digest before loading via ``onnxruntime``.

Preserves JI-1.0's Stage 10 evaluation behavior:
- Bernoulli wait gate ``exp(first_logp[0])`` without temperature scaling, followed by conditional
  temperature-0.25 draws over legal hand slots/abilities and legal placement tiles.
- Translates live crforge vocabulary IDs to the model's native ``17.456.261210`` vocabulary.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ...references import ensure_artifact, sha256_file
from ...vocab import id_positions, load_vocabulary, proxies_for, translation
from .. import Bot

DEFAULT_URL = "https://github.com/FrancisJi/JI-ClashRoyale-Bot/releases/download/v1.0.0/JI-1.0.onnx"
DEFAULT_SHA256 = "c04368a76cefb15acb1d5de25ef119f322279fe14d6dd43daf71d891b528e580"
MODEL_FILENAME = "JI-1.0.onnx"
MODEL_VOCAB = "17.456.261210"

_TILES = 18 * 32
_SLOTS = 4
_FIRST_ABILITY = 1 + _SLOTS * _TILES
_TEMPERATURE = 0.25


def _draw(logp: np.ndarray, legal: np.ndarray, rng: np.random.Generator, temperature: float) -> int:
    indices = np.flatnonzero(legal)
    logits = np.asarray(logp[indices], dtype=np.float64) / max(float(temperature), 1e-6)
    weights = np.exp(logits - logits.max())
    cdf = np.cumsum(weights)
    position = np.searchsorted(cdf, max(float(rng.random()), 1e-12) * cdf[-1], side="right")
    return int(indices[min(position, len(indices) - 1)])


def sample_action(
    first: np.ndarray,
    tiles: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    temperature: float = _TEMPERATURE,
) -> int:
    """Sample WAIT, a legal card/tile, or a legal champion ability button."""
    grid = mask[1:_FIRST_ABILITY].reshape(_SLOTS, _TILES)
    legal_slot = np.concatenate((grid.any(axis=-1), mask[_FIRST_ABILITY:]))
    if not legal_slot.any():
        return 0
    wait = float(np.clip(np.exp(np.float64(first[0])), 0.0, 1.0))
    if float(rng.random()) < wait:
        return 0
    slot = _draw(first[1:], legal_slot, rng, temperature)
    if slot >= _SLOTS:
        return _FIRST_ABILITY + slot - _SLOTS
    tile = _draw(tiles[slot], grid[slot], rng, temperature)
    return 1 + slot * _TILES + tile


class JI10Bot(Bot):
    """ONNX Runtime reference bot for JI-1.0 (MIT, fine-tuned from GolemSmash v2)."""

    max_batch = 16
    needs_fields = False
    hidden_reads: list[str] = []

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        ref_id: str = "ji-1-0",
        weights_url: str = DEFAULT_URL,
        fallback_urls: tuple[str, ...] = (),
        sha256: str | None = DEFAULT_SHA256,
        device: str = "cpu",
        temperature: float = _TEMPERATURE,
        intra_threads: int = 1,
        cache_dir: Path | None = None,
        weights_dir: str | Path | None = None,
        offline: bool = False,
    ) -> None:
        if model_path is not None:
            self.model_path = Path(model_path).expanduser()
            if not self.model_path.is_file():
                raise FileNotFoundError(f"JI-1.0 weights not found at {self.model_path}")
            if sha256 and sha256_file(self.model_path) != sha256:
                raise ValueError(f"model sha256 mismatch for {self.model_path}")
        else:
            self.model_path = ensure_artifact(
                weights_url,
                fallback_urls=fallback_urls,
                sha256=sha256,
                ref_id=ref_id,
                filename=MODEL_FILENAME,
                cache_dir=cache_dir,
                weights_dir=weights_dir,
                offline=offline,
            )
        self.model_sha256 = sha256_file(self.model_path)
        self.device = device
        self.temperature = float(temperature)
        self.intra_threads = int(intra_threads)
        self.sess: Any = None
        self.provider: str = ""
        self._model_vocab_names: list[str] | None = None
        self._columns: np.ndarray | None = None
        self._map: np.ndarray | None = None
        self._view: Any = None
        self._rng: dict[tuple[int, int], np.random.Generator] = {}

    def _ensure_session(self) -> None:
        if self.sess is not None:
            return
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "JI-1.0 requires `onnxruntime` (pip install onnxruntime)."
            ) from exc
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.intra_threads
        opts.inter_op_num_threads = 1
        avail = ort.get_available_providers()
        want_cuda = self.device == "cuda" or (self.device == "auto" and "CUDAExecutionProvider" in avail)
        providers: list[Any] = ["CPUExecutionProvider"]
        if want_cuda and "CUDAExecutionProvider" in avail:
            dev_env = os.environ.get("TOWERBENCH_TORCH_DEVICE", "")
            dev_id = int(dev_env.split(":")[1]) if ":" in dev_env else 0
            providers = [("CUDAExecutionProvider", {"use_tf32": 0, "device_id": dev_id}), "CPUExecutionProvider"]
        try:
            self.sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=providers)
        except Exception:
            self.sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.provider = self.sess.get_providers()[0]
        if {inp.name for inp in self.sess.get_inputs()} != {"observations", "masks"}:
            raise ValueError("Expected a seat-only policy with no privileged inputs")
        meta_raw = self.sess.get_modelmeta().custom_metadata_map.get("crforge.metadata")
        if meta_raw:
            try:
                vocab_obj = json.loads(meta_raw).get("vocabulary")
                if isinstance(vocab_obj, dict) and isinstance(vocab_obj.get("names"), list):
                    self._model_vocab_names = vocab_obj["names"]
                elif isinstance(vocab_obj, list):
                    self._model_vocab_names = vocab_obj
            except Exception:
                pass

    def bind(self, vector: Any, registry: Any = None) -> None:
        self._ensure_session()
        metadata = vector.metadata
        cfg = metadata["config"]
        if (
            vector.schema.seat_ints != 7024
            or vector.schema.first_ability != _FIRST_ABILITY
            or vector.schema.play_delay_ticks != 20
            or int(cfg["decision_ticks"]) != 5
            or int(cfg["level"]) != 11
            or int(cfg["tower_level"]) != 11
            or int(metadata["mask_version"]) != 2
        ):
            raise ValueError("JI-1.0 requires crforge 7024-int ABI, 11/11 levels, 5/20 ticks and mask v2")
        self._view = vector
        self._columns = id_positions(vector.schema)
        try:
            names = load_vocabulary(MODEL_VOCAB)["names"]
            self._map, _ = translation(vector.vocabulary, names, proxies_for(vector.data_version, MODEL_VOCAB))
        except Exception:
            if self._model_vocab_names:
                dst_idx = {n: i for i, n in enumerate(self._model_vocab_names)}
                self._map = np.array([dst_idx.get(n, -1) for n in vector.vocabulary], dtype=np.int32)
            else:
                self._map = np.arange(len(vector.vocabulary), dtype=np.int32)
        self._rng.clear()

    def begin(self, env: int, seat: int, game: Any) -> None:
        self._rng[(int(env), int(seat))] = game.rng

    def end(self, env: int, seat: int) -> None:
        self._rng.pop((int(env), int(seat)), None)

    def act(self, envs: np.ndarray, seats: np.ndarray) -> np.ndarray:
        self._ensure_session()
        assert self.sess is not None and self._columns is not None and self._map is not None
        envs = np.asarray(envs)
        seats = np.asarray(seats)
        masks = self._view.masks[envs, seats].astype(bool)
        rows = np.flatnonzero(masks[:, 1:].any(axis=1))
        moves = np.zeros(len(envs), dtype=np.int32)
        if not len(rows):
            return moves
        live_envs = envs[rows]
        live_seats = seats[rows]
        obs = np.array(self._view.observations[live_envs, live_seats], dtype=np.int32, order="C", copy=True)
        ids = obs[:, self._columns]
        defined = (ids >= 0) & (ids < len(self._map))
        ids[defined] = self._map[ids[defined]]
        obs[:, self._columns] = ids
        first, tiles = self.sess.run(["first_logp", "tile_logp"], {"observations": obs, "masks": masks[rows]})
        for j, (env, seat, row) in enumerate(zip(live_envs, live_seats, rows)):
            moves[row] = sample_action(first[j], tiles[j], masks[row], self._rng[(int(env), int(seat))], self.temperature)
        return moves

    def describe(self) -> dict[str, Any]:
        return {
            "kind": "onnx-policy JI-1.0",
            "model_sha256": self.model_sha256,
            "provider": self.provider,
            "temperature": self.temperature,
            "native_vocabulary": MODEL_VOCAB,
        }


def make(
    *,
    model_path: str | Path | None = None,
    ref_id: str = "ji-1-0",
    weights_url: str = DEFAULT_URL,
    fallback_urls: tuple[str, ...] = (),
    sha256: str | None = DEFAULT_SHA256,
    device: str = "cpu",
    temperature: float = _TEMPERATURE,
    intra_threads: int = 1,
    cache_dir: Path | None = None,
    weights_dir: str | Path | None = None,
    offline: bool = False,
    **_unused: Any,
) -> JI10Bot:
    return JI10Bot(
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
