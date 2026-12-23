"""Self-contained reference opponent wrapper for cr-rl-public PPO 724M (MIT, Superbaaaaber).

Zero bundled weights: downloads the pinned upstream repository archive and release weights
directly from GitHub into the local cache and verifies SHA-256 digests before loading.
"""
from __future__ import annotations

import os
from pathlib import Path

from ...references import ensure_artifact, ensure_source_archive, sha256_file
from .. import SingleGameBot

DEFAULT_WEIGHTS_URL = (
    "https://github.com/Superbaaaaber/Attention-is-all-you-in-ClashRoyale-need/"
    "releases/download/weights-2026-10-31/ppo_step724051358.pt"
)
DEFAULT_WEIGHTS_SHA256 = "eb93bd3b44cefc18a059682aff80e82b435087bab05e46120e83e60eed90fef5"
DEFAULT_SOURCE_COMMIT = "1e48faccf10f1465d4a88dd018959aafec7eeb0a"
DEFAULT_SOURCE_URL = (
    f"https://github.com/Superbaaaaber/Attention-is-all-you-in-ClashRoyale-need/"
    f"archive/{DEFAULT_SOURCE_COMMIT}.tar.gz"
)


class CrRlPpo724mBot(SingleGameBot):
    """Stateful LSTM reference bot for cr-rl-public PPO 724M (MIT)."""

    def __init__(
        self,
        tables: str | Path,
        *,
        ref_id: str = "crrl-ppo-724m-v1",
        checkpoint: str | Path | None = None,
        weights_url: str = DEFAULT_WEIGHTS_URL,
        fallback_urls: tuple[str, ...] = (),
        sha256: str | None = DEFAULT_WEIGHTS_SHA256,
        source_url: str = DEFAULT_SOURCE_URL,
        source_sha256: str | None = None,
        device: str | None = None,
        threads: int | None = None,
        cache_dir: Path | None = None,
        weights_dir: str | Path | None = None,
        offline: bool = False,
    ) -> None:
        super().__init__()
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                f"PyTorch (`torch`) is required for reference opponent {ref_id!r}. "
                "Install PyTorch or pass `--opponents onnx` to use ONNX-only references."
            ) from exc

        src_dir = ensure_source_archive(
            source_url,
            sha256=source_sha256,
            ref_id=ref_id,
            subdir_name=f"src_{DEFAULT_SOURCE_COMMIT[:10]}",
            cache_dir=cache_dir,
            weights_dir=weights_dir,
            offline=offline,
        )
        if checkpoint is not None:
            ckpt_path = Path(checkpoint)
            if sha256 and sha256_file(ckpt_path) != sha256:
                raise ValueError(f"checkpoint sha256 mismatch for {ckpt_path}")
        else:
            ckpt_path = ensure_artifact(
                weights_url,
                fallback_urls=fallback_urls,
                sha256=sha256,
                ref_id=ref_id,
                filename="ppo_step724051358.pt",
                cache_dir=cache_dir,
                weights_dir=weights_dir,
                offline=offline,
            )

        os.environ["CRRL_HOME"] = str(src_dir)
        os.environ["CRRL_CKPT"] = str(ckpt_path)

        from . import _crrl_translate as CR

        d = device or os.environ.get("TOWERBENCH_TORCH_DEVICE", "auto")
        if d == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = "cuda" if d.startswith("cuda") and torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        n_threads = int(threads) if threads is not None else min(4, max(1, os.cpu_count() or 1))
        self.CR = CR
        self.tables = str(tables)
        self.ckpt_path = ckpt_path
        self.ckpt_sha256 = sha256 or sha256_file(ckpt_path)
        self.net, self.cfg = CR.load_model(str(ckpt_path), device=self.device, threads=n_threads)

    def bind(self, vector, registry=None) -> None:
        self.vector = vector
        self.layout = self.CR.Layout.from_vector(vector)
        self.static = self.CR.Static(
            self.layout, list(vector.buff_names), self.tables,
            net=self.net, cfg=self.cfg, device=self.device,
        )

    def new_player(self, env: int, seat: int, game):
        ad = self.CR.SeatAdapter(self.static)
        ad.rng = game.rng
        return ad

    def player_act(self, player, env: int, seat: int) -> int:
        h, ents = self.CR.split_obs(self.vector.observations[env, seat], self.layout)
        return int(player.act(h, ents, self.vector.masks[env, seat], player.rng))

    def describe(self) -> dict:
        return {
            "kind": "crrl-ppo-724m-v1",
            "license": "MIT",
            "runtime": "torch",
            "device": self.device,
            "weights_sha256": self.ckpt_sha256,
        }


def make(**kwargs) -> CrRlPpo724mBot:
    return CrRlPpo724mBot(**kwargs)
