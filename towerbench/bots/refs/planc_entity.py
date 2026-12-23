"""Self-contained reference opponent wrapper for Plan C Entity V2 checkpoints (MIT).

Zero bundled weights: downloads ``Kylmaro-PlanC-u280.pt`` or ``PlanC-EntityV2-106780410.pt``
directly from GitHub Releases and verifies SHA-256 digests before loading via PyTorch.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ...references import ensure_artifact, sha256_file
from .. import SingleGameBot

_PLANC_DIR = Path(__file__).resolve().parent / "_planc"

DEFAULT_U280_URL = (
    "https://github.com/kylmaroclash/kylmaro-ai/releases/download/models/Kylmaro-PlanC-u280.pt"
)
DEFAULT_U280_SHA256 = "bae7ce0d1844835ef3d23a3d1c50fb1904f0fe83687a3a8293a01549ec49d676"

DEFAULT_ENTITYV2_URL = (
    "https://github.com/kylmaroclash/kylmaro-ai/releases/download/models/PlanC-EntityV2-106780410.pt"
)
DEFAULT_ENTITYV2_SHA256 = "a0d98905dcdb51c50def569b33c96351b5f7ce6d17078ef439e19d7ac75ac0b3"


def _import_planc():
    if str(_PLANC_DIR) not in sys.path:
        sys.path.insert(0, str(_PLANC_DIR))
    from ._planc import planc_crforge as PC

    return PC


def _warmup_net(net: Any, PC: Any, device: str) -> None:
    import torch

    n_ent = 8
    o = {
        "scal": torch.zeros(1, PC.N_SCAL, device=device),
        "hand_id": torch.zeros(1, PC.N_HAND, dtype=torch.int16, device=device),
        "hand_form": torch.zeros(1, PC.N_HAND, dtype=torch.int8, device=device),
        "hand_num": torch.zeros(1, PC.N_HAND, 3, device=device),
        "deck_id": torch.zeros(1, 8, dtype=torch.int16, device=device),
        "deck_form": torch.zeros(1, 8, dtype=torch.int8, device=device),
        "opp_id": torch.zeros(1, PC.MAX_SEEN, dtype=torch.int16, device=device),
        "opp_form": torch.zeros(1, PC.MAX_SEEN, dtype=torch.int8, device=device),
        "opp_num": torch.zeros(1, PC.MAX_SEEN, 3, device=device),
        "ab_id": torch.zeros(1, 2, dtype=torch.int16, device=device),
        "ab_num": torch.zeros(1, 2, 2, device=device),
        "pend_id": torch.zeros(1, PC.MAX_PEND, dtype=torch.int16, device=device),
        "pend_num": torch.zeros(1, PC.MAX_PEND, 3, device=device),
        "last_id": torch.zeros(1, 1, dtype=torch.int16, device=device),
        "last_num": torch.zeros(1, 2, device=device),
        "card_mask": torch.ones(1, 7, dtype=torch.bool, device=device),
        "tstate": torch.zeros(1, dtype=torch.int16, device=device),
        "ent_id": torch.zeros(1, n_ent, 1, dtype=torch.int16, device=device),
        "ent_num": torch.zeros(1, n_ent, PC.N_ENT_F, dtype=torch.float16, device=device),
        "ab_ext": torch.zeros(1, 2, PC.AB_EXT, device=device),
        "hand_ext": torch.zeros(1, PC.N_HAND, PC.FORM_EXT, device=device),
        "opp_ext": torch.zeros(1, PC.MAX_SEEN, PC.FORM_EXT, device=device),
        "ent_ext": torch.zeros(1, n_ent, PC.N_STATUS, dtype=torch.float16, device=device),
        "ent_combat": torch.zeros(1, n_ent, PC.N_CORE, dtype=torch.float16, device=device),
        "opp_cycle": torch.zeros(1, PC.MAX_SEEN, 5, device=device),
    }
    o["ent_num"][0, 0, 0] = 1.0
    st = net.init_state(1, device)
    cuda = device.startswith("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
        out, _ = net.forward_policy(o, st)
        _ = net.place_logits(out, torch.tensor([1], device=device))


class PlanCEntityBot(SingleGameBot):
    """Stateful Entity-Transformer reference bot for Plan C Entity V2 checkpoints (MIT)."""

    needs_fields: bool = False
    hidden_reads: tuple[str, ...] = ()
    needs_oracle: bool = False

    def __init__(
        self,
        tables: str | Path,
        *,
        ref_id: str = "kylmaro-u280",
        checkpoint: str | Path | None = None,
        weights_url: str = DEFAULT_U280_URL,
        fallback_urls: tuple[str, ...] = (),
        sha256: str | None = DEFAULT_U280_SHA256,
        rule: str = "live",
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

        PC = _import_planc()
        self.PC = PC
        self.ref_id = ref_id
        self.tables = Path(tables)
        self.rule = rule

        d = device or os.environ.get("TOWERBENCH_TORCH_DEVICE", "auto")
        if d == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = "cuda" if d.startswith("cuda") and torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False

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
                cache_dir=cache_dir,
                weights_dir=weights_dir,
                offline=offline,
            )

        n_threads = int(threads) if threads is not None else min(4, max(1, os.cpu_count() or 1))
        self.ckpt_path = ckpt_path
        self.net, self.cfg, self.ckpt_sha256, self.ckpt_step = PC.load_planc_model(
            ckpt_path,
            device=self.device,
            threads=n_threads,
            expected_sha256=sha256,
        )
        _warmup_net(self.net, PC, self.device)

    def bind(self, vector: Any, registry: Any = None) -> None:
        self.vector = vector
        self.layout = self.PC.Layout.from_vector(vector)
        self.static = self.PC.Static(
            self.layout,
            list(vector.buff_names),
            self.tables,
            net=self.net,
            cfg=self.cfg,
            device=self.device,
            rule=self.rule,
        )

    def new_player(self, env: int, seat: int, game: Any):
        ad = self.PC.SeatAdapter(self.static)
        ad.rng = game.rng
        return ad

    def player_act(self, player: Any, env: int, seat: int) -> int:
        h, ents = self.PC.split_obs(self.vector.observations[env, seat], self.layout)
        return int(player.act(h, ents, self.vector.masks[env, seat], player.rng))

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.ref_id,
            "license": "MIT",
            "runtime": "torch",
            "device": self.device,
            "weights_sha256": self.ckpt_sha256,
        }


def make_u280(**kwargs) -> PlanCEntityBot:
    kwargs.setdefault("ref_id", "kylmaro-u280")
    kwargs.setdefault("weights_url", DEFAULT_U280_URL)
    kwargs.setdefault("sha256", DEFAULT_U280_SHA256)
    return PlanCEntityBot(**kwargs)


def make_entityv2(**kwargs) -> PlanCEntityBot:
    kwargs.setdefault("ref_id", "kylmaro-entityv2")
    kwargs.setdefault("weights_url", DEFAULT_ENTITYV2_URL)
    kwargs.setdefault("sha256", DEFAULT_ENTITYV2_SHA256)
    return PlanCEntityBot(**kwargs)


def make(**kwargs) -> PlanCEntityBot:
    return make_u280(**kwargs)
