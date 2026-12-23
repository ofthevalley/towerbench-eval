"""Self-contained reference opponent wrapper for RoyaleFish B-general-12m-424k (Apache-2.0).

Zero bundled weights and zero ``royalesim`` wheel required: uses the bundled 27 KB static
vocabulary shim (``towerbench/data/rf_vocab.json``) when ``royalesim`` is not installed, and
downloads the pinned RoyaleFish source archive and checkpoint directly from GitHub with SHA-256
verification.
"""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

from ...references import ensure_artifact, ensure_source_archive, sha256_file
from .. import SingleGameBot

DEFAULT_SOURCE_COMMIT = "706c5c9acfdba50dd901a8d21014f8eba8b9d96d"
DEFAULT_WEIGHTS_URL = (
    f"https://raw.githubusercontent.com/fabiospalla9-tech/RoyaleFish/"
    f"{DEFAULT_SOURCE_COMMIT}/models/B-general-12m-424k.pt"
)
DEFAULT_WEIGHTS_SHA256 = "83d550fdcf6aae2d08f0da4bfc93245a79120d69878e7ee55d997fa6159bb220"
DEFAULT_SOURCE_URL = (
    f"https://github.com/fabiospalla9-tech/RoyaleFish/archive/{DEFAULT_SOURCE_COMMIT}.tar.gz"
)
DEFAULT_RF_TABLE = "client160635007_20261103"
RF_VOCAB_PATH = Path(__file__).resolve().parents[2] / "data" / "rf_vocab.json"

HIDDEN_READS = (
    "enemy.ability.champion.true",
    "enemy.ability.state.true",
    "enemy.ability.cooldown_ms.true",
    "enemy.ability.charges.true",
)


def _install_royalesim_shim() -> None:
    """Provide the 4 static vocabulary constants RoyaleFish's encoder reads when ``royalesim`` is absent."""
    if "royalesim" in sys.modules:
        return
    try:
        import royalesim  # noqa: F401
        return
    except ImportError:
        pass
    blob = json.loads(RF_VOCAB_PATH.read_text(encoding="utf-8"))
    mod = types.ModuleType("royalesim")
    mod.STATUS_BITS = list(blob["status_bits"])

    class _ShimBattle:
        def __init__(self, card_names=None, slot_of_k=None, calibration_overrides=None):
            self._is16 = bool(calibration_overrides and calibration_overrides.get("cards.CARD_TABLE"))

        def catalogue_json(self) -> str:
            return json.dumps(blob["cat16"] if self._is16 else blob["cat0"])

        def unit_types_json(self) -> str:
            return json.dumps(blob["units16"] if self._is16 else blob["units0"])

    mod.Battle = _ShimBattle
    sys.modules["royalesim"] = mod


class RoyaleFish12mBot(SingleGameBot):
    """Reference bot for RoyaleFish B-general-12m-424k (Apache-2.0)."""

    needs_fields = True
    hidden_reads = HIDDEN_READS

    def __init__(
        self,
        tables: str | Path,
        *,
        ref_id: str = "royalefish-general-12m-v424k-r2",
        checkpoint: str | Path | None = None,
        weights_url: str = DEFAULT_WEIGHTS_URL,
        fallback_urls: tuple[str, ...] = (),
        sha256: str | None = DEFAULT_WEIGHTS_SHA256,
        source_url: str = DEFAULT_SOURCE_URL,
        source_sha256: str | None = None,
        rf_table: str = DEFAULT_RF_TABLE,
        threads: int | None = None,
        cache_dir: Path | None = None,
        weights_dir: str | Path | None = None,
        offline: bool = False,
    ) -> None:
        super().__init__()
        try:
            import torch  # noqa: F401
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
                filename="B-general-12m-424k.pt",
                cache_dir=cache_dir,
                weights_dir=weights_dir,
                offline=offline,
            )

        n_threads = int(threads) if threads is not None else min(4, max(1, os.cpu_count() or 1))
        _install_royalesim_shim()
        os.environ["RF_HOME"] = str(src_dir)
        os.environ["RF_CKPT"] = str(ckpt_path)
        os.environ["RF_TABLE"] = rf_table
        os.environ["RF_THREADS"] = str(n_threads)

        from . import _rf_translate as RC

        self.RC = RC
        self.tables = str(tables)
        self.ckpt_path = ckpt_path
        self.ckpt_sha256 = sha256 or sha256_file(ckpt_path)
        self.model = RC.load_model()

    def bind(self, vector, registry=None) -> None:
        self.vector = vector
        self.static = self.RC.Static(vector.vocabulary, vector.buff_names, self.tables)
        self.view = registry.view(vector.fields, self.RC.READS + self.RC.ENEMY_ABILITY_READS)
        self.first_ability = vector.schema.first_ability

    def new_player(self, env: int, seat: int, game):
        ad = self.RC.RoyaleFishAdapter(self.static, self.model, seed=int(game.rng.integers(0, 2**31)))
        ad.view_ticks = 5
        return ad

    def player_act(self, player, env: int, seat: int) -> int:
        return int(player.act(self.view, seat, self.vector.masks[env, seat], env, self.first_ability))

    def describe(self) -> dict:
        return {
            "kind": "royalefish-general-12m-v424k-r2",
            "license": "Apache-2.0",
            "runtime": "torch",
            "weights_sha256": self.ckpt_sha256,
        }


def make(**kwargs) -> RoyaleFish12mBot:
    return RoyaleFish12mBot(**kwargs)
