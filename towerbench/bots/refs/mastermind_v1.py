"""Self-contained reference opponent wrapper for Mastermind v1 (AGPL-3.0-only, Mr-Badass2).

Zero bundled weights or AGPL source code: downloads the pinned upstream repository archive and
checkpoint directly from GitHub into the local cache and verifies SHA-256 digests before loading
via pure PyTorch.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

from ...references import default_cache_dir, ensure_artifact, ensure_source_archive, sha256_file
from .. import Bot

DEFAULT_SOURCE_COMMIT = "ca07ef4e56e1af3bc80d3e6a61b13f8f03bda0f8"
DEFAULT_WEIGHTS_URL = (
    f"https://raw.githubusercontent.com/Mr-Badass2/mastermind-v1/"
    f"{DEFAULT_SOURCE_COMMIT}/weights/mastermind_v1.pt"
)
DEFAULT_WEIGHTS_SHA256 = "b6cdfdbeb722ad5202749f63187d874ef12c1113d7c7d38af689fc4946186514"
DEFAULT_TABLES_SHA256 = "cae81bb2f7bc44603aacb1c399b3f40faf4fe5724f3be24a70be196a652d9f7e"
DEFAULT_SOURCE_URL = (
    f"https://github.com/Mr-Badass2/mastermind-v1/archive/{DEFAULT_SOURCE_COMMIT}.tar.gz"
)


def _load_upstream_bot_module(src_dir: Path) -> Any:
    """Load Mastermind v1's ``bot.py`` under a private module name to avoid colliding with user ``bot`` modules."""
    src_str = str(src_dir.resolve())
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    bot_py = src_dir / "bot.py"
    if not bot_py.is_file():
        raise FileNotFoundError(f"Mastermind v1 upstream bot.py not found at {bot_py}")
    mod_name = "_towerbench_mastermind_v1_upstream"
    cached = sys.modules.get(mod_name)
    if cached is not None and Path(getattr(cached, "__file__", "")).resolve() == bot_py.resolve():
        return cached
    spec = importlib.util.spec_from_file_location(mod_name, bot_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load Mastermind v1 module from {bot_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _resolve_checkpoint(
    *,
    src_dir: Path,
    ref_id: str,
    checkpoint: str | Path | None,
    weights_url: str,
    fallback_urls: tuple[str, ...],
    sha256: str | None,
    cache_dir: Path | None,
    weights_dir: str | Path | None,
    offline: bool,
) -> Path:
    """Resolve and SHA-256-verify Mastermind v1 weights without duplicate downloads when bundled in ``src_dir``."""
    fname = "mastermind_v1.pt"
    if checkpoint is not None:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Mastermind v1 checkpoint not found at {ckpt_path}")
        if sha256 and sha256_file(ckpt_path) != sha256:
            raise ValueError(f"checkpoint sha256 mismatch for {ckpt_path}")
        return ckpt_path

    if weights_dir is not None:
        wdir = Path(weights_dir)
        for cand in (wdir / ref_id / fname, wdir / fname):
            if cand.is_file():
                if sha256 and sha256_file(cand) != sha256:
                    raise ValueError(f"checkpoint sha256 mismatch for {cand}")
                return cand

    cdir = cache_dir or default_cache_dir()
    cached_ckpt = cdir / "models" / ref_id / fname
    if cached_ckpt.is_file() and (not sha256 or sha256_file(cached_ckpt) == sha256):
        return cached_ckpt

    bundled_ckpt = src_dir / "weights" / fname
    if bundled_ckpt.is_file() and (not sha256 or sha256_file(bundled_ckpt) == sha256):
        return bundled_ckpt

    return ensure_artifact(
        weights_url,
        fallback_urls=fallback_urls,
        sha256=sha256,
        ref_id=ref_id,
        filename=fname,
        cache_dir=cache_dir,
        weights_dir=weights_dir,
        offline=offline,
    )


class MastermindV1Bot(Bot):
    """GPU-batched (and CPU-compatible) fair-play reference bot for Mastermind v1 (AGPL-3.0-only)."""

    needs_fields: bool = False
    hidden_reads: tuple[str, ...] = ()
    needs_oracle: bool = False
    max_batch: int | None = None

    def __init__(
        self,
        *,
        tables: str | Path | None = None,
        ref_id: str = "mastermind-v1",
        checkpoint: str | Path | None = None,
        weights_url: str = DEFAULT_WEIGHTS_URL,
        fallback_urls: tuple[str, ...] = (),
        sha256: str | None = DEFAULT_WEIGHTS_SHA256,
        tables_sha256: str | None = DEFAULT_TABLES_SHA256,
        source_url: str = DEFAULT_SOURCE_URL,
        source_sha256: str | None = None,
        source_dir: str | Path | None = None,
        gate_temp: float = 1.0,
        cand_temp: float = 0.25,
        tile_temp: float = 0.25,
        cand_top_p: float = 0.9,
        tile_top_p: float = 0.9,
        device: str | None = None,
        dtype: str | None = None,
        threads: int | None = None,
        cache_dir: Path | None = None,
        weights_dir: str | Path | None = None,
        offline: bool = False,
    ) -> None:
        del tables  # Mastermind v1 uses its own bundled static tables (mastermind/data/tables.json.gz)
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                f"PyTorch (`torch`) is required for reference opponent {ref_id!r}. "
                "Install PyTorch or pass `--opponents onnx` to use ONNX-only references."
            ) from exc

        if source_dir is not None:
            src_dir = Path(source_dir)
            if not src_dir.is_dir():
                raise FileNotFoundError(f"Mastermind v1 source_dir not found at {src_dir}")
        else:
            src_dir = ensure_source_archive(
                source_url,
                sha256=source_sha256,
                ref_id=ref_id,
                subdir_name=f"src_{DEFAULT_SOURCE_COMMIT[:10]}",
                cache_dir=cache_dir,
                weights_dir=weights_dir,
                offline=offline,
            )

        ckpt_path = _resolve_checkpoint(
            src_dir=src_dir,
            ref_id=ref_id,
            checkpoint=checkpoint,
            weights_url=weights_url,
            fallback_urls=tuple(fallback_urls),
            sha256=sha256,
            cache_dir=cache_dir,
            weights_dir=weights_dir,
            offline=offline,
        )

        tables_path = src_dir / "mastermind" / "data" / "tables.json.gz"
        upstream = _load_upstream_bot_module(src_dir)
        self.ref_id = str(ref_id)
        self.src_dir = src_dir
        self.ckpt_path = ckpt_path
        self._inner = upstream.MastermindBot(
            checkpoint=ckpt_path,
            tables_path=tables_path,
            sha256=sha256,
            tables_sha256=tables_sha256,
            gate_temp=gate_temp,
            cand_temp=cand_temp,
            tile_temp=tile_temp,
            cand_top_p=cand_top_p,
            tile_top_p=tile_top_p,
            device=device,
            dtype=dtype,
            threads=threads,
        )

    def bind(self, vector: Any, registry: Any = None) -> None:
        self.vector = vector
        self._inner.bind(vector, registry=registry)

    def begin(self, env: int, seat: int, game: Any) -> None:
        self._inner.begin(env, seat, game)

    def act(self, envs: Any, seats: Any) -> Any:
        return self._inner.act(envs, seats)

    def end(self, env: int, seat: int) -> None:
        self._inner.end(env, seat)

    def describe(self) -> dict[str, Any]:
        info = dict(self._inner.describe())
        info.setdefault("kind", "mastermind-v1")
        info.setdefault("license", "AGPL-3.0-only")
        info.setdefault("runtime", "torch")
        return info


def make(**kwargs: Any) -> MastermindV1Bot:
    return MastermindV1Bot(**kwargs)
