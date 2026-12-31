"""Self-contained ONNX reference opponent wrapper for CRYPtonite v0.6 (CC BY-NC 4.0, crip-torium).

Zero bundled weights: downloads ``CRYPtonite-v0.6.onnx`` directly from Hugging Face and verifies
its SHA-256 digest before loading via ``onnxruntime``. Uses the same recurrent ONNX inference
protocol and Tournament-Standard level scaling as CRYPtonite v0.5.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .cryptonite_v05 import CRYPtoniteV05Bot

DEFAULT_URL = "https://huggingface.co/crip-torium/CRYPtonite/resolve/main/CRYPtonite-v0.6.onnx"
DEFAULT_SHA256 = "7e237ef08dac2227ea7584c965257794314b90d7a912cd54c4a360ad7abfad08"
MODEL_FILENAME = "CRYPtonite-v0.6.onnx"


class CRYPtoniteV06Bot(CRYPtoniteV05Bot):
    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info["kind"] = "onnx-recurrent-policy CRYPtonite v0.6"
        return info


def make(
    *,
    model_path: str | Path | None = None,
    ref_id: str = "cryptonite-v0-6",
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
) -> CRYPtoniteV06Bot:
    return CRYPtoniteV06Bot(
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
