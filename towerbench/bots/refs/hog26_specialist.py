"""Self-contained reference opponent wrappers for Hog 2.6 Specialist v0.2 and v0.1 (AGPL-3.0, riccont).

Fine-tuned from Mastermind v1 on Hog 2.6 only. Zero bundled weights or AGPL source code: reuses
Mastermind v1's pinned inference architecture and downloads the fine-tuned checkpoints directly
from ``riccont/crai`` into the local cache.

Always paired with ``specialist_only: true`` and ``locked_deck: "hog-26"`` in snapshot manifests;
never auto-selected by generalist presets.
"""
from __future__ import annotations

from typing import Any

from .mastermind_v1 import MastermindV1Bot

DEFAULT_CRAI_COMMIT = "e8713a3ce7c9044648967bff40cb228703fd96b3"
DEFAULT_V02_URL = (
    f"https://raw.githubusercontent.com/riccont/crai/"
    f"{DEFAULT_CRAI_COMMIT}/checkpoints/2_6hog_expert/hog26-specialist-v0.2.pt"
)
DEFAULT_V01_URL = (
    f"https://raw.githubusercontent.com/riccont/crai/"
    f"{DEFAULT_CRAI_COMMIT}/checkpoints/2_6hog_expert/hog26-specialist-v0.1.pt"
)


class Hog26SpecialistBot(MastermindV1Bot):
    def __init__(self, *, variant: str = "hog26-specialist-v0-2", **kwargs: Any) -> None:
        self.variant = variant
        super().__init__(**kwargs)

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info["kind"] = self.variant
        info["locked_deck"] = "hog-26"
        return info


def make_v02(
    *,
    weights_url: str = DEFAULT_V02_URL,
    sha256: str | None = None,
    **kwargs: Any,
) -> Hog26SpecialistBot:
    return Hog26SpecialistBot(
        variant="hog26-specialist-v0-2",
        weights_url=weights_url,
        sha256=sha256,
        **kwargs,
    )


def make_v01(
    *,
    weights_url: str = DEFAULT_V01_URL,
    sha256: str | None = None,
    **kwargs: Any,
) -> Hog26SpecialistBot:
    return Hog26SpecialistBot(
        variant="hog26-specialist-v0-1",
        weights_url=weights_url,
        sha256=sha256,
        **kwargs,
    )
