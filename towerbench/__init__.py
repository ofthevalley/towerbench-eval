"""TowerBench evaluation library & CLI for Clash Royale bots targeting crforge."""
from __future__ import annotations

__version__ = "0.2.0"

from .bots import Bot, Game, PerSeatBot, SingleGameBot, from_fn
from .deck import Deck, load_deck
from .diagnostics import TestResult
from .lookahead import PublicLookahead
from .references import SnapshotVersionMismatchError, resolve_snapshot
from .sdk import (
    CompareResult,
    EvalResult,
    Evaluator,
    compare,
    head_to_head,
    list_decks,
    list_snapshots,
    test,
)
from .vocab import VocabRemap

__all__ = [
    "__version__",
    "Bot",
    "SingleGameBot",
    "PerSeatBot",
    "Game",
    "from_fn",
    "PublicLookahead",
    "VocabRemap",
    "Deck",
    "load_deck",
    "Evaluator",
    "EvalResult",
    "TestResult",
    "CompareResult",
    "test",
    "compare",
    "head_to_head",
    "list_decks",
    "list_snapshots",
    "resolve_snapshot",
    "SnapshotVersionMismatchError",
]
