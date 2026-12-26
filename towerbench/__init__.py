"""TowerBench evaluation library & CLI for Clash Royale bots targeting crforge."""
from __future__ import annotations

__version__ = "0.2.1"

from .adapter import (
    ENEMY_ABILITY_PUBLIC_READS,
    ParsedAbility,
    ParsedEnemyPlay,
    ParsedEntity,
    ParsedHandSlot,
    ParsedObs,
    ParsedPending,
    StaticTables,
    battle_delta_to_seat,
    battle_tile_to_seat,
    battle_to_seat,
    decode_action,
    legal_tiles_for_slot,
    parse_obs,
    scale_card_stat,
    seat_delta_to_battle,
    seat_tile_to_battle,
    seat_to_battle,
    snap_action,
    tile_center,
)
from .bots import Bot, Game, PerSeatBot, SingleGameBot, from_fn
from .deck import Deck, load_deck
from .diagnostics import TestResult, build_diagnostic_analytics, format_diagnostic_report
from .lookahead import PublicLookahead
from .references import SnapshotVersionMismatchError, resolve_snapshot
from .sdk import (
    CompareResult,
    EvalResult,
    Evaluator,
    MultiEvalResult,
    compare,
    head_to_head,
    list_decks,
    list_opponents,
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
    "ENEMY_ABILITY_PUBLIC_READS",
    "StaticTables",
    "ParsedObs",
    "ParsedEntity",
    "ParsedHandSlot",
    "ParsedPending",
    "ParsedEnemyPlay",
    "ParsedAbility",
    "parse_obs",
    "snap_action",
    "legal_tiles_for_slot",
    "decode_action",
    "seat_to_battle",
    "battle_to_seat",
    "seat_delta_to_battle",
    "battle_delta_to_seat",
    "seat_tile_to_battle",
    "battle_tile_to_seat",
    "tile_center",
    "scale_card_stat",
    "Deck",
    "load_deck",
    "Evaluator",
    "EvalResult",
    "MultiEvalResult",
    "TestResult",
    "CompareResult",
    "build_diagnostic_analytics",
    "format_diagnostic_report",
    "test",
    "compare",
    "head_to_head",
    "list_decks",
    "list_opponents",
    "list_snapshots",
    "resolve_snapshot",
    "SnapshotVersionMismatchError",
]
