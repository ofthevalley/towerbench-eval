"""The fixed rules of a TowerBench run (as stated on the site's Technical details page)."""

ENGINE_REPO = "https://github.com/voonhous/crforge"
ENGINE_TAG = "v16.635.13-range-16.635.10-16.635.13"
ENGINE_COMMIT = "1f4243c4aec474199ba83edc329b651686c350c6"
GAME_DATA = "16.635.8"

DECISION_TICKS = 5
"""a decision every 5 ticks (250 ms)"""
CARD_LEVEL = 11
TOWER_LEVEL = 11
MASK_VERSION = 2
"""crforge's default mask rule: a play's tile is open only where the card lands unmoved"""
COMMAND_DELAY_TICKS = 20
"""crforge's fixed play delay; checked against the schema at start"""
HASH_EVERY_TICKS = 100
MAX_DECISIONS = 1300
"""a guard only: regulation plus the longest overtime is 6,000 ticks (1,200 decisions)"""

ELO_SCALE = 400.0
ELO_MEAN = 1000.0

FORM_SLOTS = {"normal": 0, "evo": "slot_evolution", "hero": "slot_hero"}
