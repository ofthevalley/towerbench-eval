"""The fixed rules of a TowerBench run (as stated on the site's Technical details page)."""

ENGINE_REPO = "https://github.com/voonhous/crforge"
ENGINE_TAG = "v16.635.13-range-16.635.10-16.635.13"
ENGINE_COMMIT = "1f4243c4aec474199ba83edc329b651686c350c6"
GAME_DATA = "16.635.8"

DECISION_TICKS = 5
"""a decision every 5 ticks (250 ms)"""
DECISION_DEADLINE_MS = 250.0
"""real time: each decision is due within 250 ms of wall time (one decision interval), measured per
bot, game and decision from the call that hands the bot its observation to the action it returns;
a late decision is forfeited (the wait is applied, the late answer is dropped). The rule of the GPU runs
(runs 2-31, before 9 Dec 2026); CPU-only runs use CPU_DECISION_DEADLINE_MS below."""
CPU_DECISION_DEADLINE_MS = 2200.0
"""CPU-only runs (since 9 Dec 2026): one dedicated CPU core per bot seat and no GPU; each decision is due
within 2,200 ms on the reference core (Intel Core i7 11th gen, "Intel64 Family 6 Model 140"). That is the
250 ms real-time deadline times the largest CPU-to-V100 slowdown measured on the board's GPU bots: at
the 95th percentile of decision time, FirstLight Everlight 343 ms on the reference core vs 38.9 ms on a
V100 (8.8x) and RoyaleFish v275 322 vs 40.7 ms (7.9x), so a bot that runs in real time on a V100 fits.
On another CPU the deadline is scaled by that CPU's measured speed against the reference core
(CPU_SPEED), and the run's manifest records the deadline it was played with."""
CPU_SPEED = {"Intel64 Family 6 Model 140": 1.0, "Intel Core Processor (Haswell": 1.43}
"""decision-time ratio of a CPU to the reference core: the median over the bots timed on both
(Lily IL 1.41, Lily PPO 1.30, Buttercup v2 1.45, RoyaleFish 12M 1.62, ... ; runs 18-31)"""
MAX_LATE_SHARE = 0.05
"""a bot that misses more than 5% of its deadlines over a run is not listed"""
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
"""used only when no anchor is given"""
ANCHOR_BOT = "lily-il-20261130"
ANCHOR_RATING = 1000.0
"""the reference bot whose rating is fixed; every other rating is measured from it"""

PRIOR_SD = 400.0
"""weak prior on every rating, N(mean, 400^2): worth under one game (since 5 Dec 2026)"""
PAIR_CAP = 200
"""a pair with n games counts as min(n, 200) games in the fit (since 5 Dec 2026)"""
PLACEMENT_GAMES = 200
"""a new bot or specialist entry plays 200 placement games; below that it is shown provisional"""
PLACEMENT_SWEEP_MATCHUPS = 3
"""placement opens with 3 matchups (6 games) against every opponent; the rest go where they tell
the most (in proportion to p(1 - p) at the current estimate)"""

FORM_SLOTS = {"normal": 0, "evo": "slot_evolution", "hero": "slot_hero"}
