"""The fixed rules of a TowerBench run (as stated on the site's Technical details page)."""

ENGINE_REPO = "https://github.com/voonhous/crforge"
ENGINE_TAG = "main-d2488107"
ENGINE_COMMIT = "d2488107"
GAME_DATA = "17.456.261213"

DECISION_TICKS = 5
"""a decision every 5 ticks (250 ms)"""
DECISION_DEADLINE_MS = 250.0
"""reference GPU real-time target: 250 ms per decision (one decision interval), measured per
bot call. Decisions above this threshold are not auto-forfeited and bots are not blanket-banned;
slowness and faults are reviewed case-by-case so only egregiously slow search models are rejected."""
CPU_DECISION_DEADLINE_MS = 2200.0
"""lenient CPU fallback reference: CPU-only evaluation is allowed and does not disqualify games;
models are given ample time on CPU so GPU-native models are not penalized when evaluated on CPU."""
HANG_WATCHDOG_S = 3.0
"""3 s hang watchdog for genuinely frozen bot calls; minor per-tick lag spikes never drop or
replace decisions with WAIT or auto-forfeit."""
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

# Incremental evaluation protocol constants (earliest-of-three stopping, caps, Swiss seeding,
# and minor-patch Gaussian innovation variance calibration).
HEADLINE_TOP_P = 5
"""places tested on Headline boards (Overall and Best Deck)"""
HEADLINE_EPS = 0.015
"""ordered top-P settling tolerance on Headline boards (1.5 pp in win rate against the field)"""
HEADLINE_PRECISION_FLOOR = 0.020
"""pairwise 95% CI half-width floor on Headline boards (2.0 pp): practical tie once reached"""

DECK_TOP_P = 3
"""places tested on Fixed-Deck boards"""
DECK_EPS = 0.030
"""ordered top-P settling tolerance on Fixed-Deck boards (3.0 pp in win rate against the field)"""
DECK_PRECISION_FLOOR = 0.040
"""pairwise 95% CI half-width floor on Fixed-Deck boards (4.0 pp): practical tie once reached"""

STOPPING_DELTA = 0.05
"""ordered top-P settling confidence failure rate (1 - delta = 95% posterior support)"""

CAP_RESET_PER_MODEL = 1000
"""hard fresh-game cap for a full season reset: 1,000 * N games (~2,000 appearances/model)"""
CAP_ENTRANT = 2500
"""hard fresh-game cap for a single entrant insertion (O(1) in field size N)"""
CAP_PATCH_PER_MODEL = 150
"""hard fresh-game cap for a minor balance patch: 150 * N fresh games"""

PATCH_ESCALATE_WEIGHT = 0.50
"""escalate a balance patch to a clean-slate full reset if exposed meta deck weight > 50%"""
SWISS_ADJACENT_SHARE = 0.75
"""share of reset seed-pass pairings placed in adjacent archived rank bands (sampling-only)"""

DEFAULT_PATCH_Q = {
    "q_mu0": 0.01,
    "q_b0": 0.01,
    "lam_b": 0.20,
    "q_a0": 0.005,
    "lam_a": 0.05,
    "q_m0": 0.01,
    "lam_m": 0.20,
}
"""default raw innovation variances (before logit-preserving recentering) for minor patches:
general strength mu (q_mu0), piloting b(i,d) (q_b0 + lam_b * r(d)), defense a(i,h)
(q_a0 + lam_a * r(h)), and antisymmetric matchup m(d,h) (q_m0 + lam_m * max(r(d), r(h)))."""
