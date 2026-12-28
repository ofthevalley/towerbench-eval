# TowerBench Environment & Evaluation Specification

This document specifies the simulation environment, match rules, hardware/timing policy, and adapter constraints used by TowerBench and `towerbench-eval`.

For statistical rating methodology and adaptive match scheduling, see the [TowerBench technical report](https://ofthevalley.cc/blog/towerbench-eval/) ([PDF](https://ofthevalley.cc/assets/papers/towerbench-eval.pdf)). For versioned calibration snapshots, see [`docs/snapshots.md`](snapshots.md).

## Simulation Environment

| Parameter | Value |
|---|---|
| Simulator | [`crforge`](https://github.com/voonhous/crforge) (`main-d2488107`, commit `d2488107`) |
| Game data | `17.456.261213` (see `towerbench snapshots` for active & frozen editions) |
| Environment wrapper | `crforge-env 0.1.0` (Field Registry v1.2) |
| Observation | Schema 5 — `7,024` `int32` values per seat (public seat state only; `own.queue[1..3] == -1` until revealed) |
| Action space | `2,307` discrete actions (legal action mask provided every decision tick) |
| Battle mode | 1v1 ladder battle |
| Card level | 11 |
| Tower level | 11 |
| Simulation tick | 50 ms |
| Decision interval | 5 ticks (250 ms game time) |
| Command delay | 20 ticks (1.0 s) |
| Regulation time | 180 s |
| Overtime | Up to 120 s |

## Match & Scoring Rules

- **Card & tower level:** All calibrated TowerBench evaluations run at **Level 11 (Tournament Standard)** for both cards and towers (`4 Hz` / 5 ticks per decision, standard 1v1 Ladder — matching `crforge`'s `EnvConfig.DEFAULT`). If a model was trained on Level 16 (Path of Legends / live-play) data, make sure it normalizes HP/damage by `max_hp` or trains at Level 11.
- **Deck pool:** Official leaderboard evaluations use an active top-ladder meta deck pool updated periodically from ranked replays (run `towerbench decks` to inspect the active snapshot's exact decks and weights). Every generalist entrant is tested across all archetypes in the pool.
- **Paired games:** Every matchup is played twice with the same random seed and swapped seats (each bot keeps its assigned deck across both games) to cancel battle RNG and true-red/true-blue seat asymmetry.
- **Draws & faults:** Draws count as `0.5` wins. Faulted, crashed, or truncated games are excluded from the rating fit and reviewed case by case.

## Fair Play Principle

TowerBench makes an opinionated choice to enforce **human-equivalent fair play** at the observation-schema level: bots only receive public seat state (their own deck/slots/tower and what has been visibly played on the arena — never the opponent's hidden hand, unrevealed deck, true elixir, or battle RNG). While evaluating omniscient bots is technically possible, there is no principled boundary once hidden information is allowed, so restricting the schema to public state is required to keep rankings fair and comparable.

- **Schema 5 own-queue public-information parity (`own.queue[1..3]`):** In `crforge` Schema 5 (`main-d2488107`, Field Registry v1.2), `own.queue[0]` mirrors `own.next_card` (the next card shown in the player's HUD), while `own.queue[1..3]` hold `-1` for unseen cards behind `own.next_card` until those cards are revealed by card plays. Adapters reading `queue` directly must guard against `-1` sentinels (or use `tb.parse_obs(...)`, which filters unseen `-1` entries cleanly).
- **Optional public-state lookahead (`PublicLookahead`):** Bots may opt in (`needs_oracle = True`) to forward physics projection via `oracle.project()` strictly on visible public state. To preserve fair play, every fork:
  1. **Withdraws unseen opponent in-flight commands** queued during the 20-tick (1.0 s) command delay that the calling seat has not yet observed (the calling seat's own in-flight plays remain intact).
  2. **Forces the opponent to play `WAIT`** on every projected step — projections can never query, simulate, or probe the opponent's unseen hand or deck.
  3. **Reseeds fork RNG independently** from the live battle RNG stream so projections cannot peek at future random outcomes.
  4. **Expires handles at the end of the turn** and counts all wall-clock projection time toward the per-decision timing budget.
  5. **Discloses lookahead usage** in CLI summaries, `summary.json`, and HTML/PDF eval reports via a `Lookahead` badge.

`towerbench test` explicitly checks the fair-play boundary (hidden-deck invariance before cards are revealed).

## Hardware & Timing Policy

- **Standard hardware:** 1 dedicated CPU core and 1 NVIDIA GPU (V100 or newer) per bot.
- **CPU-only fallback:** Permitted as a lenient fallback with ample time so GPU-native models are not penalized; running on CPU does not disqualify games.
- **Reference timing:** 250 ms real-time reference target per decision on standard GPU hardware.
  - A seat's first decision in each game is an untimed warm-up (model load / compilation).
  - Batched bots are timed per call.
  - Decisions exceeding 250 ms are not automatically forfeited and bots are not blanket-banned; slowness is reviewed case by case so only egregiously slow search models are rejected.

## Adapters & Diagnostics

- **Translation adapters:** Bots trained for other simulators or earlier game-data versions run through an adapter that translates observations and actions.
  - Feature computation derived strictly from visible public game state (no hidden opponent hand, elixir, or battle RNG) is permitted as long as it is not egregious.
  - Bots needing `crforge`'s named field export (Field Registry v1.2: `own.plays.*`, `entity.visible`, and the four public-equivalent enemy champion ability fields `tb.ENEMY_ABILITY_PUBLIC_READS`) may set `needs_fields = True` on their `Bot` subclass; genuinely hidden fields remain blocked by `PublicRegistry`.
  - Static game-data tables (`view.static_tables()`), coordinate helpers, Mask Rule 2 tile snapping (`tb.snap_action`), and safe Schema 5 parsing (`tb.parse_obs`) are provided in `towerbench` for external adapters (see [`docs/guide.md`](guide.md#adapting-non-crforge-models)).
  - Models trained on an earlier data version receive card-name vocabulary translation, with proxy mappings only where an unseen card or form would otherwise be missing.
- **Pre-submission diagnostics:** Run `towerbench test --bot <module:factory>` before training or submitting to verify interface compliance, action-mask legality, run-time refusals, seat symmetry, mid/late-game stall detection, Evolution/Champion ability handling, state-reset hygiene, and decision latency.
