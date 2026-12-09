# TowerBench evaluation code

The code that plays and rates [TowerBench](https://ofthevalley.cc/towerbench/), an Elo leaderboard for open bots in the Clash Royale simulator [crforge](https://github.com/voonhous/crforge).

TowerBench plays public checkpoints from different projects against each other in one frozen engine, so their results can be compared on one scale. Every game runs in the simulator; nothing touches the real game or any account. Seeds are fixed by commit-reveal before each run, and every game replays bit for bit from its recorded actions. Leaderboard: https://ofthevalley.cc/towerbench/ (中文：https://ofthevalley.cc/towerbench/zh/)

TowerBench 是皇室战争模拟器 crforge 中开源 AI 的 Elo 评分排行榜；本仓库是它的对局与评分代码。

It holds the match runner, the seed and schedule derivation, the rating fit, the bot interface, the deck pool, and the results of each run. It does not hold game tables, game files or model weights.

## Rules

| | |
|---|---|
| Engine | crforge `v16.635.13-range-16.635.10-16.635.13` (commit `1f4243c`), game data 16.635.8, `crforge-env` 0.1.0 |
| Battle | 1v1 ladder battle, card and tower level 11, decision every 5 ticks, 20-tick command delay, 180 s plus up to 120 s overtime |
| Real time | each decision is due within 250 ms of wall time (one decision interval), per bot, game and decision, from handing the bot its observation to its action, adapter included; a late decision is forfeited (the wait is applied, the late answer dropped); a bot late on more than 5% of its decisions over a run is not listed; a seat's first decision of each game (warm-up, model load) is not timed. Hardware per bot seat: one dedicated CPU core and one NVIDIA GPU of compute capability 7.0 or newer (V100 or newer), which the bot may use; the CPU and GPU models are recorded in each game record (`hardware`) and in `bots.json`. Run 1 was played before this rule and has no decision times. **Since 9 Dec 2026 (run 32 on), runs are CPU only:** one dedicated CPU core per bot seat and no GPU, and each decision is due within 2,200 ms on the reference core (Intel Core i7 11th gen), scaled by the CPU's measured speed on other machines (`rules.CPU_DECISION_DEADLINE_MS`, `rules.CPU_SPEED`; the VPS's Haswell cores get 3,146 ms). 2,200 ms is 250 ms times the largest slowdown from a V100 to the reference core measured on the board's GPU bots (FirstLight Everlight, 8.8× at the 95th percentile of decision time), so a bot that runs in real time on a V100 fits. Each run's manifest records its deadline (`rules.decision_deadline_ms`) and hardware rule (`rules.hardware`). |
| Decks | `pool/decks.json`, 200 decks numbered 1–200; each deck includes its tower troop. The archetype of each pool deck (its win condition, e.g. Hog, Graveyard, Lava Hound) is in `pool/deck_archetypes.json` |
| Schedule | runs 1–4: full round robin, 50 matchups per pair. Since 5 Dec 2026 a new bot plays **200 placement games**: 3 matchups (6 games) against every opponent, then the rest split over the opponents in proportion to p(1 − p) at its current rating (`towerbench allocate`), each part committed as its own run with an explicit plan. In every run, in each matchup each bot draws a deck from the pool, in proportion to how often it was played in the replay set (`pool/deck_weights.json`; runs 1–4 drew uniformly, and each run's manifest records which); a matchup is two games on one seed, the second with the bots swapping seats (the decks stay on their seats) |
| Seeds | commit-reveal: the SHA-256 of a secret salt and a future drand round are recorded before the run; seeds and deck draws come from the salt, the round's randomness and the matchup id (`towerbench/seeds.py`); the salt is published after the run |
| Specialists | a specialist entry is a model with one fixed deck. Entries play only the frozen generalist board (never each other); the generalist always draws its deck as above, and in an entry's matchup game 1 swaps the bots together with their decks, so the entry keeps its deck on both seats. Each entry's rating is fitted against the frozen generalist ratings, which do not move (`towerbench rate-specialists`). Specialist decks are kept apart from the pool, by name, in `pool/specialist_decks.json`, each with its archetype (the label the specialist board shows) and, when it has the same cards as a pool deck, that deck's id; a run records the specialist decks it plays in its manifest. |
| Mirror boards | one leaderboard per archetype (first: Hog 2.6), where every entry plays its own deck of that archetype (its own variant allowed) and entries play each other. A mirror run is committed with `--mirror ARCHETYPE`; every entry in it has a fixed deck, and both games of a matchup keep each entry on its deck while the seats swap. A mirror board is rated on its own (`towerbench rate` over its mirror runs) with Lily Baseline on that deck fixed at 1000, so its ratings are not comparable with the other boards. |
| Rating | Bradley-Terry maximum likelihood over all games, scale 400, base 10, a draw is half a win; since 5 Dec 2026 with a weak prior N(mean, 400²) on every rating (worth under one game) and a pair cap (a pair with n games counts as min(n, 200) games), which moved runs 1–4 by at most 5 points; a bot with fewer than 200 games is provisional; anchored so Lily Baseline (`lily-il-20261130`, `rules.ANCHOR_BOT`) sits at 1000 (mean 1000 only when no anchor is given); bootstrap confidence intervals |

The rules are constants in `towerbench/rules.py` and `towerbench/schedule.py`.

## Layout

```
towerbench/
  seeds.py      salt, commitment, drand, seed and deck derivation
  schedule.py   round robin, matchups, sharding
  runner.py     plays games on a crforge VectorBattle, writes one JSON line per game
  replay.py     replays game records without the bots and checks them
  rating.py     Bradley-Terry fit, per-bot summary, bootstrap intervals
  bots/         the bot interface, crforge's ScriptedBot, clash-ai networks
  cli.py        python -m towerbench <command>
pool/decks.json the deck pool
pool/deck_archetypes.json  archetype of each pool deck
pool/specialist_decks.json specialist entries' decks, by name, with archetypes
results/<run>/  manifest, salt, drand beacon, schedule, ratings
results/final/  the first board (runs 1-4, 3 Dec)
results/board-20261206/  the generalist board of 6 Dec (runs 1-6)
results/board-20261207/  the generalist board of 7 Dec (runs 1-6, 15, 17-20; Buttercup with its author's crforge adapter replaces buttercup-e8, and CrownZero is retired; both are left out with --exclude), frozen for the specialists
results/board-20261208/  the generalist board of 8 Dec (the 7 Dec runs plus 24, 26 and 28-31, extra games for the top and the overlapping middle), frozen for the specialists
results/specialists/  specialist entries rated against the 8 Dec frozen board (runs 7-22, 24, 26; games against CrownZero left out; the two Buttercup entries of runs 7-8 are replaced by the author's-adapter entries of runs 15-21; run 22 places Light Probe)
results/mirror/hog-2.6/  the Hog 2.6 mirror board (runs 23, 25, 27), Lily Baseline on Hog 2.6 fixed at 1000
results/display_names.json  display names over the manifests' (Lily IL shows as Lily Baseline)
tests/          checks that need no engine
```

## Running

You need a crforge build of the pinned tag (`./gradlew :env:installDist`), the game tables it builds for data version 16.635.8, `crforge-env` from that checkout, and the bots' own dependencies. See crforge's documentation for building the tables.

A roster file names the bots: for each, an `id`, a `name`, a `factory` (`module:function`) and its `args`. Bots outside this repository are added with the roster's `sys_path`.

```
python -m towerbench commit   --run run1 --run-dir results/run1 --roster roster.json --salt-out SECRET/run1.hex
python -m towerbench schedule --run-dir results/run1 --salt SECRET/run1.hex
python -m towerbench play     --run-dir results/run1 --roster roster.json --install <env install> --tables <tables> --shard 0 --shards 1
python -m towerbench merge    --run-dir results/run1
python -m towerbench rate     --runs results/run1 --out results/run1
python -m towerbench reveal   --run-dir results/run1 --salt SECRET/run1.hex
```

Placement of a new bot (or specialist entry) in two runs:

```
python -m towerbench commit   --run run5 --run-dir results/run5 --roster roster.json --plan sweep.json --salt-out SECRET/run5.hex
  ... schedule, play, merge ...
python -m towerbench allocate --runs results/run1 ... results/run5 --bot NEW --opponents A B C ... --matchups 76 --out place.json
python -m towerbench commit   --run run6 --run-dir results/run6 --roster roster.json --plan place.json --salt-out SECRET/run6.hex
```

A plan is a JSON list of `[a, b, matchups]` with `a < b`. For a specialist entry add `--frozen ratings.json` to `allocate`, and rate with `python -m towerbench rate-specialists --runs ... --frozen ratings.json --out results/specialists --bootstrap 1000 --names results/display_names.json` (95% intervals resample matchups within each pair, with the frozen ratings held fixed).

Shards can run in separate processes or machines; each writes its own file and can be restarted.

To add bots later, commit a new run with `--after results/run1`: it schedules only the pairs that include a new bot, with its own salt and drand round. Then rate over all runs (`--runs results/run1 results/run2`).

`rate` writes `ratings.json`, `summary.json` and `summary.md`. The summary has each bot's late share (`late %`: forfeited decisions over decisions, in games played with the deadline enforced; `n/a` when there are none) and marks a bot over 5% `(over)`; such a bot is left off the published list.

## Checking a run

```
python -m towerbench verify --run-dir results/run1
python -m towerbench replay --run-dir results/run1 --install <env install> --tables <tables> --games 20
```

`play --no-deadline` (and `commit --no-deadline`) times the decisions but forfeits none; it is for tests and checks only, and is recorded per game (`deadline_ms: null`) and in the manifest (`rules.decision_deadline_ms`, `rules.deadline_enforced`). A run committed before the deadline existed (such as run 1) has no `decision_deadline_ms` in its manifest and is played without one.

`verify` checks the salt against its hash, the drand beacon, the pool file, and that every game's seed, seats and decks follow from them. `replay` replays games from their recorded actions alone, with no bots, and compares the observation hashes (every 100 ticks and at the end), the end tick and the crowns. A forfeited decision is recorded as the wait that was applied, so replay needs nothing more.

## Bot interface

See `towerbench/bots/__init__.py`. A bot is made once per process, bound to a view of the battles, told when each game starts on a battle and seat, and asked once per decision for an action for every battle and seat it plays. An exception makes that decision a wait and is counted in the game record.

What a bot gets (`towerbench/view.py`, since 9 Dec 2026): the observations and masks of its own battles and seats (every other row is zero, and the arrays are read-only), the static tables (schema, vocabulary, card facts), and at each game's start both decks, both tower troops and a random generator of its own. Both decks are public: the pairing deals them openly from the published pool and swaps them in the return game. A bot never gets the battle, the engine, the seed or the other seat's observation, so it cannot look ahead or change a battle. A bot that reads crforge's field export (`needs_fields`) gets the block read-only, and a registry that refuses fields tagged `hidden` unless its roster entry lists them in `hidden_reads`; the run manifest records that list, and the adapter's notes say which part of each field the bot may use (for example the enemy champion's fixed ability countdown, which the rules make public, and never an ability tapped but not yet run). This is the interface, not a sandbox: bots run in the runner's process, so the code of every entry is read before it plays.

Data version: an observation names cards and entities by their id in crforge's vocabulary, the sorted row names of one data version's tables. The ids hold only within that data version: a row added or removed by another version moves every later id (from 16.635.8 to 17.456.261209, 119 of the pool's 120 cards change id; even 17.456.261206 and 261209 differ). Every battle runs on game data 16.635.8. A bot trained on another data version's numbering declares it in its roster entry (`"vocabulary": "17.456.261209"`), and the runner then rewrites every id field of the bot's observation into that numbering by name (`towerbench/vocab.py`; the name lists are in `pool/vocabularies/`). Only the numbering changes: the cards' stats are 16.635.8's for every bot. The run manifest records the entry's `vocabulary`.

Timing: each `act` call is timed on the wall clock and every row in it is charged the whole call, since a game's action is ready only when the call returns. A bot that batches games into one call (one GPU forward for all its games) therefore has to fit the whole batch in 250 ms; a call over the limit forfeits every row in it. A bot that answers row by row sets `max_batch = 1` (as `PerSeatBot` and the scripted bot do), and its games are then given one per call and timed apart; a roster entry's `max_batch` overrides the bot's. The game clock does not run between calls (lockstep), so no game is charged for another call's time.

## Game records

Game records are not published in this repository; they are available on request. Each run's `games.jsonl` has one line per game: run, game and matchup ids, seed, bots and decks by seat, tower troops, result (`seat0`, `seat1`, `draw` or `none`), crowns, end tick, faults, illegal actions and bot errors by seat, the decision deadline in force (`deadline_ms`), and by seat the number of decisions, the number forfeited as late (`late`) and the mean, 95th percentile and maximum decision time in ms (`latency_ms`) over the timed decisions, the untimed first decision's time (`warmup_ms`), the hardware (`hardware`), the engine pins, every non-wait action with its tick, and the observation hashes.

## Submitting a bot

Release the weights publicly on GitHub or Hugging Face (a generalist that can play any deck), then post it in `#submissions` on the [TowerBench Discord](https://discord.gg/BrkqUmnV3x). Bots built for another engine are added through an adapter that only translates observations and actions; the adapters of every board entry whose licence allows it are public in [towerbench-adapters](https://github.com/ofthevalley/towerbench-adapters). Say which crforge data version the bot was trained on: one trained on another version than 16.635.8 is given its own numbering (see Data version above).

## Licence

MIT. crforge is Apache-2.0. Each bot keeps its own licence.
