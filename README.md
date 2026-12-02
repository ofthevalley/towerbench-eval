# TowerBench evaluation code

The code that plays and rates the TowerBench open model leaderboard: Clash Royale bots playing each other in the [crforge](https://github.com/voonhous/crforge) simulator.

It holds the match runner, the seed and schedule derivation, the rating fit, the bot interface, the deck pool, and the results of each run. It does not hold game tables, game files or model weights.

## Rules

| | |
|---|---|
| Engine | crforge `v16.635.13-range-16.635.10-16.635.13` (commit `1f4243c`), game data 16.635.8, `crforge-env` 0.1.0 |
| Battle | 1v1 ladder battle, card and tower level 11, decision every 5 ticks, 20-tick command delay, 180 s plus up to 120 s overtime |
| Decks | `pool/decks.json`, 200 decks; each deck includes its tower troop |
| Schedule | full round robin; 50 matchups per pair; in each matchup each bot draws a deck uniformly from the pool; a matchup is two games on one seed, the second with the bots swapping seats (the decks stay on their seats) |
| Seeds | commit-reveal: the SHA-256 of a secret salt and a future drand round are recorded before the run; seeds and deck draws come from the salt, the round's randomness and the matchup id (`towerbench/seeds.py`); the salt is published after the run |
| Rating | Bradley-Terry maximum likelihood over all games, scale 400, base 10, a draw is half a win, mean rating 1000, no anchor |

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
results/<run>/  manifest, salt, drand beacon, schedule, ratings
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

Shards can run in separate processes or machines; each writes its own file and can be restarted.

To add bots later, commit a new run with `--after results/run1`: it schedules only the pairs that include a new bot, with its own salt and drand round. Then rate over all runs (`--runs results/run1 results/run2`).

## Checking a run

```
python -m towerbench verify --run-dir results/run1
python -m towerbench replay --run-dir results/run1 --install <env install> --tables <tables> --games 20
```

`verify` checks the salt against its hash, the drand beacon, the pool file, and that every game's seed, seats and decks follow from them. `replay` replays games from their recorded actions alone, with no bots, and compares the observation hashes (every 100 ticks and at the end), the end tick and the crowns.

## Bot interface

See `towerbench/bots/__init__.py`. A bot is made once per process, bound to the vector, told when each game starts on a battle and seat, and asked once per decision for an action for every battle and seat it plays. It reads only its seat's observation and mask (or the seat and public fields of crforge's field export). An exception makes that decision a wait and is counted in the game record.

## Game records

Game records are not published in this repository; they are available on request. Each run's `games.jsonl` has one line per game: run, game and matchup ids, seed, bots and decks by seat, tower troops, result (`seat0`, `seat1`, `draw` or `none`), crowns, end tick, faults, illegal actions and bot errors by seat, the engine pins, every non-wait action with its tick, and the observation hashes.

## Licence

MIT. crforge is Apache-2.0. Each bot keeps its own licence.
