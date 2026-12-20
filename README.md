# TowerBench Eval

`towerbench-eval` is a Python evaluation library and CLI for Clash Royale bots targeting the [`crforge`](https://github.com/voonhous/crforge) training environment. It provides standardized diagnostic tests, automated evaluation hooks, and calibrated local Elo estimates on an actively-updated top-ladder meta deck pool — built for training stronger models and/or running automated research loops.

![TowerBench Eval dashboard preview](docs/dashboard_preview.png)

## Key Features

- **Diagnostic checks** (`towerbench test`): Verifies interface compliance, action-mask legality, seat symmetry, card/Evolution/Champion-ability handling, state-reset hygiene, and decision latency before committing compute to training or evaluation.
- **Local evaluation** (`towerbench eval`): Evaluates a bot as a **Specialist** (on a user-supplied deck) or a **Generalist** (across a top-ladder meta deck pool) against a configurable pool of reference opponents, producing an Unofficial ELO Estimate.
- **Metrics:** Outputs structured JSON metrics, interactive HTML/PDF analytics dashboards, and JSONL failure replays for diagnosing mistakes and training better models.
- **Programmable Python SDK** (`import towerbench as tb`): Integrates directly into training loops (W&B / TensorBoard logging with fixed seeds for smoother Elo curves) and automated keep-or-revert experiment loops (machine-readable JSON output and deterministic exit codes).


## Installation

Requires Python 3.11+ and a local [`crforge`](https://github.com/voonhous/crforge) build (`crforge-env` + game tables). PyTorch (`torch`) is also required if evaluating against PyTorch-based reference opponents.

```bash
pip install git+https://github.com/ofthevalley/towerbench-eval.git
```


## Wrapping a Policy

Stateless policies can wrap any `(obs, mask) -> action` callable directly:

```python
# my_bot.py
import towerbench as tb

def make():
    model = load_my_model()
    return tb.from_fn(lambda obs, mask: model.act(obs, mask))
```

For stateful/recurrent policies or GPU-batched inference across parallel games, subclass `tb.SingleGameBot` or `tb.Bot`:

- **`tb.SingleGameBot`** — best for stateful bots (LSTMs, card/elixir trackers) or single-game inference. Creates one isolated player instance per game (`new_player`), calls `player_act` for one game at a time, and disposes of state automatically when the game ends.
- **`tb.Bot`** — batched interface where a single `act(envs, seats)` call receives all active parallel games at once, allowing one batched GPU forward pass per step.

```python
import towerbench as tb

class MyBot(tb.SingleGameBot):
    def new_player(self, env, seat, game):
        return MyState(game.deck, game.slots, game.tower, game.opponent_tower, game.rng)

    def player_act(self, player, env, seat) -> int:
        obs = self.vector.observations[env, seat]
        mask = self.vector.masks[env, seat]
        return int(player.step(obs, mask))
```

We provide a utility `tb.PublicLookahead` for 1-ply forward physics projection on public state, which is optional and could be helpful for bot training.


## Diagnostic Checks (`towerbench test`)

The `--bot` argument uses `module:function` syntax (e.g., `my_bot:make` imports `my_bot.py` and calls `make()` to construct your bot instance).

`towerbench test` runs fast seat-swapped diagnostic games against `crforge-scripted` (exercising Evolutions, Champion/Hero active abilities, and non-Princess Tower Troops). It also enforces a fair-play boundary: bots only see human-visible state (their own deck/slots/tower and the opponent's visible tower — never the opponent's hidden deck, hand, true elixir, or battle seed), and `towerbench test` verifies that decisions do not depend on hidden opponent state before cards are revealed.

```bash
# Generalist check (meta decks with Evolutions, Heroes, and Tower Troops)
towerbench test --bot my_bot:make

# Specialist deck check
towerbench test --bot my_bot:make --deck ./my_deck.json
```

Example output:

```text
TowerBench Test — my_bot:make (crforge 17.456.261213)
  [PASS] Interface & crashes       0 errors across 4 games (seat 0 & seat 1)
  [PASS] Action mask & legality    0 illegal actions (2,714 decisions)
  [PASS] Seat symmetry             seat 0: 22.5 plays/game | seat 1: 20.0 plays/game
  [PASS] Activity                  21.2 plays/game (no wait-lock / stall)
  [PASS] Evo / Hero readiness      Hero/Champion abilities: 6 / 612 legal windows used
  [PASS] State reset hygiene       bit-identical replay across back-to-back episodes
  [PASS] Real-time eligibility     0 hangs (>3.0s) | p50: 48.3 ms overall, 54.7 ms non-WAIT
  [PASS] Fair-play boundary        public state only; hidden-deck invariance passed
Result: PASS
```

Exit code is `0` on pass and `1` on hard failure (`--strict` also fails on warnings).


## Local Evaluation (`towerbench eval`)

```bash
# Specialist evaluation (candidate locked to an exact deck; opponents play the top-ladder meta pool)
towerbench eval --bot my_bot:make --deck ./my_deck.json --budget standard

# Generalist evaluation (default preset budgets)
towerbench eval --bot my_bot:make --budget fast       #  60 games
towerbench eval --bot my_bot:make --budget standard   # 180 games (default)
towerbench eval --bot my_bot:make --budget thorough   # 600 games

# Exact game count override (--games always overrides --budget)
towerbench eval --bot my_bot:make --games 120

# Visual report (PNG charts + combined report.pdf), JSONL failure replays, and resumable runs
towerbench eval --bot my_bot:make --budget fast --out ./tb_report --plots --save-failures 5 --resume
```

Example terminal summary (illustrative 180-game `--budget standard` run):

```text
TowerBench Eval [Unofficial ELO Estimate] — snapshot 17.456.261213-20261219
Mode: Generalist (20 meta decks) | Games: 180 paired | Opponents: golemsmash-v1, crrl-ppo-724m-v1, royalefish-general-12m-v424k-r2

  Estimated Elo:    1334 ± 52   (95% CI: 1282 .. 1386)
  Meta Win Rate:    56.8% (95% CI: 49.4% .. 63.9%)
  Latency (p50):    24.6 ms overall | 27.1 ms non-WAIT | 0 hangs (>3.0s)

  vs golemsmash-v1                        16.0 / 60   ( 26.7%)
  vs crrl-ppo-724m-v1                     34.0 / 60   ( 56.7%)
  vs royalefish-general-12m-v424k-r2      51.0 / 60   ( 85.0%)

Saved ./tb_report/summary.json, ./tb_report/report.html, ./tb_report/report.pdf, 5 JSONL replays in ./tb_report/replays/
```

All local reports, charts, and JSON outputs are tagged **`Unofficial ELO Estimate`**. Saved failure replays are structured JSONL game logs (seed, decks, per-tick actions, crowns, faults). With `--plots`, the toolkit writes a self-contained `report.html` dashboard, a print-ready `report.pdf`, and PNG summary charts (Elo placement + opponent scoreboard, gameplay & runtime diagnostics, and a sorted deck × opponent win-rate heatmap).


## Training Dashboards & Automated Research Loops

`towerbench-eval` exposes a Python SDK so evaluation runs directly inside training scripts and automated research loops without shelling out or parsing text.

### Periodic Dashboard Logging (W&B / TensorBoard)

Creating `Evaluator` once caches reference opponents, decks, and a fixed seed schedule so every checkpoint is evaluated on the same matchups — reducing match-to-match variance for smoother Elo curves:

```python
import towerbench as tb

evaluator = tb.Evaluator(
    deck=None,            # None = Generalist; or deck JSON path / dict / Supercell link for Specialist
    opponents="default",
    budget="fast",        # or explicit games=120
    seed=42,              # fixed schedule across training steps
    snapshot="auto",      # matches local crforge game-data version; or pin an exact snapshot ID
)

for step in training_loop():
    if step % eval_every == 0:
        res = evaluator.evaluate(my_live_policy)   # accepts an in-memory Bot or callable
        wandb.log(res.metrics(), step=step)
```

`res.metrics()` returns a flat dictionary (`eval/elo`, `eval/elo_se`, `eval/elo_lo`, `eval/elo_hi`, `eval/win_rate`, `eval/illegal_rate`, `eval/latency_p50_ms`, `eval/non_wait_p50_ms`, `eval/hero_ability_rate`, plus per-opponent win rates).

### Automated Keep-or-Revert Loops

Independent Elo error bars often overlap between close checkpoints. For automated research loops, `compare()` and `head_to_head()` compute paired statistical deltas:

```python
import towerbench as tb

# Matched-seed comparison against a saved baseline result (0 extra baseline games)
cmp = evaluator.compare(candidate_bot, baseline="./best_eval.json", min_delta_elo=15.0)

# Direct seat-swapped head-to-head (highest statistical power per game)
h2h = tb.head_to_head(candidate_bot, baseline_bot, games=100, seed=42)

if h2h.improved and h2h.checks_passed:
    promote(candidate_bot)
else:
    revert()
```

All CLI commands also support `--json PATH` (or `--json -` to stdout with logs on stderr) for shell-driven pipelines:

```bash
towerbench eval --bot my_bot:make --budget fast --seed 42 --json ./cand.json --quiet
towerbench compare --candidate ./cand.json --baseline ./best.json --json -
```


## Reference Opponents

**No bundled weights.** This repository and package do not bundle model weights. Reference weights are downloaded on demand directly from each original author's Hugging Face or GitHub repository (pass `--weights-dir` to load pre-downloaded local weights).

Reference opponent ratings are loaded dynamically from the matched TowerBench snapshot. Compatible reference opponents available for local evaluation:

| Reference Opponent | Default | # Params | Mean CPU Latency | Runtime | License |
|---|:---:|---:|---:|---|---|
| **`golemsmash-v1`** | Yes | 8.5M | 11.9 ms | ONNX | MIT |
| **`crrl-ppo-724m-v1`** | Yes | 35.4M | 48.2 ms | PyTorch | MIT |
| **`royalefish-general-12m-v424k-r2`** | Yes | 12.8M | 8.7 ms | PyTorch | Apache-2.0 |
| `firstlight-general-v1` | No | 13.2M | 122.0 ms | ONNX | Apache-2.0 |
| `firstlight-everlight-v1-sample` | No | 17.5M | 231.8 ms | ONNX | Apache-2.0 |
| `royalefish-general-v275` | No | 17.5M | 247.6 ms | PyTorch | Apache-2.0 |
| `clashformer-v4-r2` | No | 26.8M | 153.6 ms | PyTorch | Apache-2.0 |

### Selecting Custom Opponents

Authors can customize the opponent list to match their model's strength or runtime:

- **Calibrated subset:** `--opponents golemsmash-v1,crrl-ppo-724m-v1` (or `--opponents onnx` when PyTorch is not installed). Local calibration works on any subset of reference opponents.
- **Custom local opponent:** `--opponent my_bot:make_prev` runs direct seat-swapped games against a previous checkpoint or any user-supplied bot.


## Deck Specification (`--deck`)

Because most Clash Royale archetypes have many card, Evolution, and Hero variants, specialist evaluation uses the native **`crforge` deck JSON** format by default:

```json
{
  "name": "Hog 2.6",
  "cards": ["Cannon", "Musketeer", "Ice Golem", "Fireball", "Hog Rider", "Ice Spirit", "Skeletons", "The Log"],
  "slots": ["evo", "evo", "hero", "normal", "normal", "normal", "normal", "normal"],
  "tower": "Tower Princess"
}
```

Official Supercell / RoyaleAPI deck-share links (`https://link.clashroyale.com/en/?clashroyale://copyDeck?...`) and official Supercell Clash Royale API deck JSON (`cards` / `supportCards`) are also accepted automatically.

To inspect the exact 8-card lists, Evo/Hero forms, Tower Troops, and meta weights of the current top-ladder pool:

```bash
towerbench decks
```


## Engine Versions & Snapshots

- **Automatic version matching (`--snapshot auto`, default):** `towerbench eval` detects your local `crforge` game-data version and selects the matching deck pool and calibration snapshot automatically, so new game updates never break an in-progress training run.
- **Frozen cutoff editions:** When the leaderboard advances to a newer game version, older versions remain usable against their frozen cutoff deck pool and calibration. For strict reproducibility across long experiments, pin a specific snapshot ID (`--snapshot 17.456.261213-20261219`). List available active and frozen snapshots with:
  ```bash
  towerbench snapshots
  ```
- **Offline mode & version migration:** Pass `--offline` to evaluate using previously cached data without network access. To test a model trained on an older game-data version against a newer `crforge` build before retraining, wrap it with `tb.VocabRemap` (which remaps card IDs by name).


## Evaluation Methodology

The detailed mathematical framework behind the ELO model is described in this [**technical report as HTML**](https://ofthevalley.cc/blog/towerbench-eval/) or [**as PDF**](https://ofthevalley.cc/assets/papers/towerbench-eval.pdf).


## Official Leaderboard Submissions

Once `towerbench test` passes, you are welcome to submit your model to [TowerBench](https://github.com/ofthevalley/towerbench) for a full-roster evaluation and listing.

## License

MIT. Reference opponent weights remain under their respective authors' licenses (MIT / Apache-2.0) and are fetched directly from upstream.
