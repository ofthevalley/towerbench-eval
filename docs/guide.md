# TowerBench Eval — SDK, Decks & Research Loops Guide

This guide covers advanced bot interfaces, training-loop hooks, automated keep-or-revert comparisons, custom opponents, and deck formats in `towerbench-eval`.

- Environment constants, schema, hardware & adapter rules: [`docs/spec.md`](spec.md)
- Versioned calibration snapshots & offline mode: [`docs/snapshots.md`](snapshots.md)

---

## Bot Interfaces

### Stateless Callable (`tb.from_fn`)

```python
import towerbench as tb

def make():
    model = load_my_model()
    return tb.from_fn(lambda obs, mask: model.act(obs, mask))
```

### Stateful / Recurrent Policies (`tb.SingleGameBot`)

Creates one isolated player instance per game (`new_player`), calls `player_act` for one game at a time, and disposes of state automatically when the game ends:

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

### GPU-Batched Policies (`tb.Bot`)

Subclass `tb.Bot` for a batched `act(envs, seats)` call that receives all active parallel games at once, enabling one batched GPU forward pass per step.

### Optional Public-State Lookahead (`tb.PublicLookahead`)

Set `needs_oracle = True` on a `tb.Bot` or `tb.SingleGameBot` subclass to receive a fair-play `tb.PublicLookahead` instance in `bind(view, registry, oracle)` (also stored as `self.oracle` by default) for forward physics projection strictly on visible public state.

`oracle.project(env, seat, actions=None, ticks=20)` forks the live battle as `seat` knows it and returns a `ProjectionBatch` of immutable, turn-scoped `PublicState` objects that can be chained within the same decision:

- **Opponent always plays `WAIT`:** `project()` only accepts actions for your own `seat`—the opponent strictly executes `WAIT` on every projected step so you can never probe or reveal the opponent's unseen hand/deck.
- **Unseen enemy in-flight commands withdrawn:** Any opponent play or ability queued during the 20-tick (1 s) command delay that `seat` has not seen yet is removed on fork, while your own in-flight plays remain intact and land on schedule.
- **Independent RNG reseed:** Every fork is reseeded from `PublicLookahead`'s own seed stream so projections cannot peek at the real battle's future random draws.
- **Post-delay legality & independent batching:** Passing a list of candidate `actions` runs each candidate in its own separate copy and validates legality against the state you branch from (`s1.mask`, not `t = 0`), setting `valid=False` for illegal candidates without executing them. Pass `actions=None` (or `[schema.wait]`) for a no-action rollout.
- **Real-time budget & turn scope:** All time spent inside `project()` counts toward the 250 ms per-decision budget, and all `PublicState` handles expire automatically when `act()` returns.

```python
class PlannerBot(tb.SingleGameBot):
    needs_oracle = True

    def player_act(self, player, env, seat) -> int:
        # Step 1: advance 5 ticks (0.25 s) with WAIT to inspect the upcoming board & legal mask
        s1 = self.oracle.project(env, seat, ticks=5)[0]
        # s1.obs  -> read-only observation at t + 5
        # s1.mask -> read-only legal action mask at t + 5
        candidates = player.top_k_actions(s1.obs, s1.mask, k=8)

        # Step 2: test up to 8 candidate placements in parallel from s1 over 8 s (160 ticks)
        results = s1.project(candidates, ticks=160, chainable=False)
        best = max((r for r in results if r.valid), key=lambda r: player.score(r.obs))
        return best.action
```

---

## Adapting Non-`crforge` Models

If your model was trained in a custom simulator or on live-game data rather than natively on `crforge` Schema 4, `towerbench` provides fair-play adapter helpers to bridge the most common observation, table, coordinate, and legality differences:

### 1. Safe Observation Parsing & Static Game Tables (`tb.parse_obs`, `view.static_tables()`)

Raw Schema 4 observations (`7,024` `int32` values) use `-1` as an "unknown / not shown on screen" sentinel in several places that frequently cause silent bugs when indexed directly:
- **Undamaged enemy troops** with hidden health bars report `hp = -1` (not dead) and `shield = -1` until first damaged.
- **Underground enemy trails** (Miner / Goblin Drill) report `row = -1` until surfacing (`vocab[-1]` in Python would silently pick the last vocabulary entry).
- **Fallen towers** remain in the entity list with `flags & F_ALIVE == 0`.
- **Enemy play rows** only reveal `card`/`cast`/`form` when `card_shown` is set and `(x, y)` when `point_shown` is set.

Use `tb.parse_obs(...)` together with `self.vector.static_tables()` (cached per game-data version) to read both dynamic observations and static card/unit/buff stats not carried per-tick in Schema 4 (all card costs, evolution cycle counts, `hit_speed_ms`, level-scaled `shield_hitpoints`, buff stun/slow/rage flags, and spawned-unit-to-card reverse lookup):

```python
import towerbench as tb

class ExternalAdapterBot(tb.SingleGameBot):
    def bind(self, vector, registry=None):
        super().bind(vector, registry)
        self.tables = vector.static_tables()  # card_cost, entity_info, buff_info, unit_shield_max, infer_card_for_row

    def new_player(self, env, seat, game):
        return MyState(game.deck, game.slots, game.card_level, game.tower, game.opponent_tower)

    def player_act(self, player, env, seat) -> int:
        obs = tb.parse_obs(
            self.vector.observations[env, seat],
            self.vector.schema,
            self.vector.vocabulary,
            self.vector.buff_names,
            static_tables=self.tables,
            card_level=self.vector.card_level,
        )
        mask = self.vector.masks[env, seat]
        # Check obs.last_run_refusal if your adapter maintains shadow state across the 20-tick command delay
        slot, col, row = player.decide(obs, mask)
        return tb.snap_action(slot, col, row, mask, self.vector.schema, max_dist=3.0)
```

### 2. Coordinate Frames & Mask Rule 2 Snapping

- **Seat frame vs. battle frame:** `crforge` delivers observations and expects actions in the seat's own frame (`y = 0` at own back line, `x` increasing right). Seat 0 mirrors X relative to the absolute battle frame (`battle_x = 18000 - seat_x`), while seat 1 mirrors Y (`battle_y = 32000 - seat_y`). Use `tb.seat_to_battle`, `tb.battle_to_seat`, `tb.seat_tile_to_battle`, `tb.battle_tile_to_seat`, and `tb.seat_delta_to_battle` instead of hand-rolling transforms.
- **Mask Rule 2 (`MASK_LANDING_TILES`):** `crforge`'s legal mask only opens exact landing tiles (unlike live Clash Royale, which snaps drops on river/bridges/occupied tiles). Use `tb.snap_action(slot, col, row, mask, schema)` to snap a model's chosen tile onto the nearest legal landing tile instead of emitting illegal actions or falling back to `WAIT`.
- **20-tick command delay & run refusals:** An action legal at decision tick `t` can still be refused when it executes at `t + 20` (for example, if a building was placed on that tile in the meantime). Shadow-board or state-tracking adapters should monitor `obs.last_run_refusal` / `obs.last_ability_run_refusal` (and `own.plays.*` via `needs_fields = True`) so they never silently drift out of sync.

### 3. Named Field Export (`needs_fields = True`)

To read `crforge`'s structured `FieldExport` arrays (including `own.plays.*`, `entity.visible`, and all named `public`/`seat` fields), set `needs_fields = True` on your `Bot` / `SingleGameBot` subclass. If your model also reads enemy champion ability readiness/cooldown/charges (permitted under TowerBench's public-state rules), opt into `tb.ENEMY_ABILITY_PUBLIC_READS`:

```python
class FieldAwareBot(tb.SingleGameBot):
    needs_fields = True
    hidden_reads = tb.ENEMY_ABILITY_PUBLIC_READS  # optional; other hidden fields are rejected

    def bind(self, vector, registry=None):
        super().bind(vector, registry)
        self.F = registry.view(
            vector.fields,
            ["game.tick", "own.plays.count", "own.plays.card", "entity.visible", *tb.ENEMY_ABILITY_PUBLIC_READS],
        )
```

Call `registry.allowed_fields()` in `bind()` to inspect every field name your bot may legally read.

### 4. Shareable Diagnostic Analytics (`--diagnostics` / `diagnostics.txt`)

Whenever `towerbench test` hits a warning or failure — or `towerbench eval` detects bot errors, illegal actions, run-time refusals, coordinate asymmetry, or mid/late-game 10-elixir stalls — it prints a self-contained **`TowerBench Adapter Diagnostic Report`** block (with zero local paths or hostnames) summarizing refusal codes with card/tile samples, seat-0 vs. seat-1 tile distributions, stall snapshots, exception traces, and automated compatibility hints.

- Force printing it even on passing runs with `--diagnostics` (`-v`) on `towerbench test` or `towerbench eval`.
- When `--out DIR` is passed to `towerbench eval`, the same report is saved to `DIR/diagnostics.txt` and structured under `"diagnostics"` in `DIR/summary.json`.
- In Python, call `res.format_diagnostic_report()` on any `TestResult` or `EvalResult`.

---

## Training Dashboards & Automated Research Loops

### Periodic Dashboard Logging (W&B / TensorBoard)

Creating `Evaluator` once caches reference opponents, decks, and a fixed seed schedule so every checkpoint is evaluated on the same matchups — reducing match-to-match variance for smoother Elo curves:

```python
import towerbench as tb

evaluator = tb.Evaluator(
    deck=None,            # None = Generalist; or deck JSON path / dict / Supercell link for Specialist
    opponents="auto",
    budget="fast",        # or explicit games=120
    seed=42,              # fixed schedule across training steps
    snapshot="auto",      # matches local crforge game-data version; or pin an exact snapshot ID
)

for step in training_loop():
    if step % eval_every == 0:
        res = evaluator.evaluate(my_live_policy)   # accepts an in-memory Bot or callable
        wandb.log(res.metrics(), step=step)
```

`res.metrics()` returns a flat, non-redundant dictionary ready for W&B / TensorBoard:
- **Strength:** `eval/elo`, `eval/elo_se`, `eval/elo_ci95_lo`, `eval/elo_ci95_hi`, `eval/wins`, `eval/losses`, `eval/projected_field_win_rate` *(Elo-projected vs. full leaderboard)*
- **Gameplay:** `eval/mean_crown_diff`, `eval/median_duration_s`, `eval/median_plays_per_game`, `eval/ability_plays_per_game`, `eval/elixir_leaked_per_game` *(Clash Royale elixir units leaked/game)*
- **Seat balance:** `eval/seat0_wins`, `eval/seat0_losses`, `eval/seat1_wins`, `eval/seat1_losses`
- **Health & latency:** `eval/illegal_rate`, `eval/run_refusals`, `eval/hangs`, `eval/stalled_games`, `eval/latency_p50_ms`, `eval/non_wait_p50_ms`
- **Matchup W/L counts:** `eval/vs_<opp>_{wins,losses}`, `eval/deck/<deck>_{wins,losses}`, `eval/vs_deck/<deck>_{wins,losses}`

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

---

## Selecting Reference & Custom Opponents

Inspect the active snapshot's reference opponents, Elo anchors, availability status (`active` / `withdrawn`), and local cache state with:

```bash
towerbench opponents
```

- **Presets (`--opponents`):**
  - `auto` *(default)*: 3-bot bracket anchored on the #1 strongest active opponent plus mid-range and calibration tiers (updates automatically as stronger models top the leaderboard)
  - `top` / `mid` / `entry`: top, middle, or entry-tier 3-bot bracket by Elo
  - `onnx`: ONNX-only opponents (works when PyTorch is not installed)
  - `all`: all active runnable opponents in the snapshot
- **Interactive terminal selector:** Pass `-i` / `--interactive` (or `--opponents select`) to `towerbench eval` to toggle opponents from the live snapshot interactively before running, or run `towerbench opponents --select` (`-i`) to generate a copy-paste `--opponents` flag. All commands remain 100% non-interactive by default for scripts and CI.
- **Explicit subset & mixed local opponents:** Pass `--opponents <ref_a>,<ref_b>` (using IDs from `towerbench opponents`) to pin exact reference opponents, or mix presets with your own local checkpoints using `alias=module:fn` syntax (e.g. `--opponents auto,v15=ckpts:v15,furnace=ckpts:u280_furnace`). Any custom local opponents played alongside official references automatically receive anchored Elo ± CI estimates and a `LOCAL` badge in reports.
- **Withdrawn / 404 fallback:** Snapshots check upstream weight URLs daily and mark definitively gone (`404`/`410`) releases as `withdrawn`. If a preset opponent fails to download at runtime (and isn't already cached locally), `towerbench eval` warns and automatically substitutes the nearest-Elo active opponent instead of failing.
- **Custom local opponent (1v1):** `--opponent my_bot:make_prev` runs direct seat-swapped games against a single previous checkpoint or user-supplied bot.
- **Specialist opponent vs. Generalist bot (`--opponent-deck`):** Pass `--opponent-deck <slug|path|url>` (or `Evaluator(opponent_deck=...)` / `head_to_head(opponent_deck=...)`) to lock the opponent onto a single fixed deck (e.g. `--opponent-deck golem`) while your bot plays the full meta deck pool (or pair with `--deck` for a fixed deck-vs-deck matchup).
- **Local weight cache:** Pass `--weights-dir /path/to/weights` to load pre-downloaded reference weights without network access (pair with `--offline`).

---

## Multi-Bot & Checkpoint Evaluation (`--bots` / `evaluate_many`)

To benchmark multiple checkpoints, architectures, or league variants together in a single run, pass `--bots` (using `module:fn` or `alias=module:fn` syntax). TowerBench plays a paired round-robin across your local bots (plus optional snapshot reference anchors for calibrated Elo) and generates a 2-page report with a **joint Elo ladder** and a color-coded **Bot × Bot Head-to-Head W/L Matrix** built from 100% locally measured games:

```bash
# Round-robin across 3 checkpoints + official reference anchors for calibrated Elo
towerbench eval \
  --bots r480=ckpts:r480,r320=ckpts:r320,v15=ckpts:v15 \
  --opponents auto \
  --games-per-pair 60 \
  --out ./arena_report --plots

# Pure local round-robin (no reference downloads; relative Elo centered at 1200)
towerbench eval \
  --bots r480=ckpts:r480,r320=ckpts:r320,v15=ckpts:v15 \
  --opponents none \
  --games-per-pair 100 \
  --out ./local_rr --plots

# Evaluate multiple checkpoints against reference anchors only (skip local-vs-local games)
towerbench eval \
  --bots r480=ckpts:r480,r320=ckpts:r320 \
  --opponents auto --no-round-robin \
  --games-per-pair 60 --out ./vs_refs --plots
```

From Python:

```python
import towerbench as tb

evaluator = tb.Evaluator(opponents="auto", seed=42)
res = evaluator.evaluate_many(
    {"r480": make_r480, "r320": make_r320, "v15": make_v15},
    round_robin=True,
    games_per_pair=60,
    out_dir="./arena_report",
    plots=True,
)
print(res.format_text())
# Access joint Elo estimates and full local H2H W/L matrix:
# res.bots["r480"]["elo"], res.h2h["r480"]["v15"]
```

With `--plots`, PDF reports are saved with concise, self-identifying filenames (`tb_<bot>_<games>g_<MMDD>.pdf` for single-bot runs, `tb_arena_<N>bots_<games>g_<MMDD>.pdf` for multi-bot runs) alongside `report.html`.

### Custom Card & Tower Level (`test`, `eval`, `head_to_head`)

All official leaderboard matches use **Level 11 (Tournament Standard)** for both cards and towers (matching `crforge`'s `EnvConfig.DEFAULT`). If you are developing a model trained at another level (for example, **Level 16 Path of Legends**), pass `--level 16` to `towerbench test`, `towerbench eval`, or `tb.Evaluator(..., level=16)`:

```bash
towerbench test --bot my_bot:make --level 16
towerbench eval --bot my_bot:make --level 16 --budget standard --out ./tb_lvl16 --plots
```

```python
import towerbench as tb

evaluator = tb.Evaluator(budget="standard", level=16, seed=42)
res = evaluator.evaluate("my_bot:make", out_dir="./tb_lvl16", plots=True)

h2h = tb.head_to_head("my_bot:make_v2", "my_bot:make_v1", games=100, level=16)
```

When `--level` differs from 11, the simulator and your candidate bot run at the exact requested level (e.g. Level 16), while built-in Level-11 reference opponents automatically receive level-normalized HP/shield observations (`1.10 ** (11 - level)`) so they play at full strength and Win Rate / Estimated Elo remain directly interpretable.

---

## Deck Specification (`--deck`)

Specialist evaluation uses the native **`crforge` deck JSON** format by default:

```json
{
  "name": "Hog 2.6",
  "cards": ["Cannon", "Musketeer", "Ice Golem", "Fireball", "Hog Rider", "Ice Spirit", "Skeletons", "The Log"],
  "slots": ["evo", "evo", "hero", "normal", "normal", "normal", "normal", "normal"],
  "tower": "Tower Princess"
}
```

Official Supercell / RoyaleAPI deck-share links (`https://link.clashroyale.com/en/?clashroyale://copyDeck?...`) and official Supercell Clash Royale API deck JSON (`cards` / `supportCards`) are also accepted automatically.

Inspect the exact 8-card lists, Evo/Hero forms, Tower Troops, and meta weights of the current top-ladder pool with:

```bash
towerbench decks
```

---

## Version Migration (`tb.VocabRemap`)

To evaluate a model trained on an older `crforge` game-data version against a newer build before retraining, wrap it with `tb.VocabRemap`, which remaps card IDs by name. See [`docs/snapshots.md`](snapshots.md) for `--snapshot auto`, pinned snapshot IDs, frozen cutoff editions, and `--offline` mode.
