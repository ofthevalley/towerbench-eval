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

`tb.PublicLookahead` provides optional 1-ply forward physics projection strictly on visible public state.

---

## Training Dashboards & Automated Research Loops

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

`res.metrics()` returns a flat dictionary:
- `eval/elo`, `eval/elo_se`, `eval/elo_lo`, `eval/elo_hi`
- `eval/win_rate`, `eval/illegal_rate`
- `eval/latency_p50_ms`, `eval/non_wait_p50_ms`, `eval/hero_ability_rate`
- Per-opponent win rates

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

## Selecting Custom Opponents

- **Calibrated subset:** `--opponents golemsmash-v1,crrl-ppo-724m-v1` (or `--opponents onnx` when PyTorch is not installed). Local calibration works on any subset of reference opponents.
- **Custom local opponent:** `--opponent my_bot:make_prev` runs direct seat-swapped games against a previous checkpoint or any user-supplied bot.
- **Local weight cache:** Pass `--weights-dir /path/to/weights` to load pre-downloaded reference weights without network access (pair with `--offline`).

### Custom Card & Tower Level (`test` / `head_to_head`)

All calibrated `towerbench eval` runs and official leaderboard matches use **Level 11 (Tournament Standard)** for both cards and towers (matching `crforge`'s `EnvConfig.DEFAULT`). If you are developing a model trained at another level (for example, Level 16 Path of Legends), you can override the card and tower level during local diagnostics or checkpoint-vs-checkpoint comparisons:

```bash
towerbench test --bot my_bot:make --level 16
```

```python
import towerbench as tb

res = tb.head_to_head("my_bot:make_v2", "my_bot:make_v1", games=100, level=16)
```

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
