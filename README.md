# TowerBench Eval

`towerbench-eval` is a Python evaluation library and CLI for Clash Royale bots targeting the [`crforge`](https://github.com/voonhous/crforge) training environment. It provides standardized diagnostic tests, automated evaluation hooks, and calibrated Elo estimates on a top-ladder meta deck pool updated daily — built for training stronger models and/or running automated research loops. **All tests are performed locally, and no weights are uploaded to any server.**

![TowerBench Eval dashboard preview](https://raw.githubusercontent.com/ofthevalley/towerbench-eval/main/docs/dashboard_preview.png)

## Features

- **Diagnostic checks** (`towerbench test`): Verifies interface compliance, action-mask legality, seat symmetry, card/Evolution/Champion-ability handling, state-reset hygiene, fair-play boundary, and decision latency before committing compute to training or evaluation.
- **Local evaluation** (`towerbench eval`): Evaluates a bot as a **Specialist** (on a user-supplied deck) or a **Generalist** (across a top-ladder meta deck pool) against a configurable pool of frozen reference opponents, reporting Meta Win Rate, head-to-head W–L records, and a reference Estimated Elo.
- **Metrics:** Outputs structured JSON metrics, interactive HTML/PDF analytics dashboards, and JSONL failure replays for diagnosing mistakes and training better models.
- **Programmable Python SDK** (`import towerbench as tb`): Integrates directly into training loops (W&B / TensorBoard logging with fixed seeds for smoother Elo curves) and automated keep-or-revert experiment loops (machine-readable JSON output and deterministic exit codes).


## Installation

Requires Python 3.11+ and a local [`crforge`](https://github.com/voonhous/crforge) build (`crforge-env` + game tables). PyTorch (`torch`) is also required if evaluating against PyTorch-based reference opponents.

```bash
pip install towerbench
# Or install directly from GitHub:
# pip install git+https://github.com/ofthevalley/towerbench-eval.git
```


## Quickstart

### 1. Wrap a policy

Stateless policies can wrap any `(obs, mask) -> action` callable directly (for stateful `tb.SingleGameBot`, GPU-batched `tb.Bot`, `tb.PublicLookahead`, or adapting models trained outside `crforge` with `tb.parse_obs` / `tb.snap_action` / `view.static_tables()` / `needs_fields = True`, see [`docs/guide.md`](https://github.com/ofthevalley/towerbench-eval/blob/main/docs/guide.md#adapting-non-crforge-models)):

```python
# my_bot.py
import towerbench as tb

def make():
    model = load_my_model()
    return tb.from_fn(lambda obs, mask: model.act(obs, mask))
```

### 2. Run diagnostic checks (`towerbench test`)

Pass your bot as `module:function` (e.g., `my_bot:make`) to run fast seat-swapped sanity checks before training or evaluating:

```bash
towerbench test --bot my_bot:make                       # Generalist check
towerbench test --bot my_bot:make --deck ./my_deck.json # Specialist deck check
towerbench test --bot my_bot:make --diagnostics         # Print full copy-paste adapter diagnostic report
```

```text
TowerBench Test — my_bot:make (crforge 17.456.261213 | Level 11)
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

Exit code is `0` on pass and `1` on hard failure (`--strict` also fails on warnings). If any warning or failure occurs — or when `--diagnostics` (`-v`) is passed to `towerbench test` or `towerbench eval` — TowerBench prints a copy-pasteable **Adapter Diagnostic Report** (refusal codes with card/tile samples, per-seat coordinate stats, 10-elixir stall snapshots, exceptions, and compatibility hints) to help pinpoint model/interface mismatches.

### 3. Run a local evaluation (`towerbench eval`)

```bash
# Generalist evaluation (fast = 60, standard = 180 [default], thorough = 600, or --games N)
towerbench eval --bot my_bot:make --budget standard --out ./tb_report --plots --save-failures 5

# Specialist evaluation (deck JSON, Supercell share link, or Supercell API JSON)
towerbench eval --bot my_bot:make --deck ./my_deck.json --budget standard
```

Example terminal summary (illustrative 180-game `--budget standard` run):

```text
TowerBench Local Eval — snapshot 17.456.261213-20261221
Mode: Generalist (20 meta decks) | Level 11 (cards & towers) | Games: 180 clean (101W–79L)

  Meta Win Rate:    56.8%   (101W–79L across 3 reference opponents)

  Head-to-Head vs Reference Opponents:
    vs golemsmash-v1                     16W–44L     26.7%
    vs crrl-ppo-724m-v1                  34W–26L     56.7%
    vs royalefish-general-12m-v424k-r2   51W–9L      85.0%

  Estimated Elo:    ~1334   (95% CI: 1282 .. 1386)  [for reference only]
    Local fixed-reference Elo & CIs may differ from the live leaderboard as the roster and game counts evolve.

  Latency (p50):    24.6 ms overall | 27.1 ms non-WAIT | 0 hangs (>3.0s)

Saved ./tb_report/summary.json, ./tb_report/diagnostics.txt, ./tb_report/report.html, ./tb_report/report.pdf, 5 JSONL replays in ./tb_report/replays/
```

Local evaluations prioritize **Meta Win Rate** and **head-to-head W–L records** against frozen reference checkpoints, with **Estimated Elo & 95% CI** reported for reference only. With `--plots`, the toolkit writes a self-contained `report.html` dashboard, print-ready 2-page `report.pdf`, and PNG charts.


## Python SDK

Evaluate live checkpoints directly inside training loops with a cached `Evaluator` and fixed seed schedule:

```python
import towerbench as tb

evaluator = tb.Evaluator(budget="fast", seed=42, snapshot="auto")

for step in training_loop():
    if step % eval_every == 0:
        res = evaluator.evaluate(my_live_policy)
        wandb.log(res.metrics(), step=step)
```

For paired checkpoint comparisons (`compare()`, `head_to_head()`), `--json` pipelines, `--deck` formats, custom opponents, and `tb.VocabRemap`, see [`docs/guide.md`](https://github.com/ofthevalley/towerbench-eval/blob/main/docs/guide.md).


## Reference Opponents

**No bundled weights.** Reference weights are downloaded on demand directly from each original author's Hugging Face or GitHub repository (pass `--weights-dir` for pre-downloaded local weights). Run `towerbench opponents` to inspect the active snapshot's opponents, Elo anchors, availability status, and local cache state:

| Reference Opponent | Default | # Params | Runtime | License |
|---|:---:|---:|---|---|
| **`golemsmash-v1`** | Yes | 8.5M | ONNX | MIT |
| **`kylmaro-u280`** | Yes | 13.3M | PyTorch | MIT |
| **`kylmaro-entityv2`** | Optional | 13.3M | PyTorch | MIT |
| **`royalefish-general-12m-v424k-r2`** | Yes | 12.8M | PyTorch | Apache-2.0 |

Pass `--opponents` to choose a preset or explicit list:
- `auto` *(default)*: balanced 3-bot bracket across active runnable opponents in the current snapshot
- `top` / `mid` / `entry`: top, middle, or entry-tier 3-bot bracket by Elo
- `onnx`: ONNX-only opponents (no PyTorch required)
- `all`: all active runnable opponents in the snapshot
- Comma-separated IDs (e.g. `--opponents golemsmash-v1,kylmaro-u280`) for fixed reproducibility

If an upstream weight URL is withdrawn (`404`/`410`) or fails to download at runtime (and isn't already in your local cache), `towerbench eval` automatically substitutes the nearest-Elo active opponent instead of crashing.


## Documentation

- **[Environment & Evaluation Spec (`docs/spec.md`)](https://github.com/ofthevalley/towerbench-eval/blob/main/docs/spec.md)** — `crforge` simulation constants, observation/action schema, hardware & timing policy, and adapter rules
- **[SDK, Decks & Research Loops (`docs/guide.md`)](https://github.com/ofthevalley/towerbench-eval/blob/main/docs/guide.md)** — stateful/batched bot interfaces, adapting non-`crforge` models (`parse_obs`, `snap_action`, `static_tables`, `needs_fields`, `--diagnostics`), W&B/TensorBoard metrics, `compare()` / `head_to_head()`, `--deck` formats, custom opponents, and `VocabRemap`
- **[Snapshots & Version Compatibility (`docs/snapshots.md`)](https://github.com/ofthevalley/towerbench-eval/blob/main/docs/snapshots.md)** — `--snapshot auto`, pinned & frozen editions, and `--offline` mode
- **[Statistical Methodology](https://ofthevalley.cc/blog/towerbench-eval/)** ([PDF](https://ofthevalley.cc/assets/papers/towerbench-eval.pdf)) — Bradley-Terry rating model and adaptive match scheduling


## Official Leaderboard Submissions

If you're interested in a full-roster evaluation and listing on [ofthevalley.cc/towerbench](https://ofthevalley.cc/towerbench/), you're welcome to share your open-weight model in [TowerBench Discussions](https://github.com/ofthevalley/towerbench/discussions) once `towerbench test` passes.

## License

MIT. Reference opponent weights remain under their respective authors' licenses (MIT / Apache-2.0) and are fetched directly from upstream.
