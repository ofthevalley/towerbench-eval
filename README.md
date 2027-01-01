# TowerBench Eval

`towerbench-eval` is a Python evaluation library and CLI for Clash Royale bots targeting the [`crforge`](https://github.com/voonhous/crforge) training environment. It provides standardized diagnostic tests, automated evaluation hooks, and calibrated Elo estimates on a top-ladder meta deck pool updated daily — built for training stronger models and/or running automated research loops. **All tests are performed locally, and no weights are uploaded to any server.**

![TowerBench Eval dashboard preview](https://ofthevalley.cc/towerbench/assets/eval_dashboard_preview.png)

## Features

- **Diagnostic checks** (`towerbench test`): Verifies interface compliance, action-mask legality, seat symmetry, card/Evolution/Champion-ability handling, state-reset hygiene, fair-play boundary, and decision latency before committing compute to training or evaluation.
- **Local evaluation** (`towerbench eval`): Evaluates a bot as a **Specialist** (on a user-supplied deck) or a **Generalist** (across a top-ladder meta deck pool) against a configurable pool of frozen reference opponents, reporting empirical Win Rate, head-to-head W–L records, projected field Win Rate, and a reference Estimated Elo.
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
towerbench eval --bot my_bot:make --name "my-bot-r480" --budget standard --out ./tb_report --plots --save-failures 5

# Mix official reference anchors with your own local checkpoints (anchored Elo ± CI for all)
towerbench eval --bot my_bot:make --opponents auto,v15=my_bot:make_v15 --budget standard --out ./tb_report --plots

# Multi-bot / checkpoint round-robin + Bot × Bot H2H W/L Matrix
towerbench eval --bots r480=ckpts:r480,r320=ckpts:r320,v15=ckpts:v15 --opponents auto --games-per-pair 60 --out ./arena --plots

# Specialist evaluation (deck JSON, Supercell share link, or Supercell API JSON)
towerbench eval --bot my_bot:make --deck ./my_deck.json --budget standard
```

Example terminal summary (illustrative 180-game `--budget standard` run):

```text
TowerBench Local Eval — snapshot 17.456.261213-20261230
Mode: Generalist (45 meta decks) | Level 11 (cards & towers) | Games: 180 clean (104W–76L)

  Win Rate:         57.8%   (104W–76L across 3 opponents)
  Est. Field WR:    85.4%   (projected vs full leaderboard)

  Head-to-Head vs Opponents:
    vs cryptonite-v0-6                   22W–38L     36.7%
    vs ji-1-0                            35W–25L     58.3%
    vs royalefish-general-12m-v424k-r2   47W–13L     78.3%

  Estimated Elo:    ~1554   (95% CI: 1500 .. 1608)  [for reference only]
    Local fixed-reference Elo & CIs may differ from the live leaderboard as the roster and game counts evolve.

  Latency (p50):    18.4 ms overall | 17.9 ms non-WAIT | 0 hangs (>3.0s)

Saved ./tb_report/summary.json, ./tb_report/diagnostics.txt, ./tb_report/report.html, ./tb_report/tb_my-bot-v2_180g_1230.pdf, 5 JSONL replays in ./tb_report/replays/
```

Local evaluations prioritize **empirical Win Rate** and **head-to-head W–L records** against frozen reference checkpoints, with **Est. Field WR** and **Estimated Elo (95% CI)** reported for reference. With `--plots`, the toolkit writes a self-contained `report.html` dashboard, print-ready PDF report (`tb_<bot>_<N>g_<MMDD>.pdf`), and PNG charts.

Sections in the PDF report unlock automatically as sample size grows so small runs stay clean and noise-free:

| Section | Quick | Standard | Thorough |
|---|:---:|:---:|:---:|
| KPIs, H2H vs Opponents, Elo Ladder, No-Contest Banner | ✓ | ✓ | ✓ |
| Play Style | ✓ | ✓ | ✓ |
| Crown Margin & Game Phase Breakdown | ✓ | ✓ | ✓ |
| Runtime & Health Diagnostics | ✓ | ✓ | ✓ |
| Game Duration — Wins vs. Losses | — | ✓ | ✓ |
| Your Deck vs. Opponent Bot Heatmap | — | ✓ | ✓ |
| Per-Deck Est. Elo | — | — | ✓ |
| Matchups vs. Opponent's Deck | — | — | ✓ |


## Python SDK

Evaluate live checkpoints directly inside training loops with a cached `Evaluator` and fixed seed schedule:

```python
import towerbench as tb

# Pin a specific snapshot_id during a training run so the deck pool & Elo anchors
# never shift mid-training (re-run with snapshot="auto" on your final checkpoint):
evaluator = tb.Evaluator(budget="fast", seed=42, snapshot="17.456.261213-20261231")

for step in training_loop():
    if step % eval_every == 0:
        res = evaluator.evaluate(my_live_policy)
        wandb.log(res.metrics(), step=step)
```

> **Tip (Pinning during training):** All daily snapshots are permanently archived (`towerbench snapshots`). Use `--snapshot <snapshot_id>` (printed at the bottom of every `auto` run) across checkpoints of the same training run so your validation curve stays strictly comparable, then run `--snapshot auto` at the end to measure on the latest meta. If a live snapshot is lagging (`≥ 3` days old), offline-cached, or an old pin (`≥ 14` days), `towerbench eval` automatically displays a subtle freshness notice in both CLI output and PDF reports.

For paired checkpoint comparisons (`compare()`, `head_to_head()`), `--json` pipelines, `--deck` formats, custom opponents, and `tb.VocabRemap`, see [`docs/guide.md`](https://github.com/ofthevalley/towerbench-eval/blob/main/docs/guide.md).


## Reference Opponents

**No bundled weights or hardcoded roster.** The active reference opponent list, Elo anchors, and upstream download URLs are fetched live from the active TowerBench snapshot (weights are downloaded on demand directly from each original author's Hugging Face or GitHub repository, or loaded from `--weights-dir`). Run `towerbench opponents` to inspect the current snapshot's opponents, ratings, runtimes, availability status, and local cache state (or `towerbench opponents -i` to toggle them interactively).

Pass `--opponents` to choose a preset, interactive selector, or explicit list:
- `auto` *(default)*: 3-bot bracket anchored on the #1 strongest active opponent plus mid-range and calibration tiers (updates automatically as stronger models top the leaderboard)
- `top` / `mid` / `entry`: top, middle, or entry-tier 3-bot bracket by Elo
- `onnx`: ONNX-only opponents (no PyTorch required)
- `all`: all active runnable opponents in the snapshot
- `-i` / `--interactive` (or `--opponents select`): interactive terminal picker over the live snapshot roster
- Comma-separated IDs (e.g. `--opponents <ref_a>,<ref_b>`) for fixed reproducibility

If an upstream weight URL is withdrawn (`404`/`410`) or fails to download at runtime (and isn't already in your local cache), `towerbench eval` automatically substitutes the nearest-Elo active opponent instead of crashing.


## Documentation

- **[Environment & Evaluation Spec (`docs/spec.md`)](https://github.com/ofthevalley/towerbench-eval/blob/main/docs/spec.md)** — `crforge` simulation constants, observation/action schema, fair-play principle (including `PublicLookahead`), hardware & timing policy, and adapter rules
- **[SDK, Decks & Research Loops (`docs/guide.md`)](https://github.com/ofthevalley/towerbench-eval/blob/main/docs/guide.md)** — stateful/batched bot interfaces, chainable `PublicLookahead.project()`, adapting non-`crforge` models (`parse_obs`, `snap_action`, `static_tables`, `needs_fields`, `--diagnostics`), W&B/TensorBoard metrics, `compare()` / `head_to_head()`, `--deck` formats, custom opponents, and `VocabRemap`
- **[Snapshots & Version Compatibility (`docs/snapshots.md`)](https://github.com/ofthevalley/towerbench-eval/blob/main/docs/snapshots.md)** — `--snapshot auto`, pinned & frozen editions, and `--offline` mode
- **[Statistical Methodology](https://ofthevalley.cc/blog/towerbench-eval/)** ([PDF](https://ofthevalley.cc/assets/papers/towerbench-eval.pdf)) — Bradley-Terry rating model and adaptive match scheduling


## Official Leaderboard Submissions

If you're interested in a full-roster evaluation and listing on [ofthevalley.cc/towerbench](https://ofthevalley.cc/towerbench/), you're welcome to open an issue in [TowerBench Issues](https://github.com/ofthevalley/towerbench/issues) with a link to your open-weight model once `towerbench test` passes.

## License

MIT. Reference opponent weights remain under their respective authors' licenses and are fetched directly from upstream.
