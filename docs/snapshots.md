# TowerBench Snapshots & Version Compatibility

TowerBench hosts calibration snapshots indexed by `crforge` game-data version (for example `16.635.8`, `17.456.261213`).

## Version Matching (`--snapshot auto`)

By default, `towerbench eval` detects the game-data version of your local `crforge` tables and selects the matching TowerBench edition automatically:

- **Active edition:** Uses the latest calibration snapshot and the current top-ladder meta deck weights for that version.
- **Frozen cutoff edition:** When the leaderboard migrates to a newer game-data version, older editions remain hosted at their cutoff so ongoing training runs continue evaluating without interruption.
- **Pinned snapshot (`--snapshot <snapshot_id>`):** Pins an exact permanently archived dated snapshot (for example `17.456.261213-20261231`) for zero drift across a model's training run or paper experiments. Re-evaluate with `--snapshot auto` on the final checkpoint to score on the latest meta.
- **Freshness & staleness notices:** `towerbench eval` records `snapshot_freshness` in `summary.json` and surfaces a subtle notice in CLI output and PDF report headers when an `auto` run is using a stale snapshot (`≥ 3` days old), an offline/cached fallback, or an older pinned snapshot (`≥ 14` days old).
- **Offline mode (`--offline`):** Evaluates using locally cached snapshots and weights (or the bundled fallback manifest on a fresh install alongside `--weights-dir`).

List all available active and frozen editions with:

```bash
towerbench snapshots
```

## Snapshot Schema (`<snapshot_id>.json`)

Each calibration snapshot carries `"schema_version": 1` and contains:

- `schema_version`, `snapshot_id`, `game_data`, `engine_tag`, `status` (`"active"` or `"frozen"`), `cutoff_at`, `published_at`, `meta_pool_day`
- `fit_policy`: calibration constants (`tau`, `sa`, `sv`, `no_contest_open_tick`, `min_deck_elo_games`) consumed dynamically by `towerbench` local fits
- `decks`: exact 8-card lists (`cards`, `slots`, `tower`, `weight`, `slug`)
- `reference_opponents`: upstream weight URLs, SHA-256 digests, runtimes, licenses, and snapshot ratings
- `posterior`: fixed reference parameters (`ref_theta`, `ref_v`), shared deck-matchup matrix (`shared_m`), field tables, and Elo anchor (`baseline_win_rate`, `baseline_rating`)

### Backward Compatibility Contract

- **`schema_version: 1` is strictly additive:** existing keys in `snapshots/index.json`, `<ver>/latest.json`, and `<ver>/meta_pool.json` are never renamed or removed, so older `towerbench` installs keep working without breaking.
- **Breaking schemas use a new URL namespace:** any future breaking schema (`schema_version >= 2`) is published under a versioned path (e.g. `snapshots/v2/index.json`) rather than overwriting v1 in place, and clients reject unsupported `schema_version` / `min_client_version` values with a clear `pip install -U towerbench` message.
