# TowerBench Snapshots & Version Compatibility

TowerBench hosts calibration snapshots indexed by `crforge` game-data version (for example `16.635.8`, `17.456.261213`).

## Version Matching (`--snapshot auto`)

By default, `towerbench eval` detects the game-data version of your local `crforge` tables and selects the matching TowerBench edition automatically:

- **Active edition:** Uses the latest calibration snapshot and the current top-ladder meta deck weights for that version.
- **Frozen cutoff edition:** When the leaderboard migrates to a newer game-data version, older editions remain hosted at their cutoff so ongoing training runs continue evaluating without interruption.
- **Pinned snapshot (`--snapshot <snapshot_id>`):** Pins an exact dated snapshot (for example `17.456.261213-20261221`) for zero drift across long experiments or papers.
- **Offline mode (`--offline`):** Evaluates using locally cached snapshots and weights (or the bundled fallback manifest on a fresh install alongside `--weights-dir`).

List all available active and frozen editions with:

```bash
towerbench snapshots
```

## Snapshot Schema (`<snapshot_id>.json`)

Each calibration snapshot contains:

- `snapshot_id`, `game_data`, `engine_tag`, `status` (`"active"` or `"frozen"`), `cutoff_at`, `published_at`
- `decks`: exact 8-card lists (`cards`, `slots`, `tower`, `weight`, `slug`)
- `reference_opponents`: upstream weight URLs, SHA-256 digests, runtimes, licenses, and snapshot ratings
- `posterior`: fixed reference parameters (`ref_theta`, `ref_v`), shared deck-matchup matrix (`shared_m`), field tables, and Elo anchor (`baseline_win_rate`, `baseline_rating`)
