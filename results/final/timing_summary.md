# Timing pass (run timing1, 2 Dec 2026)

112 games, 2 matchups per pair of the 8 bots (28 games per bot), 250 ms deadline enforced, first decision per seat and game untimed. Hardware: one pinned core per worker; GPU workers one GPU each (L40S on Xeon Gold 6426Y, V100-PCIE on Xeon Gold 6132, A40 on Xeon Gold 6326).

| bot | device | games | timed decisions | late | late % | mean ms | median per-game p95 | worst per-game p95 | max ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| crownzero-live | CPU | 28 | 22063 | 146 | 0.662 | 29.4 | 171.2 | 217.2 | 870 |
| firstlight-everlight | GPU | 28 | 23663 | 14 | 0.059 | 32.6 | 39.7 | 76.4 | 381 |
| firstlight-general | CPU | 28 | 24264 | 14 | 0.058 | 61.3 | 69.0 | 135.0 | 461 |
| royalefish-b-general-v275 | GPU | 28 | 20795 | 9 | 0.043 | 35.9 | 38.8 | 46.3 | 441 |
| lily-ppo-20261202 | GPU (batched) | 28 | 20302 | 4 | 0.020 | 11.1 | 12.7 | 13.9 | 389 |
| crforge-scripted | CPU | 28 | 17671 | 0 | 0.000 | 0.1 | 0.1 | 0.3 | 1 |
| lily-il-20261130 | GPU (batched) | 28 | 20771 | 0 | 0.000 | 10.4 | 12.5 | 14.3 | 188 |
| royalefish-b-general-12m-424k | CPU | 28 | 22939 | 0 | 0.000 | 5.7 | 17.4 | 29.5 | 61 |
