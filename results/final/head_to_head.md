# TowerBench final ratings

Bradley-Terry, scale 400, base 10, draws 1/2, anchor lily-il-20261130 = 1000; 95% intervals from 1000 bootstrap resamples (matchups resampled within each pair). Games: 2800 (2800 with a result); replaced games left out: 500.

| bot | rating | 95% CI | games | W-D-L | score | timed decisions | late % | mean ms | max ms | listed |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| FirstLight Everlight (adapted) | 1212 | 1177-1246 | 700 | 508-15-177 | 0.736 | 154609 | 0.02 | 34.27 | 744.01 | yes |
| RoyaleFish B-general-v275 (adapted) | 1206 | 1172-1245 | 700 | 511-0-189 | 0.730 | 156483 | 0.02 | 37.58 | 753.57 | yes |
| Lily PPO (2 Dec 2026) | 1144 | 1110-1183 | 700 | 457-0-243 | 0.653 | 73444 | 0.00 | 15.66 | 57.02 | yes |
| FirstLight General (adapted) | 1082 | 1048-1118 | 700 | 398-8-294 | 0.574 | 81004 | 0.21 | 95.43 | 893.24 | yes |
| RoyaleFish B-general-12m-424k (adapted) | 1076 | 1042-1112 | 700 | 394-4-302 | 0.566 | 79217 | 0.00 | 7.01 | 276.85 | yes |
| Lily IL (30 Nov 2026) | 1000 | anchor | 700 | 328-2-370 | 0.470 | 76083 | 0.02 | 17.57 | 1307.55 | yes |
| CrownZero search, live mode, real-time cap (private port) | 772 | 723-816 | 700 | 162-0-538 | 0.231 | 528603 | 0.56 | 34.49 | 1203.7 | yes |
| crforge ScriptedBot | 452 | 367-518 | 700 | 27-1-672 | 0.039 | 73317 | 0.00 | 0.05 | 24.1 | yes |

## Head to head (row bot's W-D-L against the column bot)

| | FirstLight Everlight (adapted) | RoyaleFish B-general-v275 (adapted) | Lily PPO (2 Dec 2026) | FirstLight General (adapted) | RoyaleFish B-general-12m-424k (adapted) | Lily IL (30 Nov 2026) | CrownZero search, live mode, real-time cap (private port) | crforge ScriptedBot |
|---|---|---|---|---|---|---|---|---|
| FirstLight Everlight (adapted) | - | 65-0-35 | 74-0-26 | 7-8-85 | 78-4-18 | 89-2-9 | 98-0-2 | 97-1-2 |
| RoyaleFish B-general-v275 (adapted) | 35-0-65 | - | 61-0-39 | 78-0-22 | 70-0-30 | 76-0-24 | 91-0-9 | 100-0-0 |
| Lily PPO (2 Dec 2026) | 26-0-74 | 39-0-61 | - | 70-0-30 | 59-0-41 | 70-0-30 | 93-0-7 | 100-0-0 |
| FirstLight General (adapted) | 85-8-7 | 22-0-78 | 30-0-70 | - | 38-0-62 | 49-0-51 | 77-0-23 | 97-0-3 |
| RoyaleFish B-general-12m-424k (adapted) | 18-4-78 | 30-0-70 | 41-0-59 | 62-0-38 | - | 60-0-40 | 84-0-16 | 99-0-1 |
| Lily IL (30 Nov 2026) | 9-2-89 | 24-0-76 | 30-0-70 | 51-0-49 | 40-0-60 | - | 81-0-19 | 93-0-7 |
| CrownZero search, live mode, real-time cap (private port) | 2-0-98 | 9-0-91 | 7-0-93 | 23-0-77 | 16-0-84 | 19-0-81 | - | 86-0-14 |
| crforge ScriptedBot | 2-1-97 | 0-0-100 | 0-0-100 | 3-0-97 | 1-0-99 | 7-0-93 | 14-0-86 | - |

## Pairs and the runs their games come from

| pair | W-D-L (first bot) | runs |
|---|---|---|
| crforge-scripted vs crownzero-live | 14-0-86 | run4-crownzero-replay |
| crforge-scripted vs firstlight-everlight | 2-1-97 | run2-firstlight-everlight |
| crforge-scripted vs firstlight-general | 3-0-97 | run1 |
| crforge-scripted vs lily-il-20261130 | 7-0-93 | run1 |
| crforge-scripted vs lily-ppo-20261202 | 0-0-100 | run1 |
| crforge-scripted vs royalefish-b-general-12m-424k | 1-0-99 | run1 |
| crforge-scripted vs royalefish-b-general-v275 | 0-0-100 | run2-royalefish-v275 |
| crownzero-live vs firstlight-everlight | 2-0-98 | run3-new-pairs |
| crownzero-live vs firstlight-general | 23-0-77 | run4-crownzero-replay |
| crownzero-live vs lily-il-20261130 | 19-0-81 | run4-crownzero-replay |
| crownzero-live vs lily-ppo-20261202 | 7-0-93 | run4-crownzero-replay |
| crownzero-live vs royalefish-b-general-12m-424k | 16-0-84 | run4-crownzero-replay |
| crownzero-live vs royalefish-b-general-v275 | 9-0-91 | run3-new-pairs |
| firstlight-everlight vs firstlight-general | 7-8-85 | run2-firstlight-everlight |
| firstlight-everlight vs lily-il-20261130 | 89-2-9 | run2-firstlight-everlight |
| firstlight-everlight vs lily-ppo-20261202 | 74-0-26 | run2-firstlight-everlight |
| firstlight-everlight vs royalefish-b-general-12m-424k | 78-4-18 | run2-firstlight-everlight |
| firstlight-everlight vs royalefish-b-general-v275 | 65-0-35 | run3-new-pairs |
| firstlight-general vs lily-il-20261130 | 49-0-51 | run1 |
| firstlight-general vs lily-ppo-20261202 | 30-0-70 | run1 |
| firstlight-general vs royalefish-b-general-12m-424k | 38-0-62 | run1 |
| firstlight-general vs royalefish-b-general-v275 | 22-0-78 | run2-royalefish-v275 |
| lily-il-20261130 vs lily-ppo-20261202 | 30-0-70 | run1 |
| lily-il-20261130 vs royalefish-b-general-12m-424k | 40-0-60 | run1 |
| lily-il-20261130 vs royalefish-b-general-v275 | 24-0-76 | run2-royalefish-v275 |
| lily-ppo-20261202 vs royalefish-b-general-12m-424k | 59-0-41 | run1 |
| lily-ppo-20261202 vs royalefish-b-general-v275 | 39-0-61 | run2-royalefish-v275 |
| royalefish-b-general-12m-424k vs royalefish-b-general-v275 | 30-0-70 | run2-royalefish-v275 |
