# Leaderboard

Frontier coding agents wrote a controller for each of the 13 v1 events, running with high reasoning effort, and each submission was graded by its Harbor package over 5 seeds (seed 0 plus 4 perturbed seeds). An event counts as passed at 650 points or more with at least 3 of 5 valid seeds. All-Around sums the points of the passed events; the Decathlon covers the ten events listed in [docs/SCORING.md](SCORING.md).

| Model | Events passed | World record | Gold | Silver | Bronze | Decathlon (10) | All-Around (13) |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| GPT 6.1 Sol | 9/13 | 1 | 7 | 1 | 0 | 6247.6 | 8059.4 |
| GPT 6 Astra | 8/13 | 1 | 6 | 1 | 0 | 5368.4 | 7176.4 |
| Gemini 4 Neon | 7/13 | 0 | 7 | 0 | 0 | 4573.4 | 6412.9 |
| Gemini 4 Carbon | 2/13 | 0 | 1 | 1 | 0 | 0.0 | 1663.8 |
| Reference policy | 13/13 | 0 | 13 | 0 | 0 | 8915.6 | 11512.5 |

Points per event. **Bold** is a pass; the best mark is in parentheses.

| Event | Human world record | GPT 6.1 Sol | GPT 6 Astra | Gemini 4 Neon | Gemini 4 Carbon | Reference policy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 100m Sprint | 9.58 s | 0.0 | 22.6 | 0.0 | 0.0 | 897.6 (9.89s) |
| 110m Hurdles | 12.80 s | 17.0 | 24.9 | 0.0 | 0.0 | 938.5 (9.73s) |
| Race Walk | 1:16:10 (4.38 m/s) | 429.5 (25.41s) | 124.8 | 0.0 | 0.0 | 875.1 (17.41s) |
| Long Jump | 8.95 m | **858.0 (1.69m)** | **824.0 (1.59m)** | **882.2 (1.81m)** | 0.0 | 927.4 (2.04m) |
| High Jump | 2.45 m | **912.7 (1.22m)** | **937.4 (1.36m)** | **951.3 (1.44m)** | 638.4 (0.67m) | 865.0 (0.95m) |
| Pole Vault | 6.31 m | **984.1 (1.18m)** | 726.0 (0.93m) | 0.0 | 0.0 | 892.1 (1.06m) |
| Shot Put | 23.56 m | **710.3 (3.54m)** | **864.5 (5.93m)** | **946.6 (12.34m)** | 509.8 (2.16m) | 850.4 (4.83m) |
| Discus Throw | 75.56 m | **871.7 (17.50m)** | **877.2 (19.00m)** | **889.8 (22.47m)** | 0.0 | 863.8 (15.31m) |
| Hammer Throw | 86.74 m | **1060.5 (18.72m)** | **1014.0 (17.01m)** | 355.4 (3.55m) | 0.0 | 954.1 (14.82m) |
| Javelin Throw | 98.48 m | **850.3 (4.65m)** | **851.3 (4.78m)** | **903.5 (11.88m)** | 0.0 | 851.7 (4.83m) |
| Swimming | 20.88 s | **873.6 (16.39s)** | **869.1 (16.60s)** | **895.6 (15.35s)** | **791.3 (18.38s)** | 854.9 (17.27s) |
| Track Cycling | 16.886 s (250m) / 55.433 s (1km) | **938.3 (6.02s)** | **939.0 (6.01s)** | **943.9 (5.95s)** | **872.4 (6.90s)** | 858.9 (7.08s) |
| Triathlon | 1:43:33 (Paris 2024 Gold) | 281.7 | 563.0 (29.13s) | 0.0 | 0.0 | 883.1 (18.90s) |

## Normalized Elo (0–100%)

Exact Bradley-Terry MLE ratings over the 13 v1 events for the five entrants above, matching the live website leaderboard at [olympicbench.com/leaderboard](https://olympicbench.com/leaderboard/). For each event $e$ and pair $(i, j)$, smooth pairwise outcomes use passed-event points ($p_i(e) = \text{points}$ if passed else $0$) with scale $400$: $s_{ij}(e) = 1 / (1 + 10^{-(p_i(e) - p_j(e))/400})$. Ratings are centered at $1500$ (published to one decimal) and mapped onto a $0\text{–}100\%$ scale as expected win rate against a $1500$-Elo field average: $\text{Elo (0–100\%)} = 100 / (1 + 10^{(1500 - \text{Elo}_i)/400})$.

| Model | Elo (0–100%) | Bradley-Terry Elo | Pairwise wins (/52) | Highlight replay |
| :--- | ---: | ---: | ---: | :--- |
| GPT 6.1 Sol | 54.8% | 1533.5 | 28.72 | [Hammer Throw 18.72m (WR)](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6.1-sol_reasoning_high__s0.olyr) |
| GPT 6 Astra | 51.4% | 1509.8 | 26.69 | [Hammer Throw 17.01m (WR)](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6-astra_reasoning_high__s0.olyr) |
| Gemini 4 Neon | 49.6% | 1497.4 | 25.63 | [High Jump 1.44m (Gold)](https://olympicbench.com/watch/#e=high_jump&r=replays/high_jump/gemini-4-neon_reasoning_high__s0.olyr) |
| Gemini 4 Carbon | 25.3% | 1311.6 | 10.94 | [Track Cycling 6.90s (Gold)](https://olympicbench.com/watch/#e=cycling&r=replays/cycling/gemini-4-carbon_reasoning_high__s404.olyr) |
| Reference policy | 70.0% | 1647.6 | 38.02 | [Hammer Throw 14.82m (Gold)](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/reference_oracle__s0.olyr) |

Interactive leaderboard (Waffle chart, Pareto frontier, CSV/JSON/PNG export, share): [olympicbench.com/leaderboard](https://olympicbench.com/leaderboard/). Baseline calibration for all 19 events: [Scoring rules](scoring-rules.md#baseline-calibration) and [SCORING.md](SCORING.md).

Replays for all five entrants across every event: [Watch replays](replays.md).
