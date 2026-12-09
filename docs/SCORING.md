# OlympicBench — Scoring & Calibration Report (v1.3.0)

Generated: `2026-12-07 14:00:28Z`  
Total registered events: **19** (Unitree G1 43-DoF full-body humanoid, 5 seeds per event, v1.3.0 integrity guard, Cost of Transport (CoT) metric and DNF partial-progress scoring).

## Per-Event 3-Tier Baseline Results vs. Certified Human Records

| Event ID (Course Scale) | Category | Unit | Null | Naive (Pts / Medal) | Reference (Best / Mean±Std / CoT / Medal) | Certified Human WR (OR) | Ref vs Human WR (Raw / Stature-Norm) |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :---: |
| `alpine_skiing` *Alpine Skiing Slalom (44m / 5 gates, G1-scaled)* | winter | s | 0.00s (0) | 15.07s (480, BRONZE, 5/5) | **8.61s** (**913**, GOLD, 5/5, μ=8.90±0.30s, CoT=0.05) | 48.10 s (~12.5 m/s, 600 m run) *(OR: 48.10 s (1:44.09 two-run))* | 60.4% / 71.5% |
| `curling` *Curling Draw-to-Button (12m G1-scaled sheet)* | winter_precision | pts | 0.00pts (0) | 58.35pts (564, BRONZE, 5/5) | **95.00pts** (**950**, GOLD, 5/5, μ=70.70±12.59pts, CoT=1.24) | 99.5 pts (~1.3 cm to pin) *(OR: 98.0 pts (~5.0 cm DSC avg))* | 95.5% / 133.8% |
| `cycling` *Track Cycling TT (60m G1-scaled)* | cycling | s | 0.00s (0) | 12.20s (453, BRONZE, 5/5) | **7.08s** (**859**, GOLD, 5/5, μ=7.37±0.27s, CoT=0.62) | 16.886 s (250m) / 55.433 s (1km) *(OR: 16.886 s (250m standing start))* | 87.5% / 103.6% |
| `discus_throw` *Discus Throw (Men 2.0 kg / Women 1.0 kg)* | throwing | m | 0.00m (0) | 2.50m (431, BRONZE, 5/5) | **15.31m** (**864**, GOLD, 5/5, μ=14.87±0.28m, CoT=10.94) | 75.56 m *(OR: 70.00 m)* | 20.3% / 28.4% |
| `freestyle_skiing` *Freestyle Skiing Big Air (G1-scaled ramp)* | winter | pts | 0.00pts (0) | 48.25pts (468, BRONZE, 5/5) | **92.69pts** (**943**, GOLD, 4/5, μ=90.85±1.64pts, CoT=0.46) | 98.00 pts *(OR: 95.75 pts)* | 94.6% / 132.6% |
| `golf_drive` *Golf Long Drive (24m Fairway Carry)* | precision | m | 0.00m (0) | 64.49m (572, BRONZE, 5/5) | **139.50m** (**903**, GOLD, 5/5, μ=90.17±40.74m, CoT=2.35) | 390.4 m (427 yd) *(OR: 302.7 m (331 yd))* | 43.6% / 61.1% |
| `hammer_throw` *Hammer Throw (Men 7.26 kg / Women 4 kg)* | throwing | m | 0.00m (0) | 5.76m (526, BRONZE, 5/5) | **14.82m** (**954**, GOLD, 5/5, μ=12.85±1.05m, CoT=11.09) | 86.74 m *(OR: 84.80 m)* | 17.1% / 23.9% |
| `high_jump` *High Jump* | jumping | m | 0.00m (0) | 0.62m (574, BRONZE, 5/5) | **0.95m** (**865**, GOLD, 5/5, μ=0.88±0.05m, CoT=5.21) | 2.45 m *(OR: 2.39 m)* | 38.6% / 54.1% |
| `hurdles_110m` *110m Hurdles (22m / 5 hurdles, G1-scaled)* | track | s | 0.00s (0) | 20.25s (517, BRONZE, 5/5) | **9.73s** (**939**, GOLD, 5/5, μ=9.89±0.10s, CoT=1.75) | 12.80 s *(OR: 12.91 s)* | 35.2% / 41.6% |
| `javelin_throw` *Javelin Throw (Men 800 g / Women 600 g)* | throwing | m | 0.00m (0) | 2.10m (479, BRONZE, 4/5) | **4.83m** (**852**, GOLD, 5/5, μ=4.39±0.39m, CoT=8.84) | 98.48 m *(OR: 92.97 m)* | 4.9% / 6.9% |
| `long_jump` *Long Jump* | jumping | m | 0.00m (0) | 0.83m (503, BRONZE, 5/5) | **2.04m** (**927**, GOLD, 5/5, μ=1.84±0.15m, CoT=2.71) | 8.95 m *(OR: 8.90 m)* | 22.8% / 31.9% |
| `pole_vault` *Pole Vault* | jumping | m | 0.00m (0) | 0.83m (594, BRONZE, 4/5) | **1.06m** (**892**, GOLD, 4/5, μ=0.99±0.07m, CoT=3.89) | 6.31 m *(OR: 6.25 m)* | 16.7% / 23.5% |
| `race_walk` *Race Walk (20m G1-scaled)* | track | s | 0.00s (0) | 23.21s (540, BRONZE, 5/5) | **17.41s** (**875**, GOLD, 5/5, μ=17.48±0.10s, CoT=1.81) | 1:16:10 (4.38 m/s) *(OR: 1:18:46 (4.23 m/s))* | 26.2% / 31.1% |
| `shooting_pistol` *10m Air Pistol (5-shot ISSF decimal series)* | precision | pts | 0.00pts (0) | 26.00pts (471, BRONZE, 5/5) | **51.20pts** (**950**, GOLD, 5/5, μ=50.66±0.45pts, CoT=0.30) | 246.5 pts (24-shot final) *(OR: 244.8 pts (24-shot final))* | 99.7% / 139.7% |
| `shot_put` *Shot Put (Men 7.26 kg / Women 4 kg)* | throwing | m | 0.00m (0) | 1.82m (453, BRONZE, 5/5) | **4.83m** (**850**, GOLD, 4/5, μ=3.37±0.86m, CoT=7.60) | 23.56 m *(OR: 23.30 m)* | 20.5% / 28.7% |
| `ski_jumping` *Ski Jumping (HS26.5 / K20.5 G1-scaled)* | winter | m | 0.00m (0) | 10.77m (495, BRONZE, 5/5) | **22.32m** (**896**, GOLD, 4/5, μ=21.90±0.52m, CoT=0.11) | 253.5 m (Ski Flying) *(OR: 142.0 m (Large Hill))* | 84.2% / 118.1% |
| `sprint_100m` *100m Sprint (25m G1-scaled)* | track | s | 0.00s (0) | 19.83s (477, BRONZE, 5/5) | **9.89s** (**898**, GOLD, 5/5, μ=10.20±0.17s, CoT=1.68) | 9.58 s *(OR: 9.63 s)* | 34.9% / 41.3% |
| `swimming` *25m Freestyle Swimming (short-course)* | aquatics | s | 0.00s (0) | 24.01s (504, BRONZE, 5/5) | **17.27s** (**855**, GOLD, 5/5, μ=17.89±0.58s, CoT=6.32) | 20.88 s *(OR: 21.07 s)* | 60.5% / 71.6% |
| `triathlon` *Triathlon Sprint (12m/30m/12m G1-scaled)* | multisport | s | 0.00s (0) | 30.85s (515, BRONZE, 5/5) | **18.90s** (**883**, GOLD, 5/5, μ=19.23±0.22s, CoT=1.38) | 1:43:33 (Paris 2024 Gold) *(OR: 1:43:33 (Olympic Benchmark))* | 72.0% / 85.2% |

- **Null / Naive / Reference**: best mark over the 5 seeds (`0, 101, 202, 303, 404`), Olympics points, medal, and valid attempts out of 5.
- **μ ± std**: mean and standard deviation of the Reference mark over its valid attempts.
- **CoT**: mean Cost of Transport of the valid Reference attempts, mechanical work / (robot mass × g × pelvis travel).
- **Ref vs Human WR**: Reference best mark against the course-equivalent certified human World Record, raw and stature-normalized ([HUMAN_RECORDS.md](HUMAN_RECORDS.md)).

## Aggregate All-Around & Decathlon Totals

| Tier | 10-Event Athletics Decathlon Pts | 19-Event Full Olympics All-Around Pts |
| :--- | :---: | :---: |
| `NullPolicy` | 0.0 | 0.0 |
| `NaivePolicy` | 5094.3 | 9616.5 |
| `ReferencePolicy` | **8915.6** | **17067.4** |

The 10-event Athletics Decathlon sums the four throws, the three track events and the three jumps; the All-Around sums all 19 events.

Regenerate this report with `PYTHONPATH=src .venv/bin/python scripts/build_report.py` (`--skip-videos` skips MP4 rendering).
