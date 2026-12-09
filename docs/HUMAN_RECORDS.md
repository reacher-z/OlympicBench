# Official Certified Human Olympic & World Records (Human vs. Robot Reference)

This document catalogs the official certified human **World Records (WR)**, **Olympic Records (OR)** and latest **Olympic Gold** marks for all **19 OlympicBench events**. They anchor the direct quantitative comparison between policies controlling the **Unitree G1 (43 DoF, 1.32 m, 34.4 kg)** and elite human Olympians (~1.85 m, ~75–85 kg). The records are defined in `src/olympics/core/human_records.py`.

## Official Certified Records Table

| Event ID | Official Olympic Event | Governing Body | Men's World Record | Men's Olympic Record | Women's World Record | Olympic Men's Gold (Paris 2024 / Beijing 2022) | Course-Equivalent Human WR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| `shot_put` | Shot Put | World Athletics | **23.56 m** (Ryan Crouser, 2023) | 23.30 m (Ryan Crouser, 2021) | 22.63 m (N. Lisovskaya, 1987) | 22.90 m (Ryan Crouser) | 23.56 m |
| `javelin_throw` | Javelin Throw | World Athletics | **98.48 m** (Jan Zelezny, 1996) | 92.97 m (Arshad Nadeem, 2024) | 72.28 m (B. Spotakova, 2008) | 92.97 m (Arshad Nadeem) | 98.48 m |
| `discus_throw` | Discus Throw | World Athletics | **75.56 m** (Mykolas Alekna, 2025) | 70.00 m (Roje Stona, 2024) | 76.80 m (G. Reinsch, 1988) | 70.00 m (Roje Stona) | 75.56 m |
| `hammer_throw` | Hammer Throw | World Athletics | **86.74 m** (Yuriy Sedykh, 1986) | 84.80 m (Sergey Litvinov, 1988) | 82.98 m (A. Wlodarczyk, 2016) | 84.12 m (Ethan Katzberg) | 86.74 m |
| `sprint_100m` | 100 Metres | World Athletics | **9.58 s** (Usain Bolt, 2009) | 9.63 s (Usain Bolt, 2012) | 10.49 s (F. Griffith-Joyner, 1988) | 9.79 s (Noah Lyles) | 3.45 s *(25m standing split)* |
| `hurdles_110m` | 110m / 100m Hurdles | World Athletics | **12.80 s** (Aries Merritt, 2012) | 12.91 s (Liu Xiang, 2004) | 12.12 s (Tobi Amusan, 2022) | 12.99 s (Grant Holloway) | 3.42 s *(22m 5-hurdle split)* |
| `race_walk` | 20km Race Walk | World Athletics | **1:16:10** (T. Yamanishi, 2025) | 1:18:46 (Chen Ding, 2012) | 1:23:49 (Yang Jiayu, 2021) | 1:18:55 (Brian Pintado) | 4.57 s *(20m @ 4.38 m/s)* |
| `long_jump` | Long Jump | World Athletics | **8.95 m** (Mike Powell, 1991) | 8.90 m (Bob Beamon, 1968) | 7.52 m (G. Chistyakova, 1988) | 8.48 m (M. Tentoglou) | 8.95 m |
| `high_jump` | High Jump | World Athletics | **2.45 m** (Javier Sotomayor, 1993) | 2.39 m (Charles Austin, 1996) | 2.10 m (Y. Mahuchikh, 2024) | 2.36 m (Hamish Kerr) | 2.45 m |
| `pole_vault` | Pole Vault | World Athletics | **6.31 m** (Armand Duplantis, 2026) | 6.25 m (Armand Duplantis, 2024) | 5.06 m (Y. Isinbayeva, 2009) | 6.25 m (Armand Duplantis) | 6.31 m |
| `swimming` | 50m Freestyle | World Aquatics | **20.88 s** (Cameron McEvoy, 2026) | 21.07 s (Caeleb Dressel, 2021) | 23.19 s (Kate Douglass, 2026) | 21.25 s (Cameron McEvoy) | 10.44 s *(25m @ WR pace)* |
| `cycling` | Track 250m Standing / 1km TT | UCI | **16.886 s** / 55.433 s (Hoffman / Hoogland) | 16.886 s (Leigh Hoffman, 2024) | 18.420 s (250m standing) | 16.886 s (Leigh Hoffman) | 6.20 s *(60m standing split)* |
| `triathlon` | Olympic Triathlon | World Triathlon | **1:43:33** (Alex Yee, Paris 2024) | 1:43:33 (Alex Yee, 2024) | 1:54:55 (C. Beaugrand, 2024) | 1:43:33 (Alex Yee) | 13.60 s *(12m/30m/12m pace)* |
| `alpine_skiing` | Alpine Skiing Slalom | FIS | **48.10 s** single run, ~12.5 m/s over 600 m (Clément Noël, 2022) | 48.10 s, 1:44.09 two-run (Clément Noël, 2022) | 49.55 s, 1:44.98 two-run (P. Vlhová, 2022) | 48.10 s (Clément Noël, Beijing 2022) | 5.20 s *(44m 5-gate split)* |
| `ski_jumping` | Ski Jumping (Large Hill / Ski Flying) | FIS | **253.5 m** ski flying (Stefan Kraft, 2017) | 142.0 m large hill (Ryoyu Kobayashi, 2022) | 230.5 m ski flying (S. Opseth, 2024) | 140.5 m (Marius Lindvik, Beijing 2022) | 26.5 m *(HS26.5 / K20.5 G1-scaled hill)* |
| `freestyle_skiing` | Freestyle Skiing Big Air (100-pt FIS scale) | FIS | **98.00 pts** (Birk Ruud, 2022) | 95.75 pts (Birk Ruud, 2022) | 94.50 pts (E. Gu, 2022) | 95.75 pts (Birk Ruud, Beijing 2022) | 98.00 pts |
| `curling` | Curling Draw Shot Challenge | World Curling | **99.5 pts**, ~1.3 cm to pin (Niklas Edin / elite DSC, 2022) | 98.0 pts, ~5.0 cm DSC avg (Niklas Edin, 2022) | 98.5 pts, ~3.8 cm DSC avg (E. Muirhead, 2022) | 98.0 pts DSC (Team Niklas Edin, Beijing 2022) | 99.5 pts |
| `golf_drive` | Golf Long Drive (driver carry) | IGF / World Long Drive | **390.4 m** / 427 yd (Kyle Berkshire, 2023) | 302.7 m / 331 yd (Rory McIlroy, 2024) | 319.1 m / 349 yd (P. Meti, 2019) | 284.4 m / 311 yd avg (Scottie Scheffler, Paris 2024) | 320.0 m *(elite carry)* |
| `shooting_pistol` | 10m Air Pistol | ISSF | **246.5 pts** 24-shot final (Jin Jong-oh, 2018) | 244.8 pts (Javad Foroughi, 2021) | 246.9 pts (Z. Arunovic, 2017) | 240.9 pts (Xie Yu, Paris 2024) | 51.35 pts *(5-shot equivalent)* |

The **Course-Equivalent Human WR** maps each record onto the benchmark's course. Throws and jumps compare distances and heights directly. G1-scaled races use the human split or pace over the same distance (for example, the 25 m sprint compares with a 3.45 s standing-start split of the 9.58 s 100 m WR). The air pistol uses the 5-shot equivalent of the 24-shot final WR (10.27 pts/shot, 5-shot max 54.5 pts), ski jumping the HS26.5 / K20.5 G1-scaled hill, and the golf drive an elite ~320 m carry.

## How Human-vs-Robot Comparison Is Computed (`src/olympics/core/human_records.py`)
1. **Raw `% of Human WR`**: Direct comparison against the course-equivalent certified human World Record (`mark / human_wr` for distance, height and points events; `human_wr / mark` speed ratio for timed events).
2. **Stature / Froude-Normalized `% of Human WR`**: Accounts for Unitree G1's compact physical scale (`1.32 m` height vs `1.85 m` elite human = `1.40x` geometric length scale, `sqrt(1.40) = 1.18x` Froude speed scale), allowing fair biomechanical comparison alongside raw physical marks.

Both percentages appear for every event's Reference baseline in [SCORING.md](SCORING.md).
