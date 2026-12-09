# Events

OlympicBench has 19 events, 15 Summer and 4 Winter. Each card opens the event's page on [olympicbench.com/events](https://olympicbench.com/events/).

<table>
<tr>
<td align="center" width="20%"><a href="https://olympicbench.com/events/sprint_100m/"><img src="../web/public/thumbs/sprint_100m.jpg" width="160" alt="100m Sprint"><br><sub><b>100m Sprint</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/hurdles_110m/"><img src="../web/public/thumbs/hurdles_110m.jpg" width="160" alt="110m Hurdles"><br><sub><b>110m Hurdles</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/race_walk/"><img src="../web/public/thumbs/race_walk.jpg" width="160" alt="Race Walk"><br><sub><b>Race Walk</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/long_jump/"><img src="../web/public/thumbs/long_jump.jpg" width="160" alt="Long Jump"><br><sub><b>Long Jump</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/high_jump/"><img src="../web/public/thumbs/high_jump.jpg" width="160" alt="High Jump"><br><sub><b>High Jump</b></sub></a></td>
</tr>
<tr>
<td align="center" width="20%"><a href="https://olympicbench.com/events/pole_vault/"><img src="../web/public/thumbs/pole_vault.jpg" width="160" alt="Pole Vault"><br><sub><b>Pole Vault</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/shot_put/"><img src="../web/public/thumbs/shot_put.jpg" width="160" alt="Shot Put"><br><sub><b>Shot Put</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/discus_throw/"><img src="../web/public/thumbs/discus_throw.jpg" width="160" alt="Discus Throw"><br><sub><b>Discus Throw</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/hammer_throw/"><img src="../web/public/thumbs/hammer_throw.jpg" width="160" alt="Hammer Throw"><br><sub><b>Hammer Throw</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/javelin_throw/"><img src="../web/public/thumbs/javelin_throw.jpg" width="160" alt="Javelin Throw"><br><sub><b>Javelin Throw</b></sub></a></td>
</tr>
<tr>
<td align="center" width="20%"><a href="https://olympicbench.com/events/swimming/"><img src="../web/public/thumbs/swimming.jpg" width="160" alt="25m Freestyle"><br><sub><b>25m Freestyle</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/cycling/"><img src="../web/public/thumbs/cycling.jpg" width="160" alt="Track Cycling"><br><sub><b>Track Cycling</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/triathlon/"><img src="../web/public/thumbs/triathlon.jpg" width="160" alt="Triathlon"><br><sub><b>Triathlon</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/golf_drive/"><img src="../web/public/thumbs/golf_drive.jpg" width="160" alt="Golf Long Drive"><br><sub><b>Golf Long Drive</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/shooting_pistol/"><img src="../web/public/thumbs/shooting_pistol.jpg" width="160" alt="10m Air Pistol"><br><sub><b>10m Air Pistol</b></sub></a></td>
</tr>
<tr>
<td align="center" width="20%"><a href="https://olympicbench.com/events/alpine_skiing/"><img src="../web/public/thumbs/alpine_skiing.jpg" width="160" alt="Alpine Slalom"><br><sub><b>Alpine Slalom</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/ski_jumping/"><img src="../web/public/thumbs/ski_jumping.jpg" width="160" alt="Ski Jumping"><br><sub><b>Ski Jumping</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/freestyle_skiing/"><img src="../web/public/thumbs/freestyle_skiing.jpg" width="160" alt="Big Air"><br><sub><b>Big Air</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/curling/"><img src="../web/public/thumbs/curling.jpg" width="160" alt="Curling"><br><sub><b>Curling</b></sub></a></td>
<td align="center" width="20%"><a href="https://olympicbench.com/events/"><sub><b>All 19 events →</b></sub></a></td>
</tr>
</table>

Courses are scaled to the 1.32 m G1 (for example, the sprint is 25 m and the hurdles race is 22 m over 5 hurdles). Every event has three calibrated baselines (`NullPolicy`, `NaivePolicy`, `ReferencePolicy`), a pytest suite (`tests/events/`), and an exported [Harbor task package](harbor.md) under `harbor_tasks/` with a SHA-256 fingerprint (published on Harbor Hub as [`olympicbench/OlympicBench`](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench)). The first 13 events (Throwing, Track, Jumping, and Aquatics/Cycling/Multisport) form the 13-event v1 scored [leaderboard](leaderboard.md) ([olympicbench.com/leaderboard](https://olympicbench.com/leaderboard/)).

## 19-event full Olympic program

15 Summer + 4 Winter: event ids, physics and certified human records.

| Pillar | Event ID | Event Name | Physics Paradigm | Certified Human Record |
| :--- | :--- | :--- | :--- | :--- |
| **Throwing (4)** | `shot_put` | Shot Put | Rigid-body kinetic chain + throwing circle / stopboard + 34.92° sector | 23.56 m (R. Crouser) |
| | `javelin_throw` | Javelin Throw | Angle-of-attack aerodynamics + wind + tip-first landing rule | 98.48 m (J. Zelezny) |
| | `discus_throw` | Discus Throw | Spin-stabilized airfoil lift/drag + wind + 1.0m circle | 75.56 m (M. Alekna) |
| | `hammer_throw` | Hammer Throw | 5-link damped ball-joint wire chain + centrifugal balance | 86.74 m (Y. Sedykh) |
| **Track (3)** | `sprint_100m` | 100m Sprint | Pure 43-DoF bipedal contact sprint + deterministic start gun | 9.58 s (U. Bolt) |
| | `hurdles_110m` | 110m Hurdles | 5 toppleable weighted L-shaped hurdles + rhythmic clearance | 12.80 s (A. Merritt) |
| | `race_walk` | Race Walk | World Athletics red-card judge (zero-flight + straight-knee) | 1:16:10 (T. Yamanishi) |
| **Jumping (3)** | `long_jump` | Long Jump | Takeoff foul board + damped sand pit + rear-most touch rule | 8.95 m (M. Powell) |
| | `high_jump` | High Jump | Gravity-rested knockable crossbar + vertical body clearance | 2.45 m (J. Sotomayor) |
| | `pole_vault` | Pole Vault | 7-segment elastic spring pole + recessed plant box + knockable bar | 6.31 m (A. Duplantis) |
| **Aquatics, Cycling & Multisport (3)** | `swimming` | 25m Freestyle | Hydrodynamic buoyancy + current + paddle/fin propulsion | 20.88 s 50m (C. McEvoy) |
| | `cycling` | Track Cycling TT | Articulated 3D fixed-gear bike (`mjEQ_JOINT` drivetrain) + aero drag | 16.886 s 250m (L. Hoffman) |
| | `triathlon` | Triathlon Sprint | Full 3-stage Swim → T1 → Bike → T2 → Run with split timers | 1:43:33 (A. Yee) |
| **Winter Sports (4)** | `alpine_skiing` | Alpine Skiing Slalom | Anisotropic snow glide + edge carving (`IceSnowGlideHook`) + 5-gate slalom | 48.10 s slalom run (C. Noël) |
| | `ski_jumping` | Ski Jumping | In-run acceleration + V-style aerodynamic lift/drag + landing slope | 253.5 m ski flying (S. Kraft) |
| | `freestyle_skiing` | Freestyle Big Air | Kicker launch + 3D aerial flip/grab style judging + sloped landing | 98.00 pts FIS scale (B. Ruud) |
| | `curling` | Olympic Curling | Low-friction ice glide + curl spin physics + guard stone collision | 99.5 pts draw shot (N. Edin) |
| **Precision (2)** | `golf_drive` | Golf Long Drive | Full-body club swing + impact + Magnus backspin lift + fairway | 390.4 m long drive (K. Berkshire) |
| | `shooting_pistol` | 10m Air Pistol | Whole-body stance stability + recoil impulse + ISSF 5-shot scoring | 246.5 pts 24-shot final (Jin Jong-oh) |

Men's and women's World Records, Olympic Records, the latest Olympic Gold and the course-equivalent marks: [HUMAN_RECORDS.md](HUMAN_RECORDS.md). Recorded replays across all 19 events: [replays.md](replays.md) · [olympicbench.com/watch](https://olympicbench.com/watch/).
