# Scoring rules

Each attempt produces a raw physical mark (metres, seconds or points) that maps to **Olympics points** through the event's medal anchors:

| Anchor | Points |
| :--- | :---: |
| Zero / no mark | 0 |
| Bronze threshold | 400 |
| Silver threshold (Olympic qualifying standard) | 650 |
| Gold threshold | 850 |
| World-record anchor | 1000 (extrapolates up to 1200) |

Points interpolate linearly between anchors; timed events use the same anchors with lower times scoring higher. The medal (`PARTICIPANT`, `BRONZE`, `SILVER`, `GOLD`, `WORLD_RECORD`) comes from the best valid mark.

- **Event score**: points of the best valid attempt over the 5 seeds, reported with the 5-seed `mean ± std` and the mean Cost of Transport (`CoT`, mechanical work per unit weight and distance).
- **Pass (`reward = 1`)**: at least 650 points (Silver), at least 3/5 valid attempts, and no integrity violation.
- **DNF partial progress**: when no attempt is valid, the seven timed events plus freestyle skiing and air pistol award 0–350 points for progress, below the 400-point Bronze anchor. `NullPolicy` scores `0.0` on every event.
- **Totals**: a 10-event Athletics Decathlon (the throws, track and jumps) and a 19-event All-Around. The v1 agent leaderboard reports the 13-event v1 All-Around and 0–100% Normalized Elo across all five entrants ([leaderboard.md](leaderboard.md) · [olympicbench.com/leaderboard](https://olympicbench.com/leaderboard/)).
- **Human comparison**: every mark is compared with the course-equivalent certified human World Record, both raw and stature-normalized for the G1's size ([HUMAN_RECORDS.md](HUMAN_RECORDS.md)).

## Integrity checks

`PhysicsIntegrityGuard` checks every step and invalidates attempts with NaN/Inf actions or state, velocity blow-ups, rigid ground penetration above 65 mm (a warning is logged above 35 mm), or more than 5 control steps over 25 ms of compute. In `sprint_100m`, `hurdles_110m`, `race_walk` and `alpine_skiing`, any non-foot body touching the floor ends the attempt with `FALL_DNF`.

## Baseline calibration

Baseline calibration (5 seeds per event, full table in [SCORING.md](SCORING.md)):

| Tier | Medals | 10-Event Decathlon | 19-Event All-Around |
| :--- | :--- | :---: | :---: |
| `NullPolicy` | none | 0.0 | 0.0 |
| `NaivePolicy` | Bronze on 19/19 | 5094.3 | 9616.5 |
| `ReferencePolicy` | Gold on 19/19 | 8915.6 | 17067.4 |
