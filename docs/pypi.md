# OlympicBench

**Can Agents Win Olympic Events?**

OlympicBench (`v1.3.0`) is a 3D full-body humanoid physics benchmark for coding agents built on [MuJoCo](https://mujoco.org) and the 43-DoF Unitree G1 humanoid (with Dex3 hands). Coding agents write a Python controller (`SubmittedPolicy`) for each of **19 Olympic events** (15 Summer + 4 Winter), graded in an isolated subprocess across **5 seeds** and calibrated against certified human World Records (1000 pts).

[![100m sprint in the broadcast replay viewer](https://raw.githubusercontent.com/reacher-z/OlympicBench/main/docs/replay/gallery/hero_sprint.jpg)](https://olympicbench.com/watch/)

## Install & quick start

The `olympicbench` wheel bundles all 19 events and the pinned Unitree G1 MuJoCo Menagerie assets (Python 3.11+):

```sh
pip install olympicbench
# or with uv:
uv pip install olympicbench

# Inspect version and list all 19 auto-discovered events
olympics --version
olympics list

# Verify Null / Naive / Reference baselines on an event
olympics verify --event long_jump

# Evaluate a SubmittedPolicy in an isolated subprocess (as in grading)
olympics eval --event long_jump --policy path/to/policy.py:SubmittedPolicy --isolated

# Real-Sensor Vision Hard Mode (ego camera + latency + IMU noise, no world coordinates)
olympics eval --event alpine_skiing --policy path/to/policy.py:SubmittedPolicy --isolated --sensor-mode real_sensor_vision
```

On headless machines rendering video (`--video-dir <dir>`), set `MUJOCO_GL=egl` (GPU) or `MUJOCO_GL=osmesa` (CPU, requires `libOSMesa`). Pure physics evaluation needs no display.

## Run via Harbor Hub

All 19 events are published as [Harbor](https://github.com/harbor-framework/harbor) tasks at [`olympicbench/OlympicBench`](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench) (requires Docker):

```sh
uv tool install harbor
harbor run -d olympicbench/OlympicBench@v1 --agent <agent> --model <model>
harbor run -t olympicbench/olympics-long-jump@v1 --agent oracle
```

## Leaderboard (13 v1 events)

Frontier coding agents wrote a controller for each of the 13 v1 events and were graded over 5 seeds (pass: 650+ pts and ≥3/5 valid seeds). **Elo (0–100%)** is the Bradley-Terry win rate vs. a 1500-Elo field average ([full per-event marks](https://github.com/reacher-z/OlympicBench/blob/main/docs/leaderboard.md) · [interactive charts](https://olympicbench.com/leaderboard/)).

| Model | Passed | WR | Gold | Silver | Bronze | Decathlon (10) | All-Around (13) | Elo (0–100%) | Highlight replay |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| GPT 6.1 Sol | 9/13 | 1 | 7 | 1 | 0 | 6247.6 | 8059.4 | 54.8% | [Hammer 18.72m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6.1-sol_reasoning_high__s0.olyr) |
| GPT 6 Astra | 8/13 | 1 | 6 | 1 | 0 | 5368.4 | 7176.4 | 51.4% | [Hammer 17.01m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6-astra_reasoning_high__s0.olyr) |
| Gemini 4 Neon | 7/13 | 0 | 7 | 0 | 0 | 4573.4 | 6412.9 | 49.6% | [High Jump 1.44m](https://olympicbench.com/watch/#e=high_jump&r=replays/high_jump/gemini-4-neon_reasoning_high__s0.olyr) |
| Gemini 4 Carbon | 2/13 | 0 | 1 | 1 | 0 | 0.0 | 1663.8 | 25.3% | [Cycling 6.90s](https://olympicbench.com/watch/#e=cycling&r=replays/cycling/gemini-4-carbon_reasoning_high__s404.olyr) |
| Reference policy | 13/13 | 0 | 13 | 0 | 0 | 8915.6 | 11512.5 | 70.0% | [Hammer 14.82m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/reference_oracle__s0.olyr) |

## Links

- **Website:** [olympicbench.com](https://olympicbench.com) ([Leaderboard](https://olympicbench.com/leaderboard/) · [Events](https://olympicbench.com/events/) · [Policy Guide](https://olympicbench.com/policy/))
- **Broadcast Replay Viewer:** [olympicbench.com/watch](https://olympicbench.com/watch/) ([all replay links](https://github.com/reacher-z/OlympicBench/blob/main/docs/replays.md))
- **Harbor Hub Dataset:** [olympicbench/OlympicBench](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench) ([Harbor guide](https://github.com/reacher-z/OlympicBench/blob/main/docs/harbor.md))
- **Documentation:** [docs/README.md](https://github.com/reacher-z/OlympicBench/blob/main/docs/README.md) · [Quick start](https://github.com/reacher-z/OlympicBench/blob/main/docs/quickstart.md) · [How a task works](https://github.com/reacher-z/OlympicBench/blob/main/docs/tasks.md)
- **Events & Scoring:** [19-event program](https://github.com/reacher-z/OlympicBench/blob/main/docs/events.md) · [Scoring rules](https://github.com/reacher-z/OlympicBench/blob/main/docs/scoring-rules.md) · [19-event calibration](https://github.com/reacher-z/OlympicBench/blob/main/docs/SCORING.md)
- **Source & Issues:** [github.com/reacher-z/OlympicBench](https://github.com/reacher-z/OlympicBench) · [Issues](https://github.com/reacher-z/OlympicBench/issues)

## License

Code is licensed under [Apache-2.0](https://github.com/reacher-z/OlympicBench/blob/main/LICENSE). Bundled Unitree G1 model files from MuJoCo Menagerie are licensed under [BSD-3-Clause](https://github.com/reacher-z/OlympicBench/blob/main/assets/menagerie/unitree_g1/LICENSE).
