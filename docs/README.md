# Documentation

Documentation index for **OlympicBench: Can Agents Win Olympic Events?**

| Guide | Contents |
| --- | --- |
| [Quick start](quickstart.md) | Install (PyPI / source), list and verify events, evaluate a policy, tests, reports, Docker, replay viewer |
| [How a task works](tasks.md) | Benchmark overview, what the agent receives and delivers, the policy API, the seeds |
| [Events](events.md) | Event gallery and the 19-event program: event ids, physics, certified human records |
| [Leaderboard](leaderboard.md) | Agent results for all 5 entrants: summary, per-event points & marks, and 0–100% Normalized Elo |
| [Watch replays](replays.md) | Broadcast replay links across all 5 entrants (80 `.olyr` files) and running the `web/` viewer locally |
| [Scoring rules](scoring-rules.md) | Medal anchors, pass rule, partial progress, totals, integrity checks, baseline calibration |
| [Scoring and calibration report](SCORING.md) | 19-event 3-tier calibration table (`v1.3.0`), 5-seed `mean ± std`, Cost of Transport, Decathlon and All-Around totals, and comparison with certified human World Records |
| [Human records](HUMAN_RECORDS.md) | Certified human records for all 19 events (Men's WR, OR, latest Olympic Gold, Women's WR) and how the human comparison is computed |
| [Real-Sensor Hard Mode](sensor-modes.md) | Sensor modes, delays and noise, onboard camera, observation allowlist |
| [Harbor task packages](harbor.md) | Package layout, Harbor Hub download/run, agent container, verifier outputs, seeds, local grading, re-export |
| [Repository layout](repository.md) | Where each part of the benchmark lives in the source tree |
| [Broadcast replay viewer](replay/README.md) | Broadcast replay viewer guide: `.olyr` format, URL state, recording and publishing |
| [News](news.md) | Release notes |
| [中文 README](README.zh-CN.md) · [中文指南](guide.zh-CN.md) | Chinese README and guide |

## What are you looking for?

| I want to… | Start here |
| --- | --- |
| Run on Harbor Hub | [Harbor task packages](harbor.md) · [`olympicbench/OlympicBench`](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench) |
| Run a policy locally | [Quick start](quickstart.md) · [How a task works](tasks.md) · [Interactive Policy Guide](https://olympicbench.com/policy/) |
| See scores & Elo | [Leaderboard](leaderboard.md) · [olympicbench.com/leaderboard](https://olympicbench.com/leaderboard/) · [Scoring rules](scoring-rules.md) |
| Watch replays (all 5 models) | [Replay links](replays.md) · [Broadcast viewer](https://olympicbench.com/watch/) |
| Browse the 19 events | [Event gallery](events.md) · [olympicbench.com/events](https://olympicbench.com/events/) |
| Reproduce a score | [Grade with the Harbor verifier](harbor.md#grade-a-policy-locally) · [Calibration table](SCORING.md) |
| Add an event | [Adding an event](../CONTRIBUTING.md#adding-an-event) · [Repository layout](repository.md) |

## Other references

- **[benchmark_manifest.json](../benchmark_manifest.json)**: frozen `v1.3.0` SHA-256 manifest of `core/`, `sdk/`, `assets/menagerie/unitree_g1/` and all 19 events.
- **[Dockerfile](../Dockerfile)**: pure-CPU reproducible container with OSMesa headless rendering.
- **[olympicbench.com/docs](https://olympicbench.com/docs/)**: getting started, writing a policy, scoring, Real-Sensor Hard Mode, Harbor task packages and replays.
- **[CONTRIBUTING.md](../CONTRIBUTING.md)**: development setup, test suites, adding an event, and submitting a score or replay. Questions and bug reports go to [GitHub issues](https://github.com/reacher-z/OlympicBench/issues).
