<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/reacher-z/OlympicBench/main/docs/brand/wordmark-dark.svg">
  <img alt="OlympicBench" src="https://raw.githubusercontent.com/reacher-z/OlympicBench/main/docs/brand/wordmark-light.svg" width="375">
</picture>

<h3>OlympicBench: Can Agents Win Olympic Events?</h3>

19 Olympic events for a simulated Unitree G1 humanoid. Coding agents write the controller;<br>every mark is calibrated against certified human world records.

<p>
<a href="https://olympicbench.com"><img alt="Website: olympicbench.com" src="https://img.shields.io/badge/website-olympicbench.com-005EFF"></a>
<a href="https://olympicbench.com/watch/"><img alt="Watch replays" src="https://img.shields.io/badge/watch-replays-FF0000"></a>
<a href="https://mujoco.org"><img alt="Physics: MuJoCo" src="https://img.shields.io/badge/physics-MuJoCo-000000"></a>
<a href="https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench"><img alt="Harbor Hub: olympicbench/OlympicBench" src="https://img.shields.io/badge/Harbor%20Hub-olympicbench%2FOlympicBench-0FA911"></a>
<a href="docs/harbor.md"><img alt="19 Harbor tasks" src="https://img.shields.io/badge/Harbor-19%20tasks-FFDB00"></a>
</p>

[Quick start](#quick-start) · [Leaderboard](#leaderboard) · [Replays](#watch-replays) · [Events](docs/events.md) · [Policy](https://olympicbench.com/policy/) · [Docs](docs/README.md) · [Website](https://olympicbench.com) · [Citation](#citation) · [中文](docs/README.zh-CN.md)

</div>

<p align="center">
<a href="https://olympicbench.com/watch/"><img src="https://raw.githubusercontent.com/reacher-z/OlympicBench/main/docs/replay/gallery/hero_sprint.jpg" alt="100m sprint in the broadcast replay viewer" width="100%"></a>
<br><sub>100m sprint in the broadcast replay viewer · <a href="https://olympicbench.com/watch/">open the viewer</a> · <a href="docs/replays.md">all 5 models&rsquo; replays</a></sub>
</p>

OlympicBench (`v1.3.0`) is a 3D full-body humanoid physics benchmark for coding agents on MuJoCo and the 43-DoF Unitree G1. Agents write a Python controller (`SubmittedPolicy`) for each of the 19 events (15 Summer + 4 Winter), packaged as [Harbor tasks](docs/harbor.md), graded over 5 seeds, and scored against human world records (1000 pts). See [how a task works](docs/tasks.md) and the [19 events](docs/events.md).

## Leaderboard

Frontier coding agents wrote a controller for each of the 13 v1 events and were graded over 5 seeds (pass: 650+ pts & ≥3/5 valid seeds). **Elo (0–100%)** is the Bradley-Terry win rate vs. a 1500-Elo field average ([formula & per-event scores](docs/leaderboard.md)).

| Model | Passed | WR | Gold | Silver | Bronze | Decathlon (10) | All-Around (13) | Elo (0–100%) | Highlight replay |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| GPT 6.1 Sol | 9/13 | 1 | 7 | 1 | 0 | 6247.6 | 8059.4 | 54.8% | [Hammer 18.72m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6.1-sol_reasoning_high__s0.olyr) |
| GPT 6 Astra | 8/13 | 1 | 6 | 1 | 0 | 5368.4 | 7176.4 | 51.4% | [Hammer 17.01m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6-astra_reasoning_high__s0.olyr) |
| Gemini 4 Neon | 7/13 | 0 | 7 | 0 | 0 | 4573.4 | 6412.9 | 49.6% | [High Jump 1.44m](https://olympicbench.com/watch/#e=high_jump&r=replays/high_jump/gemini-4-neon_reasoning_high__s0.olyr) |
| Gemini 4 Carbon | 2/13 | 0 | 1 | 1 | 0 | 0.0 | 1663.8 | 25.3% | [Cycling 6.90s](https://olympicbench.com/watch/#e=cycling&r=replays/cycling/gemini-4-carbon_reasoning_high__s404.olyr) |
| Reference policy | 13/13 | 0 | 13 | 0 | 0 | 8915.6 | 11512.5 | 70.0% | [Hammer 14.82m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/reference_oracle__s0.olyr) |

Per-event marks: [docs/leaderboard.md](docs/leaderboard.md) · Interactive Waffle/Pareto charts & exports: [olympicbench.com/leaderboard](https://olympicbench.com/leaderboard/).

## Quick start

Run the Long Jump reference policy in Harbor with Docker.

```sh
uv tool install harbor
harbor run -t olympicbench/olympics-long-jump@v1 --agent oracle
```

To run an agent on all 19 tasks, use `harbor run -d olympicbench/OlympicBench@v1 --agent <agent> --model <model>`. [Harbor Hub](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench) · [Dataset manifest](harbor_tasks/dataset.toml)

For a local Python check, install the CLI and run the built-in Long Jump baselines. [PyPI](https://pypi.org/project/olympicbench/)

```sh
pip install olympicbench
olympics list
olympics verify --event long_jump
```

To grade your own `SubmittedPolicy`, run `olympics eval --event long_jump --policy path/to/policy.py:SubmittedPolicy --isolated`. The setup guide covers source installs, headless rendering, Docker, and Real-Sensor Hard Mode. [Setup guide](docs/quickstart.md) · [Policy contract](docs/tasks.md)

## Scoring

Raw marks (metres, seconds or points) map linearly between medal anchors: 400 Bronze, 650 Silver, 850 Gold, and 1000 at the world-record anchor (extrapolating up to 1200). Each event scores its best valid attempt across 5 seeds and passes (`reward = 1`) at 650+ points with ≥3/5 valid seeds and zero integrity violations. Full rules: [docs/scoring-rules.md](docs/scoring-rules.md); 19-event calibration vs. human records: [docs/SCORING.md](docs/SCORING.md).

## Watch replays

Compare all five entrants side by side in the WebGPU broadcast viewer at [olympicbench.com/watch](https://olympicbench.com/watch/) ([all replay links](docs/replays.md)), or run it locally with all 80 bundled `.olyr` replays (`web/public/replays/`):

```sh
cd web && npm ci && npm run dev    # http://127.0.0.1:5301/
```

## Contributing

New events, policies, scores and replays are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) or open a [GitHub issue](https://github.com/reacher-z/OlympicBench/issues).

## Citation

```bibtex
@misc{olympicbench2026,
  title  = {OlympicBench: Can Agents Win Olympic Events?},
  author = {{OlympicBench contributors}},
  year   = {2026},
  url    = {https://github.com/reacher-z/OlympicBench}
}
```

GitHub&rsquo;s "Cite this repository" button reads the same entry from [CITATION.cff](CITATION.cff).

## License

Code: [Apache License 2.0](LICENSE). Unitree G1 model files in `assets/menagerie/unitree_g1/`: BSD-3-Clause ([LICENSE](assets/menagerie/unitree_g1/LICENSE)). Third-party web assets: [web/ASSETS.md](web/ASSETS.md).

## Star History

<a href="https://star-history.com/#reacher-z/OlympicBench&Date"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=reacher-z/OlympicBench&type=Date&theme=dark">
  <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=reacher-z/OlympicBench&type=Date" width="600">
</picture></a>
