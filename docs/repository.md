# Repository layout

| Path | Contents |
| :--- | :--- |
| `src/olympics/core/` | event base class, runner, scoring, integrity guard, sensor wrapper, physics hooks, human records |
| `src/olympics/sdk/` | policy API: `AthletePolicy`, `G1StandingHelper`, grip poses |
| `src/olympics/events/<event>/` | event definition, Null / Naive / Reference baselines, instructions |
| `src/olympics/replay/` | `.olyr` format, trajectory recorder, scene export |
| `assets/menagerie/unitree_g1/` | Unitree G1 model from MuJoCo Menagerie |
| `docs/` | [documentation index](README.md), guides, scoring reports, and replay viewer docs |
| `harbor_tasks/` | `dataset.toml` and the 19 exported [Harbor task packages](harbor.md) (published on Harbor Hub as [`olympicbench/OlympicBench`](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench)) |
| `scripts/` | Harbor export, sealed agent package, calibration report, replay recording and publishing, web assets and FK goldens |
| `tests/` | core, per-event and replay test suites |
| `web/` | broadcast replay viewer |
