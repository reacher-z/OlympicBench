# Quick start

**Prerequisites:** Python 3.11+. Optional: [uv](https://docs.astral.sh/uv/) for fast environments, Docker for the pure-CPU image, and Node.js for the local replay viewer.

On a headless machine, set the MuJoCo rendering backend first: `export MUJOCO_GL=egl` (GPU) or `export MUJOCO_GL=osmesa` (CPU only, needs libOSMesa). The test suite picks `egl` by itself when no display is present.

## Install the CLI

The `olympicbench` package bundles all 19 events and the pinned Unitree G1 MuJoCo Menagerie assets. [PyPI](https://pypi.org/project/olympicbench/)

```bash
pip install olympicbench

# List all 19 auto-discovered Olympic events
olympics list

# Verify a single event (Null / Naive / Reference) or all 19 events across all 5 seeds
olympics verify --event long_jump
olympics verify --event all --full

# Evaluate a policy file (isolated subprocess, as in grading)
olympics eval --event long_jump --policy path/to/policy.py:SubmittedPolicy --isolated

# Evaluate in Real-Sensor Vision Hard Mode (ego camera + latency + IMU noise, no world coords)
olympics eval --event alpine_skiing --policy path/to/policy.py:SubmittedPolicy --isolated --sensor-mode real_sensor_vision
```

`olympics eval` prints the full `EventResult` as JSON: best mark, points, medal, valid attempts, per-attempt fouls and metrics. `--video-dir <dir>` also renders MP4s.

## Install from source (development)

```bash
git clone https://github.com/reacher-z/OlympicBench.git
cd OlympicBench
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Tests and lint
.venv/bin/pytest -v
.venv/bin/ruff check src tests scripts

# Regenerate docs/SCORING.md, the baseline leaderboard and highlight reel (artifacts/) and benchmark_manifest.json
PYTHONPATH=src .venv/bin/python scripts/build_report.py
```

## Docker

Docker (pure CPU, OSMesa headless rendering):

```bash
docker build -t olympicbench:base .
docker run --rm olympicbench:base olympics verify --event shot_put
```

## Replay viewer

Node.js runs the replay viewer ([Watch replays](replays.md#run-the-viewer-locally)):

```bash
cd web && npm ci && npm run dev    # http://127.0.0.1:5301/
```

## Next

- [How a task works](tasks.md): what the agent receives and delivers, the policy API and the seeds.
- [Real-Sensor Hard Mode](sensor-modes.md): the `--sensor-mode` options.
- [Harbor task packages](harbor.md#grade-a-policy-locally): grade a policy locally with the same verifier.
