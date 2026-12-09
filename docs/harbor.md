# Harbor task packages

`harbor_tasks/` holds one Harbor / Terminal-Bench 4.0 package per event:

```
harbor_tasks/
├── dataset.toml         # the 19 tasks, pinned by content digest
└── olympics-<event>/
    ├── task.toml            # schema 1.4: resources, timeouts, rank keys, canary GUID
    ├── instruction.md       # problem statement + deliverable and grading contract
    ├── instruction.zh.md    # Chinese version
    ├── environment/         # agent container: Dockerfile, public_eval.py, starter_policy.py
    ├── solution/            # solve.sh + policy.py (the Reference policy as SubmittedPolicy)
    ├── tests/               # test.sh + grade.py (isolated 5-seed verifier)
    └── FINGERPRINT.sha256
```

- The agent image builds from `python:3.12-slim`. Docker needs network access during the build to install MuJoCo dependencies and clone this repository. The agent gets 2 CPUs, 4 GB of memory, no GPU and a 3600 s timeout. The verifier runs in a separate environment without internet access.
- Inside the container, `python3 /app/public_eval.py /app/policy.py` scores the nominal seed; `--keyframes <dir> --camera side` exports HUD-annotated PNG keyframes and `--video <file.mp4>` records the rollout.
- `tests/grade.py` writes `metrics.json`, `reward.json` and `review.json` to `/logs/verifier`. Tasks rank by `success`, then Olympics points, then the best raw mark.
- `OLYMPICS_EVAL_SEEDS` overrides the seed list, and `OLYMPICS_SEED_SALT` salts every non-nominal seed so held-out perturbations cannot be overfitted. The nominal seed `0` is shared by public debugging and grading.
- `scripts/build_sealed_package.py --event <event> --out <dir>` builds the agent-visible copy of the `olympics` package for one event: `core`, `sdk` and that event without baselines or tests, with the held-out `eval_seeds` rewritten to `(0,)`, plus the G1 assets.

## Harbor registry

The 19 tasks and the dataset are publicly published as [`olympicbench/OlympicBench`](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench) (no login required to download or run):

```bash
uv tool install harbor

# Download one task or all 19 tasks
harbor download olympicbench/olympics-long-jump@v1 --export -o local-tasks
harbor download olympicbench/OlympicBench@v1 --export -o local-tasks

# Run the full dataset (-d / --dataset) or a single task (-t / --task)
harbor run -d olympicbench/OlympicBench@v1 --agent <agent> --model <model>
harbor run -t olympicbench/olympics-long-jump@v1 --agent oracle
```

Omitting `@v1` resolves to `@latest` (currently aligned with `v1`).

After re-exporting the packages, refresh the pinned digests and publish again:

```bash
harbor sync harbor_tasks/dataset.toml
harbor publish harbor_tasks/ --tag v1 --public
```

## Grade a policy locally

Grade a policy locally with the same verifier:

```bash
mkdir -p /tmp/app && cp my_policy.py /tmp/app/policy.py
OLYMPICS_APP_DIR=/tmp/app OLYMPICS_VERIFIER_OUT=/tmp/verifier \
    .venv/bin/python harbor_tasks/olympics-long-jump/tests/grade.py
```

## Re-export the packages

Re-export the packages after changing an event (`--docker-image <image>` pins a prebuilt image and disables networking):

```bash
PYTHONPATH=src .venv/bin/python scripts/export_harbor.py --event all
```
