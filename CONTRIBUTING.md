# Contributing to OlympicBench

OlympicBench takes new events, policies, scores, replays, fixes and docs. For anything larger than a fix, open an [issue](https://github.com/reacher-z/OlympicBench/issues) first so the design can be settled before you write it.

## Development setup

```bash
git clone https://github.com/reacher-z/OlympicBench.git
cd OlympicBench
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/olympics list            # the 19 auto-discovered events
```

Python 3.11+ and a CPU are enough for everything on the Python side. The replay viewer in `web/` needs Node.js:

```bash
cd web && npm ci && npm run dev    # http://127.0.0.1:5301/
```

## Tests and checks

```bash
.venv/bin/pytest -v                                   # core, per-event and replay suites
.venv/bin/pytest tests/events/test_long_jump.py -v    # one event
.venv/bin/ruff check src tests scripts
.venv/bin/olympics verify --event all --full          # Null / Naive / Reference on all 5 seeds
```

```bash
cd web
npx tsc --noEmit -p .
npx vitest run                                        # replay decode, FK vs MuJoCo goldens, director, graphics
npx vite build
```

Run the suites that cover your change before you open a pull request.

## Frozen benchmark code

`src/olympics/core/`, `src/olympics/sdk/`, `assets/menagerie/unitree_g1/` and the 19 events are pinned by SHA-256 in [`benchmark_manifest.json`](benchmark_manifest.json) (`v1.3.0`), and every Harbor package carries a `FINGERPRINT.sha256`. A change to any of them changes the benchmark. Regenerate the report, the manifest and the Harbor packages in the same pull request, and list the scores it moves in the description:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_report.py            # docs/SCORING.md, artifacts/, benchmark_manifest.json
PYTHONPATH=src .venv/bin/python scripts/export_harbor.py --event all
```

## Adding an event

Events are discovered from `src/olympics/events/<event_id>/event.py`. A new event brings:

1. **`event.py`**: a `BaseOlympicEvent` subclass with an `EventMeta` (id, name, unit, `higher_is_better`, control and physics time steps, `eval_seeds = (0, 101, 202, 303, 404)`, and the Bronze / Silver / Gold / world-record anchors) and the `build_spec`, `get_obs`, `is_terminated` and `judge` methods. [`long_jump/event.py`](src/olympics/events/long_jump/event.py) is a compact example.
2. **`baselines/`**: `null_policy.py`, `naive_policy.py` and `reference_policy.py`. The shipped events calibrate Naive to Bronze and Reference to Gold ([docs/SCORING.md](docs/SCORING.md)).
3. **`instruction.md` and `instruction.zh.md`**: the problem statement, deliverable and grading contract, including every foul code the event can record.
4. **A certified human record** in `src/olympics/core/human_records.py`, with the course-equivalent mark for the scaled course.
5. **`tests/events/test_<event_id>.py`**: a pytest suite in the style of the existing ones.
6. **The Harbor package and report**:

   ```bash
   .venv/bin/olympics verify --event <event_id> --full
   PYTHONPATH=src .venv/bin/python scripts/export_harbor.py --event <event_id>
   PYTHONPATH=src .venv/bin/python scripts/build_report.py
   ```

The replay viewer plays a new event on its generic venue. Dedicated scenes live in `web/src/events/<event_id>/`.

## Submitting a score

Grade the policy for every event with the verifier inside its Harbor package. It runs the policy in an isolated subprocess on all five eval seeds:

```bash
mkdir -p /tmp/app && cp my_policy.py /tmp/app/policy.py
OLYMPICS_APP_DIR=/tmp/app OLYMPICS_VERIFIER_OUT=/tmp/verifier \
    .venv/bin/python harbor_tasks/olympics-long-jump/tests/grade.py
```

Then open an issue or pull request with the model and its reasoning setting, the agent harness, the policy files, and `metrics.json`, `reward.json` and `review.json` from the verifier output directory of each event.

Leaderboard rows in `docs/leaderboard.md` follow the existing format, which [olympicbench.com](https://olympicbench.com/leaderboard/) reads directly: one column per entrant, points with one decimal, the best mark in parentheses, and passes in **bold**.

## Submitting replays

Record the attempts with the same isolated runner as grading, then copy each agent's best valid seed into the viewer and rebuild `index.json`:

```bash
PYTHONPATH=src .venv/bin/python scripts/record_replays.py \
    --policy my_policy.py:SubmittedPolicy --agent-id my-agent --source agent_submission \
    --event long_jump --seeds 0,101,202,303,404 --out /path/to/replays
PYTHONPATH=src .venv/bin/python scripts/publish_replays.py --from /path/to/replays --to web/public/replays
```

Check the result in the viewer (`cd web && npm run dev`, or drop the `.olyr` files onto the page), then open a pull request with the `.olyr` files and the updated `web/public/replays/index.json`. The format and URL state are documented in [docs/replay/README.md](docs/replay/README.md).

## Pull requests

- Keep one topic per pull request and say how you checked it.
- Python follows `ruff` (line length 100); TypeScript must pass `tsc --noEmit`.
- Contributions are accepted under the [Apache License 2.0](LICENSE).
