# Broadcast Replay

OlympicBench attempts are recorded as compact motion files (`.olyr`: gzip of a JSON header plus one float32 `qpos` row per 50 Hz control step) and rendered live in the browser with three.js r187 (`WebGPURenderer`, WebGL2 fallback). Every robot and implement pose is reconstructed with MuJoCo-exact forward kinematics, so what you see is the recorded physics. Any number of attempts can share one scene: each entrant gets its own lane, and everyone starts on the same gun.

![100m sprint broadcast](gallery/hero_sprint.jpg)

*100m sprint (G1-scaled 25 m): night stadium, starter with pistol, live standings, bench record line.*

## Run it

```bash
cd web
npm ci
npm run dev                     # http://127.0.0.1:5301/
npm run build                   # tsc --noEmit + vite build -> dist/ (static site)
npm test                        # vitest: replay decode, FK vs MuJoCo goldens, director, graphics
```

`web/public/replays/` holds 80 replays. Every one of the 19 events has two Reference runs: the Reference policy on the nominal seed `0` (`reference__s0.olyr`) and its best of the five eval seeds (`reference_oracle__s<seed>.olyr`). The 13 v1 events also have one replay per model evaluated on them, from GPT 6.1 Sol, GPT 6 Astra, Gemini 4 Neon and Gemini 4 Carbon (42 files, `<agent_id>__s<seed>.olyr`): each model's featured seed, its best valid seed or seed `0` when no seed was valid. Model replays carry `agent.source = "agent_submission"` and race in their provider's livery; Reference runs carry `baseline` and wear the neutral livery.

The page opens an event with its featured line-up from `web/public/replays/index.json`: the Reference plus every model with a replay of that event, strongest in the centre lanes. Use the event picker, the line-up panel (add, remove or swap seeds), play/scrub, speed (1×, 0.5×, 0.25×, 0.1×), the camera menu (auto director by default), clip recording, or drop any `.olyr` file onto the page to add it as a new lane.

Every view is a URL:

```
#e=long_jump&r=replays/long_jump/gemini-4-neon_reasoning_high__s303.olyr,replays/long_jump/reference_oracle__s101.olyr&t=1.1&cam=orbit&paused=1
```

| Key | Meaning |
|---|---|
| `e` | event id |
| `r` | comma-separated replay paths (relative to `web/public`) or URLs |
| `t` | broadcast time in seconds; `0` is the start signal |
| `cam` | camera rig: `auto` (director), `wide`, `rail`, `low_start`, `overhead`, `follow`, `orbit`, `underwater`, `photo_finish`, `implement`, `replay`, `free` |
| `speed`, `paused`, `tier` (`ultra`/`high`/`medium`/`low`), `webgl=1`, `ui=0` | playback, quality and overlay |

## Record replays

```bash
# one policy file on chosen seeds (isolated subprocess, same runner as grading)
PYTHONPATH=src .venv/bin/python scripts/record_replays.py \
    --policy my_policy.py:SubmittedPolicy --agent-id my-agent --event long_jump --seeds 0,101,202,303,404

# a folder of submissions laid out as DIR/<event>/<agent_id>.py, every eval seed
PYTHONPATH=src .venv/bin/python scripts/record_replays.py \
    --submissions-dir /path/to/submissions --event all --out /path/to/replays_all

# copy each agent's best valid seed into the website and rebuild index.json
PYTHONPATH=src .venv/bin/python scripts/publish_replays.py \
    --from /path/to/replays_all --to web/public/replays
```

The shipped Reference set is rebuilt with:

```bash
# Reference policy, nominal seed 0, for every event (written to web/public/replays)
PYTHONPATH=src .venv/bin/python scripts/record_replays.py --baselines --kinds reference --event all --seeds 0

# Reference policy on all five eval seeds; the best seed of each event is featured
for e in $(cd src/olympics/events && ls -d [a-z]*/ | tr -d /); do
  PYTHONPATH=src .venv/bin/python scripts/record_replays.py \
      --policy olympics.events.$e.baselines.reference_policy:ReferencePolicy \
      --agent-id reference_oracle --display-name Reference --source baseline \
      --event $e --seeds 0,101,202,303,404 --out /path/to/replays_ref
done
PYTHONPATH=src .venv/bin/python scripts/publish_replays.py --from /path/to/replays_ref --to web/public/replays
```

Each header carries the agent, seed, result (valid, raw score, fouls, per-attempt medal tier and points), key moments (gun, takeoff, release, landing mark, clearance, finish, splits), the kinematic tree, the field-of-play geometry and the event cameras. Recording uses the runner's existing `recorder` hook, so the frozen benchmark code and manifests stay unchanged.

`PYTHONPATH=src .venv/bin/python scripts/build_web_assets.py` rebuilds the G1 web mesh (`web/public/assets/g1.glb`) from `assets/menagerie/unitree_g1/`, and `scripts/export_golden_fk.py --out web/test/fixtures` regenerates the MuJoCo forward-kinematics goldens the web tests check against.

## Data

| | Files | Size |
|---|---|---|
| Reference replays: seed 0 + best seed, 19 events | 38 | 3.5 MB |
| Model replays: featured seed per model, 13 v1 events | 42 | 3.6 MB |
| G1 robot mesh (`g1.glb`, 49 meshes, 172k triangles) | 1 | 1.4 MB |

Field events, golf, air pistol, ski jumping and freestyle skiing are 25–70 KB per replay; races, alpine skiing and curling are 17–400 KB.

## What the viewer renders

- G1 web mesh with MuJoCo-exact forward kinematics and a multi-lane field layout for every event.
- Night stadium with floodlights, crowd, atmosphere and post-processing; aquatics centre (water, underwater views), velodrome, and a night city venue for the triathlon (swim tanks, course, finish gantry).
- Dedicated scenes for the 13 athletics, aquatics, cycling and triathlon events; alpine skiing, ski jumping, freestyle skiing, curling, golf drive and air pistol play on the generic venue with director coverage, front-page cards and pictograms.
- Robot PBR and team liveries (logos, bibs, visors); starter (pistol, horn, flag), judges and audio.
- Broadcast graphics: title card, live standings, DNF/foul captions, bench record line, line-up panel, clip recording. In crowded fields only the top three marks and the robot on camera keep their name tag.
- Auto director: camera rigs, cuts, slow-motion replays of the key moment, overhead mark comparison after field events.
- Fast loading: pipeline prewarm, shared shader programs, single-pass additive effects, post passes compiled once.

## Gallery

Auto-director frames with Reference and Gemini 4 Neon lanes.

| | |
|---|---|
| ![](gallery/sprint_100m.jpg) | ![](gallery/hurdles_110m.jpg) |
| ![](gallery/race_walk.jpg) | ![](gallery/swimming.jpg) |
| ![](gallery/cycling.jpg) | ![](gallery/long_jump.jpg) |
| ![](gallery/high_jump.jpg) | ![](gallery/pole_vault.jpg) |
| ![](gallery/javelin_throw.jpg) | ![](gallery/shot_put.jpg) |
| ![](gallery/discus_throw.jpg) | ![](gallery/hammer_throw.jpg) |
| ![](gallery/triathlon.jpg) | |
