"""Export golden forward-kinematics fixtures for the web FK tests.

For each event: run a baseline (reference, seed 0 by default) with a `TrajectoryRecorder`, take
frames ``[0, n//4, n//2, 3n//4, n-1]`` and store MuJoCo's own ``xpos``/``xquat`` for every body,
computed by ``mj_kinematics`` from exactly the float32 qpos that the `.olyr` file carries. The
header ``model`` block is embedded so the fixture is self-contained.

Fixture: ``{"event", "policy", "seed", "dt", "n_frames", "nq", "nbody", "model",
"frames": [{"k", "t", "qpos", "xpos": [[x,y,z]]*nbody, "xquat": [[w,x,y,z]]*nbody}]}``.

    python scripts/export_golden_fk.py --out web/test/fixtures
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import mujoco
import numpy as np

from olympics.core.registry import discover_events, make_event
from olympics.core.runner import run_attempt
from olympics.replay.recorder import TrajectoryRecorder
from olympics.replay.scene_export import export_model

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "web" / "test" / "fixtures"


def golden_frame_indices(n: int) -> list[int]:
    return [0, n // 4, n // 2, 3 * n // 4, n - 1]


def export_event(event_id: str, out_dir: Path, kind: str = "reference", seed: int = 0) -> Path:
    mod = importlib.import_module(f"olympics.events.{event_id}.baselines.{kind}_policy")
    policy = getattr(mod, f"{kind.capitalize()}Policy")()
    event = make_event(event_id)
    rec = TrajectoryRecorder()
    run_attempt(event, policy, seed=seed, recorder=rec)
    assert event.model is not None
    model = event.model
    frames = rec.frames
    times = rec.times
    data = mujoco.MjData(model)

    out_frames = []
    for k in golden_frame_indices(frames.shape[0]):
        qpos = frames[k].astype(np.float64)
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        out_frames.append(
            {
                "k": k,
                "t": float(times[k]),
                "qpos": qpos.tolist(),
                "xpos": data.xpos.tolist(),
                "xquat": data.xquat.tolist(),
            }
        )

    fixture = {
        "event": event_id,
        "policy": kind,
        "seed": seed,
        "dt": float(event.META.control_dt),
        "n_frames": int(frames.shape[0]),
        "nq": int(model.nq),
        "nbody": int(model.nbody),
        "model": export_model(model),
        "frames": out_frames,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{event_id}_golden.json"
    path.write_text(json.dumps(fixture, separators=(",", ":")) + "\n", encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--event", default="all", help="event id, comma list, or 'all'")
    ap.add_argument("--kind", default="reference", choices=("null", "naive", "reference"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    events = list(discover_events()) if args.event == "all" else args.event.split(",")
    for event_id in events:
        path = export_event(event_id, args.out, args.kind, args.seed)
        print(f"{path} ({path.stat().st_size / 1024:.1f} KiB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
