"""TrajectoryRecorder: duck-typed `start/capture` hook for both runner entry points."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from olympics.core.registry import make_event
from olympics.core.runner import run_attempt_isolated
from olympics.core.scoring import compute_medal, compute_normalized_score
from olympics.replay.format import read_olyr, write_olyr
from olympics.replay.recorder import TrajectoryRecorder

from .conftest import baseline_policy, record_baseline

AGENT = {
    "id": "reference",
    "display_name": "Reference",
    "provider": "baseline",
    "policy_name": "long_jump_reference",
    "source": "baseline",
    "preview": True,
}


def test_frames_equal_steps_plus_one() -> None:
    rec = record_baseline("long_jump", "reference", 0)
    assert rec.frames.dtype == np.float32
    assert rec.frames.shape == (rec.result.sim_steps + 1, rec.event.model.nq)

    fresh = make_event("long_jump")
    fresh.reset(seed=0)
    assert np.array_equal(rec.frames[0], fresh.data.qpos.astype(np.float32))
    assert np.array_equal(rec.frames[-1], rec.event.data.qpos.astype(np.float32))


def test_finish_builds_complete_header(tmp_path: Path) -> None:
    rec = record_baseline("long_jump", "reference", 0)
    header, frames = rec.recorder.finish(rec.event, rec.result, AGENT)
    json.dumps(header, allow_nan=False)

    assert header["format"] == "olyr" and header["version"] == 1
    assert header["event"] == {
        "id": "long_jump",
        "name": "Long Jump",
        "category": "jumping",
        "unit": "m",
        "higher_is_better": True,
    }
    assert header["seed"] == 0
    assert header["agent"] == AGENT
    meta = rec.event.META
    res = header["result"]
    assert res["valid"] is True
    assert res["raw_score"] == rec.result.raw_score
    assert res["medal"] == compute_medal(rec.result.raw_score, meta, True)
    assert res["normalized_score"] == round(
        compute_normalized_score(rec.result.raw_score, meta, True), 2
    )
    assert res["fouls"] == []
    assert res["metrics"]["takeoff_time_s"] == rec.result.metrics["takeoff_time_s"]
    assert header["timing"]["dt"] == 0.02
    assert header["timing"]["n_frames"] == frames.shape[0] == rec.result.sim_steps + 1
    assert header["timing"]["t0"] == 0.0
    assert abs(header["timing"]["t_last"] - rec.result.duration_s) < 1e-9
    assert header["model"]["nq"] == frames.shape[1]
    assert header["static_geoms"] and header["cameras"]
    assert set(header) >= {"sync", "marks", "physics"}

    path = tmp_path / "lj.olyr"
    write_olyr(path, header, frames)
    back_header, back_frames = read_olyr(path)
    assert back_header == json.loads(json.dumps(header))
    assert np.array_equal(back_frames, frames)


def test_agent_defaults_are_filled() -> None:
    rec = record_baseline("long_jump", "reference", 0)
    header, _ = rec.recorder.finish(rec.event, rec.result, {"id": "x"})
    agent = header["agent"]
    assert agent["id"] == "x"
    assert agent["display_name"] == "x"
    assert agent["source"] == "baseline"
    assert agent["preview"] is True
    assert set(agent) == {"id", "display_name", "provider", "policy_name", "source", "preview"}


def test_works_with_isolated_runner() -> None:
    event = make_event("shot_put")
    rec = TrajectoryRecorder()
    spec = "olympics.events.shot_put.baselines.naive_policy:NaivePolicy"
    _, result = run_attempt_isolated(event, spec, seed=0, recorder=rec)
    assert rec.frames.shape == (result.sim_steps + 1, event.model.nq)

    # Same physics as the in-process runner: frames are bit-identical.
    inproc = record_baseline("shot_put", "naive", 0)
    assert np.array_equal(rec.frames, inproc.frames)


def test_frames_replay_through_kinematics() -> None:
    """Recorded qpos reproduces the simulated body poses (float32 precision)."""
    rec = record_baseline("javelin_throw", "reference", 0)
    model = rec.event.model
    data = mujoco.MjData(model)
    data.qpos[:] = rec.frames[-1].astype(np.float64)
    mujoco.mj_kinematics(model, data)
    assert np.allclose(data.xpos, rec.event.data.xpos, atol=1e-4)


def test_recorder_restarts_cleanly() -> None:
    event = make_event("shot_put")
    rec = TrajectoryRecorder()
    from olympics.core.runner import run_attempt

    run_attempt(event, baseline_policy("shot_put", "naive"), seed=0, recorder=rec)
    first = rec.frames.copy()
    run_attempt(event, baseline_policy("shot_put", "naive"), seed=0, recorder=rec)
    assert np.array_equal(rec.frames, first)
