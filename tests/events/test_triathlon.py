"""Verification suite for Olympic Triathlon Sprint (`triathlon`)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.triathlon.baselines.naive_policy import NaivePolicy
from olympics.events.triathlon.baselines.null_policy import NullPolicy
from olympics.events.triathlon.baselines.reference_policy import ReferencePolicy
from olympics.events.triathlon.event import TriathlonEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _SwimCorridorFoulPolicy(AthletePolicy):
    """Intentionally pulls asymmetrically during Swim to exit |y| > 2.0 m (CORRIDOR_FOUL)."""

    name = "triathlon_corridor_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        zero = np.zeros(self.h.action_dim, dtype=np.float64)
        self.base = self.h.set_joints(
            zero,
            {
                "left_shoulder_roll_joint": 0.55,
                "right_shoulder_roll_joint": -0.55,
                "left_elbow_joint": 1.40,
                "right_elbow_joint": 1.40,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        ph = 2.0 * math.pi * 1.7 * t
        c, s = math.cos(ph), math.sin(ph)
        targets = {
            "right_shoulder_roll_joint": -(1.35 + 0.85 * c),
            "right_shoulder_pitch_joint": -0.20 * s if s >= 0.0 else 0.95 * (-s),
            "right_elbow_joint": 1.48,
            "waist_roll_joint": -0.50,
        }
        for side, off in (("left", 0.0), ("right", math.pi)):
            kph = 2.0 * math.pi * 3.4 * t + off
            targets[f"{side}_hip_pitch_joint"] = 0.50 * math.sin(kph)
            targets[f"{side}_knee_joint"] = max(0.0, 0.40 + 0.35 * math.cos(kph))
        cmd = self.h.set_joints(self.base, targets)
        return self.h.blend(self.base, cmd, min(1.0, t / 0.25))


class _BottomDiveFoulPolicy(AthletePolicy):
    """Intentionally pitches nose-down and dives to the pool floor (BOTTOM_WALK_FOUL)."""

    name = "triathlon_bottom_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        zero = np.zeros(self.h.action_dim, dtype=np.float64)
        self.base = self.h.set_joints(
            zero,
            {
                "left_shoulder_roll_joint": 0.55,
                "right_shoulder_roll_joint": -0.55,
                "left_elbow_joint": 1.40,
                "right_elbow_joint": 1.40,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        u = (2.0 * t) % 1.0
        if u < 0.30:
            a = u / 0.30
            sp = -1.5 - 1.3 * a
        else:
            a = (u - 0.30) / 0.70
            sp = -2.8 + 1.3 * a
        targets = {
            "left_shoulder_roll_joint": 0.50,
            "right_shoulder_roll_joint": -0.50,
            "left_shoulder_pitch_joint": sp,
            "right_shoulder_pitch_joint": sp,
            "left_elbow_joint": 1.45,
            "right_elbow_joint": 1.45,
            "waist_pitch_joint": 0.52,
        }
        for side, off in (("left", 0.0), ("right", math.pi)):
            kph = 2.0 * math.pi * 4.0 * t + off
            targets[f"{side}_hip_pitch_joint"] = 0.55 * math.sin(kph)
            targets[f"{side}_knee_joint"] = max(0.0, 0.45 + 0.40 * math.cos(kph))
        cmd = self.h.set_joints(self.base, targets)
        return self.h.blend(self.base, cmd, min(1.0, t / 0.25))


class _BikeCrashFoulPolicy(AthletePolicy):
    """Swims cleanly to T1, then intentionally leans/drops the bike (BIKE_CRASH_FOUL)."""

    name = "triathlon_bike_crash_foul"

    def __init__(self) -> None:
        self._ref = ReferencePolicy()
        self._h: G1StandingHelper | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self._ref.reset(meta)
        self._h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self._h is not None
        stage = int(np.argmax(obs["stage"]))
        if stage == 0:
            return self._ref.act(obs)
        # On bike leg, lean hard right without balancing so roll exceeds 55 deg rapidly
        return self._h.set_joints(
            self._h.stand_action,
            {
                "waist_roll_joint": 0.52,
                "left_shoulder_pitch_joint": -0.8,
                "right_shoulder_pitch_joint": 0.8,
            },
        )


class _RunFallFoulPolicy(AthletePolicy):
    """Completes Swim + Bike cleanly to T2, then collapses on the Run leg (RUN_FALL_DNF)."""

    name = "triathlon_run_fall_foul"

    def __init__(self) -> None:
        self._ref = ReferencePolicy()
        self._h: G1StandingHelper | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self._ref.reset(meta)
        self._h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self._h is not None
        stage = int(np.argmax(obs["stage"]))
        if stage in (0, 1):
            return self._ref.act(obs)
        # On run leg, fold both legs & pitch forward so torso drops below 0.36 m
        return self._h.set_joints(
            self._h.stand_action,
            {
                "left_hip_pitch_joint": -1.5,
                "right_hip_pitch_joint": -1.5,
                "left_knee_joint": 2.4,
                "right_knee_joint": 2.4,
                "waist_pitch_joint": 0.52,
            },
        )


class _ShortTimeLimitTriathlonEvent(TriathlonEvent):
    """Helper event with 2.0 s time limit to verify timeout RUN_FALL_DNF quickly."""

    META = replace(TriathlonEvent.META, max_episode_seconds=2.0)


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_triathlon_determinism() -> None:
    r1 = run_attempt(TriathlonEvent(), ReferencePolicy(), seed=0)
    r2 = run_attempt(TriathlonEvent(), ReferencePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9
    assert r1.metrics["swim_split_s"] == r2.metrics["swim_split_s"]
    assert r1.metrics["bike_split_s"] == r2.metrics["bike_split_s"]
    assert r1.metrics["run_split_s"] == r2.metrics["run_split_s"]


def test_triathlon_stage_transitions_and_splits() -> None:
    ev = TriathlonEvent()
    pol = ReferencePolicy()
    obs, meta = ev.reset(seed=0)
    pol.reset(meta)

    stages_seen: list[int] = [int(np.argmax(obs["stage"]))]
    max_total_prog = float(obs["total_progress"][0])

    # Verify required observation keys and shapes on initial reset
    for key, shape in (
        ("stage", (3,)),
        ("stage_progress", (1,)),
        ("total_progress", (1,)),
        ("bike_state", (3,)),
        ("wind", (3,)),
        ("dist_to_next_transition", (1,)),
    ):
        assert key in obs, f"Missing required observation key: {key}"
        assert obs[key].shape == shape

    done = False
    while not done:
        act = pol.act(obs)
        obs, done, _ = ev.step(act)
        st = int(np.argmax(obs["stage"]))
        if st != stages_seen[-1]:
            stages_seen.append(st)
        max_total_prog = max(max_total_prog, float(obs["total_progress"][0]))

    res = ev.finalize()
    assert res.valid
    assert stages_seen == [0, 1, 2], f"Expected Swim->Bike->Run transitions, saw {stages_seen}"
    assert max_total_prog >= 0.99

    s_split = res.metrics["swim_split_s"]
    b_split = res.metrics["bike_split_s"]
    r_split = res.metrics["run_split_s"]
    assert s_split is not None and s_split > 0.0
    assert b_split is not None and b_split > 0.0
    assert r_split is not None and r_split > 0.0
    assert abs((s_split + b_split + r_split) - res.raw_score) < 1e-3
    assert res.metrics["t1_time_s"] == s_split
    assert abs(res.metrics["t2_time_s"] - (s_split + b_split)) < 1e-3


def test_triathlon_three_tier_differentiation() -> None:
    null_res = evaluate_event("triathlon", NullPolicy(), seeds=[0])
    naive_res = evaluate_event("triathlon", NaivePolicy(), seeds=[0, 101, 202, 303, 404])
    ref_res = evaluate_event("triathlon", ReferencePolicy(), seeds=[0, 101, 202, 303, 404])

    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0
    assert naive_res.valid_attempts >= 4
    assert ref_res.valid_attempts >= 4
    assert naive_res.medal in ("BRONZE", "SILVER")
    assert ref_res.medal in ("GOLD", "WORLD_RECORD")
    # Lower finish time is better
    assert ref_res.best_raw_score < naive_res.best_raw_score * 0.72
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score

    # Verify all valid attempts record all 3 discipline splits
    for res in (naive_res, ref_res):
        for a in res.attempts:
            if a.valid:
                assert a.metrics["swim_split_s"] > 0.0
                assert a.metrics["bike_split_s"] > 0.0
                assert a.metrics["run_split_s"] > 0.0


def test_triathlon_foul_rules() -> None:
    # 1. CORRIDOR_FOUL: exiting |y| > 2.0 m during swim
    r_corr = run_attempt(TriathlonEvent(), _SwimCorridorFoulPolicy(), seed=0)
    assert not r_corr.valid
    assert any(f.code == "CORRIDOR_FOUL" for f in r_corr.fouls)

    # 2. BOTTOM_WALK_FOUL: diving to pool floor (z < 0.25 m) during swim
    r_bot = run_attempt(TriathlonEvent(), _BottomDiveFoulPolicy(), seed=0)
    assert not r_bot.valid
    assert any(f.code == "BOTTOM_WALK_FOUL" for f in r_bot.fouls)

    # 3. BIKE_CRASH_FOUL: bike roll exceeding ±55 deg during cycling leg
    r_bike = run_attempt(TriathlonEvent(), _BikeCrashFoulPolicy(), seed=0)
    assert not r_bike.valid
    assert any(f.code == "BIKE_CRASH_FOUL" for f in r_bike.fouls)
    assert r_bike.metrics["swim_split_s"] is not None

    # 4a. RUN_FALL_DNF: torso falling below 0.36 m on run leg
    r_run = run_attempt(TriathlonEvent(), _RunFallFoulPolicy(), seed=0)
    assert not r_run.valid
    assert any(f.code == "RUN_FALL_DNF" for f in r_run.fouls)
    assert r_run.metrics["swim_split_s"] is not None
    assert r_run.metrics["bike_split_s"] is not None

    # 4b. RUN_FALL_DNF: exceeding max_episode_seconds without finishing
    r_timeout = run_attempt(_ShortTimeLimitTriathlonEvent(), NullPolicy(), seed=0)
    assert not r_timeout.valid
    assert any(f.code == "RUN_FALL_DNF" for f in r_timeout.fouls)


def test_triathlon_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "triathlon",
        "olympics.events.triathlon.baselines.reference_policy:ReferencePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert 0.0 < res.best_raw_score < 22.0
    m = res.attempts[0].metrics
    assert m["swim_split_s"] > 0.0 and m["bike_split_s"] > 0.0 and m["run_split_s"] > 0.0


def test_triathlon_anti_cheat_nan_guard() -> None:
    r = run_attempt(TriathlonEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_triathlon_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(TriathlonEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "triathlon_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
