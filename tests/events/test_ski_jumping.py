"""Verification suite for Winter Olympic Ski Jumping (`ski_jumping`)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.ski_jumping.baselines.naive_policy import NaivePolicy
from olympics.events.ski_jumping.baselines.null_policy import NullPolicy
from olympics.events.ski_jumping.baselines.reference_policy import ReferencePolicy, _quat_to_euler
from olympics.events.ski_jumping.event import SkiJumpingEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _InrunCrashPolicy(AthletePolicy):
    """Intentionally collapses onto the in-run ramp before reaching takeoff (x = 0.0)."""

    name = "inrun_crash_foul"

    def __init__(self) -> None:
        self.h: G1StandingHelper | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.h is not None
        return self.h.set_joints(
            self.h.stand_action,
            {
                "left_hip_pitch_joint": -2.20,
                "right_hip_pitch_joint": -2.20,
                "left_knee_joint": 2.60,
                "right_knee_joint": 2.60,
                "left_ankle_pitch_joint": 0.45,
                "right_ankle_pitch_joint": 0.45,
                "waist_pitch_joint": 0.50,
                "left_shoulder_pitch_joint": -1.50,
                "right_shoulder_pitch_joint": -1.50,
            },
        )


class _OutOfBoundsPolicy(ReferencePolicy):
    """Carves left on in-run, side-kicks off lip, and banks left in flight to exceed |y| > 2.5 m."""

    name = "out_of_bounds_foul"

    def __init__(self) -> None:
        super().__init__()
        self._naive = NaivePolicy()

    def reset(self, meta: dict[str, Any]) -> None:
        super().reset(meta)
        self._naive.reset(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        phase = float(obs["phase"][0])
        t = float(obs["time"][0])
        table_dist = float(obs["table_dist"][0])
        if phase < 0.5:
            if table_dist > 0.95:
                act = self._naive.act(obs)
                a = min(1.0, t / 0.5)
                return self.helper.set_joints(
                    act,
                    {"left_hip_yaw_joint": 0.20 * a, "right_hip_yaw_joint": 0.20 * a},
                )
            act = super().act(obs)
            return self.helper.set_joints(
                act,
                {
                    "left_hip_yaw_joint": 0.20,
                    "right_hip_yaw_joint": 0.20,
                    "left_hip_roll_joint": -0.35,
                    "right_hip_roll_joint": -0.35,
                },
            )
        act = super().act(obs)
        if phase < 1.5:
            roll, _, _ = _quat_to_euler(obs["root_quat"])
            wx = float(obs["root_angvel"][0])
            r_tgt = -math.radians(52.0)
            ail = float(np.clip(1.60 * (roll - r_tgt) + 0.40 * wx, -0.32, 0.32))
            la = float(act[self.helper.idx("left_ankle_pitch_joint")])
            ra = float(act[self.helper.idx("right_ankle_pitch_joint")])
            mid = 0.5 * (la + ra)
            return self.helper.set_joints(
                act,
                {
                    "left_ankle_pitch_joint": float(np.clip(mid + ail, -0.84, 0.42)),
                    "right_ankle_pitch_joint": float(np.clip(mid - ail, -0.84, 0.42)),
                },
            )
        return act


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def __init__(self) -> None:
        self.dim = 43

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_ski_jumping_determinism() -> None:
    r1 = run_attempt(SkiJumpingEvent(), NaivePolicy(), seed=0)
    r2 = run_attempt(SkiJumpingEvent(), NaivePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9


def test_ski_jumping_three_tier_differentiation() -> None:
    seeds = [0, 101, 202, 303, 404]
    null_res = evaluate_event("ski_jumping", NullPolicy(), seeds=seeds)
    naive_res = evaluate_event("ski_jumping", NaivePolicy(), seeds=seeds)
    ref_res = evaluate_event("ski_jumping", ReferencePolicy(), seeds=seeds)

    # NullPolicy must score 0.0 pts on ALL 5 seeds
    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0
    assert all((not a.valid) and a.raw_score == 0.0 for a in null_res.attempts)

    # NaivePolicy: >= 4/5 valid, BRONZE (400-600 pts)
    assert naive_res.valid_attempts >= 4
    assert naive_res.medal == "BRONZE"
    assert 400.0 <= naive_res.normalized_score <= 600.0

    # ReferencePolicy: >= 4/5 valid, GOLD (850-960 pts), cleanly outperforms Naive via V-style lift
    assert ref_res.valid_attempts >= 4
    assert ref_res.medal == "GOLD"
    assert 850.0 <= ref_res.normalized_score <= 960.0
    assert ref_res.best_raw_score >= naive_res.best_raw_score * 1.8
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score

    # Verify V-style aerodynamics actually produced significant lift on Reference vs Naive
    ref_nom = next(a for a in ref_res.attempts if a.seed == 0)
    naive_nom = next(a for a in naive_res.attempts if a.seed == 0)
    assert ref_nom.metrics["avg_flight_lift_n"] > naive_nom.metrics["avg_flight_lift_n"] + 50.0
    assert ref_nom.metrics["max_v_angle_deg"] > 20.0


def test_ski_jumping_foul_rules() -> None:
    # 1. LANDING_CRASH_FOUL from NullPolicy (passive standing tumbles on landing)
    r_null = run_attempt(SkiJumpingEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert r_null.raw_score == 0.0
    assert any(f.code == "LANDING_CRASH_FOUL" for f in r_null.fouls)

    # 2 & 3. INRUN_CRASH_FOUL and NO_FLIGHT_FOUL from collapsing on the in-run ramp
    r_inrun = run_attempt(SkiJumpingEvent(), _InrunCrashPolicy(), seed=0)
    assert not r_inrun.valid
    assert r_inrun.raw_score == 0.0
    assert any(f.code == "INRUN_CRASH_FOUL" for f in r_inrun.fouls)
    assert any(f.code == "NO_FLIGHT_FOUL" for f in r_inrun.fouls)

    # 4. OUT_OF_BOUNDS_FOUL from carving/drifting past |y| > 2.5 m
    r_oob = run_attempt(SkiJumpingEvent(), _OutOfBoundsPolicy(), seed=0)
    assert not r_oob.valid
    assert r_oob.raw_score == 0.0
    assert any(f.code == "OUT_OF_BOUNDS_FOUL" for f in r_oob.fouls)


def test_ski_jumping_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "ski_jumping",
        "olympics.events.ski_jumping.baselines.naive_policy:NaivePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score >= 8.5


def test_ski_jumping_anti_cheat_nan_guard() -> None:
    r = run_attempt(SkiJumpingEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_ski_jumping_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(SkiJumpingEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "ski_jumping_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
