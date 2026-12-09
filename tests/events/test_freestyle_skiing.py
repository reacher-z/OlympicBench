"""Standard 6-check verification suite for Freestyle Skiing Big Air."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.freestyle_skiing.baselines.naive_policy import (
    NaivePolicy,
    _mat_to_rpy,
    _quat_to_mat,
)
from olympics.events.freestyle_skiing.baselines.null_policy import NullPolicy
from olympics.events.freestyle_skiing.baselines.reference_policy import ReferencePolicy
from olympics.events.freestyle_skiing.event import FreestyleSkiingEvent
from olympics.sdk import AthletePolicy


class _MidAirCollapsePolicy(NaivePolicy):
    """Launches cleanly off the kicker lip, then pitches forward uncontrollably to trigger LANDING_CRASH_FOUL."""

    name = "midair_collapse"

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        airborne = float(obs["airborne"][0]) > 0.5
        landed = float(obs["landed"][0]) > 0.5
        if not airborne and not landed:
            return super().act(obs)
        # Pitch knees straight & fling torso/arms hard forward so upper body impacts snow
        act = self.h.stand_action.copy()
        return self.h.set_joints(
            act,
            {
                "left_hip_pitch_joint": -1.60,
                "right_hip_pitch_joint": -1.60,
                "left_knee_joint": 0.10,
                "right_knee_joint": 0.10,
                "left_ankle_pitch_joint": -0.75,
                "right_ankle_pitch_joint": -0.75,
                "waist_pitch_joint": 0.52,
                "left_shoulder_pitch_joint": -1.50,
                "right_shoulder_pitch_joint": -1.50,
            },
        )


class _HardCarveOOBPolicy(NaivePolicy):
    """Steers skis diagonally across the in-run while maintaining slope-normal balance to trigger OUT_OF_BOUNDS_FOUL."""

    name = "hard_carve_oob"

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        airborne = float(obs["airborne"][0]) > 0.5
        landed = float(obs["landed"][0]) > 0.5
        if airborne or landed:
            return super().act(obs)
        R_p = _quat_to_mat(obs["root_quat"])
        _roll, _pitch, yaw = _mat_to_rpy(R_p)
        wx, wy, _wz = (float(v) for v in obs["root_angvel"])
        sa = float(obs["surface_slope_ahead"][0])
        a = min(1.0, t / 0.25)
        n_b = R_p.T @ np.array([-math.sin(sa), 0.0, math.cos(sa)], dtype=np.float64)
        pe = math.atan2(float(n_b[0]), float(n_b[2]))
        re = math.atan2(float(n_b[1]), float(n_b[2]))
        u_p = -0.75 * pe + 0.12 * wy
        u_r = 0.22 * re + 0.03 * wx
        hy = float(np.clip(0.50 * (0.65 - yaw), -0.25, 0.25)) if t > 0.20 else 0.0
        act = self.h.stand_action.copy()
        return self.h.set_joints(
            act,
            {
                "left_hand_thumb_1_joint": 0.0,
                "right_hand_thumb_1_joint": 0.0,
                "left_hip_pitch_joint": a * (-0.35 + 0.45 * u_p),
                "right_hip_pitch_joint": a * (-0.35 + 0.45 * u_p),
                "left_knee_joint": a * 0.60,
                "right_knee_joint": a * 0.60,
                "left_ankle_pitch_joint": a * (-0.25 + 0.85 * u_p),
                "right_ankle_pitch_joint": a * (-0.25 + 0.85 * u_p),
                "left_hip_roll_joint": a * u_r,
                "right_hip_roll_joint": a * u_r,
                "left_ankle_roll_joint": -a * u_r,
                "right_ankle_roll_joint": -a * u_r,
                "left_hip_yaw_joint": hy,
                "right_hip_yaw_joint": hy,
                "waist_pitch_joint": a * (0.06 - 0.35 * u_p),
                "waist_yaw_joint": -0.4 * hy,
            },
        )


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_freestyle_skiing_determinism() -> None:
    r1 = run_attempt(FreestyleSkiingEvent(), NaivePolicy(), seed=0)
    r2 = run_attempt(FreestyleSkiingEvent(), NaivePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9
    assert r1.metrics["taken_off"] is True
    assert r1.metrics["landed"] is True


def test_freestyle_skiing_three_tier_differentiation() -> None:
    seeds = [0, 101, 202, 303, 404]
    null_res = evaluate_event("freestyle_skiing", NullPolicy(), seeds=seeds)
    naive_res = evaluate_event("freestyle_skiing", NaivePolicy(), seeds=seeds)
    ref_res = evaluate_event("freestyle_skiing", ReferencePolicy(), seeds=seeds)

    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0
    assert null_res.medal == "NONE"

    assert naive_res.valid_attempts >= 4
    assert naive_res.medal == "BRONZE"
    assert 400.0 <= naive_res.normalized_score <= 600.0
    assert all(a.integrity_ok for a in naive_res.attempts)

    assert ref_res.valid_attempts >= 4
    assert ref_res.medal == "GOLD"
    assert 850.0 <= ref_res.normalized_score <= 960.0
    assert all(a.integrity_ok and len(a.integrity_errors) == 0 for a in ref_res.attempts)

    assert ref_res.best_raw_score >= naive_res.best_raw_score * 1.5
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_freestyle_skiing_foul_rules() -> None:
    # 1. NO_TAKEOFF_FOUL from NullPolicy crashing before kicker lip
    r_null = run_attempt(FreestyleSkiingEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert r_null.raw_score == 0.0
    assert r_null.metrics["taken_off"] is False
    assert any(f.code == "NO_TAKEOFF_FOUL" for f in r_null.fouls)

    # 2. LANDING_CRASH_FOUL when skier launches cleanly past lip then crashes on landing
    r_crash = run_attempt(FreestyleSkiingEvent(), _MidAirCollapsePolicy(), seed=0)
    assert not r_crash.valid
    assert r_crash.raw_score == 0.0
    assert r_crash.metrics["taken_off"] is True
    assert any(f.code == "LANDING_CRASH_FOUL" for f in r_crash.fouls)

    # 3. OUT_OF_BOUNDS_FOUL when skier carves beyond |y| > 2.5 m
    r_oob = run_attempt(FreestyleSkiingEvent(), _HardCarveOOBPolicy(), seed=0)
    assert not r_oob.valid
    assert r_oob.raw_score == 0.0
    assert r_oob.metrics["max_abs_y_m"] > 2.5
    assert any(f.code == "OUT_OF_BOUNDS_FOUL" for f in r_oob.fouls)


def test_freestyle_skiing_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "freestyle_skiing",
        "olympics.events.freestyle_skiing.baselines.naive_policy:NaivePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score >= 42.0


def test_freestyle_skiing_anti_cheat_nan_guard() -> None:
    r = run_attempt(FreestyleSkiingEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_freestyle_skiing_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(FreestyleSkiingEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "freestyle_skiing_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
