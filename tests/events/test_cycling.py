"""Standard verification suite for Track Cycling Time Trial (`cycling`)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.cycling.baselines.naive_policy import NaivePolicy
from olympics.events.cycling.baselines.null_policy import NullPolicy
from olympics.events.cycling.baselines.reference_policy import ReferencePolicy
from olympics.events.cycling.event import CyclingEvent
from olympics.events.cycling.kinematics import arm_ik_for_grip, leg_ik_for_pedal
from olympics.sdk import AthletePolicy, G1StandingHelper


class _TrackBoundsFoulPolicy(AthletePolicy):
    """Intentionally steers out of the left lane boundary to verify TRACK_BOUNDS_FOUL."""

    name = "cycling_bounds_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        act = self.h.stand_action.copy()
        bike_vel = obs["bike_linvel"]
        roll, _pitch, yaw = obs["bike_rpy"]
        roll_rate = float(obs["bike_roll_rate"][0])
        crank_q = float(obs["crank_angle"][0])
        steer_q = float(obs["steer_angle"][0])
        speed = math.hypot(float(bike_vel[0]), float(bike_vel[1]))

        lh, lk, la = leg_ik_for_pedal(crank_q + 0.55, is_left=True)
        rh, rk, ra = leg_ik_for_pedal(crank_q + 0.55, is_left=False)

        # Command sustained left heading (+0.40 rad) until exiting |y| > 1.55 m
        yaw_des = 0.40
        phi_des = float(np.clip(-0.45 * (yaw_des - float(yaw)), -0.18, 0.18))
        v_eff = max(speed, 1.5)
        delta_des = float(
            np.clip(-min(2.6, 5.2 / v_eff) * (float(roll) - phi_des) - min(0.6, 1.2 / v_eff) * roll_rate, -0.45, 0.45)
        )
        steer_cmd = float(np.clip(delta_des + 0.55 * (delta_des - steer_q), -0.58, 0.58))
        lsh, lsr, lel = arm_ik_for_grip(steer_cmd, 0.05, is_left=True)
        rsh, rsr, rel = arm_ik_for_grip(steer_cmd, 0.05, is_left=False)

        return self.h.set_joints(
            act,
            {
                "left_hip_pitch_joint": lh,
                "left_knee_joint": lk,
                "left_ankle_pitch_joint": la,
                "right_hip_pitch_joint": rh,
                "right_knee_joint": rk,
                "right_ankle_pitch_joint": ra,
                "waist_pitch_joint": 0.05,
                "left_shoulder_pitch_joint": lsh,
                "left_shoulder_roll_joint": lsr,
                "left_elbow_joint": lel,
                "right_shoulder_pitch_joint": rsh,
                "right_shoulder_roll_joint": rsr,
                "right_elbow_joint": rel,
            },
        )


class _ShortTimeLimitCyclingEvent(CyclingEvent):
    """Test helper with a 4.0 s time limit so a valid upright rider triggers DNF."""

    META = replace(CyclingEvent.META, max_episode_seconds=4.0)


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_cycling_determinism() -> None:
    r1 = run_attempt(CyclingEvent(), NaivePolicy(), seed=0)
    r2 = run_attempt(CyclingEvent(), NaivePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9


def test_cycling_three_tier_differentiation() -> None:
    null_res = evaluate_event("cycling", NullPolicy(), seeds=[0, 101])
    naive_res = evaluate_event("cycling", NaivePolicy(), seeds=[0, 101, 202, 303, 404])
    ref_res = evaluate_event("cycling", ReferencePolicy(), seeds=[0, 101, 202, 303, 404])

    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0
    assert naive_res.valid_attempts >= 4
    assert ref_res.valid_attempts >= 4
    # Lower time is better
    assert ref_res.best_raw_score < naive_res.best_raw_score * 0.75
    assert naive_res.medal in ("BRONZE", "SILVER")
    assert ref_res.medal in ("GOLD", "WORLD_RECORD")
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_cycling_foul_rules() -> None:
    # 1. CRASH_FOUL from NullPolicy (falls over without pedaling/balancing)
    r_crash = run_attempt(CyclingEvent(), NullPolicy(), seed=0)
    assert not r_crash.valid
    assert any(f.code == "CRASH_FOUL" for f in r_crash.fouls)

    # 2. TRACK_BOUNDS_FOUL from intentionally steering outside |y| > 1.55 m
    r_bounds = run_attempt(CyclingEvent(), _TrackBoundsFoulPolicy(), seed=0)
    assert not r_bounds.valid
    assert any(f.code == "TRACK_BOUNDS_FOUL" for f in r_bounds.fouls)

    # 3. DNF from failing to cross x=60 m before max_episode_seconds while staying upright
    r_dnf = run_attempt(_ShortTimeLimitCyclingEvent(), NaivePolicy(), seed=0)
    assert not r_dnf.valid
    assert any(f.code == "DNF" for f in r_dnf.fouls)


def test_cycling_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "cycling",
        "olympics.events.cycling.baselines.naive_policy:NaivePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert 0.0 < res.best_raw_score < 20.0


def test_cycling_anti_cheat_nan_guard() -> None:
    r = run_attempt(CyclingEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_cycling_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(CyclingEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "cycling_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
