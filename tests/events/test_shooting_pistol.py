"""Standard 6-check verification suite for 10m Air Pistol Shooting (`shooting_pistol`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.shooting_pistol.baselines.naive_policy import NaivePolicy
from olympics.events.shooting_pistol.baselines.null_policy import NullPolicy
from olympics.events.shooting_pistol.baselines.reference_policy import ReferencePolicy
from olympics.events.shooting_pistol.event import ShootingPistolEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _LineFoulPolicy(AthletePolicy):
    """Intentionally lunges a foot across the x=0.35 m firing line to verify LINE_FOUL."""

    name = "line_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.trig = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        act = self.h.stand_action.copy()
        if t < 0.30:
            act = self.h.set_joints(
                act,
                {
                    "right_hip_pitch_joint": -1.15,
                    "right_knee_joint": 0.45,
                    "left_ankle_pitch_joint": -0.35,
                },
            )
        else:
            act = self.h.set_joints(
                act,
                {
                    "right_hip_pitch_joint": -1.35,
                    "right_knee_joint": 0.15,
                    "left_hip_pitch_joint": 0.40,
                    "left_ankle_pitch_joint": -0.45,
                },
            )
        act[self.trig] = 0.0
        return act


class _FallFoulPolicy(AthletePolicy):
    """Intentionally collapses stance to drop torso below 0.38 m and verify FALL_FOUL."""

    name = "fall_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.trig = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        act = self.h.set_joints(
            self.h.stand_action,
            {
                "left_hip_pitch_joint": -1.60,
                "right_hip_pitch_joint": -1.60,
                "left_knee_joint": 2.40,
                "right_knee_joint": 2.40,
                "waist_pitch_joint": 0.50,
            },
        )
        act[self.trig] = 0.0
        return act


class _TwoHandFoulPolicy(AthletePolicy):
    """Intentionally brings left palm up to support the pistol/right wrist (TWO_HAND_FOUL)."""

    name = "two_hand_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.trig = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        target = self.h.set_joints(
            self.h.stand_action,
            {
                "waist_pitch_joint": -0.04,
                "left_ankle_pitch_joint": 0.02,
                "right_ankle_pitch_joint": 0.02,
                "right_shoulder_pitch_joint": -1.25,
                "right_shoulder_roll_joint": 0.25,
                "right_elbow_joint": 1.20,
                "left_shoulder_pitch_joint": -1.25,
                "left_shoulder_roll_joint": -0.35,
                "left_shoulder_yaw_joint": -0.35,
                "left_elbow_joint": 1.20,
            },
        )
        act = self.h.blend(self.h.stand_action, target, min(1.0, t / 0.5))
        act[self.trig] = 1.0 if t > 1.2 else 0.0
        return act


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_shooting_pistol_determinism() -> None:
    r1 = run_attempt(ShootingPistolEvent(), ReferencePolicy(), seed=0)
    r2 = run_attempt(ShootingPistolEvent(), ReferencePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert r1.integrity_ok and r2.integrity_ok
    assert abs(r1.raw_score - r2.raw_score) < 1e-9
    assert r1.metrics["shot_scores"] == r2.metrics["shot_scores"]


def test_shooting_pistol_three_tier_differentiation() -> None:
    seeds = [0, 101, 202, 303, 404]
    null_res = evaluate_event("shooting_pistol", NullPolicy(), seeds=seeds)
    naive_res = evaluate_event("shooting_pistol", NaivePolicy(), seeds=seeds)
    ref_res = evaluate_event("shooting_pistol", ReferencePolicy(), seeds=seeds)

    # Null: 0 valid, 0 normalized score across all 5 seeds
    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0

    # Naive: BRONZE tier (400-600 pts), >= 4/5 valid
    assert naive_res.valid_attempts >= 4
    assert naive_res.medal == "BRONZE"
    assert 400.0 <= naive_res.normalized_score <= 600.0

    # Reference: GOLD tier (850-960 pts), >= 4/5 valid, zero integrity errors
    assert ref_res.valid_attempts >= 4
    assert all(a.integrity_ok and len(a.integrity_errors) == 0 for a in ref_res.attempts)
    assert ref_res.medal == "GOLD"
    assert 850.0 <= ref_res.normalized_score <= 960.0

    # Strict monotonic three-tier separation
    assert ref_res.best_raw_score > naive_res.best_raw_score * 1.5
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_shooting_pistol_foul_rules() -> None:
    # 1. NO_SHOTS_FOUL from NullPolicy
    r_null = run_attempt(ShootingPistolEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert any(f.code == "NO_SHOTS_FOUL" for f in r_null.fouls)

    # 2. LINE_FOUL from stepping over firing line x > 0.35 m
    r_line = run_attempt(ShootingPistolEvent(), _LineFoulPolicy(), seed=0)
    assert not r_line.valid
    assert any(f.code == "LINE_FOUL" for f in r_line.fouls)

    # 3. FALL_FOUL from torso dropping below 0.38 m
    r_fall = run_attempt(ShootingPistolEvent(), _FallFoulPolicy(), seed=0)
    assert not r_fall.valid
    assert any(f.code == "FALL_FOUL" for f in r_fall.fouls)

    # 4. TWO_HAND_FOUL from left hand supporting pistol / right wrist
    r_two = run_attempt(ShootingPistolEvent(), _TwoHandFoulPolicy(), seed=0)
    assert not r_two.valid
    assert any(f.code == "TWO_HAND_FOUL" for f in r_two.fouls)


def test_shooting_pistol_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "shooting_pistol",
        "olympics.events.shooting_pistol.baselines.reference_policy:ReferencePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score >= 46.0
    assert res.medal == "GOLD"


def test_shooting_pistol_anti_cheat_nan_guard() -> None:
    r = run_attempt(ShootingPistolEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_shooting_pistol_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(ShootingPistolEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "shooting_pistol_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
