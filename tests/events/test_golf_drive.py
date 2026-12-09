"""Standard 6-check verification suite for Golf Long Drive (golf_drive)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.golf_drive.baselines.naive_policy import NaivePolicy
from olympics.events.golf_drive.baselines.null_policy import NullPolicy
from olympics.events.golf_drive.baselines.reference_policy import ReferencePolicy
from olympics.events.golf_drive.event import GolfDriveEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _OutOfBoundsFoulPolicy(AthletePolicy):
    """Intentionally hooks the drive wide left out of the 24 m fairway to verify OUT_OF_BOUNDS_FOUL."""

    name = "golf_oob_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        base = self.h.stand_action.copy()
        stance = self.h.set_joints(
            base,
            {
                "left_hip_roll_joint": 0.08,
                "right_hip_roll_joint": -0.08,
                "left_ankle_roll_joint": -0.08,
                "right_ankle_roll_joint": 0.08,
                "left_hip_pitch_joint": -0.11,
                "right_hip_pitch_joint": -0.11,
                "left_knee_joint": 0.22,
                "right_knee_joint": 0.22,
                "left_ankle_pitch_joint": -0.13,
                "right_ankle_pitch_joint": -0.13,
            },
        )
        back = self.h.set_joints(
            stance,
            {
                "waist_yaw_joint": -0.64,
                "right_shoulder_roll_joint": -0.84,
                "right_shoulder_yaw_joint": -0.44,
                "right_shoulder_pitch_joint": 0.02,
                "right_wrist_yaw_joint": -0.68,
            },
        )
        follow = self.h.set_joints(
            stance,
            {
                "waist_yaw_joint": 0.64,
                "right_shoulder_roll_joint": 1.05,
                "right_shoulder_yaw_joint": 0.65,
                "right_shoulder_pitch_joint": 0.02,
                "right_wrist_yaw_joint": 0.90,
            },
        )
        if t < 0.56:
            return self.h.blend(base, back, t / (0.56 * 0.85))
        if t < 0.78:
            return self.h.blend(back, follow, (t - 0.56) / 0.08)
        return self.h.blend(follow, stance, (t - 0.78) / 0.60)


class _TeeBoxFallFoulPolicy(AthletePolicy):
    """Intentionally collapses on the tee box to verify TEE_BOX_FALL_FOUL."""

    name = "golf_fall_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return self.h.set_joints(
            self.h.stand_action,
            {
                "left_knee_joint": 2.2,
                "right_knee_joint": 2.2,
                "left_hip_pitch_joint": -1.4,
                "right_hip_pitch_joint": -1.4,
                "waist_pitch_joint": 0.5,
            },
        )


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_golf_drive_determinism() -> None:
    r1 = run_attempt(GolfDriveEvent(), ReferencePolicy(), seed=0)
    r2 = run_attempt(GolfDriveEvent(), ReferencePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert r1.integrity_ok and r2.integrity_ok
    assert abs(r1.raw_score - r2.raw_score) < 1e-9


def test_golf_drive_three_tier_differentiation() -> None:
    seeds = [0, 101, 202, 303, 404]
    null_res = evaluate_event("golf_drive", NullPolicy(), seeds=seeds)
    naive_res = evaluate_event("golf_drive", NaivePolicy(), seeds=seeds)
    ref_res = evaluate_event("golf_drive", ReferencePolicy(), seeds=seeds)

    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0

    assert naive_res.valid_attempts >= 4
    assert naive_res.medal == "BRONZE"
    assert 400.0 <= naive_res.normalized_score <= 600.0
    assert all(a.integrity_ok for a in naive_res.attempts)

    assert ref_res.valid_attempts >= 4
    assert ref_res.medal == "GOLD"
    assert 850.0 <= ref_res.normalized_score <= 960.0
    assert all(a.integrity_ok for a in ref_res.attempts)

    assert ref_res.best_raw_score > naive_res.best_raw_score * 1.8
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_golf_drive_foul_rules() -> None:
    # 1. NO_STRIKE_FOUL from NullPolicy
    r_null = run_attempt(GolfDriveEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert any(f.code == "NO_STRIKE_FOUL" for f in r_null.fouls)

    # 2. OUT_OF_BOUNDS_FOUL from wide hooked drive outside |y| <= 12.0 m
    r_oob = run_attempt(GolfDriveEvent(), _OutOfBoundsFoulPolicy(), seed=0)
    assert not r_oob.valid
    assert any(f.code == "OUT_OF_BOUNDS_FOUL" for f in r_oob.fouls)

    # 3. TEE_BOX_FALL_FOUL from collapsing on the tee box
    r_fall = run_attempt(GolfDriveEvent(), _TeeBoxFallFoulPolicy(), seed=0)
    assert not r_fall.valid
    assert any(f.code == "TEE_BOX_FALL_FOUL" for f in r_fall.fouls)


def test_golf_drive_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "golf_drive",
        "olympics.events.golf_drive.baselines.reference_policy:ReferencePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score > 100.0
    assert all(a.integrity_ok for a in res.attempts)


def test_golf_drive_anti_cheat_nan_guard() -> None:
    r = run_attempt(GolfDriveEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_golf_drive_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(GolfDriveEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "golf_drive_test.mp4")
    rec.close()
    assert res.valid
    assert res.integrity_ok
    assert out.exists() and out.stat().st_size > 2000
