"""Standard 6-check verification suite for Hammer Throw."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.hammer_throw.baselines.naive_policy import NaivePolicy
from olympics.events.hammer_throw.baselines.null_policy import NullPolicy
from olympics.events.hammer_throw.baselines.reference_policy import ReferencePolicy
from olympics.events.hammer_throw.event import HammerThrowEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _SidewaysFoulPolicy(AthletePolicy):
    """Intentionally releases the hammer sideways/short to trigger SECTOR_FOUL."""

    name = "hammer_sideways_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.rel = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        act = self.h.stand_action.copy()
        if t < 0.35:
            act = self.h.set_joints(
                act,
                {
                    "waist_yaw_joint": 1.2,
                    "right_shoulder_roll_joint": -1.0,
                    "right_shoulder_pitch_joint": -0.5,
                    "right_elbow_joint": 1.57,
                },
            )
            act[self.rel] = 0.0
        else:
            act = self.h.set_joints(
                act,
                {
                    "waist_yaw_joint": 1.5,
                    "right_shoulder_roll_joint": -1.2,
                    "right_shoulder_pitch_joint": -0.9,
                    "right_elbow_joint": 1.57,
                },
            )
            act[self.rel] = 1.0 if t >= 0.45 else 0.0
        return act


class _CircleFoulPolicy(AthletePolicy):
    """Intentionally lunges/falls outside r > 0.87m to trigger CIRCLE_FOUL / CIRCLE_FALL_FOUL."""

    name = "hammer_circle_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.rel = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        act = self.h.stand_action.copy()
        # Aggressive forward lunge + kick outward past the 0.87m circle rim
        if t < 0.5:
            act = self.h.set_joints(
                act,
                {
                    "left_hip_pitch_joint": -1.1,
                    "right_hip_pitch_joint": 0.9,
                    "left_knee_joint": 0.3,
                    "right_knee_joint": 0.3,
                    "waist_pitch_joint": 0.52,
                    "right_shoulder_pitch_joint": -1.5,
                    "right_elbow_joint": 1.57,
                },
            )
        else:
            act = self.h.set_joints(
                act,
                {
                    "left_hip_pitch_joint": 0.9,
                    "right_hip_pitch_joint": -1.3,
                    "left_knee_joint": 0.1,
                    "right_knee_joint": 0.1,
                    "waist_pitch_joint": 0.52,
                    "left_ankle_pitch_joint": 0.52,
                    "right_ankle_pitch_joint": 0.52,
                },
            )
        act[self.rel] = 0.0
        return act


class _ExploitNanPolicy(AthletePolicy):
    name = "hammer_exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_hammer_throw_determinism() -> None:
    r1 = run_attempt(HammerThrowEvent(), NaivePolicy(), seed=0)
    r2 = run_attempt(HammerThrowEvent(), NaivePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9


def test_hammer_throw_three_tier_differentiation() -> None:
    null_res = evaluate_event("hammer_throw", NullPolicy(), seeds=[0, 101])
    naive_res = evaluate_event("hammer_throw", NaivePolicy(), seeds=[0, 101, 202, 303, 404])
    ref_res = evaluate_event("hammer_throw", ReferencePolicy(), seeds=[0, 101, 202, 303, 404])

    assert null_res.valid_attempts == 0
    assert naive_res.valid_attempts >= 4
    assert ref_res.valid_attempts >= 4
    assert naive_res.medal == "BRONZE"
    assert ref_res.medal == "GOLD"
    assert ref_res.best_raw_score >= naive_res.best_raw_score * 1.8
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_hammer_throw_foul_rules() -> None:
    # 1. NO_RELEASE foul from NullPolicy
    r_null = run_attempt(HammerThrowEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert any(f.code == "NO_RELEASE" for f in r_null.fouls)

    # 2. SECTOR_FOUL from sideways/short release
    r_side = run_attempt(HammerThrowEvent(), _SidewaysFoulPolicy(), seed=0)
    assert not r_side.valid
    assert any(f.code == "SECTOR_FOUL" for f in r_side.fouls)

    # 3. CIRCLE_FOUL / CIRCLE_FALL_FOUL from stepping/falling outside r > 0.87m
    r_circle = run_attempt(HammerThrowEvent(), _CircleFoulPolicy(), seed=0)
    assert not r_circle.valid
    assert any(f.code in ("CIRCLE_FOUL", "CIRCLE_FALL_FOUL") for f in r_circle.fouls)


def test_hammer_throw_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "hammer_throw",
        "olympics.events.hammer_throw.baselines.naive_policy:NaivePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score >= 4.0


def test_hammer_throw_anti_cheat_nan_guard() -> None:
    r = run_attempt(HammerThrowEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_hammer_throw_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(HammerThrowEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "hammer_throw_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
