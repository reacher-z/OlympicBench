"""Standard 6-check verification suite for Winter Olympic Curling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.curling.baselines.naive_policy import NaivePolicy
from olympics.events.curling.baselines.null_policy import NullPolicy
from olympics.events.curling.baselines.reference_policy import ReferencePolicy
from olympics.events.curling.event import CurlingEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _ShortHogFoulPolicy(AthletePolicy):
    """Releases immediately with zero push so stone stops short of the hog line."""

    name = "short_hog_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.rel = int(meta["nu"])
        self.base = self.h.set_joints(
            self.h.stand_action,
            {"left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2},
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        act = self.base.copy()
        act[self.rel] = 1.0
        return act


class _SideOutOfBoundsFoulPolicy(AthletePolicy):
    """Pushes with strong clockwise curl so stone crosses the right side board."""

    name = "side_oob_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.rel = int(meta["nu"])
        self.base = self.h.set_joints(
            self.h.stand_action,
            {"left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2},
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        back = self.h.set_joints(
            self.base,
            {
                "waist_yaw_joint": -0.35,
                "right_shoulder_pitch_joint": 0.42,
                "right_elbow_joint": 0.95,
            },
        )
        fwd = self.h.set_joints(
            self.base,
            {
                "waist_yaw_joint": 0.30,
                "waist_pitch_joint": 0.40,
                "right_shoulder_pitch_joint": -1.12,
                "right_elbow_joint": 1.70,
                "right_wrist_roll_joint": 0.85,
            },
        )
        if t < 0.45:
            act = self.h.blend(self.base, back, t / 0.45)
            act[self.rel] = 0.0
        elif t < 0.58:
            act = fwd.copy()
            act[self.rel] = 0.0
        else:
            act = self.base.copy()
            act[self.rel] = 1.0
        return act


class _BackLineFoulPolicy(AthletePolicy):
    """Pushes straight down the sheet with excessive weight past the back line (x > 14.2 m)."""

    name = "back_line_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.rel = int(meta["nu"])
        self.base = self.h.set_joints(
            self.h.stand_action,
            {"left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2},
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        back = self.h.set_joints(
            self.base,
            {
                "waist_yaw_joint": -0.38,
                "waist_pitch_joint": -0.14,
                "right_shoulder_pitch_joint": 0.50,
                "right_elbow_joint": 0.90,
                "left_shoulder_pitch_joint": -0.45,
            },
        )
        fwd = self.h.set_joints(
            self.base,
            {
                "waist_yaw_joint": 0.34,
                "waist_pitch_joint": 0.48,
                "right_shoulder_pitch_joint": -1.24,
                "right_shoulder_roll_joint": -0.22,
                "right_elbow_joint": 1.75,
                "right_wrist_roll_joint": -0.05,
                "left_shoulder_pitch_joint": 0.98,
            },
        )
        if t < 0.45:
            act = self.h.blend(self.base, back, t / 0.45)
            act[self.rel] = 0.0
        elif t < 0.58:
            act = fwd.copy()
            act[self.rel] = 0.0
        else:
            act = self.base.copy()
            act[self.rel] = 1.0
        return act


class _FallBeforeReleasePolicy(AthletePolicy):
    """Collapses knees before releasing to verify FALL_FOUL detection."""

    name = "fall_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.rel = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        act = self.h.set_joints(
            self.h.stand_action,
            {
                "left_knee_joint": 2.2,
                "right_knee_joint": 2.2,
                "left_hip_pitch_joint": -0.2,
                "right_hip_pitch_joint": -0.2,
                "left_ankle_pitch_joint": 0.4,
                "right_ankle_pitch_joint": 0.4,
            },
        )
        act[self.rel] = 0.0
        return act


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_curling_determinism() -> None:
    r1 = run_attempt(CurlingEvent(), NaivePolicy(), seed=0)
    r2 = run_attempt(CurlingEvent(), NaivePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9


def test_curling_three_tier_differentiation() -> None:
    null_res = evaluate_event("curling", NullPolicy(), seeds=[0, 101, 202, 303, 404])
    naive_res = evaluate_event("curling", NaivePolicy(), seeds=[0, 101, 202, 303, 404])
    ref_res = evaluate_event("curling", ReferencePolicy(), seeds=[0, 101, 202, 303, 404])

    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0
    assert naive_res.valid_attempts >= 4
    assert ref_res.valid_attempts >= 4
    assert all(a.integrity_ok and len(a.integrity_errors) == 0 for a in ref_res.attempts)
    assert 400.0 <= naive_res.normalized_score <= 600.0
    assert 850.0 <= ref_res.normalized_score <= 960.0
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_curling_foul_rules() -> None:
    # 1. NO_RELEASE foul from NullPolicy
    r_null = run_attempt(CurlingEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert any(f.code == "NO_RELEASE" for f in r_null.fouls)

    # 2. HOG_LINE_FOUL from stone failing to cross x = 2.0 m
    r_hog = run_attempt(CurlingEvent(), _ShortHogFoulPolicy(), seed=0)
    assert not r_hog.valid
    assert any(f.code == "HOG_LINE_FOUL" for f in r_hog.fouls)

    # 3. OUT_OF_BOUNDS_FOUL from crossing side boards (|y| > 2.2 m)
    r_oob = run_attempt(CurlingEvent(), _SideOutOfBoundsFoulPolicy(), seed=0)
    assert not r_oob.valid
    assert any(f.code == "OUT_OF_BOUNDS_FOUL" for f in r_oob.fouls)

    # 4. BACK_LINE_FOUL from excessive weight past back line (x > 14.2 m)
    r_back = run_attempt(CurlingEvent(), _BackLineFoulPolicy(), seed=0)
    assert not r_back.valid
    assert any(f.code == "BACK_LINE_FOUL" for f in r_back.fouls)

    # 5. FALL_FOUL from torso dropping below 0.38 m before release
    r_fall = run_attempt(CurlingEvent(), _FallBeforeReleasePolicy(), seed=0)
    assert not r_fall.valid
    assert any(f.code == "FALL_FOUL" for f in r_fall.fouls)


def test_curling_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "curling",
        "olympics.events.curling.baselines.naive_policy:NaivePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score >= 40.0


def test_curling_anti_cheat_nan_guard() -> None:
    r = run_attempt(CurlingEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_curling_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(CurlingEvent(), NaivePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "curling_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
