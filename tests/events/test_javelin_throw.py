"""Standard verification suite for Olympic Javelin Throw."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.javelin_throw.baselines.naive_policy import NaivePolicy
from olympics.events.javelin_throw.baselines.null_policy import NullPolicy
from olympics.events.javelin_throw.baselines.reference_policy import ReferencePolicy
from olympics.events.javelin_throw.event import JavelinThrowEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _FoulLinePolicy(AthletePolicy):
    """Intentionally falls forward over x = 0.02 to verify FOUL_LINE detection."""

    name = "foul_line"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.rel = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        act = self.h.stand_action.copy()
        act = self.h.set_joints(
            act,
            {
                "left_ankle_pitch_joint": -0.87,
                "right_ankle_pitch_joint": -0.87,
                "waist_pitch_joint": 0.52,
                "left_shoulder_pitch_joint": -1.5,
                "right_shoulder_pitch_joint": -1.5,
                "left_elbow_joint": -0.5,
                "right_elbow_joint": -0.5,
            },
        )
        act[self.rel] = 0.0
        return act


class _SidewaysFoulPolicy(AthletePolicy):
    """Intentionally throws sideways outside +/-14.48 deg to verify SECTOR_FOUL detection."""

    name = "sideways_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.rel = int(meta["nu"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        act = self.h.stand_action.copy()
        if t < 0.40:
            act = self.h.set_joints(
                act,
                {
                    "waist_yaw_joint": 1.2,
                    "right_shoulder_pitch_joint": 1.2,
                    "right_elbow_joint": 0.1,
                },
            )
            act[self.rel] = 0.0
        else:
            act = self.h.set_joints(
                act,
                {
                    "waist_yaw_joint": 1.5,
                    "right_shoulder_pitch_joint": -1.6,
                    "right_elbow_joint": -0.4,
                },
            )
            act[self.rel] = 1.0 if t >= 0.56 else 0.0
        return act


class _FlatLandingFoulPolicy(AthletePolicy):
    """Intentionally tosses nose-high so tail lands first inside sector (FLAT_LANDING_FOUL)."""

    name = "flat_landing_foul"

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
                    "waist_yaw_joint": 0.25,
                    "right_shoulder_pitch_joint": 0.5,
                    "right_elbow_joint": 1.6,
                    "right_wrist_pitch_joint": -1.3,
                },
            )
            act[self.rel] = 0.0
        else:
            act = self.h.set_joints(
                act,
                {
                    "waist_yaw_joint": 0.45,
                    "right_shoulder_pitch_joint": -0.8,
                    "right_elbow_joint": 1.8,
                    "right_wrist_pitch_joint": -1.5,
                },
            )
            act[self.rel] = 1.0 if t >= 0.45 else 0.0
        return act


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_javelin_throw_determinism() -> None:
    r1 = run_attempt(JavelinThrowEvent(), ReferencePolicy(), seed=0)
    r2 = run_attempt(JavelinThrowEvent(), ReferencePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9


def test_javelin_throw_three_tier_differentiation() -> None:
    null_res = evaluate_event("javelin_throw", NullPolicy(), seeds=[0, 101])
    naive_res = evaluate_event("javelin_throw", NaivePolicy(), seeds=[0, 101, 202, 303, 404])
    ref_res = evaluate_event("javelin_throw", ReferencePolicy(), seeds=[0, 101, 202, 303, 404])

    assert null_res.valid_attempts == 0
    assert naive_res.valid_attempts >= 4
    assert naive_res.medal == "BRONZE"
    assert ref_res.valid_attempts >= 4
    assert ref_res.medal in ("GOLD", "WORLD_RECORD")
    assert ref_res.best_raw_score >= naive_res.best_raw_score * 1.8
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_javelin_throw_foul_rules() -> None:
    # 1. NO_RELEASE foul from NullPolicy
    r_null = run_attempt(JavelinThrowEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert any(f.code == "NO_RELEASE" for f in r_null.fouls)

    # 2. FOUL_LINE foul from crossing x > 0.02
    r_line = run_attempt(JavelinThrowEvent(), _FoulLinePolicy(), seed=0)
    assert not r_line.valid
    assert any(f.code == "FOUL_LINE" for f in r_line.fouls)

    # 3. SECTOR_FOUL from sideways throw outside +/-14.48 deg
    r_side = run_attempt(JavelinThrowEvent(), _SidewaysFoulPolicy(), seed=0)
    assert not r_side.valid
    assert any(f.code == "SECTOR_FOUL" for f in r_side.fouls)

    # 4. FLAT_LANDING_FOUL from nose-high / tail-first landing inside sector
    r_flat = run_attempt(JavelinThrowEvent(), _FlatLandingFoulPolicy(), seed=0)
    assert not r_flat.valid
    assert any(f.code == "FLAT_LANDING_FOUL" for f in r_flat.fouls)


def test_javelin_throw_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "javelin_throw",
        "olympics.events.javelin_throw.baselines.naive_policy:NaivePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score >= 1.6


def test_javelin_throw_anti_cheat_nan_guard() -> None:
    r = run_attempt(JavelinThrowEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_javelin_throw_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(JavelinThrowEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "javelin_throw_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
