"""Standard 6-check verification suite for 100m Sprint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.sprint_100m.baselines.naive_policy import NaivePolicy
from olympics.events.sprint_100m.baselines.null_policy import NullPolicy
from olympics.events.sprint_100m.baselines.reference_policy import ReferencePolicy
from olympics.events.sprint_100m.event import Sprint100mEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _FalseStartPolicy(AthletePolicy):
    """Lunges forward aggressively at t=0 before gun_fired to verify FALSE_START."""

    name = "false_start_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return self.h.set_joints(
            self.h.stand_action,
            {
                "left_hip_pitch_joint": 0.85,
                "right_hip_pitch_joint": 0.85,
                "left_knee_joint": 0.0,
                "right_knee_joint": 0.0,
                "left_ankle_pitch_joint": -0.85,
                "right_ankle_pitch_joint": -0.85,
                "waist_pitch_joint": 0.52,
                "left_shoulder_pitch_joint": -1.5,
                "right_shoulder_pitch_joint": -1.5,
            },
        )


class _LaneDriftFoulPolicy(AthletePolicy):
    """Steers strongly toward +Y after gun_fired to verify LANE_FOUL."""

    name = "lane_drift_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.ref = ReferencePolicy()
        self.ref.reset(meta)
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if float(obs["gun_fired"][0]) < 0.5:
            return self.ref.act(obs)
        # Override hip_yaw and hip_roll to walk diagonally across the +Y lane line
        act = self.ref.act(obs)
        return self.h.set_joints(
            act,
            {
                "left_hip_yaw_joint": 0.35,
                "right_hip_yaw_joint": 0.35,
                "left_hip_roll_joint": act[self.h.idx("left_hip_roll_joint")] + 0.10,
                "right_hip_roll_joint": act[self.h.idx("right_hip_roll_joint")] + 0.10,
            },
        )


class _FallPolicy(AthletePolicy):
    """Collapses legs right after gun_fired to verify torso-fall FALL_DNF."""

    name = "fall_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if float(obs["gun_fired"][0]) < 0.5:
            return self.h.stand_action.copy()
        return self.h.set_joints(
            self.h.stand_action,
            {
                "left_hip_pitch_joint": -1.4,
                "right_hip_pitch_joint": -1.4,
                "left_knee_joint": 2.4,
                "right_knee_joint": 2.4,
                "left_ankle_pitch_joint": 0.45,
                "right_ankle_pitch_joint": 0.45,
                "waist_pitch_joint": 0.50,
            },
        )


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_sprint_100m_determinism() -> None:
    r1 = run_attempt(Sprint100mEvent(), ReferencePolicy(), seed=0)
    r2 = run_attempt(Sprint100mEvent(), ReferencePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9


def test_sprint_100m_three_tier_differentiation() -> None:
    null_res = evaluate_event("sprint_100m", NullPolicy(), seeds=[0, 101])
    naive_res = evaluate_event("sprint_100m", NaivePolicy(), seeds=[0, 101, 202, 303, 404])
    ref_res = evaluate_event("sprint_100m", ReferencePolicy(), seeds=[0, 101, 202, 303, 404])

    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0
    assert naive_res.valid_attempts >= 4
    assert ref_res.valid_attempts >= 4
    assert naive_res.medal == "BRONZE"
    assert ref_res.medal in ("GOLD", "WORLD_RECORD")
    # Lower elapsed time is better: reference must be substantially faster than naive
    assert ref_res.best_raw_score < naive_res.best_raw_score * 0.65
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_sprint_100m_foul_rules() -> None:
    # 1. FALSE_START before gun_fired
    r_false = run_attempt(Sprint100mEvent(), _FalseStartPolicy(), seed=0)
    assert not r_false.valid
    assert any(f.code == "FALSE_START" for f in r_false.fouls)

    # 2. LANE_FOUL by stepping outside |y| > 0.65m
    r_lane = run_attempt(Sprint100mEvent(), _LaneDriftFoulPolicy(), seed=0)
    assert not r_lane.valid
    assert any(f.code == "LANE_FOUL" for f in r_lane.fouls)

    # 3a. FALL_DNF from collapsing torso to ground (torso_z < 0.38m)
    r_fall = run_attempt(Sprint100mEvent(), _FallPolicy(), seed=0)
    assert not r_fall.valid
    assert any(f.code == "FALL_DNF" for f in r_fall.fouls)

    # 3b. FALL_DNF from failing to cross finish line before time limit (NullPolicy)
    r_null = run_attempt(Sprint100mEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert any(f.code == "FALL_DNF" for f in r_null.fouls)


def test_sprint_100m_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "sprint_100m",
        "olympics.events.sprint_100m.baselines.reference_policy:ReferencePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score < 12.0


def test_sprint_100m_anti_cheat_nan_guard() -> None:
    r = run_attempt(Sprint100mEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_sprint_100m_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(Sprint100mEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "sprint_100m_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
