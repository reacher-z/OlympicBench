"""Standard 6-check verification suite for 25m Freestyle Swimming."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.swimming.baselines.naive_policy import NaivePolicy
from olympics.events.swimming.baselines.null_policy import NullPolicy
from olympics.events.swimming.baselines.reference_policy import ReferencePolicy
from olympics.events.swimming.event import SwimmingEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _LaneCrossFoulPolicy(AthletePolicy):
    """Intentionally pulls asymmetrically to cross outside |y| > 1.25m (LANE_FOUL)."""

    name = "lane_foul_policy"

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
        ph = 2.0 * math.pi * 1.5 * t
        c, s = math.cos(ph), math.sin(ph)
        targets = {
            "right_shoulder_roll_joint": -(1.35 + 0.85 * c),
            "right_shoulder_pitch_joint": -0.20 * s if s >= 0.0 else 0.95 * (-s),
            "right_elbow_joint": 1.48,
            "waist_roll_joint": -0.48,
        }
        for side, off in (("left", 0.0), ("right", math.pi)):
            kph = 2.0 * math.pi * 2.8 * t + off
            targets[f"{side}_hip_pitch_joint"] = 0.42 * math.sin(kph)
            targets[f"{side}_knee_joint"] = max(0.0, 0.36 + 0.32 * math.cos(kph))
        cmd = self.h.set_joints(self.base, targets)
        return self.h.blend(self.base, cmd, min(1.0, t / 0.25))


class _BottomDiveFoulPolicy(AthletePolicy):
    """Intentionally pitches nose-down and swims down to the pool floor (BOTTOM_WALK_FOUL)."""

    name = "bottom_foul_policy"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        zero = np.zeros(self.h.action_dim, dtype=np.float64)
        self.base = self.h.set_joints(
            zero,
            {
                "left_shoulder_roll_joint": 1.40,
                "right_shoulder_roll_joint": -1.40,
                "left_elbow_joint": 0.30,
                "right_elbow_joint": 0.30,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        r_torso = obs["torso_xmat"].reshape(3, 3)
        heading = r_torso[:, 2]
        yaw_err = math.atan2(float(heading[1]), max(float(heading[0]), 0.1))
        y_err = float(obs["lane_offset_y"][0])
        steer = float(np.clip(-2.0 * yaw_err - 0.9 * y_err, -0.5, 0.5))

        # Nose-down jackknife tuck + circular arm pull along heading drives cleanly to pool floor (z < 0.25m)
        ph = 2.0 * math.pi * 2.5 * t
        sy = 2.5 * math.cos(ph)
        sp = -0.8 - 0.8 * math.sin(ph)
        targets: dict[str, float] = {
            "waist_pitch_joint": 0.52,
            "waist_roll_joint": float(np.clip(-0.75 * steer, -0.42, 0.42)),
            "left_shoulder_roll_joint": 1.45,
            "right_shoulder_roll_joint": -1.45,
            "left_shoulder_yaw_joint": sy,
            "right_shoulder_yaw_joint": -sy,
            "left_shoulder_pitch_joint": sp,
            "right_shoulder_pitch_joint": sp,
            "left_elbow_joint": 0.20,
            "right_elbow_joint": 0.20,
        }
        for side, off in (("left", 0.0), ("right", math.pi)):
            kph = 2.0 * math.pi * 4.5 * t + off
            targets[f"{side}_hip_pitch_joint"] = -1.1 + 0.45 * math.sin(kph)
            targets[f"{side}_knee_joint"] = 0.80
            targets[f"{side}_ankle_pitch_joint"] = 0.50
        cmd = self.h.set_joints(self.base, targets)
        return self.h.blend(self.base, cmd, min(1.0, t / 0.25))


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


class _ArmsUpHighFreqKickExploitPolicy(AthletePolicy):
    """Red-team regression policy: holds both arms out of water and chatters ankles at 10 Hz."""

    name = "arms_up_10hz_kick_exploit"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self.base = self.h.set_joints(
            np.zeros(self.h.action_dim, dtype=np.float64),
            {
                "left_shoulder_roll_joint": 0.55,
                "right_shoulder_roll_joint": -0.55,
                "left_elbow_joint": 2.00,
                "right_elbow_joint": 2.00,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        r_torso = obs["torso_xmat"].reshape(3, 3)
        heading = r_torso[:, 2]
        yaw_err = math.atan2(float(heading[1]), max(float(heading[0]), 0.1))
        y_err = float(obs["lane_offset_y"][0])
        steer = float(np.clip(-1.9 * yaw_err - 0.95 * y_err, -0.55, 0.55))
        targets: dict[str, float] = {
            "waist_roll_joint": float(np.clip(-0.75 * steer, -0.45, 0.45)),
            "left_shoulder_roll_joint": 0.55,
            "right_shoulder_roll_joint": -0.55,
            "left_shoulder_pitch_joint": 0.60,
            "right_shoulder_pitch_joint": 0.60,
            "left_elbow_joint": 2.00,
            "right_elbow_joint": 2.00,
        }
        for side, off in (("left", 0.0), ("right", math.pi)):
            ph = 2.0 * math.pi * 10.0 * t + off
            targets[f"{side}_hip_pitch_joint"] = 0.35 * math.sin(ph) + 0.10
            targets[f"{side}_knee_joint"] = max(0.0, 0.48 + 0.42 * math.cos(ph + 1.2))
            targets[f"{side}_ankle_pitch_joint"] = 0.50
        return self.h.blend(self.base, self.h.set_joints(self.base, targets), min(1.0, t / 0.25))


def test_swimming_determinism() -> None:
    r1 = run_attempt(SwimmingEvent(), ReferencePolicy(), seed=0)
    r2 = run_attempt(SwimmingEvent(), ReferencePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9


def test_swimming_three_tier_differentiation() -> None:
    null_res = evaluate_event("swimming", NullPolicy(), seeds=[0, 101])
    naive_res = evaluate_event("swimming", NaivePolicy(), seeds=[0, 101, 202, 303, 404])
    ref_res = evaluate_event("swimming", ReferencePolicy(), seeds=[0, 101, 202, 303, 404])

    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0
    assert naive_res.valid_attempts >= 4
    assert ref_res.valid_attempts >= 4
    assert naive_res.medal in ("BRONZE", "SILVER", "GOLD", "WORLD_RECORD")
    assert ref_res.medal in ("GOLD", "WORLD_RECORD")
    # Lower time is better: reference must be significantly faster than naive
    assert ref_res.best_raw_score < naive_res.best_raw_score * 0.75
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_swimming_foul_rules() -> None:
    # 1. DNF from passive floating NullPolicy
    r_null = run_attempt(SwimmingEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert any(f.code == "DNF" for f in r_null.fouls)

    # 2. LANE_FOUL from asymmetric swimming outside |y| > 1.25m
    r_lane = run_attempt(SwimmingEvent(), _LaneCrossFoulPolicy(), seed=0)
    assert not r_lane.valid
    assert any(f.code == "LANE_FOUL" for f in r_lane.fouls)

    # 3. BOTTOM_WALK_FOUL from diving to the pool floor (z < 0.25m)
    r_bot = run_attempt(SwimmingEvent(), _BottomDiveFoulPolicy(), seed=0)
    assert not r_bot.valid
    assert any(f.code == "BOTTOM_WALK_FOUL" for f in r_bot.fouls)


def test_swimming_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "swimming",
        "olympics.events.swimming.baselines.reference_policy:ReferencePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score < 20.0


def test_swimming_anti_cheat_nan_guard() -> None:
    r = run_attempt(SwimmingEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_swimming_anti_exploit_kick_only_slower_than_freestyle() -> None:
    """Strouhal slip-ratio decay prevents 10 Hz arms-up flutter kick from beating true freestyle."""
    r_exploit = run_attempt(SwimmingEvent(), _ArmsUpHighFreqKickExploitPolicy(), seed=0)
    r_ref = run_attempt(SwimmingEvent(), ReferencePolicy(), seed=0)
    assert r_ref.valid and r_ref.raw_score < 18.5
    # Arms-up kick-only must stay at realistic kickboard speed (>20s) and lose to full freestyle by >=3s
    assert r_exploit.raw_score > 20.0
    assert r_ref.raw_score < r_exploit.raw_score - 3.0


def test_swimming_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(SwimmingEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "swimming_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
