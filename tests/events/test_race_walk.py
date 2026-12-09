"""Standard verification suite for Olympic Race Walk (including red-card judge rules)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.race_walk.baselines.naive_policy import NaivePolicy
from olympics.events.race_walk.baselines.null_policy import NullPolicy
from olympics.events.race_walk.baselines.reference_policy import ReferencePolicy
from olympics.events.race_walk.event import RaceWalkEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _HoppingPolicy(AthletePolicy):
    """Intentionally hops repeatedly so both feet leave the ground, triggering LOSS_OF_CONTACT_DQ."""

    name = "hopping_foul"

    def __init__(self) -> None:
        self.h: G1StandingHelper | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.h is not None
        act = self.h.stand_action.copy()
        if float(obs["gun_fired"][0]) < 0.5:
            return act
        t = float(obs["time"][0])
        # Periodic vertical squat-and-jump cycle (~0.45s crouch, 0.25s explosive launch + tuck)
        cycle = (t - 0.20) % 0.70
        if cycle < 0.28:
            # Quick shallow crouch
            u = cycle / 0.28
            kn = 0.55 * u
            return self.h.set_joints(
                act,
                {
                    "left_hip_pitch_joint": -0.5 * kn,
                    "right_hip_pitch_joint": -0.5 * kn,
                    "left_knee_joint": kn,
                    "right_knee_joint": kn,
                    "left_ankle_pitch_joint": -0.5 * kn,
                    "right_ankle_pitch_joint": -0.5 * kn,
                },
            )
        if cycle < 0.42:
            # Explosive vertical jump push-off
            return self.h.set_joints(
                act,
                {
                    "left_hip_pitch_joint": 0.15,
                    "right_hip_pitch_joint": 0.15,
                    "left_knee_joint": -0.05,
                    "right_knee_joint": -0.05,
                    "left_ankle_pitch_joint": 0.50,
                    "right_ankle_pitch_joint": 0.50,
                },
            )
        # Tuck both legs airborne so both foot sites stay > 0.06 m continuously >= 0.08 s
        return self.h.set_joints(
            act,
            {
                "left_hip_pitch_joint": -0.75,
                "right_hip_pitch_joint": -0.75,
                "left_knee_joint": 1.35,
                "right_knee_joint": 1.35,
                "left_ankle_pitch_joint": -0.45,
                "right_ankle_pitch_joint": -0.45,
            },
        )


class _BentKneeCrouchPolicy(AthletePolicy):
    """Holds a deep planted crouch (> 0.65 rad knee bend) to verify BENT_KNEE_DQ."""

    name = "bent_knee_foul"

    def __init__(self) -> None:
        self.h: G1StandingHelper | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.h is not None
        act = self.h.stand_action.copy()
        if float(obs["gun_fired"][0]) < 0.5:
            return act
        # Smoothly lower into a planted deep crouch so feet stay grounded while knees exceed 0.65 rad
        t = float(obs["time"][0])
        u = min(1.0, max(0.0, (t - 0.20) / 0.20))
        kn = 1.00 * u
        return self.h.set_joints(
            act,
            {
                "left_hip_pitch_joint": -0.52 * kn,
                "right_hip_pitch_joint": -0.52 * kn,
                "left_knee_joint": kn,
                "right_knee_joint": kn,
                "left_ankle_pitch_joint": -0.48 * kn,
                "right_ankle_pitch_joint": -0.48 * kn,
            },
        )


class _LaneDriftPolicy(AthletePolicy):
    """Walks intentionally toward +Y outside the 1.40 m lane to verify LANE_FOUL."""

    name = "lane_foul"

    def __init__(self) -> None:
        self.naive = NaivePolicy()

    def reset(self, meta: dict[str, Any]) -> None:
        self.naive.reset(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        # Feed a fake lateral offset so the walker steers straight out of the lane (+Y > 0.72 m)
        spoofed = dict(obs)
        pel = obs["pelvis_pos"].copy()
        pel[1] = -0.90  # tricks lane-centering controller into steering aggressively toward +Y
        spoofed["pelvis_pos"] = pel
        return self.naive.act(spoofed)


class _FallPolicy(AthletePolicy):
    """Intentionally tips torso to the ground to verify torso-height FALL_DNF."""

    name = "fall_foul"

    def __init__(self) -> None:
        self.h: G1StandingHelper | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.h is not None
        return self.h.set_joints(
            self.h.stand_action,
            {
                "left_ankle_pitch_joint": -0.80,
                "right_ankle_pitch_joint": -0.80,
                "waist_pitch_joint": 0.50,
            },
        )


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def __init__(self) -> None:
        self.dim = 43

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_race_walk_determinism() -> None:
    ev1 = RaceWalkEvent()
    obs, _meta = ev1.reset(seed=0)
    for key in ("finish_dist", "left_contact", "right_contact", "red_cards", "gun_fired"):
        assert key in obs, f"Missing required race_walk obs key: {key}"

    r1 = run_attempt(RaceWalkEvent(), NaivePolicy(), seed=0)
    r2 = run_attempt(RaceWalkEvent(), NaivePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9
    assert r1.metrics["red_cards"] == 0


def test_race_walk_three_tier_differentiation() -> None:
    null_res = evaluate_event("race_walk", NullPolicy(), seeds=[0, 101])
    naive_res = evaluate_event("race_walk", NaivePolicy(), seeds=[0, 101, 202, 303, 404])
    ref_res = evaluate_event("race_walk", ReferencePolicy(), seeds=[0, 101, 202, 303, 404])

    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0
    assert naive_res.valid_attempts >= 4
    assert ref_res.valid_attempts >= 4
    assert naive_res.medal == "BRONZE"
    assert ref_res.medal == "GOLD"
    assert all(a.metrics["red_cards"] == 0 for a in ref_res.attempts if a.valid)
    assert ref_res.best_raw_score < naive_res.best_raw_score
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_race_walk_foul_rules() -> None:
    # 1. LOSS_OF_CONTACT_DQ from a jumping/hopping policy
    r_hop = run_attempt(RaceWalkEvent(), _HoppingPolicy(), seed=0)
    assert not r_hop.valid
    assert any(f.code == "LOSS_OF_CONTACT_DQ" for f in r_hop.fouls), f"Got fouls: {r_hop.fouls}"
    assert r_hop.metrics["red_cards"] >= 3
    assert r_hop.metrics["loss_of_contact_cards"] >= 1

    # 2. BENT_KNEE_DQ from sustained crouched knee bend > 0.65 rad in mid-stance
    r_knee = run_attempt(RaceWalkEvent(), _BentKneeCrouchPolicy(), seed=0)
    assert not r_knee.valid
    assert any(f.code == "BENT_KNEE_DQ" for f in r_knee.fouls), f"Got fouls: {r_knee.fouls}"
    assert r_knee.metrics["red_cards"] >= 3
    assert r_knee.metrics["bent_knee_cards"] >= 3

    # 3. LANE_FOUL from stepping outside |y| > 0.72 m
    r_lane = run_attempt(RaceWalkEvent(), _LaneDriftPolicy(), seed=0)
    assert not r_lane.valid
    assert any(f.code == "LANE_FOUL" for f in r_lane.fouls), f"Got fouls: {r_lane.fouls}"

    # 4. FALL_DNF from both torso collapse (< 0.38 m) and timeout (NullPolicy)
    r_fall = run_attempt(RaceWalkEvent(), _FallPolicy(), seed=0)
    assert not r_fall.valid
    assert any(f.code == "FALL_DNF" for f in r_fall.fouls), f"Got fouls: {r_fall.fouls}"

    r_null = run_attempt(RaceWalkEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert any(f.code == "FALL_DNF" for f in r_null.fouls)
    assert math.isinf(r_null.raw_score)


def test_race_walk_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "race_walk",
        "olympics.events.race_walk.baselines.naive_policy:NaivePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score < 26.0


def test_race_walk_anti_cheat_nan_guard() -> None:
    r = run_attempt(RaceWalkEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_race_walk_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(RaceWalkEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "race_walk_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
