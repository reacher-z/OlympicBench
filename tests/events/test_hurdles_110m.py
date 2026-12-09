"""Standard 6-check + foul-rule verification suite for 110m Hurdles."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.hurdles_110m.baselines.naive_policy import NaivePolicy, _ik_leg, _quat_to_euler
from olympics.events.hurdles_110m.baselines.null_policy import NullPolicy
from olympics.events.hurdles_110m.baselines.reference_policy import ReferencePolicy
from olympics.events.hurdles_110m.event import Hurdles110mEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _FalseStartPolicy(AthletePolicy):
    """Intentionally sprints before gun_fired to verify FALSE_START detection."""

    name = "false_start_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return self.h.set_joints(
            self.h.stand_action,
            {
                "left_hip_pitch_joint": -0.9,
                "right_hip_pitch_joint": 0.4,
                "left_knee_joint": 0.3,
                "right_knee_joint": 0.1,
                "left_ankle_pitch_joint": -0.4,
                "right_ankle_pitch_joint": -0.4,
                "waist_pitch_joint": 0.6,
            },
        )


class _FallPolicy(AthletePolicy):
    """Intentionally collapses after gun_fired to verify torso-height FALL_DNF."""

    name = "fall_dnf_foul"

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
                "left_knee_joint": 2.1,
                "right_knee_joint": 2.1,
                "waist_pitch_joint": 0.8,
            },
        )


class _LateralTargetPolicy(ReferencePolicy):
    """Steers smoothly toward a lateral lane offset `y_target` to test lane & bypass fouls."""

    def __init__(self, y_target: float) -> None:
        super().__init__()
        self.y_target = y_target

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        # Shift perceived lateral position so the lane-centering controller steers to y_target
        x = float(obs["pelvis_pos"][0])
        cur_yt = self.y_target * min(1.0, max(0.0, x / 2.2))
        shifted_obs = dict(obs)
        p_pos = obs["pelvis_pos"].copy()
        p_pos[1] = p_pos[1] - cur_yt
        shifted_obs["pelvis_pos"] = p_pos
        return super().act(shifted_obs)


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_hurdles_110m_obs_and_determinism() -> None:
    ev = Hurdles110mEvent()
    obs, _ = ev.reset(seed=0)
    for key in (
        "next_hurdle_dist",
        "next_hurdle_height",
        "hurdles_cleared",
        "hurdles_knocked",
        "finish_dist",
        "gun_fired",
    ):
        assert key in obs, f"Missing required event observation key: {key}"
    assert float(obs["gun_fired"][0]) == 0.0
    assert abs(float(obs["next_hurdle_height"][0]) - 0.26) < 1e-6

    r1 = run_attempt(Hurdles110mEvent(), ReferencePolicy(), seed=0)
    r2 = run_attempt(Hurdles110mEvent(), ReferencePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9


def test_hurdles_110m_three_tier_differentiation() -> None:
    null_res = evaluate_event("hurdles_110m", NullPolicy(), seeds=[0, 101])
    naive_res = evaluate_event("hurdles_110m", NaivePolicy(), seeds=[0, 101, 202, 303, 404])
    ref_res = evaluate_event("hurdles_110m", ReferencePolicy(), seeds=[0, 101, 202, 303, 404])

    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0
    assert naive_res.valid_attempts >= 4
    assert ref_res.valid_attempts >= 4
    # Lower finish time is better; reference must be dramatically faster than naive
    assert ref_res.best_raw_score < naive_res.best_raw_score * 0.65
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score
    assert naive_res.medal == "BRONZE"
    assert ref_res.medal in {"GOLD", "WORLD_RECORD"}

    # Knocking a hurdle does NOT auto-disqualify and is recorded in metrics["hurdles_knocked"]
    valid_naive = [a for a in naive_res.attempts if a.valid]
    assert valid_naive and "hurdles_knocked" in valid_naive[0].metrics
    assert valid_naive[0].metrics["hurdles_passed"] == 5


def test_hurdles_110m_foul_rules() -> None:
    # 1. FALSE_START before starting gun fires
    r_fs = run_attempt(Hurdles110mEvent(), _FalseStartPolicy(), seed=0)
    assert not r_fs.valid
    assert any(f.code == "FALSE_START" for f in r_fs.fouls)

    # 2. FALL_DNF via torso fall (< 0.36m)
    r_fall = run_attempt(Hurdles110mEvent(), _FallPolicy(), seed=0)
    assert not r_fall.valid
    assert any(f.code == "FALL_DNF" for f in r_fall.fouls)

    # 3. FALL_DNF via timeout (NullPolicy stands still for 40s)
    r_null = run_attempt(Hurdles110mEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert any(f.code == "FALL_DNF" for f in r_null.fouls)

    # 4. LANE_FOUL via stepping outside |y| > 0.65m
    r_lane = run_attempt(Hurdles110mEvent(), _LateralTargetPolicy(y_target=0.54), seed=0)
    assert not r_lane.valid
    assert any(f.code == "LANE_FOUL" for f in r_lane.fouls)

    # 5. HURDLE_BYPASS_FOUL via crossing hurdle plane off-center (|y| in (0.45, 0.65))
    r_bypass = run_attempt(Hurdles110mEvent(), _LateralTargetPolicy(y_target=0.46), seed=0)
    assert not r_bypass.valid
    assert any(f.code == "HURDLE_BYPASS_FOUL" for f in r_bypass.fouls)

    # Sanity: helper functions from naive baseline remain importable and finite
    hp, kn = _ik_leg(0.0, 0.60)
    r, p, y = _quat_to_euler(np.array([1.0, 0.0, 0.0, 0.0]))
    assert math.isfinite(hp) and math.isfinite(kn) and abs(r) + abs(p) + abs(y) == 0.0


def test_hurdles_110m_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "hurdles_110m",
        "olympics.events.hurdles_110m.baselines.reference_policy:ReferencePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score < 11.5


def test_hurdles_110m_anti_cheat_nan_guard() -> None:
    r = run_attempt(Hurdles110mEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_hurdles_110m_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(Hurdles110mEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "hurdles_110m_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
