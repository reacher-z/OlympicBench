"""Standard 6-check + foul-rule verification suite for Winter Olympic Alpine Skiing Slalom."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.alpine_skiing.baselines.naive_policy import (
    NaivePolicy,
    _ik_leg,
    _quat_to_slope_euler,
)
from olympics.events.alpine_skiing.baselines.null_policy import NullPolicy
from olympics.events.alpine_skiing.baselines.reference_policy import ReferencePolicy
from olympics.events.alpine_skiing.event import SLALOM_GATES, SLOPE_RAD, AlpineSkiingEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _CollapsePolicy(AthletePolicy):
    """Intentionally collapses onto the snow piste to verify FALL_DNF detection."""

    name = "alpine_fall_dnf"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return self.h.set_joints(
            self.h.stand_action,
            {
                "left_hip_pitch_joint": -1.6,
                "right_hip_pitch_joint": -1.6,
                "left_knee_joint": 2.2,
                "right_knee_joint": 2.2,
                "waist_pitch_joint": 0.52,
            },
        )


class _CollapseAfterGate1Policy(ReferencePolicy):
    """Carves cleanly through Gate 1 and then intentionally collapses to verify DNF partial_progress."""

    name = "alpine_partial_progress_dnf"

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        if float(obs["gates_passed"][0]) >= 1.0 and float(obs["slope_pos"][0]) > 9.5:
            return self.helper.set_joints(
                self.helper.stand_action,
                {
                    "left_hip_pitch_joint": -1.6,
                    "right_hip_pitch_joint": -1.6,
                    "left_knee_joint": 2.2,
                    "right_knee_joint": 2.2,
                    "waist_pitch_joint": 0.52,
                },
            )
        return super().act(obs)


class _CourseOutPolicy(ReferencePolicy):
    """Clears Gate 1 wide left then carves off the piste boundary (|y| > 4.0 m)."""

    name = "alpine_course_out"

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        shifted = dict(obs)
        s = float(obs["slope_pos"][0])
        y = float(obs["slope_pos"][1])
        if float(obs["gates_passed"][0]) < 1.0:
            shifted["next_gate_rel"] = np.array([max(0.5, 8.0 - s), 1.80 - y], dtype=np.float64)
            shifted["after_next_gate_rel"] = np.array(
                [max(2.0, 14.0 - s), 5.5 - y], dtype=np.float64
            )
        else:
            shifted["next_gate_idx"] = np.array([1.0], dtype=np.float64)
            shifted["next_gate_rel"] = np.array([max(1.0, 13.5 - s), 6.0 - y], dtype=np.float64)
            shifted["after_next_gate_rel"] = np.array(
                [max(4.0, 18.0 - s), 7.5 - y], dtype=np.float64
            )
        return super().act(shifted)


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_alpine_skiing_determinism() -> None:
    ev = AlpineSkiingEvent()
    obs, _ = ev.reset(seed=0)
    for key in (
        "slope_pos",
        "slope_vel",
        "slope_angle",
        "next_gate_idx",
        "next_gate_rel",
        "next_gate_bounds",
        "after_next_gate_rel",
        "gates_passed",
        "finish_dist",
        "ski_edge_angles",
        "wind_vec",
    ):
        assert key in obs, f"Missing required event observation key: {key}"
    assert abs(float(obs["slope_angle"][0]) - SLOPE_RAD) < 1e-6
    assert abs(float(obs["next_gate_rel"][1]) - SLALOM_GATES[0][1]) < 1e-3

    r1 = run_attempt(AlpineSkiingEvent(), ReferencePolicy(), seed=0)
    r2 = run_attempt(AlpineSkiingEvent(), ReferencePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert r1.integrity_ok and r2.integrity_ok
    assert abs(r1.raw_score - r2.raw_score) < 1e-9


def test_alpine_skiing_three_tier_differentiation() -> None:
    null_res = evaluate_event("alpine_skiing", NullPolicy())
    naive_res = evaluate_event("alpine_skiing", NaivePolicy())
    ref_res = evaluate_event("alpine_skiing", ReferencePolicy())

    # NullPolicy must fail across ALL 5 seeds with strictly 0.0 points
    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0
    assert all(a.partial_progress == 0.0 for a in null_res.attempts)

    # NaivePolicy: Bronze tier (400-600 pts), >= 4/5 valid
    assert naive_res.valid_attempts >= 4
    assert naive_res.medal == "BRONZE"
    assert 400.0 <= naive_res.normalized_score <= 600.0

    # ReferencePolicy: Gold tier (850-960 pts), >= 4/5 valid, zero integrity errors
    assert ref_res.valid_attempts >= 4
    assert ref_res.medal == "GOLD"
    assert 850.0 <= ref_res.normalized_score <= 960.0
    assert all(a.integrity_ok and len(a.integrity_errors) == 0 for a in ref_res.attempts)

    # Lower race time is better; reference must cleanly beat naive
    assert ref_res.best_raw_score < naive_res.best_raw_score * 0.70
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score

    valid_ref = [a for a in ref_res.attempts if a.valid]
    assert valid_ref and valid_ref[0].metrics["gates_passed"] == len(SLALOM_GATES)


def test_alpine_skiing_foul_rules() -> None:
    # 1. GATE_MISS_FOUL (NullPolicy glides straight down and misses Red Gate 1)
    r_gate = run_attempt(AlpineSkiingEvent(), NullPolicy(), seed=0)
    assert not r_gate.valid
    assert any(f.code == "GATE_MISS_FOUL" for f in r_gate.fouls)
    assert r_gate.partial_progress == 0.0

    # 2. COURSE_OUT_FOUL (carves past piste lateral boundary |y| > 4.0 m)
    r_out = run_attempt(AlpineSkiingEvent(), _CourseOutPolicy(), seed=0)
    assert not r_out.valid
    assert any(f.code == "COURSE_OUT_FOUL" for f in r_out.fouls)
    assert r_out.partial_progress == 0.0

    # 3. FALL_DNF via torso collapse at start (0 gates -> 0.0 partial progress)
    r_fall = run_attempt(AlpineSkiingEvent(), _CollapsePolicy(), seed=0)
    assert not r_fall.valid
    assert any(f.code == "FALL_DNF" for f in r_fall.fouls)
    assert r_fall.partial_progress == 0.0

    # 4. FALL_DNF after clearing Gate 1 -> non-zero partial_progress credit
    r_prog = run_attempt(AlpineSkiingEvent(), _CollapseAfterGate1Policy(), seed=0)
    assert not r_prog.valid
    assert any(f.code == "FALL_DNF" for f in r_prog.fouls)
    assert r_prog.metrics["gates_passed"] >= 1
    assert 0.10 < r_prog.partial_progress < 0.99

    # Sanity check helper math functions
    hp, kn = _ik_leg(0.015, 0.50)
    r, p, y = _quat_to_slope_euler(np.array([1.0, 0.0, 0.0, 0.0]), 0.0)
    assert math.isfinite(hp) and math.isfinite(kn) and abs(r) + abs(p) + abs(y) == 0.0


def test_alpine_skiing_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "alpine_skiing",
        "olympics.events.alpine_skiing.baselines.reference_policy:ReferencePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score <= 9.2
    assert res.medal in {"GOLD", "WORLD_RECORD"}


def test_alpine_skiing_anti_cheat_nan_guard() -> None:
    r = run_attempt(AlpineSkiingEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_alpine_skiing_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(AlpineSkiingEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "alpine_skiing_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
