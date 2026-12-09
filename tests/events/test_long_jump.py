"""Verification suite for Olympic Long Jump (`long_jump`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.events.long_jump.baselines.naive_policy import NaivePolicy
from olympics.events.long_jump.baselines.null_policy import NullPolicy
from olympics.events.long_jump.baselines.reference_policy import ReferencePolicy
from olympics.events.long_jump.event import LongJumpEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _TakeoffFoulPolicy(AthletePolicy):
    """Intentionally steps onto the red plasticine foul zone (0.01 < x < 0.20) before takeoff."""

    name = "takeoff_foul"

    def __init__(self) -> None:
        self.h: G1StandingHelper | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.h is not None
        t = float(obs["time"][0])
        base = self.h.stand_action
        if t < 0.30:
            target = self.h.set_joints(
                base,
                {
                    "left_ankle_pitch_joint": -0.80,
                    "right_ankle_pitch_joint": -0.80,
                    "left_knee_joint": 0.55,
                    "right_knee_joint": 0.85,
                    "left_hip_pitch_joint": -0.30,
                    "right_hip_pitch_joint": -0.95,
                    "waist_pitch_joint": 0.40,
                },
            )
            return self.h.blend(base, target, t / 0.30)
        return self.h.set_joints(
            base,
            {
                "left_ankle_pitch_joint": 0.25,
                "left_knee_joint": 0.20,
                "left_hip_pitch_joint": 0.30,
                "right_ankle_pitch_joint": 0.0,
                "right_knee_joint": 0.15,
                "right_hip_pitch_joint": -0.55,
                "waist_pitch_joint": 0.35,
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


def test_long_jump_determinism() -> None:
    r1 = run_attempt(LongJumpEvent(), NaivePolicy(), seed=0)
    r2 = run_attempt(LongJumpEvent(), NaivePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9


def test_long_jump_three_tier_differentiation() -> None:
    null_res = evaluate_event("long_jump", NullPolicy(), seeds=[0, 101])
    naive_res = evaluate_event("long_jump", NaivePolicy(), seeds=[0, 101, 202, 303, 404])
    ref_res = evaluate_event("long_jump", ReferencePolicy(), seeds=[0, 101, 202, 303, 404])

    assert null_res.valid_attempts == 0
    assert naive_res.valid_attempts >= 4
    assert ref_res.valid_attempts >= 4
    assert 0.60 <= naive_res.best_raw_score <= 0.95
    assert ref_res.best_raw_score >= naive_res.best_raw_score * 1.6
    assert naive_res.medal == "BRONZE"
    assert ref_res.medal in ("GOLD", "WORLD_RECORD")
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_long_jump_foul_rules() -> None:
    # 1. PIT_MISS_FOUL from NullPolicy (never jumps into the sand pit)
    r_null = run_attempt(LongJumpEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert r_null.raw_score == 0.0
    assert any(f.code == "PIT_MISS_FOUL" for f in r_null.fouls)

    # 2. TAKEOFF_FOUL when foot contacts foul zone (0.01 < x < 0.20) before becoming airborne
    r_foul = run_attempt(LongJumpEvent(), _TakeoffFoulPolicy(), seed=0)
    assert not r_foul.valid
    assert r_foul.raw_score == 0.0
    assert any(f.code == "TAKEOFF_FOUL" for f in r_foul.fouls)


def test_long_jump_rearmost_mark_measurement() -> None:
    # Verify rear-most body contact reduces the measured mark when sitting back into the sand
    r_back = run_attempt(LongJumpEvent(), NaivePolicy(), seed=101)
    assert r_back.valid
    first_x = r_back.metrics["first_sand_touch_x_m"]
    min_x = r_back.metrics["min_sand_touch_x_m"]
    assert first_x is not None and min_x is not None
    assert min_x < first_x - 0.30, (
        f"Expected backward fall onto {r_back.metrics['rearmost_body']} to shorten mark "
        f"(first={first_x}, min={min_x})"
    )
    assert abs(r_back.raw_score - min_x) < 1e-4

    # Verify forward landing tuck in ReferencePolicy keeps feet as the rear-most mark
    r_ref = run_attempt(LongJumpEvent(), ReferencePolicy(), seed=0)
    assert r_ref.valid
    assert r_ref.metrics["rearmost_body"] in {
        "left_ankle_roll_link",
        "right_ankle_roll_link",
        "left_ankle_pitch_link",
        "right_ankle_pitch_link",
    }
    assert r_ref.raw_score > 1.80


def test_long_jump_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "long_jump",
        "olympics.events.long_jump.baselines.naive_policy:NaivePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score >= 0.60


def test_long_jump_anti_cheat_nan_guard() -> None:
    r = run_attempt(LongJumpEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_long_jump_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(LongJumpEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "long_jump_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
