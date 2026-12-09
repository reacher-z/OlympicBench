"""Physics realism, invariant, human-record monotonicity, and integrity-guard tests for all 13 events."""

from __future__ import annotations

import numpy as np
import pytest

from olympics.core.human_records import HUMAN_RECORDS, compare_agent_to_human
from olympics.core.integrity import PhysicsIntegrityGuard
from olympics.core.registry import discover_events

ALL_EVENTS = sorted(discover_events().items())


@pytest.mark.parametrize(("event_id", "event_cls"), ALL_EVENTS)
def test_event_physics_invariants_and_g1_contract(event_id: str, event_cls: type) -> None:
    event = event_cls()
    meta = event.META
    assert meta.event_id == event_id
    assert meta.physics_dt == pytest.approx(0.002, abs=1e-6)
    assert meta.control_dt >= meta.physics_dt
    assert meta.eval_seeds == (0, 101, 202, 303, 404)
    assert meta.nominal_seed == 0

    obs, policy_meta = event.reset(seed=0)
    assert event.model is not None and event.data is not None
    model, data = event.model, event.data

    # Standard Earth gravity
    np.testing.assert_allclose(model.opt.gravity, [0.0, 0.0, -9.81], atol=1e-3)
    # Full 43-DoF Unitree G1 with Dex3 hands
    assert model.nu >= 43
    assert policy_meta["action_dim"] >= 43
    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))
    assert np.all(np.isfinite(model.actuator_ctrlrange))
    assert np.all(model.actuator_ctrlrange[:, 1] > model.actuator_ctrlrange[:, 0])

    # Required cameras present in compiled model
    cam_names = [model.camera(i).name for i in range(model.ncam)]
    for req_cam in ("broadcast", "side", "top"):
        assert req_cam in cam_names, f"{event_id}: missing camera '{req_cam}'"

    # Structured G1 base observations finite
    for req_key in ("time", "root_pos", "root_quat", "root_linvel", "root_angvel", "joint_pos", "joint_vel"):
        assert req_key in obs, f"{event_id}: missing base obs['{req_key}']"
    for key, val in obs.items():
        assert np.all(np.isfinite(val)), f"{event_id}: non-finite initial obs['{key}']"


@pytest.mark.parametrize(("event_id", "event_cls"), ALL_EVENTS)
def test_human_records_comparison_monotonicity(event_id: str, event_cls: type) -> None:
    meta = event_cls.META
    rec = HUMAN_RECORDS[event_id]
    assert rec.mens_wr.athlete and rec.mens_wr.display
    assert rec.course_equiv_human_wr > 0.0

    # Better mark must strictly yield higher % of human WR
    c_bronze = compare_agent_to_human(event_id, meta.bronze_threshold, valid=True)
    c_gold = compare_agent_to_human(event_id, meta.gold_threshold, valid=True)
    assert c_gold["pct_of_human_wr"] > c_bronze["pct_of_human_wr"] > 0.0
    assert c_gold["stature_scaled_pct"] > c_bronze["stature_scaled_pct"] > 0.0

    c_invalid = compare_agent_to_human(event_id, meta.bronze_threshold, valid=False)
    assert c_invalid["pct_of_human_wr"] == 0.0


def test_physics_integrity_guard_rejects_exploits() -> None:
    low = np.full(43, -3.0)
    high = np.full(43, 3.0)

    # 1. NaN / Inf actions rejected
    g1 = PhysicsIntegrityGuard()
    bad_nan = np.zeros(43)
    bad_nan[5] = np.nan
    g1.validate_action(bad_nan, 43, low, high)
    assert not g1.report.ok and any("NaN" in e for e in g1.report.errors)

    # 2. Wrong action dimension rejected
    g2 = PhysicsIntegrityGuard()
    g2.validate_action(np.zeros(10), 43, low, high)
    assert not g2.report.ok and any("dim mismatch" in e for e in g2.report.errors)

    # 3. Extreme magnitude action rejected
    g3 = PhysicsIntegrityGuard(max_ctrl_abs=1e4)
    g3.validate_action(np.full(43, 1e6), 43, low, high)
    assert not g3.report.ok and any("exceeds limit" in e for e in g3.report.errors)

    # 4. Repeated per-step latency timeouts rejected
    g4 = PhysicsIntegrityGuard(max_step_time_ms=10.0, max_timeouts_allowed=2)
    for _ in range(3):
        g4.validate_action(np.zeros(43), 43, low, high, step_elapsed_ms=25.0)
    assert not g4.report.ok and any("time limit" in e for e in g4.report.errors)

    # 5. Velocity explosion caught by check_state
    events = discover_events()
    ev = events["shot_put"]()
    ev.reset(seed=0)
    assert ev.model is not None and ev.data is not None
    ev.data.qvel[0] = 500.0
    g5 = PhysicsIntegrityGuard(max_qvel=120.0)
    assert not g5.check_state(ev.model, ev.data)
    assert not g5.report.ok
