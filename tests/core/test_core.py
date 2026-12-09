"""Core unit tests for OlympicBench."""

from __future__ import annotations

import mujoco
import numpy as np

from olympics.core.physics_hooks import HydrodynamicsHook, WindField
from olympics.core.registry import discover_events
from olympics.core.robot_loader import (
    G1_NU,
    add_standard_stadium_lighting,
    get_g1_stand_ctrl,
    load_g1_spec,
    reset_g1_pose,
)
from olympics.core.scoring import compute_medal, compute_normalized_score
from olympics.events.shot_put.event import ShotPutEvent


def test_g1_stands_stably_5_seconds() -> None:
    spec = load_g1_spec()
    add_standard_stadium_lighting(spec)
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [10.0, 10.0, 0.1]

    model = spec.compile()
    data = mujoco.MjData(model)
    reset_g1_pose(model, data)
    stand = get_g1_stand_ctrl(model)
    assert stand.shape == (G1_NU,)

    for _ in range(2500):  # 5.0 seconds at 500 Hz
        data.ctrl[:G1_NU] = stand
        mujoco.mj_step(model, data)

    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    z = float(data.xpos[pelvis_id][2])
    assert 0.72 <= z <= 0.85, f"G1 failed to stand stably: pelvis z={z}"
    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))


def test_hydrodynamics_hook_buoys_g1() -> None:
    spec = load_g1_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    reset_g1_pose(model, data, z=0.8)
    hydro = HydrodynamicsHook(water_z=1.0)
    for _ in range(500):
        data.xfrc_applied[:] = 0.0
        hydro.apply(model, data)
        mujoco.mj_step(model, data)
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    z = float(data.xpos[pelvis_id][2])
    assert z > 0.65, f"Buoyancy failed to float G1: z={z}"
    assert np.all(np.isfinite(data.qpos))


def test_wind_field_determinism() -> None:
    w0 = WindField.from_seed(0, nominal_seed=0)
    assert np.allclose(w0.sample(1.23), np.zeros(3))
    w1a = WindField.from_seed(101, nominal_seed=0)
    w1b = WindField.from_seed(101, nominal_seed=0)
    assert np.allclose(w1a.sample(2.5), w1b.sample(2.5))


def test_registry_discovers_shot_put() -> None:
    events = discover_events()
    assert "shot_put" in events
    assert events["shot_put"] is ShotPutEvent


def test_scoring_monotonic_and_medals() -> None:
    meta = ShotPutEvent.META
    assert compute_normalized_score(0.0, meta, valid=False) == 0.0
    p_b = compute_normalized_score(meta.bronze_threshold, meta, valid=True)
    p_s = compute_normalized_score(meta.silver_threshold, meta, valid=True)
    p_g = compute_normalized_score(meta.gold_threshold, meta, valid=True)
    p_wr = compute_normalized_score(meta.world_record_anchor, meta, valid=True)
    assert abs(p_b - 400.0) < 1e-6
    assert abs(p_s - 650.0) < 1e-6
    assert abs(p_g - 850.0) < 1e-6
    assert abs(p_wr - 1000.0) < 1e-6
    assert compute_medal(meta.gold_threshold, meta, valid=True) == "GOLD"
    assert compute_medal(meta.bronze_threshold, meta, valid=True) == "BRONZE"
    assert compute_medal(meta.gold_threshold, meta, valid=False) == "NONE"


def test_human_records_coverage_and_comparison() -> None:
    from olympics.core.human_records import HUMAN_RECORDS, compare_agent_to_human

    expected_13 = {
        "shot_put",
        "javelin_throw",
        "discus_throw",
        "hammer_throw",
        "sprint_100m",
        "hurdles_110m",
        "race_walk",
        "long_jump",
        "high_jump",
        "pole_vault",
        "swimming",
        "cycling",
        "triathlon",
    }
    assert expected_13.issubset(set(HUMAN_RECORDS.keys()))
    c_shot = compare_agent_to_human("shot_put", 11.78, valid=True)
    assert abs(c_shot["pct_of_human_wr"] - 50.0) < 0.2
    c_sprint = compare_agent_to_human("sprint_100m", 6.90, valid=True)
    assert abs(c_sprint["pct_of_human_wr"] - 50.0) < 0.2
