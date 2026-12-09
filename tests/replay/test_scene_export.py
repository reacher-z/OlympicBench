"""Scene export: compiled MjModel -> header `model` / `static_geoms` / `cameras` for every event."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from olympics.core.registry import make_event
from olympics.replay.scene_export import export_cameras, export_model, export_static_geoms

from .conftest import ALL_EVENTS
from .fk_reference import forward_kinematics, quat_angle

EXPECTED_EQUIPMENT: dict[str, set[str]] = {
    "sprint_100m": set(),
    "long_jump": set(),
    "race_walk": set(),
    "swimming": set(),
    "javelin_throw": {"javelin"},
    "discus_throw": {"discus"},
    "shot_put": {"shot_ball"},
    "high_jump": {"crossbar"},
    "hurdles_110m": {f"hurdle_{i}" for i in range(5)},
    "hammer_throw": {"hammer_handle", *(f"hammer_wire_{i}" for i in range(5)), "hammer_head"},
    "pole_vault": {"crossbar", *(f"pole_seg_{i}" for i in range(7))},
    "cycling": {"bike_frame", "rear_wheel", "bike_crank", "bike_fork", "front_wheel"},
    "triathlon": {"bike_frame", "rear_wheel", "bike_crank", "bike_fork", "front_wheel"},
    "alpine_skiing": set(),
    "ski_jumping": set(),
    "freestyle_skiing": set(),
    "curling": {"curling_stone", "guard_stone"},
    "golf_drive": {"golf_ball", "golf_club"},
    "shooting_pistol": {
        "air_pistol",
        "pellet_tracer",
        *(f"shot_marker_{i}" for i in range(5)),
    },
}
GEOM_TYPES = {"mesh", "box", "sphere", "capsule", "cylinder", "ellipsoid", "plane"}


def _model(event_id: str) -> mujoco.MjModel:
    event = make_event(event_id)
    event.reset(seed=0)
    assert event.model is not None
    return event.model


def test_expected_equipment_covers_all_events() -> None:
    assert set(EXPECTED_EQUIPMENT) == set(ALL_EVENTS)
    assert len(ALL_EVENTS) == 19


@pytest.mark.parametrize("event_id", ALL_EVENTS)
def test_every_event_exports(event_id: str) -> None:
    model = _model(event_id)
    exported = export_model(model)
    json.dumps(exported, allow_nan=False)

    assert exported["nq"] == model.nq
    bodies = exported["bodies"]
    ids = [b["id"] for b in bodies]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    listed = set(ids)
    for b in bodies:
        assert 0 < b["id"] < model.nbody
        assert b["parent"] < b["id"]
        assert b["parent"] == 0 or b["parent"] in listed
        assert b["name"] == model.body(b["id"]).name
        assert len(b["pos"]) == 3 and len(b["quat"]) == 4
        for j in b["joints"]:
            assert j["type"] in {"free", "ball", "slide", "hinge"}
            assert 0 <= j["qposadr"] < model.nq
            assert len(j["axis"]) == 3 and len(j["pos"]) == 3
        for g in b["geoms"]:
            assert g["type"] in GEOM_TYPES
            assert len(g["size"]) == 3 and len(g["pos"]) == 3 and len(g["quat"]) == 4
            assert len(g["rgba"]) == 4

    robot = [b for b in bodies if b["role"] == "robot"]
    equipment = {b["name"] for b in bodies if b["role"] == "equipment"}
    assert {b["role"] for b in bodies} <= {"robot", "equipment"}
    assert robot[0]["name"] == "pelvis" and robot[0]["joints"][0]["type"] == "free"
    assert len(robot) == 44
    assert equipment == EXPECTED_EQUIPMENT[event_id]

    mesh_names = {model.mesh(i).name for i in range(model.nmesh)}
    robot_geoms = [g for b in robot for g in b["geoms"]]
    assert len(robot_geoms) == 49
    for g in robot_geoms:
        assert g["contype"] == 0 and g["group"] == 2
        assert g["type"] == "mesh" and g["mesh"] in mesh_names
    assert {g["mesh"] for g in robot_geoms} == mesh_names

    # Every qpos slot is owned by exactly one exported joint.
    widths = {"free": 7, "ball": 4, "slide": 1, "hinge": 1}
    covered = np.zeros(model.nq, dtype=int)
    for b in bodies:
        for j in b["joints"]:
            covered[j["qposadr"] : j["qposadr"] + widths[j["type"]]] += 1
    assert np.all(covered == 1)


@pytest.mark.parametrize("event_id", ALL_EVENTS)
def test_static_geoms_and_cameras(event_id: str) -> None:
    model = _model(event_id)
    static = export_static_geoms(model)
    cams = export_cameras(model)
    json.dumps([static, cams], allow_nan=False)
    assert static, "every event has a field of play"
    for g in static:
        assert g["type"] in GEOM_TYPES
        assert "contype" in g
    names = {g["name"] for g in static}
    bodies = {b["name"] for b in export_model(model)["bodies"]}
    if event_id == "triathlon":
        assert {"t1_rack_marker", "t2_rack_marker"} <= names
        assert "t1_bike_rack" not in bodies
    assert {c["name"] for c in cams} == {model.camera(i).name for i in range(model.ncam)}
    for c in cams:
        assert c["mode"] in {"fixed", "track", "trackcom", "targetbody", "targetbodycom"}
        assert len(c["pos"]) == 3 and len(c["quat"]) == 4 and c["fovy"] > 0
        if c["mode"].startswith("targetbody"):
            assert c["target"] in bodies


@pytest.mark.parametrize("event_id", ALL_EVENTS)
def test_static_geoms_are_world_placed(event_id: str) -> None:
    model = _model(event_id)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    for g in export_static_geoms(model):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g["name"])
        assert gid >= 0
        assert np.allclose(g["pos"], data.geom_xpos[gid], atol=1e-9)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, data.geom_xmat[gid])
        assert quat_angle(np.asarray(g["quat"]), q) < 1e-6


@pytest.mark.parametrize("event_id", ALL_EVENTS)
def test_exported_model_reproduces_mujoco_kinematics(event_id: str) -> None:
    """The header alone is enough for exact FK (what the web golden test relies on)."""
    model = _model(event_id)
    exported = export_model(model)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(3)
    for trial in range(3):
        qpos = model.qpos0.copy()
        if trial:
            qpos += rng.normal(scale=0.4, size=model.nq)
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        poses = forward_kinematics(exported, data.qpos)
        for b in exported["bodies"]:
            xpos, xquat = poses[b["id"]]
            assert np.allclose(xpos, data.xpos[b["id"]], atol=1e-9), b["name"]
            assert quat_angle(xquat, data.xquat[b["id"]]) < 1e-7, b["name"]
