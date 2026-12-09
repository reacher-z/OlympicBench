"""Generate the synthetic web test fixtures from tiny hand-written MJCF models.

Outputs (next to this file):
  synthetic_golden.json  - FK golden: model + qpos + MuJoCo xpos/xquat at 5 frames.
                           Exercises free, ball, hinge, slide, multi-joint bodies,
                           off-center joint anchors, rotated body frames, jointless children.
  synthetic_replay.olyr  - a small .olyr v1 replay of a primitive stick walker plus a
                           thrown ball (equipment) for decode tests and generic-scene shots.

Run from the repository root:
  PYTHONPATH=src .venv/bin/python web/test/fixtures/gen_synthetic.py
"""

from __future__ import annotations

import gzip
import json
import math
import struct
from pathlib import Path

import mujoco
import numpy as np

OUT = Path(__file__).resolve().parent

GEOM_TYPES = {
    mujoco.mjtGeom.mjGEOM_PLANE: "plane",
    mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
    mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule",
    mujoco.mjtGeom.mjGEOM_ELLIPSOID: "ellipsoid",
    mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
    mujoco.mjtGeom.mjGEOM_BOX: "box",
    mujoco.mjtGeom.mjGEOM_MESH: "mesh",
}
JOINT_TYPES = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}


def _f(a) -> list[float]:
    return [float(x) for x in np.asarray(a).ravel()]


def export_geom(m: mujoco.MjModel, g: int) -> dict:
    out = {
        "name": m.geom(g).name,
        "type": GEOM_TYPES[int(m.geom_type[g])],
        "size": _f(m.geom_size[g]),
        "pos": _f(m.geom_pos[g]),
        "quat": _f(m.geom_quat[g]),
        "rgba": _f(m.geom_rgba[g]),
        "group": int(m.geom_group[g]),
        "contype": int(m.geom_contype[g]),
    }
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        out["mesh"] = m.mesh(int(m.geom_dataid[g])).name
    return out


def export_model(m: mujoco.MjModel, equipment: set[str]) -> dict:
    bodies = []
    for b in range(1, m.nbody):
        joints = []
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            joints.append(
                {
                    "type": JOINT_TYPES[int(m.jnt_type[j])],
                    "qposadr": int(m.jnt_qposadr[j]),
                    "axis": _f(m.jnt_axis[j]),
                    "pos": _f(m.jnt_pos[j]),
                }
            )
        geoms = [export_geom(m, g) for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        root_name = m.body(int(m.body_rootid[b])).name
        bodies.append(
            {
                "id": b,
                "name": m.body(b).name,
                "parent": int(m.body_parentid[b]),
                "pos": _f(m.body_pos[b]),
                "quat": _f(m.body_quat[b]),
                "joints": joints,
                "geoms": geoms,
                "role": "equipment" if root_name in equipment else "robot",
            }
        )
    return {"nq": int(m.nq), "bodies": bodies}


def write_olyr(path: Path, header: dict, frames: np.ndarray) -> int:
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((-len(hb)) % 4)
    blob = b"OLYR" + struct.pack("<II", 1, len(hb)) + hb
    blob += np.ascontiguousarray(frames, dtype="<f4").tobytes()
    data = gzip.compress(blob, compresslevel=9, mtime=0)
    path.write_bytes(data)
    return len(data)


# --------------------------------------------------------------------------- golden FK

GOLDEN_XML = """
<mujoco model="synthetic_fk">
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="base" pos="0.1 -0.2 1.0" quat="0.9 0.1 0.3 -0.2">
      <freejoint name="root"/>
      <geom name="base_box" type="box" size="0.1 0.2 0.05" pos="0.01 0.02 0.03"
            quat="0.8 0.2 0.1 0.3"/>
      <body name="link1" pos="0.3 0.0 -0.1" quat="0.7 0.0 0.7 0.1">
        <joint name="h1" type="hinge" axis="0.3 0.5 0.8" pos="0.05 -0.02 0.1"/>
        <geom name="link1_cap" type="capsule" size="0.03 0.1" pos="0 0 0.05"/>
        <body name="link2" pos="0 0.2 0.1">
          <joint name="b1" type="ball" pos="0.0 0.01 -0.05"/>
          <geom name="link2_sph" type="sphere" size="0.04"/>
          <body name="link3" pos="0.1 0.1 0" quat="0.5 0.5 0.5 0.5">
            <joint name="s1" type="slide" axis="1 1 0" pos="0.2 0 0"/>
            <joint name="h2" type="hinge" axis="0 0 1" pos="0 0.05 0"/>
            <geom name="link3_cyl" type="cylinder" size="0.02 0.1" quat="0.6 0.8 0 0"/>
            <body name="tip" pos="0 0 0.2" quat="0.96 0 0.28 0">
              <geom name="tip_ell" type="ellipsoid" size="0.03 0.02 0.01"/>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="arm" pos="2 0 0.5" quat="0.92 0.38 0 0">
      <joint name="h3" type="hinge" axis="1 0 0" pos="0 0 0.2"/>
      <geom name="arm_box" type="box" size="0.05 0.05 0.2"/>
      <body name="welded" pos="0 0 0.3" quat="0.7 0 0 0.7">
        <geom name="welded_sph" type="sphere" size="0.05"/>
      </body>
    </body>
    <body name="swivel" pos="-1 1 0.4">
      <joint name="b2" type="ball" pos="0.1 0 0"/>
      <geom name="swivel_box" type="box" size="0.2 0.03 0.03" pos="0.2 0 0"/>
    </body>
  </worldbody>
</mujoco>
"""


def _mat2quat(mat) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(mat, dtype=np.float64))
    return _f(q)


def random_qpos(m: mujoco.MjModel, rng: np.random.Generator) -> np.ndarray:
    q = np.zeros(m.nq)
    for j in range(m.njnt):
        a = m.jnt_qposadr[j]
        t = int(m.jnt_type[j])
        if t == 0:
            q[a : a + 3] = rng.normal(0, 1.5, 3)
            quat = rng.normal(0, 1, 4)
            # deliberately unnormalized: FK must normalize like MuJoCo
            q[a + 3 : a + 7] = quat / np.linalg.norm(quat) * rng.uniform(0.8, 1.2)
        elif t == 1:
            quat = rng.normal(0, 1, 4)
            q[a : a + 4] = quat / np.linalg.norm(quat) * rng.uniform(0.8, 1.2)
        else:
            q[a] = rng.uniform(-2.5, 2.5)
    return q


def make_golden() -> None:
    m = mujoco.MjModel.from_xml_string(GOLDEN_XML)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(7)
    frames = []
    for k in range(5):
        q = m.qpos0.copy() if k == 0 else random_qpos(m, rng)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        frames.append(
            {
                "k": k,
                "qpos": _f(q),
                "xpos": [_f(p) for p in d.xpos],
                "xquat": [_f(p) for p in d.xquat],
                "geoms": {
                    m.geom(g).name: {"pos": _f(d.geom_xpos[g]), "quat": _mat2quat(d.geom_xmat[g])}
                    for g in range(m.ngeom)
                    if m.geom_bodyid[g] != 0
                },
            }
        )
    out = {"event": "synthetic", "model": export_model(m, equipment=set()), "frames": frames}
    (OUT / "synthetic_golden.json").write_text(json.dumps(out, indent=1) + "\n")


# --------------------------------------------------------------------------- replay

WALKER_XML = """
<mujoco model="synthetic_walker">
  <default>
    <geom contype="0" conaffinity="0" group="2" rgba="0.72 0.74 0.78 1"/>
  </default>
  <worldbody>
    <geom name="ground" type="plane" size="0 0 0.1" rgba="0.20 0.42 0.24 1"/>
    <geom name="track" type="box" pos="10 0 0.001" size="14 0.61 0.001"
          rgba="0.72 0.26 0.20 1"/>
    <geom name="line_left" type="box" pos="10 0.61 0.0022" size="14 0.025 0.0002"
          rgba="0.96 0.96 0.96 1"/>
    <geom name="line_right" type="box" pos="10 -0.61 0.0022" size="14 0.025 0.0002"
          rgba="0.96 0.96 0.96 1"/>
    <geom name="start_line" type="box" pos="0.0 0 0.0022" size="0.025 0.61 0.0002"
          rgba="0.96 0.96 0.96 1"/>
    <geom name="finish_line" type="box" pos="6.0 0 0.0022" size="0.025 0.61 0.0002"
          rgba="0.96 0.96 0.96 1"/>
    <geom name="finish_post" type="cylinder" pos="6.0 0.9 0.6" size="0.04 0.6"
          rgba="0.95 0.85 0.10 1"/>
    <camera name="broadcast" pos="3 -7 2.2" xyaxes="1 0 0 0 0.3 1" fovy="48"/>
    <body name="pelvis" pos="0 0 0.9">
      <freejoint name="root"/>
      <geom name="pelvis_g" type="box" size="0.08 0.13 0.06" rgba="0.30 0.32 0.36 1"/>
      <body name="torso" pos="0 0 0.08">
        <joint name="waist" type="hinge" axis="0 1 0"/>
        <geom name="torso_g" type="capsule" fromto="0 0 0.05 0 0 0.32" size="0.11"/>
        <body name="head" pos="0 0 0.5">
          <geom name="head_g" type="sphere" size="0.1" rgba="0.15 0.16 0.18 1"/>
          <geom name="visor_g" type="box" pos="0.08 0 0.01" size="0.025 0.07 0.03"
                rgba="0.1 0.6 0.9 1"/>
        </body>
        <body name="l_upper_arm" pos="0 0.19 0.30">
          <joint name="l_shoulder" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.24" size="0.04"/>
          <body name="l_forearm" pos="0 0 -0.26">
            <joint name="l_elbow" type="hinge" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0 0 -0.22" size="0.035"/>
          </body>
        </body>
        <body name="r_upper_arm" pos="0 -0.19 0.30">
          <joint name="r_shoulder" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.24" size="0.04"/>
          <body name="r_forearm" pos="0 0 -0.26">
            <joint name="r_elbow" type="hinge" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0 0 -0.22" size="0.035"/>
          </body>
        </body>
      </body>
      <body name="l_thigh" pos="0 0.09 -0.06">
        <joint name="l_hip" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.36" size="0.055"/>
        <body name="l_shin" pos="0 0 -0.38">
          <joint name="l_knee" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.34" size="0.045"/>
          <body name="l_foot" pos="0 0 -0.38">
            <joint name="l_ankle" type="hinge" axis="0 1 0"/>
            <geom name="l_foot_g" type="box" pos="0.04 0 -0.015" size="0.11 0.045 0.025"
                  rgba="0.15 0.16 0.18 1"/>
          </body>
        </body>
      </body>
      <body name="r_thigh" pos="0 -0.09 -0.06">
        <joint name="r_hip" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.36" size="0.055"/>
        <body name="r_shin" pos="0 0 -0.38">
          <joint name="r_knee" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.34" size="0.045"/>
          <body name="r_foot" pos="0 0 -0.38">
            <joint name="r_ankle" type="hinge" axis="0 1 0"/>
            <geom name="r_foot_g" type="box" pos="0.04 0 -0.015" size="0.11 0.045 0.025"
                  rgba="0.15 0.16 0.18 1"/>
          </body>
        </body>
      </body>
    </body>
    <body name="ball" pos="0.4 -0.3 0.11">
      <freejoint name="ball_root"/>
      <geom name="ball_g" type="sphere" size="0.11" rgba="0.95 0.55 0.10 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def make_replay() -> None:
    m = mujoco.MjModel.from_xml_string(WALKER_XML)
    d = mujoco.MjData(m)
    dt = 0.02
    n = 181  # 3.6 s
    t_gun = 0.4
    speed = 2.2

    def jadr(name: str) -> int:
        return int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)])

    foot_geoms = [
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n_) for n_ in ("l_foot_g", "r_foot_g")
    ]
    ball_adr = jadr("ball_root")
    frames = np.zeros((n, m.nq), dtype=np.float64)
    x = 0.0
    finish_t = None
    for k in range(n):
        t = k * dt
        run = max(0.0, t - t_gun)
        ramp = min(1.0, run / 0.6)
        phase = 2 * math.pi * 1.9 * run
        q = m.qpos0.copy()
        x_prev = x
        x = speed * (run - 0.3 * (1 - math.exp(-run / 0.3))) if run > 0 else 0.0
        q[0], q[1] = x, 0.0
        lean = 0.12 * ramp
        q[3:7] = [math.cos(lean / 2), 0.0, math.sin(lean / 2), 0.0]
        crouch = 0.25 * (1 - ramp) if t > t_gun - 0.3 else 0.0
        q[jadr("waist")] = 0.1 * ramp
        for side, sgn in (("l", 1.0), ("r", -1.0)):
            s = math.sin(phase) * sgn
            q[jadr(f"{side}_hip")] = -0.65 * ramp * s - crouch
            q[jadr(f"{side}_knee")] = 0.9 * ramp * max(0.0, -math.cos(phase) * sgn) + 2 * crouch
            q[jadr(f"{side}_ankle")] = -0.2 * ramp * s - crouch
            q[jadr(f"{side}_shoulder")] = 0.8 * ramp * s
            q[jadr(f"{side}_elbow")] = -1.1 * ramp - 0.2
        # ball: tossed at the gun, parabolic arc, then rests
        tb = max(0.0, t - t_gun)
        bx = 0.4 + 3.0 * min(tb, 1.1)
        bz = 0.11 + max(0.0, 5.4 * min(tb, 1.1) - 4.905 * min(tb, 1.1) ** 2)
        q[ball_adr : ball_adr + 3] = [bx, -0.3, bz]
        spin = 6.0 * min(tb, 1.1)
        q[ball_adr + 3 : ball_adr + 7] = [math.cos(spin / 2), 0.0, math.sin(spin / 2), 0.0]
        # rest the lowest foot on the ground
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        lowest = min(
            float(d.geom_xpos[g][2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g])
            for g in foot_geoms
        )
        q[2] -= lowest
        frames[k] = q
        if finish_t is None and x >= 6.0 > x_prev:
            finish_t = t - (x - 6.0) / max(1e-6, (x - x_prev) / dt)

    header = {
        "format": "olyr",
        "version": 1,
        "event": {
            "id": "synthetic",
            "name": "Synthetic Dash",
            "category": "track",
            "unit": "s",
            "higher_is_better": False,
        },
        "seed": 0,
        "agent": {
            "id": "synthetic-walker",
            "display_name": "Synthetic Walker",
            "provider": "baseline",
            "policy_name": "gen_synthetic.py",
            "source": "baseline",
            "preview": True,
        },
        "result": {
            "valid": True,
            "raw_score": round(float(finish_t - t_gun), 3),
            "medal": "PARTICIPANT",
            "normalized_score": None,
            "fouls": [],
            "metrics": {"finish_time": float(finish_t)},
        },
        "timing": {"dt": dt, "n_frames": n, "t0": 0.0},
        "sync": {"t_start": 0.0, "t_gun": t_gun},
        "marks": [
            {"t": t_gun, "kind": "gun"},
            {"t": float(finish_t), "kind": "finish", "pos": [6.0, 0.0, 0.0],
             "value": round(float(finish_t - t_gun), 3)},
        ],
        "model": export_model(m, equipment={"ball"}),
        "static_geoms": [export_geom(m, g) for g in range(m.ngeom) if m.geom_bodyid[g] == 0],
        "cameras": [
            {
                "name": m.camera(c).name,
                "pos": _f(m.cam_pos[c]),
                "quat": _f(m.cam_quat[c]),
                "fovy": float(m.cam_fovy[c]),
                "mode": "fixed",
            }
            for c in range(m.ncam)
        ],
        "physics": {},
    }
    nbytes = write_olyr(OUT / "synthetic_replay.olyr", header, frames.astype(np.float32))
    print(f"synthetic_replay.olyr: {n} frames x nq={m.nq}, {nbytes} bytes gz")


if __name__ == "__main__":
    make_golden()
    make_replay()
    print("wrote", OUT)
