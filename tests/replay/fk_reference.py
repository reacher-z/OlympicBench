"""Pure-numpy forward kinematics over an exported `.olyr` model (the algorithm the web FK mirrors).

Follows MuJoCo `mj_kinematics`: a body with a single free joint takes its pose straight from
qpos; otherwise the body frame is parent ∘ (pos, quat) and each joint is applied in order
(slide: translate along the world axis; hinge/ball: rotate about the joint anchor).
"""

from __future__ import annotations

import numpy as np


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.array([0.0, *v])
    qc = np.array([q[0], -q[1], -q[2], -q[3]])
    return quat_mul(quat_mul(q, qv), qc)[1:]


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    h = 0.5 * angle
    return np.array([np.cos(h), *(np.sin(h) * axis)])


def normalize(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q)


def forward_kinematics(model: dict, qpos: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return {body_id: (xpos, xquat)} for every exported body."""
    qpos = np.asarray(qpos, dtype=np.float64)
    poses: dict[int, tuple[np.ndarray, np.ndarray]] = {0: (np.zeros(3), np.array([1.0, 0, 0, 0]))}
    for body in model["bodies"]:
        joints = body["joints"]
        if len(joints) == 1 and joints[0]["type"] == "free":
            a = joints[0]["qposadr"]
            poses[body["id"]] = (qpos[a : a + 3].copy(), normalize(qpos[a + 3 : a + 7]))
            continue
        ppos, pquat = poses[body["parent"]]
        xpos = ppos + quat_rot(pquat, np.asarray(body["pos"], dtype=np.float64))
        xquat = quat_mul(pquat, np.asarray(body["quat"], dtype=np.float64))
        for jnt in joints:
            a = jnt["qposadr"]
            jpos = np.asarray(jnt["pos"], dtype=np.float64)
            jaxis = np.asarray(jnt["axis"], dtype=np.float64)
            xanchor = xpos + quat_rot(xquat, jpos)
            if jnt["type"] == "slide":
                xpos = xpos + quat_rot(xquat, jaxis) * (qpos[a] - jnt.get("ref", 0.0))
                continue
            if jnt["type"] == "ball":
                qloc = normalize(qpos[a : a + 4])
            elif jnt["type"] == "hinge":
                qloc = axis_angle(jaxis, qpos[a] - jnt.get("ref", 0.0))
            else:
                raise ValueError(f"free joint must be the only joint of its body: {body['name']}")
            xquat = quat_mul(xquat, qloc)
            xpos = xanchor - quat_rot(xquat, jpos)
        poses[body["id"]] = (xpos, normalize(xquat))
    return poses


def quat_angle(a: np.ndarray, b: np.ndarray) -> float:
    d = abs(float(np.dot(normalize(a), normalize(b))))
    return 2.0 * float(np.arccos(min(1.0, d)))
