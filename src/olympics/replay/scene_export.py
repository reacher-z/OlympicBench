"""Export a compiled ``MjModel`` into the `.olyr` header: model, static geoms, cameras.

Everything comes from the *compiled* model (``body_pos/body_quat``, ``jnt_pos/jnt_axis``,
``geom_*``): MuJoCo recenters mesh vertices at compile time and compensates in
``geom_pos/geom_quat``, so browser meshes built from ``mesh_vert`` line up only with these values.

Bodies
    ``id`` is the MuJoCo body id (so golden fixtures index ``xpos[id]`` directly) and ``parent``
    the MuJoCo parent id (0 = world). Ids are increasing (parent before child) but may skip
    static bodies. A body is exported when it moves (welded to a body with a joint) or its
    subtree holds a joint, so every exported body's parent is either the world or exported.
    ``role`` is ``robot`` for the Unitree G1 (the ``pelvis`` subtree) and ``equipment`` otherwise.

Joints
    ``{name, type, qposadr, axis, pos}`` in the body frame, plus ``ref`` (MuJoCo ``qpos0``) for
    hinge/slide joints: the joint rotates/translates by ``qpos[qposadr] - ref``.

Geoms
    ``{name, type, size[3], pos, quat, rgba, group, contype, conaffinity, mesh?, material?}``.
    ``size`` keeps MuJoCo's per-type meaning (box half-extents, capsule/cylinder
    ``[radius, half_length, 0]``, sphere ``[radius, 0, 0]``, plane ``[half_x, half_y, spacing]``).
    ``rgba`` is resolved the way MuJoCo renders it (material colour unless the geom overrides it).
    Robot bodies carry only their visual geoms (G1 ``visual`` class, group 2, no collisions);
    equipment and static geoms carry every visible geom (groups 0-2).
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

ROBOT_ROOT_BODY = "pelvis"
ROBOT_VISUAL_GROUP = 2
VISIBLE_GROUPS = (0, 1, 2)
_DEFAULT_GEOM_RGBA = (0.5, 0.5, 0.5, 1.0)

JOINT_TYPES = {
    int(mujoco.mjtJoint.mjJNT_FREE): "free",
    int(mujoco.mjtJoint.mjJNT_BALL): "ball",
    int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
    int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
}
GEOM_TYPES = {
    int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
    int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
}
CAMERA_MODES = {
    int(mujoco.mjtCamLight.mjCAMLIGHT_FIXED): "fixed",
    int(mujoco.mjtCamLight.mjCAMLIGHT_TRACK): "track",
    int(mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM): "trackcom",
    int(mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY): "targetbody",
    int(mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODYCOM): "targetbodycom",
}


def _vec(values: Any) -> list[float]:
    return [float(v) for v in np.asarray(values, dtype=np.float64).ravel()]


def _mat_to_quat(mat: np.ndarray) -> list[float]:
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.asarray(mat, dtype=np.float64).reshape(9))
    return _vec(quat)


def _name(model: mujoco.MjModel, obj: mujoco.mjtObj, idx: int) -> str:
    return mujoco.mj_id2name(model, obj, idx) or ""


def robot_body_ids(model: mujoco.MjModel) -> set[int]:
    """Body ids in the subtree rooted at the G1 ``pelvis``."""
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ROBOT_ROOT_BODY)
    if root < 0:
        return set()
    ids: set[int] = set()
    for b in range(1, model.nbody):
        r = b
        while r > 0 and r != root:
            r = int(model.body_parentid[r])
        if r == root:
            ids.add(b)
    return ids


def exported_body_ids(model: mujoco.MjModel) -> list[int]:
    """Bodies that move or whose subtree holds a joint, in MuJoCo (topological) order."""
    keep = np.zeros(model.nbody, dtype=bool)
    for b in range(1, model.nbody):
        if int(model.body_weldid[b]) != 0 or int(model.body_jntnum[b]) > 0:
            keep[b] = True
    # Static ancestors of a jointed body must stay so the parent chain is intact.
    for b in range(model.nbody - 1, 0, -1):
        if keep[b]:
            p = int(model.body_parentid[b])
            if p > 0:
                keep[p] = True
    return [b for b in range(1, model.nbody) if keep[b]]


def _geom_rgba(model: mujoco.MjModel, gid: int) -> list[float]:
    rgba = np.asarray(model.geom_rgba[gid], dtype=np.float64)
    matid = int(model.geom_matid[gid])
    if matid >= 0 and np.allclose(rgba, _DEFAULT_GEOM_RGBA):
        rgba = np.asarray(model.mat_rgba[matid], dtype=np.float64)
    return _vec(rgba)


def export_geom(
    model: mujoco.MjModel,
    gid: int,
    pos: Any | None = None,
    quat: Any | None = None,
) -> dict[str, Any] | None:
    """One geom in its body frame (or at the given world ``pos``/``quat``); None if unsupported."""
    gtype = GEOM_TYPES.get(int(model.geom_type[gid]))
    if gtype is None:
        return None
    mesh = None
    if gtype == "mesh":
        mesh = _name(model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[gid]))
    name = _name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or mesh or f"geom_{gid}"
    out: dict[str, Any] = {
        "name": name,
        "type": gtype,
        "size": _vec(model.geom_size[gid]),
        "pos": _vec(model.geom_pos[gid] if pos is None else pos),
        "quat": _vec(model.geom_quat[gid] if quat is None else quat),
        "rgba": _geom_rgba(model, gid),
        "group": int(model.geom_group[gid]),
        "contype": int(model.geom_contype[gid]),
        "conaffinity": int(model.geom_conaffinity[gid]),
    }
    if mesh is not None:
        out["mesh"] = mesh
    matid = int(model.geom_matid[gid])
    if matid >= 0:
        out["material"] = _name(model, mujoco.mjtObj.mjOBJ_MATERIAL, matid)
    return out


def _export_joint(model: mujoco.MjModel, jid: int) -> dict[str, Any]:
    jtype = JOINT_TYPES[int(model.jnt_type[jid])]
    adr = int(model.jnt_qposadr[jid])
    out: dict[str, Any] = {
        "name": _name(model, mujoco.mjtObj.mjOBJ_JOINT, jid),
        "type": jtype,
        "qposadr": adr,
        "axis": _vec(model.jnt_axis[jid]),
        "pos": _vec(model.jnt_pos[jid]),
    }
    if jtype in ("hinge", "slide"):
        out["ref"] = float(model.qpos0[adr])
    return out


def export_model(model: mujoco.MjModel) -> dict[str, Any]:
    """Kinematic tree + visual geoms of every moving body (robot and equipment)."""
    robot = robot_body_ids(model)
    geoms_by_body: dict[int, list[int]] = {}
    for gid in range(model.ngeom):
        geoms_by_body.setdefault(int(model.geom_bodyid[gid]), []).append(gid)

    bodies: list[dict[str, Any]] = []
    for b in exported_body_ids(model):
        is_robot = b in robot
        geoms = []
        for gid in geoms_by_body.get(b, []):
            group = int(model.geom_group[gid])
            if is_robot and group != ROBOT_VISUAL_GROUP:
                continue
            if not is_robot and group not in VISIBLE_GROUPS:
                continue
            g = export_geom(model, gid)
            if g is not None:
                geoms.append(g)
        jadr, jnum = int(model.body_jntadr[b]), int(model.body_jntnum[b])
        bodies.append(
            {
                "id": b,
                "name": _name(model, mujoco.mjtObj.mjOBJ_BODY, b),
                "parent": int(model.body_parentid[b]),
                "pos": _vec(model.body_pos[b]),
                "quat": _vec(model.body_quat[b]),
                "joints": [_export_joint(model, j) for j in range(jadr, jadr + jnum)],
                "geoms": geoms,
                "role": "robot" if is_robot else "equipment",
            }
        )
    return {"nq": int(model.nq), "nbody": int(model.nbody), "bodies": bodies}


def export_static_geoms(model: mujoco.MjModel) -> list[dict[str, Any]]:
    """Visible geoms that never move (world body and static bodies), in world coordinates."""
    moving = set(exported_body_ids(model))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    out: list[dict[str, Any]] = []
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) in moving:
            continue
        if int(model.geom_group[gid]) not in VISIBLE_GROUPS:
            continue
        g = export_geom(model, gid, pos=data.geom_xpos[gid], quat=_mat_to_quat(data.geom_xmat[gid]))
        if g is not None:
            out.append(g)
    return out


def export_cameras(model: mujoco.MjModel) -> list[dict[str, Any]]:
    """Named MuJoCo cameras.

    ``fixed``/``targetbody``: ``pos``/``quat`` are in the frame of ``body`` (world when
    ``body == "world"``); a ``targetbody`` camera then turns to look at ``target``.
    ``track``: ``pos`` is a world-frame offset from ``body``'s position and ``quat`` a fixed world
    orientation (MuJoCo ``cam_pos0``/``cam_mat0``). ``trackcom`` is the same about the subtree COM.
    MuJoCo cameras look along their local -Z with +Y up.
    """
    out: list[dict[str, Any]] = []
    for cid in range(model.ncam):
        mode = CAMERA_MODES.get(int(model.cam_mode[cid]), "fixed")
        body = int(model.cam_bodyid[cid])
        if mode == "track":
            pos, quat = _vec(model.cam_pos0[cid]), _mat_to_quat(model.cam_mat0[cid])
        elif mode == "trackcom":
            pos, quat = _vec(model.cam_poscom0[cid]), _mat_to_quat(model.cam_mat0[cid])
        else:
            pos, quat = _vec(model.cam_pos[cid]), _vec(model.cam_quat[cid])
        cam: dict[str, Any] = {
            "name": _name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid),
            "mode": mode,
            "body": _name(model, mujoco.mjtObj.mjOBJ_BODY, body) if body > 0 else "world",
            "pos": pos,
            "quat": quat,
            "fovy": float(model.cam_fovy[cid]),
        }
        target = int(model.cam_targetbodyid[cid])
        if mode.startswith("targetbody") and target >= 0:
            cam["target"] = _name(model, mujoco.mjtObj.mjOBJ_BODY, target)
        out.append(cam)
    return out
