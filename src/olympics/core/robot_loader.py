"""Unitree G1 (with Dex3 hands, 43 DoF) MuJoCo Menagerie loader and observation helpers."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parents[1]
G1_ASSETS = Path("assets/menagerie/unitree_g1")
G1_MENAGERIE_DIR = PACKAGE_DIR / G1_ASSETS
if not G1_MENAGERIE_DIR.is_dir():  # Editable source checkout
    G1_MENAGERIE_DIR = PACKAGE_DIR.parents[1] / G1_ASSETS
G1_WITH_HANDS_XML = G1_MENAGERIE_DIR / "g1_with_hands.xml"

G1_NU = 43
G1_BODY_ACTUATOR_INDICES = list(range(22)) + list(range(29, 36))
G1_LEFT_HAND_INDICES = list(range(22, 29))
G1_RIGHT_HAND_INDICES = list(range(36, 43))


def yaw_to_quat(yaw_rad: float) -> np.ndarray:
    """Convert a Z-axis yaw angle (rad) to MuJoCo [w, x, y, z] quaternion."""
    half = 0.5 * yaw_rad
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def load_g1_spec(
    add_palm_sites: bool = True,
    add_head_site: bool = True,
    add_ego_camera: bool = True,
) -> mujoco.MjSpec:
    """Load the pinned Unitree G1 (with Dex3 hands) MjSpec with clean sites & defaults.

    Events should call this in `build_spec(seed)` and add arena geometry, cameras,
    lights, equipment bodies, and optional equality constraints onto the returned spec.
    """
    if not G1_WITH_HANDS_XML.exists():
        raise FileNotFoundError(
            f"Missing MuJoCo Menagerie asset: {G1_WITH_HANDS_XML}. "
            "Run Phase 0 asset setup first."
        )
    spec = mujoco.MjSpec.from_file(str(G1_WITH_HANDS_XML))

    # Ensure visual offscreen buffer is large enough for 720p rendering
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, 1280)
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, 720)

    # Fix known upstream thumb keyframe overshoot in g1_with_hands.xml
    for key in spec.keys:
        if key.name == "stand":
            if len(key.ctrl) >= 38:
                key.ctrl[23] = min(float(key.ctrl[23]), 1.04)
                key.ctrl[37] = min(float(key.ctrl[37]), 1.04)
            if len(key.qpos) >= 45:
                # qpos offset is +7 (floating base) relative to joint/actuator indices
                key.qpos[7 + 23] = min(float(key.qpos[7 + 23]), 1.04)
                key.qpos[7 + 37] = min(float(key.qpos[7 + 37]), 1.04)

    if add_palm_sites:
        for side, body_name, pos in (
            ("right_palm", "right_wrist_yaw_link", [0.075, 0.0, -0.01]),
            ("left_palm", "left_wrist_yaw_link", [0.075, 0.0, -0.01]),
        ):
            body = spec.body(body_name)
            if body is not None:
                s = body.add_site()
                s.name = side
                s.pos = pos
                s.size = [0.015, 0.015, 0.015]
                s.rgba = [0.1, 0.9, 0.2, 0.0]

    if add_head_site:
        torso = spec.body("torso_link")
        if torso is not None:
            s = torso.add_site()
            s.name = "head_top"
            s.pos = [0.0, 0.0, 0.48]
            s.size = [0.02, 0.02, 0.02]
            s.rgba = [0.9, 0.2, 0.2, 0.0]

    if add_ego_camera:
        torso = spec.body("torso_link")
        if torso is not None:
            # Mounted just in front of the Unitree G1 head visor (+X forward, pitched 12 deg down)
            cam = torso.add_camera()
            cam.name = "ego_head"
            cam.pos = [0.095, 0.0, 0.40]
            cam.fovy = 65.0
            pitch = math.radians(12.0)
            z_cam = np.array([-math.cos(pitch), 0.0, math.sin(pitch)], dtype=np.float64)
            x_cam = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            y_cam = np.cross(z_cam, x_cam)
            rot_mat = np.column_stack([x_cam, y_cam, z_cam]).reshape(9)
            quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quat, rot_mat)
            cam.quat = quat

    return spec


def get_g1_stand_ctrl(model: mujoco.MjModel) -> np.ndarray:
    """Return the clamped 43-dim default standing actuator target for G1."""
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if key_id >= 0:
        ctrl = model.key_ctrl[key_id, :G1_NU].copy()
    else:
        ctrl = np.zeros(G1_NU, dtype=np.float64)
    low = model.actuator_ctrlrange[:G1_NU, 0]
    high = model.actuator_ctrlrange[:G1_NU, 1]
    return np.clip(ctrl, low, high)


def reset_g1_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    xy: tuple[float, float] = (0.0, 0.0),
    z: float = 0.793,
    yaw: float = 0.0,
    joint_noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> None:
    """Reset G1 to its standing pose at `(xy, z, yaw)` with clamped joint/ctrl targets."""
    mujoco.mj_resetData(model, data)
    stand_ctrl = get_g1_stand_ctrl(model)

    # Set floating base pose (first 7 qpos belong to G1 pelvis freejoint)
    data.qpos[0] = float(xy[0])
    data.qpos[1] = float(xy[1])
    data.qpos[2] = float(z)
    data.qpos[3:7] = yaw_to_quat(yaw)

    # Set 43 joint angles from stand ctrl (clamped to joint limits)
    q_joints = stand_ctrl.copy()
    if joint_noise_std > 0.0 and rng is not None:
        q_joints = q_joints + rng.normal(0.0, joint_noise_std, size=G1_NU)
    low = model.actuator_ctrlrange[:G1_NU, 0]
    high = model.actuator_ctrlrange[:G1_NU, 1]
    q_joints = np.clip(q_joints, low, high)

    data.qpos[7 : 7 + G1_NU] = q_joints
    data.qvel[:] = 0.0
    data.ctrl[:G1_NU] = q_joints


def get_g1_base_obs(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
    """Extract standardized, strictly legal proprioceptive observations for G1."""
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    lfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
    rfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
    lpalm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_palm")
    rpalm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")

    obs: dict[str, np.ndarray] = {
        "time": np.array([data.time], dtype=np.float64),
        "root_pos": data.qpos[0:3].copy(),
        "root_quat": data.qpos[3:7].copy(),
        "root_linvel": data.qvel[0:3].copy(),
        "root_angvel": data.qvel[3:6].copy(),
        "joint_pos": data.qpos[7 : 7 + G1_NU].copy(),
        "joint_vel": data.qvel[6 : 6 + G1_NU].copy(),
        "pelvis_pos": data.xpos[pelvis_id].copy() if pelvis_id >= 0 else np.zeros(3),
        "torso_pos": data.xpos[torso_id].copy() if torso_id >= 0 else np.zeros(3),
        "torso_xmat": data.xmat[torso_id].copy() if torso_id >= 0 else np.eye(3).reshape(-1),
        "left_foot_pos": data.site_xpos[lfoot_id].copy() if lfoot_id >= 0 else np.zeros(3),
        "right_foot_pos": data.site_xpos[rfoot_id].copy() if rfoot_id >= 0 else np.zeros(3),
        "left_palm_pos": data.site_xpos[lpalm_id].copy() if lpalm_id >= 0 else np.zeros(3),
        "right_palm_pos": data.site_xpos[rpalm_id].copy() if rpalm_id >= 0 else np.zeros(3),
    }
    if model.nsensordata > 0:
        obs["imu_sensors"] = data.sensordata.copy()
    return obs


def add_standard_stadium_lighting(spec: mujoco.MjSpec) -> None:
    """Add bright, clean stadium directional lighting and skybox texture to a spec."""
    sky = spec.add_texture()
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = [0.45, 0.72, 0.96]
    sky.rgb2 = [0.85, 0.92, 0.98]
    sky.width = 512
    sky.height = 512

    light = spec.worldbody.add_light()
    light.name = "stadium_sun"
    light.pos = [10.0, -15.0, 25.0]
    light.dir = [-0.3, 0.4, -0.85]
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.diffuse = [0.85, 0.85, 0.82]
    light.specular = [0.25, 0.25, 0.25]

    fill = spec.worldbody.add_light()
    fill.name = "stadium_fill"
    fill.pos = [-15.0, 15.0, 18.0]
    fill.dir = [0.4, -0.4, -0.8]
    fill.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    fill.diffuse = [0.35, 0.38, 0.42]
    fill.castshadow = False


def add_lookat_camera(
    spec: mujoco.MjSpec,
    name: str,
    pos: tuple[float, float, float],
    target: tuple[float, float, float] = (0.0, 0.0, 1.0),
    fovy: float = 48.0,
    targetbody: str | None = None,
) -> mujoco.MjsCamera:
    """Add a camera at `pos` looking smoothly at `target` (or tracking `targetbody`)."""
    cam = spec.worldbody.add_camera()
    cam.name = name
    cam.pos = list(pos)
    cam.fovy = float(fovy)
    if targetbody is not None:
        cam.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
        cam.targetbody = targetbody
        return cam

    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    forward = t - p
    fnorm = float(np.linalg.norm(forward))
    if fnorm < 1e-6:
        forward = np.array([1.0, 0.0, 0.0])
    else:
        forward = forward / fnorm
    z_axis = -forward  # MuJoCo cameras look along -Z
    up_ref = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(up_ref, z_axis)
    x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-12)
    y_axis = np.cross(z_axis, x_axis)
    mat = np.column_stack([x_axis, y_axis, z_axis]).reshape(9)
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, mat)
    cam.quat = quat
    return cam
