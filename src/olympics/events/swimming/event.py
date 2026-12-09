"""Olympic Swimming (25m Freestyle Sprint) event for OlympicBench."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import HydrodynamicsHook
from olympics.core.robot_loader import (
    G1_NU,
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
)

POOL_LENGTH = 25.0  # Official short-course 25m pool (x = 0.0 to x = 25.0)
LANE_WIDTH = 2.5  # Official 2.5m lane width (y in [-1.25, +1.25])
LANE_HALF_WIDTH = LANE_WIDTH * 0.5
WATER_Z = 1.40  # Water surface height above pool floor (z = 0.0)
START_WALL_X = -0.30
START_X = 0.80  # Initial prone pelvis X position
START_Z = 1.35  # Initial prone pelvis Z position near water surface
BOTTOM_FOUL_Z = 0.25  # Pool-bottom push/walk foul height threshold
FINISH_GLIDE_S = 0.25  # Brief post-touch glide before terminating replay
FOUL_TERMINATE_DELAY_S = 0.35  # Brief post-foul window before terminating


def _prone_quat_with_yaw(yaw_rad: float) -> np.ndarray:
    """Return [w, x, y, z] quaternion for prone face-down along +X with small world-Z yaw."""
    cy = math.cos(0.5 * yaw_rad)
    sy = math.sin(0.5 * yaw_rad)
    cp = math.cos(math.pi * 0.25)
    sp = math.sin(math.pi * 0.25)
    # q_yaw(Z) * q_pitch(+pi/2 about Y)
    return np.array([cy * cp, -sy * sp, cy * sp, sy * cp], dtype=np.float64)


class SwimmingEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="swimming",
        name="25m Freestyle Swimming",
        category="aquatics",
        unit="s",
        higher_is_better=False,
        max_episode_seconds=45.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=26.5,
        silver_threshold=20.5,
        gold_threshold=17.5,
        world_record_anchor=10.44,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) 25m Olympic freestyle swimming sprint "
            "with buoyancy, paddle/fin hydrodynamics, lane boundaries, bottom-walk "
            "foul detection, and finish touch-pad timing."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.current_vec: np.ndarray = np.zeros(3, dtype=np.float64)
        self.hydro = HydrodynamicsHook(
            water_z=WATER_Z,
            water_x_range=(-0.5, 25.5),
            water_y_range=(-2.0, 2.0),
            water_density=10.0,
            buoyancy_ratio=1.12,
            linear_damping=0.06,
            angular_damping=0.80,
            current_vec=(0.0, 0.0, 0.0),
        )
        self.finish_time: float | None = None
        self.first_foul_time: float | None = None
        self.max_x: float = START_X
        self.max_abs_y: float = 0.0
        self.min_body_z: float = START_Z

        # Cached MuJoCo IDs populated on reset for fast substep evaluation
        self._torso_id: int = -1
        self._pelvis_id: int = -1
        self._lelbow_id: int = -1
        self._relbow_id: int = -1
        self._lwrist_id: int = -1
        self._rwrist_id: int = -1
        self._lankle_id: int = -1
        self._rankle_id: int = -1
        self._lpalm_sid: int = -1
        self._rpalm_sid: int = -1
        self._head_sid: int = -1

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        # Pool floor plane at z = 0.0 (tiled aquatic center blue)
        floor = spec.worldbody.add_geom()
        floor.name = "pool_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [35.0, 12.0, 0.1]
        floor.rgba = [0.66, 0.85, 0.95, 1.0]
        floor.friction = [0.85, 0.01, 0.001]

        # Classic dark-blue bottom lane T-lines (center lane + neighbor lanes)
        for lane_idx, y_center in enumerate((-2.5, 0.0, 2.5)):
            t_line = spec.worldbody.add_geom()
            t_line.name = f"bottom_lane_line_{lane_idx}"
            t_line.type = mujoco.mjtGeom.mjGEOM_BOX
            t_line.size = [10.7, 0.11, 0.004]
            t_line.pos = [12.5, y_center, 0.004]
            t_line.rgba = [0.06, 0.16, 0.36, 1.0]
            t_line.contype = 0
            t_line.conaffinity = 0

            for end_name, end_x in (("start", 1.8), ("finish", 23.2)):
                t_bar = spec.worldbody.add_geom()
                t_bar.name = f"bottom_tbar_{lane_idx}_{end_name}"
                t_bar.type = mujoco.mjtGeom.mjGEOM_BOX
                t_bar.size = [0.11, 0.48, 0.004]
                t_bar.pos = [end_x, y_center, 0.004]
                t_bar.rgba = [0.06, 0.16, 0.36, 1.0]
                t_bar.contype = 0
                t_bar.conaffinity = 0

        # Pool side walls & tiled deck borders at y = +/-4.5m
        for side_name, sign in (("left", 1.0), ("right", -1.0)):
            deck = spec.worldbody.add_geom()
            deck.name = f"pool_deck_{side_name}"
            deck.type = mujoco.mjtGeom.mjGEOM_BOX
            deck.size = [14.0, 1.2, 0.82]
            deck.pos = [12.35, sign * 5.2, 0.82]
            deck.rgba = [0.86, 0.89, 0.92, 1.0]

            # Coping stripe along pool edge
            coping = spec.worldbody.add_geom()
            coping.name = f"pool_coping_{side_name}"
            coping.type = mujoco.mjtGeom.mjGEOM_BOX
            coping.size = [13.2, 0.14, 0.04]
            coping.pos = [12.35, sign * 4.05, 1.66]
            coping.rgba = [0.18, 0.40, 0.68, 1.0]
            coping.contype = 0
            coping.conaffinity = 0

        # Start wall at x = -0.30 and starting block platform
        start_wall = spec.worldbody.add_geom()
        start_wall.name = "start_wall"
        start_wall.type = mujoco.mjtGeom.mjGEOM_BOX
        start_wall.size = [0.55, 5.2, 0.82]
        start_wall.pos = [START_WALL_X - 0.55, 0.0, 0.82]
        start_wall.rgba = [0.85, 0.88, 0.92, 1.0]

        start_block = spec.worldbody.add_geom()
        start_block.name = "start_block"
        start_block.type = mujoco.mjtGeom.mjGEOM_BOX
        start_block.size = [0.28, 0.28, 0.16]
        start_block.pos = [START_WALL_X - 0.30, 0.0, 1.80]
        start_block.rgba = [0.15, 0.32, 0.58, 1.0]
        start_block.contype = 0
        start_block.conaffinity = 0

        # Finish wall behind touch-pad (front face at x = 25.13m so sites at x >= 25.0m touch cleanly)
        finish_wall = spec.worldbody.add_geom()
        finish_wall.name = "finish_wall"
        finish_wall.type = mujoco.mjtGeom.mjGEOM_BOX
        finish_wall.size = [0.55, 5.2, 0.82]
        finish_wall.pos = [POOL_LENGTH + 0.68, 0.0, 0.82]
        finish_wall.rgba = [0.85, 0.88, 0.92, 1.0]

        # Official Olympic yellow electronic touch-pad at x = 25.0m finish wall
        touch_pad = spec.worldbody.add_geom()
        touch_pad.name = "finish_touch_pad"
        touch_pad.type = mujoco.mjtGeom.mjGEOM_BOX
        touch_pad.size = [0.025, 1.12, 0.36]
        touch_pad.pos = [POOL_LENGTH + 0.105, 0.0, 1.32]
        touch_pad.rgba = [0.98, 0.84, 0.10, 1.0]

        touch_stripe = spec.worldbody.add_geom()
        touch_stripe.name = "finish_touch_stripe"
        touch_stripe.type = mujoco.mjtGeom.mjGEOM_BOX
        touch_stripe.size = [0.008, 1.04, 0.06]
        touch_stripe.pos = [POOL_LENGTH + 0.076, 0.0, 1.32]
        touch_stripe.rgba = [0.10, 0.10, 0.12, 1.0]
        touch_stripe.contype = 0
        touch_stripe.conaffinity = 0

        # Translucent blue water surface plane (non-colliding visual surface at z = 1.40m)
        water = spec.worldbody.add_geom()
        water.name = "water_surface"
        water.type = mujoco.mjtGeom.mjGEOM_BOX
        water.size = [(POOL_LENGTH - START_WALL_X) * 0.5, 4.0, 0.008]
        water.pos = [(POOL_LENGTH + START_WALL_X) * 0.5, 0.0, WATER_Z]
        water.rgba = [0.08, 0.56, 0.88, 0.38]
        water.contype = 0
        water.conaffinity = 0

        # Floating red/white lane divider ropes at y = +/-1.25m (and outer ropes at +/-3.75m)
        rope_len = POOL_LENGTH - START_WALL_X
        rope_mid_x = 0.5 * (POOL_LENGTH + START_WALL_X)
        rot_x_quat = [math.cos(math.pi * 0.25), 0.0, math.sin(math.pi * 0.25), 0.0]

        for rope_idx, y_rope in enumerate((-3.75, -LANE_HALF_WIDTH, LANE_HALF_WIDTH, 3.75)):
            line = spec.worldbody.add_geom()
            line.name = f"lane_rope_cable_{rope_idx}"
            line.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            line.size = [0.015, rope_len * 0.5, 0.0]
            line.pos = [rope_mid_x, y_rope, WATER_Z]
            line.quat = rot_x_quat
            line.rgba = [0.92, 0.92, 0.95, 1.0]
            line.contype = 0
            line.conaffinity = 0

            # Alternating red/white buoys along the lane dividers (solid red in 5m end zones)
            is_inner = abs(abs(y_rope) - LANE_HALF_WIDTH) < 0.1
            step_m = 0.5 if is_inner else 1.0
            n_buoys = int(POOL_LENGTH / step_m)
            for k in range(n_buoys):
                bx = (k + 0.5) * step_m
                in_end_zone = bx <= 5.0 or bx >= (POOL_LENGTH - 5.0)
                is_red = in_end_zone or (k % 2 == 0)
                buoy = spec.worldbody.add_geom()
                buoy.name = f"lane_buoy_{rope_idx}_{k}"
                buoy.type = mujoco.mjtGeom.mjGEOM_CYLINDER
                buoy.size = [0.055 if is_inner else 0.045, step_m * 0.36, 0.0]
                buoy.pos = [bx, y_rope, WATER_Z]
                buoy.quat = rot_x_quat
                buoy.rgba = [0.90, 0.14, 0.14, 1.0] if is_red else [0.96, 0.97, 0.99, 1.0]
                buoy.contype = 0
                buoy.conaffinity = 0

        # Distance flags overhead at x = 5.0m and x = 20.0m + deck distance markers
        for flag_x in (5.0, 20.0):
            for sname, sign in (("l", 1.0), ("r", -1.0)):
                pole = spec.worldbody.add_geom()
                pole.name = f"flag_pole_{int(flag_x)}_{sname}"
                pole.type = mujoco.mjtGeom.mjGEOM_CYLINDER
                pole.size = [0.035, 1.0, 0.0]
                pole.pos = [flag_x, sign * 4.35, 2.55]
                pole.rgba = [0.75, 0.78, 0.82, 1.0]
                pole.contype = 0
                pole.conaffinity = 0

            wire = spec.worldbody.add_geom()
            wire.name = f"flag_wire_{int(flag_x)}"
            wire.type = mujoco.mjtGeom.mjGEOM_BOX
            wire.size = [0.012, 4.35, 0.012]
            wire.pos = [flag_x, 0.0, 3.45]
            wire.rgba = [0.22, 0.24, 0.28, 1.0]
            wire.contype = 0
            wire.conaffinity = 0

            for f_idx, fy in enumerate(np.linspace(-3.6, 3.6, 13)):
                pennant = spec.worldbody.add_geom()
                pennant.name = f"flag_pennant_{int(flag_x)}_{f_idx}"
                pennant.type = mujoco.mjtGeom.mjGEOM_BOX
                pennant.size = [0.012, 0.16, 0.16]
                pennant.pos = [flag_x, float(fy), 3.26]
                if f_idx % 3 == 0:
                    pennant.rgba = [0.90, 0.15, 0.15, 1.0]
                elif f_idx % 3 == 1:
                    pennant.rgba = [0.97, 0.97, 0.98, 1.0]
                else:
                    pennant.rgba = [0.98, 0.82, 0.12, 1.0]
                pennant.contype = 0
                pennant.conaffinity = 0

        for mark_x in (5.0, 10.0, 15.0, 20.0):
            for sname, sign in (("l", 1.0), ("r", -1.0)):
                marker = spec.worldbody.add_geom()
                marker.name = f"deck_mark_{int(mark_x)}_{sname}"
                marker.type = mujoco.mjtGeom.mjGEOM_BOX
                marker.size = [0.08, 0.35, 0.012]
                marker.pos = [mark_x, sign * 4.55, 1.65]
                marker.rgba = [0.95, 0.22, 0.18, 1.0] if mark_x in (5.0, 20.0) else [0.16, 0.36, 0.66, 1.0]
                marker.contype = 0
                marker.conaffinity = 0

        # Required cameras: broadcast (tracks swimmer along 25m pool), side, top
        add_lookat_camera(
            spec,
            "broadcast",
            pos=(12.5, -8.5, 4.8),
            target=(12.5, 0.0, 1.3),
            fovy=46.0,
            targetbody="torso_link",
        )
        add_lookat_camera(
            spec,
            "side",
            pos=(12.5, -10.5, 2.6),
            target=(12.5, 0.0, 1.25),
            fovy=50.0,
        )
        add_lookat_camera(
            spec,
            "top",
            pos=(12.5, 0.0, 18.5),
            target=(12.5, 0.0, 1.2),
            fovy=56.0,
        )

        return spec

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        rng = np.random.default_rng(seed + 4201)

        if seed == self.META.nominal_seed:
            self.current_vec = np.zeros(3, dtype=np.float64)
            dy = 0.0
            dyaw = 0.0
            j_noise = 0.0
        else:
            # Subtle deterministic pool current & start pose perturbation
            wx = float(rng.uniform(-0.10, 0.10))
            wy = float(rng.uniform(-0.03, 0.03))
            self.current_vec = np.array([wx, wy, 0.0], dtype=np.float64)
            dy = float(rng.uniform(-0.06, 0.06))
            dyaw = float(rng.uniform(-0.025, 0.025))
            j_noise = 0.008

        self.hydro = HydrodynamicsHook(
            water_z=WATER_Z,
            water_x_range=(-0.5, 25.5),
            water_y_range=(-2.0, 2.0),
            water_density=10.0,
            buoyancy_ratio=1.12,
            linear_damping=0.06,
            angular_damping=0.80,
            current_vec=(
                float(self.current_vec[0]),
                float(self.current_vec[1]),
                float(self.current_vec[2]),
            ),
        )

        reset_g1_pose(model, data, xy=(START_X, dy), z=START_Z, yaw=0.0)
        data.qpos[3:7] = _prone_quat_with_yaw(dyaw)

        # Clean streamlined horizontal start pose (arms extended clear of torso, legs straight)
        q_init = np.zeros(G1_NU, dtype=np.float64)
        for jname, val in (
            ("left_shoulder_roll_joint", 0.55),
            ("right_shoulder_roll_joint", -0.55),
            ("left_elbow_joint", 1.40),
            ("right_elbow_joint", 1.40),
        ):
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jname)
            if aid >= 0:
                q_init[aid] = val
        if j_noise > 0.0:
            q_init = q_init + rng.normal(0.0, j_noise, size=G1_NU)
        low = model.actuator_ctrlrange[:G1_NU, 0]
        high = model.actuator_ctrlrange[:G1_NU, 1]
        q_init = np.clip(q_init, low, high)

        data.qpos[7 : 7 + G1_NU] = q_init
        data.qvel[:] = 0.0
        data.ctrl[:G1_NU] = q_init

        # Cache MuJoCo body & site IDs
        self._torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._lelbow_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_elbow_link")
        self._relbow_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_elbow_link")
        self._lwrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
        self._rwrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self._lankle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self._rankle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self._lpalm_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_palm")
        self._rpalm_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")
        self._head_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "head_top")

        self.finish_time = None
        self.first_foul_time = None
        mujoco.mj_forward(model, data)
        self._start_reach_x = self._reach_x(data)
        self.max_x = self._start_reach_x
        self.max_abs_y = abs(dy)
        self.min_body_z = START_Z

    def _submersion(self, pos_z: float) -> float:
        depth = WATER_Z - pos_z
        if depth <= -0.06:
            return 0.0
        return float(np.clip((depth + 0.06) / 0.12, 0.0, 1.0))

    def _reach_x(self, data: mujoco.MjData) -> float:
        xs = [float(data.xpos[self._torso_id][0])]
        for sid in (self._lpalm_sid, self._rpalm_sid, self._head_sid):
            if sid >= 0:
                xs.append(float(data.site_xpos[sid][0]))
        return max(xs)

    def pre_substep(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        # 1. Core buoyancy, pool current, and hull drag via shared HydrodynamicsHook
        self.hydro.apply(model, data)

        # 2. Swimming-specific blade-element paddle drag, oscillating-fin kick thrust,
        #    and gentle hydrostatic metacentric stability (all strictly physical & policy-agnostic)
        r_torso = data.xmat[self._torso_id].reshape(3, 3)
        heading = r_torso[:, 2].copy()
        chest = r_torso[:, 0].copy()
        subm_torso = self._submersion(float(data.xipos[self._torso_id][2]))

        if subm_torso > 0.0:
            # Hydrostatic roll righting (dorsal lung buoyancy relative to spine)
            down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            desired_chest = down - float(np.dot(down, heading)) * heading
            dn = float(np.linalg.norm(desired_chest))
            if dn > 0.2:
                desired_chest /= dn
                data.xfrc_applied[self._torso_id, 3:6] += (
                    8.0 * subm_torso * np.cross(chest, desired_chest)
                )
            # Hydrostatic longitudinal pitch-righting moment: strong against pitching vertical nose-up
            # during deep underwater arm pulls, lighter nose-down so deliberate diving reaches pool floor
            h_horiz = np.array([heading[0], heading[1], 0.0], dtype=np.float64)
            hh = float(np.linalg.norm(h_horiz))
            if hh > 0.25:
                h_horiz /= hh
                k_pitch = 18.0 if heading[2] >= 0.0 else 2.0
                data.xfrc_applied[self._torso_id, 3:6] += (
                    k_pitch * subm_torso * np.cross(heading, h_horiz)
                )
            # Rotational fluid damping on heavy trunk bodies
            for bid, k_ang in ((self._torso_id, 4.5), (self._pelvis_id, 3.0)):
                subm = self._submersion(float(data.xipos[bid][2]))
                data.xfrc_applied[bid, 3:6] += -k_ang * subm * data.cvel[bid, 0:3]

        # Hand/forearm anisotropic blade-element paddle propulsion/drag using TRUE world-frame wrist velocity.
        # Sweeping a submerged hand backward (-heading) relative to the water produces real forward thrust
        # transmitted through the shoulder girdle to the trunk (scaled so G1's 25 Nm shoulder motors feel
        # realistic fluid loading without artificially stalling), while underwater forward sweep incurs drag
        # so above-water recovery (subm == 0) yields zero recovery drag.
        vel6 = np.zeros(6, dtype=np.float64)
        for sample_bid, apply_bid in (
            (self._lwrist_id, self._lelbow_id),
            (self._rwrist_id, self._relbow_id),
        ):
            subm = self._submersion(float(data.xipos[sample_bid][2]))
            if subm <= 0.0:
                continue
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, sample_bid, vel6, 0)
            v_rel = vel6[3:6] - self.current_vec
            v_along = float(np.dot(v_rel, heading))
            v_trans = v_rel - v_along * heading
            if v_along < 0.0:
                # Backward underwater power pull -> forward propulsive thrust (unsteady blade-element + added mass)
                v_pull = -v_along
                f_along = min(165.0, subm * (175.0 * v_pull + 270.0 * v_pull * v_pull))
            else:
                # Forward underwater motion -> hydrodynamic drag (feathered hand edge)
                f_along = -min(65.0, 40.0 * subm * v_along * v_along)
            f_trans = -8.0 * subm * v_trans
            fn_t = float(np.linalg.norm(f_trans))
            if fn_t > 20.0:
                f_trans = f_trans * (20.0 / fn_t)
            # 20% local limb fluid loading + 80% net shoulder-transmitted propulsive reaction on torso
            data.xfrc_applied[apply_bid, 0:3] += 0.20 * f_along * heading + f_trans
            data.xfrc_applied[self._torso_id, 0:3] += 0.80 * f_along * heading

        # Surface wave-making & quadratic hull drag on trunk (enforces realistic Froude hull-speed barrier)
        pel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, self._pelvis_id, pel6, 0)
        w_pel = pel6[0:3]
        v_pel = pel6[3:6]
        p_pel = data.xipos[self._pelvis_id]
        v_body_rel = v_pel - self.current_vec
        v_fwd = max(0.0, float(np.dot(v_body_rel, heading)))
        if subm_torso > 0.0 and v_fwd > 1e-4:
            # Quadratic form drag + cubic Froude surface-wave resistance above 1.55 m/s
            excess_v = max(0.0, v_fwd - 1.55)
            f_wave = subm_torso * (6.0 * v_fwd * v_fwd + 40.0 * excess_v * excess_v * excess_v)
            data.xfrc_applied[self._torso_id, 0:3] -= min(450.0, f_wave) * heading

        # Oscillating-fin foot kick hydrofoil thrust (Lighthill elongated-body propulsion with Strouhal slip decay)
        # Forward efficiency decays linearly to zero at the physical kick-only jet speed ceiling (1.40 m/s),
        # preventing high-frequency micro-chatter from beating coordinated freestyle arm-pull propulsion.
        v_kick_max = 1.40
        strouhal_slip = max(0.0, 1.0 - v_fwd / v_kick_max)
        if strouhal_slip > 0.0:
            for sample_bid in (self._lankle_id, self._rankle_id):
                pos = data.xipos[sample_bid]
                subm = self._submersion(float(pos[2]))
                if subm <= 0.0:
                    continue
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, sample_bid, vel6, 0)
                v_rigid = v_pel + np.cross(w_pel, pos - p_pel)
                v_kick = vel6[3:6] - v_rigid
                v_perp = v_kick - float(np.dot(v_kick, heading)) * heading
                v_perp_sq = float(np.dot(v_perp, v_perp))
                thrust = min(32.0, 65.0 * subm * v_perp_sq) * strouhal_slip
                data.xfrc_applied[self._pelvis_id, 0:3] += thrust * heading

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        pelvis_y = float(data.xpos[self._pelvis_id][1])
        torso_y = float(data.xpos[self._torso_id][1])
        abs_y = max(abs(pelvis_y), abs(torso_y))
        self.max_abs_y = max(self.max_abs_y, abs_y)

        reach_x = self._reach_x(data)
        self.max_x = max(self.max_x, reach_x)

        cur_min_z = float(np.min(data.xpos[1:, 2]))
        self.min_body_z = min(self.min_body_z, cur_min_z)

        # Only check in-race fouls before touching the finish pad
        if self.finish_time is None:
            if abs_y > LANE_HALF_WIDTH:
                self.record_foul(
                    "LANE_FOUL",
                    f"Swimmer crossed outside lane boundary (|y|={abs_y:.2f}m > {LANE_HALF_WIDTH:.2f}m)",
                )
            if cur_min_z < BOTTOM_FOUL_Z:
                self.record_foul(
                    "BOTTOM_WALK_FOUL",
                    f"Swimmer touched/pushed off pool floor (min_z={cur_min_z:.2f}m < {BOTTOM_FOUL_Z:.2f}m)",
                )
            if self.has_foul() and self.first_foul_time is None:
                self.first_foul_time = float(data.time)

            if reach_x >= POOL_LENGTH:
                self.finish_time = float(data.time)

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        reach_x = self._reach_x(data)
        head_pos = (
            data.site_xpos[self._head_sid].copy()
            if self._head_sid >= 0
            else data.xpos[self._torso_id].copy()
        )
        obs["head_pos"] = head_pos
        obs["distance_to_finish"] = np.array([max(0.0, POOL_LENGTH - reach_x)], dtype=np.float64)
        obs["lane_offset_y"] = np.array([float(data.xpos[self._pelvis_id][1])], dtype=np.float64)
        obs["lane_half_width"] = np.array([LANE_HALF_WIDTH], dtype=np.float64)
        obs["water_surface_z"] = np.array([WATER_Z], dtype=np.float64)
        obs["pool_current"] = self.current_vec.copy()
        obs["pool_length"] = np.array([POOL_LENGTH], dtype=np.float64)
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.finish_time is not None and (data.time - self.finish_time) >= FINISH_GLIDE_S:
            return True
        return (
            self.first_foul_time is not None
            and (data.time - self.first_foul_time) >= FOUL_TERMINATE_DELAY_S
        )

    def get_hud_lines(self) -> list[str]:
        rem = max(0.0, POOL_LENGTH - self.max_x)
        if self.finish_time is not None:
            return [f"FINISHED: {self.finish_time:.2f}s | max|y|={self.max_abs_y:.2f}m"]
        return [
            f"x={self.max_x:5.2f}/{POOL_LENGTH:.0f}m (rem={rem:4.1f}m) | max|y|={self.max_abs_y:.2f}m"
        ]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        if self.finish_time is None:
            self.record_foul(
                "DNF",
                f"Failed to reach {POOL_LENGTH:.1f}m touch-pad within "
                f"{self.META.max_episode_seconds:.1f}s (reached x={self.max_x:.2f}m)",
            )

        valid = (not self.has_foul()) and (self.finish_time is not None)
        raw_score = round(self.finish_time, 4) if (valid and self.finish_time is not None) else float("inf")
        avg_speed = (POOL_LENGTH - START_X) / self.finish_time if self.finish_time else 0.0
        disqualifying_fouls = {"LANE_FOUL", "BOTTOM_WALK_FOUL"}
        has_dq_foul = any(f.code in disqualifying_fouls for f in self.fouls)
        start_rx = getattr(self, "_start_reach_x", START_X + 0.6)
        passive_drift = max(0.0, float(self.current_vec[0])) * float(data.time)
        prog_dist = float(self.max_x - start_rx) - passive_drift
        if valid:
            partial_progress = 1.0
        elif not has_dq_foul and prog_dist >= 0.8:
            partial_progress = min(0.99, prog_dist / max(POOL_LENGTH - start_rx, 1e-6))
        else:
            partial_progress = 0.0

        return AttemptResult(
            event_id=self.META.event_id,
            seed=self.seed,
            valid=valid,
            raw_score=raw_score,
            unit=self.META.unit,
            higher_is_better=self.META.higher_is_better,
            fouls=list(self.fouls),
            partial_progress=round(partial_progress, 4),
            metrics={
                "finish_time_s": round(self.finish_time, 4) if self.finish_time is not None else None,
                "max_x_m": round(self.max_x, 3),
                "avg_speed_mps": round(avg_speed, 3),
                "max_abs_y_m": round(self.max_abs_y, 3),
                "min_body_z_m": round(self.min_body_z, 3),
                "pool_current": [round(float(v), 4) for v in self.current_vec],
            },
        )


EVENT_CLS = SwimmingEvent
