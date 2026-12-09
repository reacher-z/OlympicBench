"""Olympic Hammer Throw event (Unitree G1 43 DoF + articulated multi-link hammer)."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import (
    GripWeldHook,
    ProjectileAeroHook,
    WindField,
    add_weld_equality,
    set_joint_damping,
    set_joint_stiffness,
)
from olympics.core.robot_loader import (
    G1_NU,
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
)

CIRCLE_RADIUS = 0.85  # G1-scaled throwing circle radius (m)
CIRCLE_FOUL_RADIUS = 0.87  # Official circle boundary foul radius (m)
SECTOR_HALF_ANGLE_RAD = math.radians(17.46)  # Official 34.92 deg sector
SECTOR_LENGTH = 30.0  # Landing sector length beyond circle rim (m)
POST_RELEASE_STABILITY_S = 0.65

HANDLE_LEN = 0.08
WIRE_SEGMENTS = 5
WIRE_SEGMENT_LEN = 0.13  # 5 * 0.13m = 0.65m flexible wire chain
WIRE_RADIUS = 0.0045
WIRE_SEGMENT_MASS = 0.008
HAMMER_HEAD_RADIUS = 0.052
HAMMER_HEAD_MASS = 1.10
GRIP_RELPOSE_POS = (0.08, 0.0, 0.0)


class HammerThrowEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="hammer_throw",
        name="Hammer Throw",
        category="throwing",
        unit="m",
        higher_is_better=True,
        max_episode_seconds=8.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=4.0,
        silver_threshold=7.5,
        gold_threshold=11.0,
        world_record_anchor=16.5,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) hammer throw with a flexible 5-link "
            "articulated wire hammer, 0.85 m throwing circle, 34.92-degree sector "
            "rules, centrifugal counter-balance, and aerodynamic drag."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.grip = GripWeldHook("hammer_grip", one_shot_release=True)
        self.wind = WindField()
        self.aero = ProjectileAeroHook(
            body_name="hammer_head",
            ref_area=math.pi * HAMMER_HEAD_RADIUS * HAMMER_HEAD_RADIUS,
            cd0=0.47,
            cd_alpha2=0.0,
            cl_alpha=0.0,
            cm_alpha=0.0,
            wind=self.wind,
        )
        self.impact_pos: np.ndarray | None = None
        self.impact_time: float | None = None
        self.release_speed: float = 0.0
        self.peak_swing_speed: float = 0.0
        self.max_head_height: float = 0.0
        self._release_cmd: float = 0.0

    def configure_extra_actions(self) -> tuple[np.ndarray, np.ndarray]:
        # Extra channel [43]: grip release command (>0.5 releases hammer_handle)
        return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        # Stadium turf ground (bit 0 = G1 & hammer_head, bit 2 = hammer_handle)
        floor = spec.worldbody.add_geom()
        floor.name = "stadium_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [60.0, 60.0, 0.1]
        floor.rgba = [0.21, 0.47, 0.24, 1.0]
        floor.friction = [0.95, 0.01, 0.001]
        floor.contype = 5
        floor.conaffinity = 5

        # Throwing circle concrete pad (radius = 0.85m, flush at z=0.002)
        circle = spec.worldbody.add_geom()
        circle.name = "throwing_circle"
        circle.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        circle.size = [CIRCLE_RADIUS, 0.002, 0.0]
        circle.pos = [0.0, 0.0, 0.002]
        circle.rgba = [0.68, 0.70, 0.72, 1.0]
        circle.contype = 0
        circle.conaffinity = 0

        # White perimeter rim segments around the 0.85m throwing circle
        n_rim = 24
        seg_len = 2.0 * math.pi * CIRCLE_RADIUS / n_rim
        for i in range(n_rim):
            theta = (i + 0.5) * (2.0 * math.pi / n_rim)
            rim = spec.worldbody.add_geom()
            rim.name = f"circle_rim_{i}"
            rim.type = mujoco.mjtGeom.mjGEOM_BOX
            rim.size = [0.015, seg_len * 0.52, 0.003]
            rim.pos = [CIRCLE_RADIUS * math.cos(theta), CIRCLE_RADIUS * math.sin(theta), 0.0035]
            rim.quat = [math.cos(theta * 0.5), 0.0, 0.0, math.sin(theta * 0.5)]
            rim.rgba = [0.95, 0.95, 0.95, 1.0]
            rim.contype = 0
            rim.conaffinity = 0

        # Decorative rear hammer-cage posts (non-colliding, behind athlete)
        for idx, deg in enumerate((118.0, 154.0, -154.0, -118.0)):
            rad = math.radians(deg)
            post = spec.worldbody.add_geom()
            post.name = f"cage_post_{idx}"
            post.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            post.size = [0.025, 1.4, 0.0]
            post.pos = [1.75 * math.cos(rad), 1.75 * math.sin(rad), 1.4]
            post.rgba = [0.35, 0.38, 0.42, 0.85]
            post.contype = 0
            post.conaffinity = 0

        # Official 34.92-degree landing sector boundary lines extending to 30m
        total_line_len = CIRCLE_RADIUS + SECTOR_LENGTH
        for side, sign in (("left", 1.0), ("right", -1.0)):
            ang = sign * SECTOR_HALF_ANGLE_RAD
            line = spec.worldbody.add_geom()
            line.name = f"sector_line_{side}"
            line.type = mujoco.mjtGeom.mjGEOM_BOX
            line.size = [total_line_len * 0.5, 0.025, 0.002]
            line.pos = [
                (total_line_len * 0.5) * math.cos(ang),
                (total_line_len * 0.5) * math.sin(ang),
                0.003,
            ]
            line.quat = [math.cos(ang * 0.5), 0.0, 0.0, math.sin(ang * 0.5)]
            line.rgba = [0.96, 0.96, 0.96, 1.0]
            line.contype = 0
            line.conaffinity = 0

        # Sector distance markers out to 30m
        for dist in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0):
            r = CIRCLE_RADIUS + dist
            half_w = r * math.tan(SECTOR_HALF_ANGLE_RAD)
            bar = spec.worldbody.add_geom()
            bar.name = f"dist_mark_{int(dist)}m"
            bar.type = mujoco.mjtGeom.mjGEOM_BOX
            bar.size = [0.025, half_w, 0.002]
            bar.pos = [r, 0.0, 0.0025]
            bar.rgba = [0.95, 0.85, 0.25, 0.78]
            bar.contype = 0
            bar.conaffinity = 0

        # Articulated multi-link hammer: handle -> 5 flexible wire links -> heavy head
        handle = spec.worldbody.add_body()
        handle.name = "hammer_handle"
        handle.pos = [0.0, -0.30, 0.65]
        fj = handle.add_freejoint()
        fj.name = "hammer_freejoint"

        g_bar = handle.add_geom()
        g_bar.name = "hammer_handle_bar"
        g_bar.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        g_bar.fromto = [0.0, -0.06, 0.0, 0.0, 0.06, 0.0]
        g_bar.size = [0.011, 0.0, 0.0]
        g_bar.mass = 0.024
        g_bar.rgba = [0.85, 0.86, 0.90, 1.0]
        g_bar.friction = [0.25, 0.005, 0.001]
        g_bar.solref = [0.025, 1.2]
        g_bar.solimp = [0.88, 0.94, 0.008, 0.5, 2.0]
        # Collides with stadium floor only (no finger snagging while gripped)
        g_bar.contype = 4
        g_bar.conaffinity = 4

        for sname, y0 in (("hammer_strut_left", 0.055), ("hammer_strut_right", -0.055)):
            gs = handle.add_geom()
            gs.name = sname
            gs.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            gs.fromto = [0.0, y0, 0.0, HANDLE_LEN, 0.0, 0.0]
            gs.size = [0.007, 0.0, 0.0]
            gs.mass = 0.008
            gs.rgba = [0.74, 0.77, 0.82, 1.0]
            gs.contype = 0
            gs.conaffinity = 0

        parent = handle
        for i in range(WIRE_SEGMENTS):
            link = parent.add_body()
            link.name = f"hammer_wire_{i}"
            link.pos = [HANDLE_LEN if i == 0 else WIRE_SEGMENT_LEN, 0.0, 0.0]

            # Damped quaternion ball joint (gimbal-lock-free 3D steel wire flexibility)
            j = link.add_joint()
            j.name = f"wire_jnt_{i}"
            j.type = mujoco.mjtJoint.mjJNT_BALL
            j.pos = [0.0, 0.0, 0.0]
            j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            j.range = [0.0, 1.95] if i == 0 else [0.0, 0.75]
            set_joint_damping(j, 0.07 if i == 0 else 0.08)
            set_joint_stiffness(j, 0.005 if i == 0 else 0.02)
            j.armature = 0.008
            j.solref_limit = [0.025, 1.1]
            j.solimp_limit = [0.9, 0.95, 0.006, 0.5, 2.0]

            cg = link.add_geom()
            cg.name = f"wire_geom_{i}"
            cg.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            cg.fromto = [0.0, 0.0, 0.0, WIRE_SEGMENT_LEN, 0.0, 0.0]
            cg.size = [WIRE_RADIUS, 0.0, 0.0]
            cg.mass = WIRE_SEGMENT_MASS
            cg.rgba = [0.68, 0.72, 0.76, 1.0]
            cg.contype = 0
            cg.conaffinity = 0
            parent = link

        # Heavy spherical hammer head at distal end of the flexible wire chain
        head = parent.add_body()
        head.name = "hammer_head"
        head.pos = [WIRE_SEGMENT_LEN + HAMMER_HEAD_RADIUS, 0.0, 0.0]

        hg = head.add_geom()
        hg.name = "hammer_head_geom"
        hg.type = mujoco.mjtGeom.mjGEOM_SPHERE
        hg.size = [HAMMER_HEAD_RADIUS, 0.0, 0.0]
        hg.mass = HAMMER_HEAD_MASS
        hg.rgba = [0.86, 0.64, 0.14, 1.0]
        hg.friction = [0.65, 0.02, 0.005]
        hg.solref = [0.015, 1.0]
        hg.solimp = [0.9, 0.95, 0.005, 0.5, 2.0]
        # Collides with stadium floor and G1 body (prevents passing ball through torso)
        hg.contype = 2
        hg.conaffinity = 1

        # Equality weld linking right wrist to hammer handle (disabled cleanly on release)
        add_weld_equality(
            spec,
            name="hammer_grip",
            body1="right_wrist_yaw_link",
            body2="hammer_handle",
            anchor1=(0.0, 0.0, 0.0),
            relpose_pos=GRIP_RELPOSE_POS,
            relpose_quat=(1.0, 0.0, 0.0, 0.0),
            torquescale=1.0,
        )

        # Broadcast & analysis cameras
        add_lookat_camera(spec, "broadcast", pos=(4.2, -8.8, 3.4), target=(4.2, 0.0, 1.0))
        add_lookat_camera(spec, "side", pos=(5.5, -10.5, 2.0), target=(5.5, 0.0, 1.1))
        add_lookat_camera(spec, "top", pos=(6.0, 0.0, 15.5), target=(6.0, 0.0, 0.0))

        return spec

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        rng = np.random.default_rng(seed + 2027)
        self.wind = WindField.from_seed(
            seed,
            nominal_seed=self.META.nominal_seed,
            max_head_tail=1.5,
            max_cross=1.0,
            max_gust=0.4,
        )
        self.aero.wind = self.wind

        # Slight realistic initial pose jitter on non-nominal seeds
        dx = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.04, 0.04))
        dy = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.04, 0.04))
        dyaw = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.05, 0.05))
        j_noise = 0.0 if seed == self.META.nominal_seed else 0.01

        reset_g1_pose(
            model,
            data,
            xy=(dx, dy),
            z=0.793,
            yaw=dyaw,
            joint_noise_std=j_noise,
            rng=rng,
        )
        self.grip.reset(model, data, initially_active=True)
        mujoco.mj_forward(model, data)

        # Snap hammer handle to exact wrist weld pose and angle wire outward cleanly above ground
        wid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        h_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hammer_freejoint")
        if wid >= 0 and h_jnt >= 0:
            qadr = int(model.jnt_qposadr[h_jnt])
            wmat = data.xmat[wid].reshape(3, 3)
            data.qpos[qadr : qadr + 3] = data.xpos[wid] + wmat @ np.asarray(
                GRIP_RELPOSE_POS, dtype=np.float64
            )
            data.qpos[qadr + 3 : qadr + 7] = data.xquat[wid]

        j0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wire_jnt_0")
        if j0 >= 0:
            j0_adr = int(model.jnt_qposadr[j0])
            ax = np.array([0.0, 0.42, -0.91], dtype=np.float64)
            ax /= np.linalg.norm(ax)
            ang = 0.85
            data.qpos[j0_adr : j0_adr + 4] = [
                math.cos(0.5 * ang),
                *(ax * math.sin(0.5 * ang)),
            ]

        self.impact_pos = None
        self.impact_time = None
        self.release_speed = 0.0
        self.peak_swing_speed = 0.0
        self.max_head_height = 0.0
        self._release_cmd = 0.0

    def apply_action(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        data.ctrl[:G1_NU] = action[:G1_NU]
        self._release_cmd = float(action[G1_NU])

    def pre_substep(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        was_released = self.grip.released
        is_released = self.grip.update(model, data, self._release_cmd)
        if is_released and not was_released:
            head_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hammer_head")
            self.release_speed = float(np.linalg.norm(data.cvel[head_bid, 3:6]))

        self.aero.apply(model, data, active=self.grip.released and self.impact_pos is None)
        if self.grip.released:
            # Mild aerodynamic rotational damping on the free-tumbling triangular handle
            handle_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hammer_handle")
            if handle_bid >= 0:
                omega_h = data.cvel[handle_bid, 0:3]
                data.xfrc_applied[handle_bid, 3:6] += -0.015 * omega_h

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        head_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hammer_head")
        head_pos = data.xpos[head_bid]
        head_spd = float(np.linalg.norm(data.cvel[head_bid, 3:6]))
        self.max_head_height = max(self.max_head_height, float(head_pos[2]))
        if not self.grip.released:
            self.peak_swing_speed = max(self.peak_swing_speed, head_spd)

        # Check circle boundary fouls before release and during post-release stability window
        check_foul = (not self.grip.released) or (
            self.grip.release_time is not None
            and (data.time - self.grip.release_time) <= POST_RELEASE_STABILITY_S
        )
        if check_foul:
            for site_name in ("left_foot", "right_foot"):
                sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
                if sid >= 0:
                    fpos = data.site_xpos[sid]
                    r = float(math.hypot(fpos[0], fpos[1]))
                    if fpos[2] < 0.08 and r > CIRCLE_FOUL_RADIUS:
                        self.record_foul(
                            "CIRCLE_FOUL",
                            f"{site_name} touched outside throwing circle (r={r:.2f}m > {CIRCLE_FOUL_RADIUS:.2f}m)",
                        )
            torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
            tpos = data.xpos[torso_id]
            tr = float(math.hypot(tpos[0], tpos[1]))
            if tpos[2] < 0.35 and tr > CIRCLE_FOUL_RADIUS:
                self.record_foul(
                    "CIRCLE_FALL_FOUL",
                    f"Fallen torso touched outside throwing circle (r={tr:.2f}m > {CIRCLE_FOUL_RADIUS:.2f}m)",
                )

        # Detect first ground impact of hammer_head after release
        if (
            self.grip.released
            and self.impact_pos is None
            and head_pos[2] <= HAMMER_HEAD_RADIUS + 0.015
        ):
            self.impact_pos = head_pos.copy()
            self.impact_time = float(data.time)
            ang = abs(math.atan2(float(head_pos[1]), float(head_pos[0])))
            if head_pos[0] <= CIRCLE_RADIUS or ang > SECTOR_HALF_ANGLE_RAD:
                self.record_foul(
                    "SECTOR_FOUL",
                    f"Hammer head landed outside 34.92-deg sector at ({head_pos[0]:.2f}, {head_pos[1]:.2f})",
                )

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        head_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hammer_head")
        handle_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hammer_handle")
        head_pos = data.xpos[head_bid].copy()
        handle_pos = data.xpos[handle_bid].copy()
        wire_vec = head_pos - handle_pos
        wire_norm = float(np.linalg.norm(wire_vec))
        wire_dir = wire_vec / wire_norm if wire_norm > 1e-6 else np.array([1.0, 0.0, 0.0])

        obs["hammer_head_pos"] = head_pos
        obs["hammer_head_vel"] = data.cvel[head_bid, 3:6].copy()
        obs["hammer_handle_pos"] = handle_pos
        obs["hammer_handle_vel"] = data.cvel[handle_bid, 3:6].copy()
        obs["wire_dir"] = wire_dir.astype(np.float64)
        obs["released"] = np.array([1.0 if self.grip.released else 0.0], dtype=np.float64)
        obs["circle_radius"] = np.array([CIRCLE_RADIUS], dtype=np.float64)
        obs["wind"] = self.wind.sample(float(data.time))
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.impact_time is None:
            return False
        post_impact_done = (data.time - self.impact_time) >= 0.45
        stability_done = (
            self.grip.release_time is None
            or (data.time - self.grip.release_time) >= POST_RELEASE_STABILITY_S
        )
        return bool(post_impact_done and stability_done)

    def get_hud_lines(self) -> list[str]:
        status = "RELEASED" if self.grip.released else "SWINGING"
        if self.impact_pos is not None:
            dist = max(
                0.0,
                float(math.hypot(self.impact_pos[0], self.impact_pos[1])) - CIRCLE_RADIUS,
            )
            return [f"state={status} | mark={dist:.2f} m | v_rel={self.release_speed:.2f} m/s"]
        return [f"state={status} | v_peak={self.peak_swing_speed:.2f} m/s"]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        if not self.grip.released:
            self.record_foul("NO_RELEASE", "Hammer was never released before time limit")
        elif self.impact_pos is None:
            self.record_foul("NO_IMPACT", "Hammer head did not land before time limit")

        if self.impact_pos is not None:
            raw_dist = max(
                0.0,
                float(math.hypot(self.impact_pos[0], self.impact_pos[1])) - CIRCLE_RADIUS,
            )
        else:
            raw_dist = 0.0

        valid = (not self.has_foul()) and (self.impact_pos is not None) and raw_dist > 0.0
        return AttemptResult(
            event_id=self.META.event_id,
            seed=self.seed,
            valid=valid,
            raw_score=round(raw_dist, 4) if valid else 0.0,
            unit=self.META.unit,
            higher_is_better=self.META.higher_is_better,
            fouls=list(self.fouls),
            metrics={
                "release_time": self.grip.release_time,
                "release_speed_mps": round(self.release_speed, 3),
                "peak_swing_speed_mps": round(self.peak_swing_speed, 3),
                "max_head_height_m": round(self.max_head_height, 3),
                "impact_xy": self.impact_pos[:2].tolist() if self.impact_pos is not None else None,
            },
        )


EVENT_CLS = HammerThrowEvent
