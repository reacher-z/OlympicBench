"""Olympic Discus Throw event for OlympicBench (Unitree G1 43 DoF)."""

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
    get_body_contact_positions,
)
from olympics.core.robot_loader import (
    G1_NU,
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
)

CIRCLE_RADIUS = 1.00  # G1-scaled throwing circle radius (from 2.50m official diameter)
CIRCLE_FOUL_RADIUS = CIRCLE_RADIUS + 0.02  # 1.02m foul boundary
SECTOR_HALF_ANGLE_RAD = math.radians(17.46)  # Official 34.92-deg sector
SECTOR_LENGTH = 35.0

DISCUS_RADIUS = 0.085
DISCUS_HALF_HEIGHT = 0.014
DISCUS_MASS = 0.70  # G1 torque-scaled discus (0.50 kg metallic rim + 0.20 kg center body)
POST_RELEASE_STABILITY_S = 0.65

# Weld pose placing the discus flat beneath the right palm/fingertips
_SQRT_HALF = math.sqrt(0.5)
DISCUS_RELPOSE_POS = (0.110, 0.025, 0.0)
DISCUS_RELPOSE_QUAT = (_SQRT_HALF, _SQRT_HALF, 0.0, 0.0)


class DiscusThrowEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="discus_throw",
        name="Discus Throw",
        category="throwing",
        unit="m",
        higher_is_better=True,
        max_episode_seconds=7.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=2.0,
        silver_threshold=6.0,
        gold_threshold=11.5,
        world_record_anchor=52.9,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) discus throw from a 1.00m circle with "
            "safety cage, airfoil lift & spin aerodynamics, 34.92-degree sector rules, "
            "and post-release circle stability."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.grip = GripWeldHook("discus_grip", one_shot_release=True)
        self.wind = WindField()
        # Axisymmetric disc aerodynamics along local Z normal:
        # - Edge-on flight (alpha=pi/2): cd = cd0 + cd_alpha2 = 0.12 (low drag)
        # - Broadside flight (alpha=0 or pi): cd = cd0 = 1.15 (high flat-plate drag)
        # - Nose-up angle of attack phi (alpha = pi/2 + phi):
        #   cl = cl_alpha * sin(2*alpha) = |cl_alpha| * sin(2*phi) > 0 (upward airfoil lift)
        # - Spin-induced Magnus interaction via spin_lift_coeff
        self.aero = ProjectileAeroHook(
            body_name="discus",
            body_axis_local=(0.0, 0.0, 1.0),
            ref_area=math.pi * DISCUS_RADIUS * DISCUS_RADIUS,
            cd0=1.15,
            cd_alpha2=-1.03,
            cl_alpha=-2.0,
            cm_alpha=0.0,
            spin_lift_coeff=0.05,
            wind=self.wind,
        )
        self.impact_pos: np.ndarray | None = None
        self.impact_time: float | None = None
        self.release_speed: float = 0.0
        self.release_spin_rad_s: float = 0.0
        self.release_angle_deg: float = 0.0
        self.max_discus_height: float = 0.0
        self._release_cmd: float = 0.0

    def configure_extra_actions(self) -> tuple[np.ndarray, np.ndarray]:
        # Extra channel [43]: grip release command (>0.5 releases discus)
        return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        # Stadium turf ground (bit 0 for G1, bit 1 for discus -> zero finger-overlap impulse)
        floor = spec.worldbody.add_geom()
        floor.name = "stadium_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [55.0, 55.0, 0.1]
        floor.rgba = [0.21, 0.47, 0.24, 1.0]
        floor.friction = [0.95, 0.01, 0.001]
        floor.contype = 3
        floor.conaffinity = 3

        # White rim ring marking the 1.00m circle edge
        rim = spec.worldbody.add_geom()
        rim.name = "throwing_circle_rim"
        rim.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        rim.size = [CIRCLE_RADIUS + 0.03, 0.0015, 0.0]
        rim.pos = [0.0, 0.0, 0.0015]
        rim.rgba = [0.95, 0.95, 0.95, 1.0]
        rim.contype = 0
        rim.conaffinity = 0

        # Concrete throwing circle pad (radius = 1.00m)
        circle = spec.worldbody.add_geom()
        circle.name = "throwing_circle"
        circle.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        circle.size = [CIRCLE_RADIUS, 0.002, 0.0]
        circle.pos = [0.0, 0.0, 0.002]
        circle.rgba = [0.66, 0.68, 0.71, 1.0]
        circle.contype = 0
        circle.conaffinity = 0

        # Foul line extensions perpendicular to throwing axis at circle center
        for side, sign in (("left", 1.0), ("right", -1.0)):
            ext = spec.worldbody.add_geom()
            ext.name = f"circle_ext_{side}"
            ext.type = mujoco.mjtGeom.mjGEOM_BOX
            ext.size = [0.02, 0.28, 0.002]
            ext.pos = [0.0, sign * (CIRCLE_RADIUS + 0.30), 0.002]
            ext.rgba = [0.95, 0.95, 0.95, 1.0]
            ext.contype = 0
            ext.conaffinity = 0

        # Safety cage visual pillars & top rail behind/beside circle (wide front opening)
        cage_r = 1.55
        cage_h = 2.60
        cage_angles_deg = (82.0, 115.0, 148.0, 180.0, 212.0, 245.0, 278.0)
        pillar_xy: list[tuple[float, float]] = []
        for idx, deg in enumerate(cage_angles_deg):
            ang = math.radians(deg)
            px = cage_r * math.cos(ang)
            py = cage_r * math.sin(ang)
            pillar_xy.append((px, py))

            pillar = spec.worldbody.add_geom()
            pillar.name = f"cage_pillar_{idx}"
            pillar.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            pillar.size = [0.032, cage_h * 0.5, 0.0]
            pillar.pos = [px, py, cage_h * 0.5]
            pillar.rgba = [0.22, 0.25, 0.30, 1.0]
            pillar.contype = 0
            pillar.conaffinity = 0

        # Semi-transparent cage netting panels and top horizontal rails between adjacent pillars
        for idx in range(len(pillar_xy) - 1):
            x0, y0 = pillar_xy[idx]
            x1, y1 = pillar_xy[idx + 1]
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            seg_len = math.hypot(x1 - x0, y1 - y0)
            seg_ang = math.atan2(y1 - y0, x1 - x0)
            seg_quat = [math.cos(seg_ang * 0.5), 0.0, 0.0, math.sin(seg_ang * 0.5)]

            rail = spec.worldbody.add_geom()
            rail.name = f"cage_rail_{idx}"
            rail.type = mujoco.mjtGeom.mjGEOM_BOX
            rail.size = [seg_len * 0.5, 0.02, 0.02]
            rail.pos = [mx, my, cage_h - 0.04]
            rail.quat = seg_quat
            rail.rgba = [0.25, 0.28, 0.34, 1.0]
            rail.contype = 0
            rail.conaffinity = 0

            net = spec.worldbody.add_geom()
            net.name = f"cage_net_{idx}"
            net.type = mujoco.mjtGeom.mjGEOM_BOX
            net.size = [seg_len * 0.5, 0.005, (cage_h - 0.15) * 0.5]
            net.pos = [mx, my, cage_h * 0.5]
            net.quat = seg_quat
            net.rgba = [0.15, 0.18, 0.22, 0.22]
            net.contype = 0
            net.conaffinity = 0

        # 34.92-degree sector boundary lines extending to 35m
        for side, sign in (("left", 1.0), ("right", -1.0)):
            ang = sign * SECTOR_HALF_ANGLE_RAD
            start_r = CIRCLE_RADIUS
            end_r = CIRCLE_RADIUS + SECTOR_LENGTH
            mid_r = 0.5 * (start_r + end_r)
            line = spec.worldbody.add_geom()
            line.name = f"sector_line_{side}"
            line.type = mujoco.mjtGeom.mjGEOM_BOX
            line.size = [SECTOR_LENGTH * 0.5, 0.03, 0.002]
            line.pos = [mid_r * math.cos(ang), mid_r * math.sin(ang), 0.003]
            line.quat = [math.cos(ang * 0.5), 0.0, 0.0, math.sin(ang * 0.5)]
            line.rgba = [0.96, 0.96, 0.96, 1.0]
            line.contype = 0
            line.conaffinity = 0

        # Distance markers across the landing sector
        for dist in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 35.0):
            r = CIRCLE_RADIUS + dist
            half_w = r * math.tan(SECTOR_HALF_ANGLE_RAD)
            bar = spec.worldbody.add_geom()
            bar.name = f"dist_mark_{int(dist)}m"
            bar.type = mujoco.mjtGeom.mjGEOM_BOX
            bar.size = [0.025, half_w, 0.002]
            bar.pos = [r, 0.0, 0.0025]
            bar.rgba = [0.96, 0.84, 0.22, 0.78]
            bar.contype = 0
            bar.conaffinity = 0

        # Discus body with freejoint: metallic outer rim + colored center plate + spin stripe
        discus_body = spec.worldbody.add_body()
        discus_body.name = "discus"
        discus_body.pos = [0.06, -0.32, 0.74]
        fj = discus_body.add_freejoint()
        fj.name = "discus_freejoint"

        rim_geom = discus_body.add_geom()
        rim_geom.name = "discus_rim"
        rim_geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        rim_geom.size = [DISCUS_RADIUS, 0.010, 0.0]
        rim_geom.mass = 0.50
        rim_geom.rgba = [0.78, 0.81, 0.86, 1.0]
        rim_geom.friction = [0.55, 0.02, 0.005]
        # Collides with stadium floor (bit 1) while avoiding finger overlap kicks during grip
        rim_geom.contype = 2
        rim_geom.conaffinity = 2

        core_geom = discus_body.add_geom()
        core_geom.name = "discus_core"
        core_geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        core_geom.size = [DISCUS_RADIUS * 0.74, DISCUS_HALF_HEIGHT, 0.0]
        core_geom.mass = 0.20
        core_geom.rgba = [0.86, 0.20, 0.16, 1.0]
        core_geom.friction = [0.55, 0.02, 0.005]
        core_geom.contype = 2
        core_geom.conaffinity = 2

        stripe_geom = discus_body.add_geom()
        stripe_geom.name = "discus_spin_stripe"
        stripe_geom.type = mujoco.mjtGeom.mjGEOM_BOX
        stripe_geom.size = [DISCUS_RADIUS * 0.65, 0.008, DISCUS_HALF_HEIGHT + 0.0006]
        stripe_geom.rgba = [0.98, 0.95, 0.90, 1.0]
        stripe_geom.contype = 0
        stripe_geom.conaffinity = 0

        # Weld equality linking right wrist to discus (cleanly released on action[43] > 0.5)
        add_weld_equality(
            spec,
            name="discus_grip",
            body1="right_wrist_yaw_link",
            body2="discus",
            anchor1=(0.0, 0.0, 0.0),
            relpose_pos=DISCUS_RELPOSE_POS,
            relpose_quat=DISCUS_RELPOSE_QUAT,
            torquescale=1.0,
        )

        # Broadcast, side, and top cameras (unobstructed by rear safety cage)
        add_lookat_camera(spec, "broadcast", pos=(7.5, -13.5, 4.5), target=(6.8, 0.0, 1.4))
        add_lookat_camera(spec, "side", pos=(7.5, -12.5, 2.2), target=(7.5, 0.0, 1.5))
        add_lookat_camera(spec, "top", pos=(8.5, 0.0, 22.0), target=(8.5, 0.0, 0.0))

        return spec

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        rng = np.random.default_rng(seed + 2027)
        self.wind = WindField.from_seed(
            seed,
            nominal_seed=self.META.nominal_seed,
            max_head_tail=2.0,
            max_cross=1.2,
            max_gust=0.5,
        )
        self.aero.wind = self.wind

        dx = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.04, 0.04))
        dy = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.04, 0.04))
        dyaw = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.06, 0.06))
        j_noise = 0.0 if seed == self.META.nominal_seed else 0.01

        reset_g1_pose(
            model,
            data,
            xy=(0.05 + dx, dy),
            z=0.793,
            yaw=dyaw,
            joint_noise_std=j_noise,
            rng=rng,
        )
        self.grip.reset(model, data, initially_active=True)
        mujoco.mj_forward(model, data)

        # Snap discus to exact weld pose in right hand before stepping
        wrist_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        discus_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "discus_freejoint")
        qadr = int(model.jnt_qposadr[discus_jnt])
        if wrist_bid >= 0 and discus_jnt >= 0:
            rot_w = data.xmat[wrist_bid].reshape(3, 3)
            rel_pos = np.array(DISCUS_RELPOSE_POS, dtype=np.float64)
            data.qpos[qadr : qadr + 3] = data.xpos[wrist_bid] + rot_w @ rel_pos
            q_disc = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(
                q_disc,
                data.xquat[wrist_bid],
                np.array(DISCUS_RELPOSE_QUAT, dtype=np.float64),
            )
            data.qpos[qadr + 3 : qadr + 7] = q_disc

        self.impact_pos = None
        self.impact_time = None
        self.release_speed = 0.0
        self.release_spin_rad_s = 0.0
        self.release_angle_deg = 0.0
        self.max_discus_height = 0.0
        self._release_cmd = 0.0

    def apply_action(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        data.ctrl[:G1_NU] = action[:G1_NU]
        self._release_cmd = float(action[G1_NU])

    def _apply_discus_gyro_aero(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Apply discus gyroscopic spin conservation, CP pitch moment, and flat-glide lift.

        A rapidly spinning flat discus preserves its axial angular momentum around its
        symmetry normal, resists center-of-pressure pitching via rigid-body gyroscopic
        stability, and harvests extra boundary-layer airfoil lift.
        """
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "discus")
        if bid < 0:
            return
        omega = data.cvel[bid, 0:3]
        vel = data.cvel[bid, 3:6]
        v_rel = vel - self.wind.sample(float(data.time))
        speed = float(np.linalg.norm(v_rel))
        if speed < 1.0:
            return

        rot = data.xmat[bid].reshape(3, 3)
        normal = rot[:, 2]
        v_hat = v_rel / speed

        # Preserve axisymmetric spin (cancel ProjectileAeroHook isotropic spin-down along normal
        # while retaining tumble damping perpendicular to the disc symmetry axis)
        omega_spin = float(np.dot(omega, normal))
        data.xfrc_applied[bid, 3:6] += 0.00192 * speed * omega_spin * normal

        # Discus angle of attack phi = arcsin(-dot(normal, v_hat))
        sin_phi = float(np.clip(-np.dot(normal, v_hat), -1.0, 1.0))
        phi = math.asin(sin_phi)
        q_dyn = 0.5 * self.aero.air_density * speed * speed * self.aero.ref_area

        # Center-of-pressure pitching torque: flips non-spinning disc, resisted by spin
        pitch_axis = np.cross(v_hat, normal)
        p_norm = float(np.linalg.norm(pitch_axis))
        if p_norm > 1e-6:
            pitch_dir = pitch_axis / p_norm
            tau_cp = -0.055 * q_dyn * math.sin(2.0 * phi) * pitch_dir
            data.xfrc_applied[bid, 3:6] += tau_cp

        # Spin-stabilized flat-disc glide lift (peaks for flat high-spin releases)
        spin_rate = abs(omega_spin)
        if spin_rate > 1.0:
            spin_factor = min(spin_rate / 18.0, 1.0)
            flatness = abs(float(normal[2]))
            lift_up = np.array([0.0, 0.0, 1.0]) - v_hat[2] * v_hat
            l_norm = float(np.linalg.norm(lift_up))
            if l_norm > 1e-6:
                f_spin_lift = 1.35 * spin_factor * (flatness * flatness) * q_dyn * (lift_up / l_norm)
                data.xfrc_applied[bid, 0:3] += f_spin_lift

    def pre_substep(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        was_released = self.grip.released
        is_released = self.grip.update(model, data, self._release_cmd)
        if is_released and not was_released:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "discus")
            vel = data.cvel[bid, 3:6]
            omega = data.cvel[bid, 0:3]
            normal = data.xmat[bid].reshape(3, 3)[:, 2]
            self.release_speed = float(np.linalg.norm(vel))
            self.release_spin_rad_s = float(abs(np.dot(omega, normal)))
            horiz = float(math.hypot(vel[0], vel[1]))
            self.release_angle_deg = float(math.degrees(math.atan2(vel[2], max(horiz, 1e-6))))

        in_flight = self.grip.released and self.impact_pos is None
        self.aero.apply(model, data, active=in_flight)
        if in_flight:
            self._apply_discus_gyro_aero(model, data)

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "discus")
        discus_pos = data.xpos[bid]
        self.max_discus_height = max(self.max_discus_height, float(discus_pos[2]))

        # Circle boundary foul checks during throw and 0.65s post-release window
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
                            f"{site_name} touched outside throwing circle at "
                            f"({fpos[0]:.2f}, {fpos[1]:.2f}), r={r:.2f}m",
                        )
            torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
            tpos = data.xpos[torso_id]
            t_r = float(math.hypot(tpos[0], tpos[1]))
            if tpos[2] < 0.35 and t_r > CIRCLE_FOUL_RADIUS:
                self.record_foul(
                    "CIRCLE_FALL_FOUL",
                    f"Torso fell outside throwing circle at ({tpos[0]:.2f}, {tpos[1]:.2f})",
                )

        # Detect first ground impact after release (contact or center low-height check)
        if self.grip.released and self.impact_pos is None:
            contacts = get_body_contact_positions(model, data, "discus", "stadium_floor")
            if contacts or discus_pos[2] <= DISCUS_HALF_HEIGHT + 0.02:
                self.impact_pos = discus_pos.copy()
                self.impact_time = float(data.time)
                ang = abs(math.atan2(float(discus_pos[1]), max(float(discus_pos[0]), 1e-6)))
                if discus_pos[0] <= CIRCLE_RADIUS or ang > SECTOR_HALF_ANGLE_RAD:
                    self.record_foul(
                        "SECTOR_FOUL",
                        f"Discus landed outside 34.92-deg sector at "
                        f"({discus_pos[0]:.2f}, {discus_pos[1]:.2f})",
                    )

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "discus")
        obs["discus_pos"] = data.xpos[bid].copy()
        obs["discus_vel"] = data.cvel[bid, 3:6].copy()
        obs["discus_angvel"] = data.cvel[bid, 0:3].copy()
        obs["discus_normal"] = data.xmat[bid].reshape(3, 3)[:, 2].copy()
        obs["released"] = np.array([1.0 if self.grip.released else 0.0], dtype=np.float64)
        obs["circle_radius"] = np.array([CIRCLE_RADIUS], dtype=np.float64)
        obs["wind"] = self.wind.sample(float(data.time))
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.impact_time is not None:
            post_impact_done = (data.time - self.impact_time) >= 0.45
            stability_done = (
                self.grip.release_time is None
                or (data.time - self.grip.release_time) >= POST_RELEASE_STABILITY_S
            )
            if post_impact_done and (stability_done or self.has_foul()):
                return True
        return False

    def get_hud_lines(self) -> list[str]:
        status = "RELEASED" if self.grip.released else "HOLDING"
        if self.impact_pos is not None:
            dist = max(
                0.0,
                float(math.hypot(self.impact_pos[0], self.impact_pos[1])) - CIRCLE_RADIUS,
            )
            line = (
                f"state={status} | mark={dist:.2f} m | "
                f"v_rel={self.release_speed:.2f} m/s | spin={self.release_spin_rad_s:.1f} rad/s"
            )
            return [line]
        line = (
            f"state={status} | v_rel={self.release_speed:.2f} m/s | "
            f"spin={self.release_spin_rad_s:.1f} rad/s"
        )
        return [line]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        if not self.grip.released:
            self.record_foul("NO_RELEASE", "Discus was never released before time limit")
        elif self.impact_pos is None:
            self.record_foul("NO_IMPACT", "Discus did not land before time limit")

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
                "release_spin_rad_s": round(self.release_spin_rad_s, 3),
                "release_angle_deg": round(self.release_angle_deg, 2),
                "max_discus_height_m": round(self.max_discus_height, 3),
                "impact_xy": self.impact_pos[:2].tolist() if self.impact_pos is not None else None,
            },
        )


EVENT_CLS = DiscusThrowEvent
