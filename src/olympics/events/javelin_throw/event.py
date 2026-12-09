"""Olympic Javelin Throw event plugin (Unitree G1 43-DoF full-body humanoid)."""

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
)
from olympics.core.robot_loader import (
    G1_NU,
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
)

RUNWAY_START_X = -6.0
RUNWAY_END_X = 0.0
RUNWAY_WIDTH = 1.80
THROWING_ARC_RADIUS = 8.0  # Official 8m-radius throwing arc tangent to x = 0
SECTOR_HALF_ANGLE_RAD = math.radians(14.48)  # Official 28.96-degree sector
SECTOR_LENGTH_M = 45.0

FOUL_LINE_TOL_X = 0.02
POST_RELEASE_STABILITY_S = 0.60

JAVELIN_LENGTH = 1.60
JAVELIN_MASS = 0.45
JAVELIN_COM_OFFSET_X = 0.10  # Slightly forward of geometric center
JAVELIN_REL_POS = (0.075, 0.0, 0.02)
JAVELIN_REL_QUAT = (math.cos(-math.pi / 4.0), 0.0, math.sin(-math.pi / 4.0), 0.0)

START_X = -0.60
MIN_NOSE_DOWN_PITCH_RAD = math.radians(2.0)


class JavelinThrowEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="javelin_throw",
        name="Javelin Throw",
        category="throwing",
        unit="m",
        higher_is_better=True,
        max_episode_seconds=7.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=1.6,
        silver_threshold=3.2,
        gold_threshold=4.6,
        world_record_anchor=25.0,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) javelin throw from a 6 m runway with "
            "curved throwing-arc foul detection, angle-of-attack aerodynamics & wind, "
            "28.96-degree landing sector, and official tip-first landing rules."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.grip = GripWeldHook("javelin_grip_weld", one_shot_release=True)
        self.wind = WindField()
        self.aero = ProjectileAeroHook(
            body_name="javelin",
            body_axis_local=(1.0, 0.0, 0.0),
            ref_area=0.026,
            cd0=0.06,
            cd_alpha2=1.60,
            cl_alpha=1.25,
            cm_alpha=-0.75,
            wind=self.wind,
        )
        self.impact_pos: np.ndarray | None = None
        self.impact_time: float | None = None
        self.impact_pitch_deg: float | None = None
        self.release_speed: float = 0.0
        self.release_pitch_deg: float = 0.0
        self.max_javelin_height: float = 0.0
        self._release_cmd: float = 0.0

    def configure_extra_actions(self) -> tuple[np.ndarray, np.ndarray]:
        # Extra channel [43]: grip release command (> 0.5 releases javelin)
        return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        # Stadium turf ground: contype=5 (bits 0 & 2) collides with G1 (1,1) and javelin (0,4)
        floor = spec.worldbody.add_geom()
        floor.name = "stadium_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [60.0, 60.0, 0.1]
        floor.rgba = [0.20, 0.48, 0.24, 1.0]
        floor.friction = [0.95, 0.01, 0.001]
        floor.contype = 5
        floor.conaffinity = 1

        # Athletics runway (x from -6.0 to 0.0, width 1.8m)
        runway_len = RUNWAY_END_X - RUNWAY_START_X
        runway = spec.worldbody.add_geom()
        runway.name = "javelin_runway"
        runway.type = mujoco.mjtGeom.mjGEOM_BOX
        runway.size = [runway_len * 0.5, RUNWAY_WIDTH * 0.5, 0.0015]
        runway.pos = [(RUNWAY_START_X + RUNWAY_END_X) * 0.5, 0.0, 0.0015]
        runway.rgba = [0.74, 0.29, 0.22, 1.0]
        runway.contype = 0
        runway.conaffinity = 0

        # White runway boundary sidelines
        for side, sign in (("left", 1.0), ("right", -1.0)):
            sline = spec.worldbody.add_geom()
            sline.name = f"runway_line_{side}"
            sline.type = mujoco.mjtGeom.mjGEOM_BOX
            sline.size = [runway_len * 0.5, 0.025, 0.002]
            sline.pos = [
                (RUNWAY_START_X + RUNWAY_END_X) * 0.5,
                sign * (RUNWAY_WIDTH * 0.5),
                0.0025,
            ]
            sline.rgba = [0.96, 0.96, 0.96, 1.0]
            sline.contype = 0
            sline.conaffinity = 0

        # White curved throwing arc foul line tangent to x = 0.0 across runway width
        n_arc_segs = 9
        half_w = RUNWAY_WIDTH * 0.5
        ys = np.linspace(-half_w, half_w, n_arc_segs + 1)
        for i in range(n_arc_segs):
            y0, y1 = float(ys[i]), float(ys[i + 1])
            x0 = -THROWING_ARC_RADIUS + math.sqrt(THROWING_ARC_RADIUS**2 - y0**2)
            x1 = -THROWING_ARC_RADIUS + math.sqrt(THROWING_ARC_RADIUS**2 - y1**2)
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            seg_len = math.hypot(x1 - x0, y1 - y0)
            seg_ang = math.atan2(y1 - y0, x1 - x0)
            seg = spec.worldbody.add_geom()
            seg.name = f"throwing_arc_{i}"
            seg.type = mujoco.mjtGeom.mjGEOM_BOX
            seg.size = [seg_len * 0.52, 0.035, 0.0025]
            seg.pos = [mx, my, 0.003]
            seg.quat = [math.cos(seg_ang * 0.5), 0.0, 0.0, math.sin(seg_ang * 0.5)]
            seg.rgba = [0.98, 0.98, 0.98, 1.0]
            seg.contype = 0
            seg.conaffinity = 0

        # Outward foul-line extension ticks at runway corners
        edge_x = -THROWING_ARC_RADIUS + math.sqrt(THROWING_ARC_RADIUS**2 - half_w**2)
        for side, sign in (("left", 1.0), ("right", -1.0)):
            ext = spec.worldbody.add_geom()
            ext.name = f"foul_ext_{side}"
            ext.type = mujoco.mjtGeom.mjGEOM_BOX
            ext.size = [0.035, 0.25, 0.0025]
            ext.pos = [edge_x, sign * (half_w + 0.25), 0.003]
            ext.rgba = [0.98, 0.98, 0.98, 1.0]
            ext.contype = 0
            ext.conaffinity = 0

        # Official 28.96-degree landing sector lines (+/- 14.48 deg) extending to 45 m
        for side, sign in (("left", 1.0), ("right", -1.0)):
            ang = sign * SECTOR_HALF_ANGLE_RAD
            line = spec.worldbody.add_geom()
            line.name = f"sector_line_{side}"
            line.type = mujoco.mjtGeom.mjGEOM_BOX
            line.size = [SECTOR_LENGTH_M * 0.5, 0.03, 0.002]
            line.pos = [
                (SECTOR_LENGTH_M * 0.5) * math.cos(ang),
                (SECTOR_LENGTH_M * 0.5) * math.sin(ang),
                0.0028,
            ]
            line.quat = [math.cos(ang * 0.5), 0.0, 0.0, math.sin(ang * 0.5)]
            line.rgba = [0.96, 0.96, 0.96, 1.0]
            line.contype = 0
            line.conaffinity = 0

        # Distance markers every 5 m out to 45 m
        for dist in range(5, int(SECTOR_LENGTH_M) + 1, 5):
            r = float(dist)
            marker_half_w = r * math.tan(SECTOR_HALF_ANGLE_RAD)
            bar = spec.worldbody.add_geom()
            bar.name = f"dist_mark_{dist}m"
            bar.type = mujoco.mjtGeom.mjGEOM_BOX
            bar.size = [0.028 if dist % 10 == 0 else 0.020, marker_half_w, 0.002]
            bar.pos = [r, 0.0, 0.0025]
            bar.rgba = (
                [0.98, 0.86, 0.22, 0.85]
                if dist % 10 == 0
                else [0.92, 0.92, 0.92, 0.65]
            )
            bar.contype = 0
            bar.conaffinity = 0

        # Slender 3D javelin scaled to Unitree G1 (length=1.60m, mass=0.45kg, forward COM)
        jav_body = spec.worldbody.add_body()
        jav_body.name = "javelin"
        jav_body.pos = [START_X, -0.24, 0.72]
        jav_body.mass = JAVELIN_MASS
        jav_body.ipos = [JAVELIN_COM_OFFSET_X, 0.0, 0.0]
        # Physically accurate pitch/yaw inertia (I = m L^2 / 12 ≈ 0.102) + regularized roll inertia
        jav_body.inertia = [0.0025, 0.102, 0.102]
        fj = jav_body.add_freejoint()
        fj.name = "javelin_freejoint"

        geom_specs = (
            ("javelin_tail", [-0.80, 0.0, 0.0, -0.08, 0.0, 0.0], 0.0095, [0.14, 0.36, 0.80, 1.0]),
            ("javelin_grip", [-0.08, 0.0, 0.0, 0.08, 0.0, 0.0], 0.0130, [0.95, 0.95, 0.95, 1.0]),
            ("javelin_nose", [0.08, 0.0, 0.0, 0.70, 0.0, 0.0], 0.0105, [0.88, 0.20, 0.16, 1.0]),
            ("javelin_tip", [0.70, 0.0, 0.0, 0.80, 0.0, 0.0], 0.0085, [0.86, 0.89, 0.93, 1.0]),
        )
        for gname, fromto, radius, rgba in geom_specs:
            g = jav_body.add_geom()
            g.name = gname
            g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            g.fromto = fromto
            g.size = [radius, 0.0, 0.0]
            g.mass = 0.0
            g.rgba = rgba
            g.friction = [0.85, 0.005, 0.001]
            # Collides cleanly with stadium_floor (contype=5), never self-collides with G1 (1,1)
            g.contype = 0
            g.conaffinity = 4

        for sname, spos in (
            ("javelin_tip_site", [0.80, 0.0, 0.0]),
            ("javelin_tail_site", [-0.80, 0.0, 0.0]),
        ):
            s = jav_body.add_site()
            s.name = sname
            s.pos = spos
            s.size = [0.012, 0.012, 0.012]
            s.rgba = [0.95, 0.95, 0.2, 0.0]

        # Equality weld linking right wrist to javelin grip (disabled cleanly upon release)
        add_weld_equality(
            spec,
            name="javelin_grip_weld",
            body1="right_wrist_yaw_link",
            body2="javelin",
            anchor1=(0.0, 0.0, 0.0),
            relpose_pos=JAVELIN_REL_POS,
            relpose_quat=JAVELIN_REL_QUAT,
            torquescale=0.35,
        )

        # Broadcast & analysis cameras
        add_lookat_camera(spec, "broadcast", pos=(3.6, -7.8, 3.0), target=(2.0, 0.0, 1.0), fovy=48.0)
        add_lookat_camera(spec, "side", pos=(2.2, -7.2, 1.6), target=(2.2, 0.0, 1.1), fovy=48.0)
        add_lookat_camera(spec, "top", pos=(2.6, 0.0, 13.0), target=(2.6, 0.0, 0.0), fovy=50.0)

        return spec

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        rng = np.random.default_rng(seed + 1001)
        self.wind = WindField.from_seed(
            seed,
            nominal_seed=self.META.nominal_seed,
            max_head_tail=1.8,
            max_cross=1.2,
            max_gust=0.5,
        )
        self.aero.wind = self.wind

        # Realistic initial pose jitter on non-nominal seeds
        dx = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.04, 0.04))
        dy = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.04, 0.04))
        dyaw = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.05, 0.05))
        j_noise = 0.0 if seed == self.META.nominal_seed else 0.01

        reset_g1_pose(
            model,
            data,
            xy=(START_X + dx, dy),
            z=0.793,
            yaw=dyaw,
            joint_noise_std=j_noise,
            rng=rng,
        )
        self.grip.reset(model, data, initially_active=True)
        mujoco.mj_forward(model, data)

        # Snap javelin freejoint to exact weld target pose on right wrist before stepping
        wid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "javelin_freejoint")
        qadr = int(model.jnt_qposadr[jnt])
        if wid >= 0:
            w_pos = data.xpos[wid]
            w_mat = data.xmat[wid].reshape(3, 3)
            w_quat = data.xquat[wid]
            j_pos = w_pos + w_mat @ np.asarray(JAVELIN_REL_POS, dtype=np.float64)
            j_quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(j_quat, w_quat, np.asarray(JAVELIN_REL_QUAT, dtype=np.float64))
            data.qpos[qadr : qadr + 3] = j_pos
            data.qpos[qadr + 3 : qadr + 7] = j_quat

        self.impact_pos = None
        self.impact_time = None
        self.impact_pitch_deg = None
        self.release_speed = 0.0
        self.release_pitch_deg = 0.0
        self.max_javelin_height = 0.0
        self._release_cmd = 0.0

    def apply_action(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        data.ctrl[:G1_NU] = action[:G1_NU]
        self._release_cmd = float(action[G1_NU])

    def pre_substep(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        was_released = self.grip.released
        is_released = self.grip.update(model, data, self._release_cmd)
        if is_released and not was_released:
            jbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "javelin")
            self.release_speed = float(np.linalg.norm(data.cvel[jbid, 3:6]))
            axis = data.xmat[jbid].reshape(3, 3)[:, 0]
            self.release_pitch_deg = math.degrees(math.asin(float(np.clip(axis[2], -1.0, 1.0))))

        self.aero.apply(model, data, active=self.grip.released and self.impact_pos is None)

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        jbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "javelin")
        tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "javelin_tip_site")
        tail_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "javelin_tail_site")
        self.max_javelin_height = max(self.max_javelin_height, float(data.xpos[jbid, 2]))

        # Check FOUL_LINE before release or within 0.6s post-release stability window
        check_foul = (not self.grip.released) or (
            self.grip.release_time is not None
            and (data.time - self.grip.release_time) <= POST_RELEASE_STABILITY_S
        )
        if check_foul:
            for site_name in ("left_foot", "right_foot"):
                sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
                if sid >= 0:
                    fpos = data.site_xpos[sid]
                    if fpos[2] < 0.08 and fpos[0] > FOUL_LINE_TOL_X:
                        self.record_foul(
                            "FOUL_LINE",
                            f"{site_name} touched beyond foul line at x={fpos[0]:.3f} m",
                        )

            for site_name in ("head_top", "left_palm", "right_palm"):
                sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
                if sid >= 0:
                    spos = data.site_xpos[sid]
                    if spos[2] < 0.12 and spos[0] > FOUL_LINE_TOL_X:
                        self.record_foul(
                            "FOUL_LINE",
                            f"{site_name} touched ground beyond foul line at x={spos[0]:.3f} m",
                        )

            torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
            if torso_id >= 0:
                tpos = data.xpos[torso_id]
                if tpos[2] < 0.45 and tpos[0] > FOUL_LINE_TOL_X:
                    self.record_foul(
                        "FOUL_LINE",
                        f"Fallen torso crossed foul line at x={tpos[0]:.3f} m",
                    )

            pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
            if pelvis_id >= 0:
                ppos = data.xpos[pelvis_id]
                if ppos[2] < 0.35 and ppos[0] > FOUL_LINE_TOL_X:
                    self.record_foul(
                        "FOUL_LINE",
                        f"Fallen pelvis crossed foul line at x={ppos[0]:.3f} m",
                    )

        # Detect first ground contact of javelin after release
        if self.grip.released and self.impact_pos is None:
            tip_pos = data.site_xpos[tip_sid]
            tail_pos = data.site_xpos[tail_sid]
            if tip_pos[2] <= 0.025 or tail_pos[2] <= 0.025:
                axis = data.xmat[jbid].reshape(3, 3)[:, 0]
                pitch_rad = math.asin(float(np.clip(axis[2], -1.0, 1.0)))
                self.impact_pitch_deg = math.degrees(pitch_rad)
                self.impact_pos = tip_pos.copy()
                self.impact_time = float(data.time)

                # Official Olympic rule: metal tip must strike first / nose-down
                tip_first = (tip_pos[2] < tail_pos[2] - 0.04) and (
                    pitch_rad < -MIN_NOSE_DOWN_PITCH_RAD
                )
                if not tip_first:
                    self.record_foul(
                        "FLAT_LANDING_FOUL",
                        (
                            f"Javelin did not land tip-first/nose-down "
                            f"(pitch={self.impact_pitch_deg:.1f} deg, "
                            f"tip_z={tip_pos[2]:.3f} m, tail_z={tail_pos[2]:.3f} m)"
                        ),
                    )

                # Official 28.96-degree landing sector rule (+/- 14.48 deg, x > 0)
                ang = abs(math.atan2(float(tip_pos[1]), max(float(tip_pos[0]), 1e-6)))
                if tip_pos[0] <= 0.0 or ang > SECTOR_HALF_ANGLE_RAD:
                    self.record_foul(
                        "SECTOR_FOUL",
                        (
                            f"Javelin landed outside 28.96-deg sector at "
                            f"({tip_pos[0]:.2f}, {tip_pos[1]:.2f})"
                        ),
                    )

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        jbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "javelin")
        tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "javelin_tip_site")
        tail_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "javelin_tail_site")
        obs["javelin_pos"] = data.xpos[jbid].copy()
        obs["javelin_vel"] = data.cvel[jbid, 3:6].copy()
        obs["javelin_quat"] = data.xquat[jbid].copy()
        obs["javelin_axis"] = data.xmat[jbid].reshape(3, 3)[:, 0].copy()
        obs["javelin_tip_pos"] = data.site_xpos[tip_sid].copy()
        obs["javelin_tail_pos"] = data.site_xpos[tail_sid].copy()
        obs["released"] = np.array([1.0 if self.grip.released else 0.0], dtype=np.float64)
        obs["foul_line_x"] = np.array([RUNWAY_END_X], dtype=np.float64)
        obs["wind"] = self.wind.sample(float(data.time))
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.impact_time is None or self.grip.release_time is None:
            return False
        post_release_done = (data.time - self.grip.release_time) >= POST_RELEASE_STABILITY_S
        if not post_release_done:
            return False
        return (data.time - self.impact_time) >= 0.45

    def get_hud_lines(self) -> list[str]:
        status = "RELEASED" if self.grip.released else "HOLDING"
        if self.impact_pos is not None:
            dist = max(0.0, float(self.impact_pos[0]))
            p_str = f"{self.impact_pitch_deg:.1f}deg" if self.impact_pitch_deg is not None else "n/a"
            return [
                f"state={status} | mark={dist:.2f} m | v_rel={self.release_speed:.2f} m/s | pitch={p_str}"
            ]
        return [f"state={status} | v_rel={self.release_speed:.2f} m/s"]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        if not self.grip.released:
            self.record_foul("NO_RELEASE", "Javelin was never released before time limit")
        elif self.impact_pos is None:
            self.record_foul("NO_IMPACT", "Javelin did not land before time limit")

        raw_dist = max(0.0, float(self.impact_pos[0])) if self.impact_pos is not None else 0.0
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
                "release_pitch_deg": round(self.release_pitch_deg, 2),
                "impact_pitch_deg": (
                    round(self.impact_pitch_deg, 2) if self.impact_pitch_deg is not None else None
                ),
                "max_javelin_height_m": round(self.max_javelin_height, 3),
                "impact_xy": self.impact_pos[:2].tolist() if self.impact_pos is not None else None,
            },
        )


EVENT_CLS = JavelinThrowEvent
