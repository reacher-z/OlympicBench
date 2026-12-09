"""Winter Olympic Curling event for OlympicBench."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import GripWeldHook, add_weld_equality
from olympics.core.robot_loader import (
    G1_NU,
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
)

# Official G1-scaled curling sheet geometry (meters)
HOG_LINE_X = 2.0
BUTTON_X = 12.0
BUTTON_Y = 0.0
BACK_LINE_X = 14.0
BACK_LINE_OUT_X = 14.2
SIDE_BOARD_OUT_Y = 2.2
SIDE_BOARD_WALL_Y = 2.45

# House ring radii (official Olympic proportions: 12ft / 8ft / 4ft / button)
HOUSE_OUTER_RADIUS = 1.83
HOUSE_MID_RADIUS = 1.22
HOUSE_INNER_RADIUS = 0.61
BUTTON_RADIUS = 0.15

# Granite curling stone physical parameters (G1 torque-scaled mass in 3.0-5.0 kg)
STONE_RADIUS = 0.145
STONE_HALF_H = 0.058
STONE_MASS = 3.0
STONE_HANDLE_MASS = 0.15  # Included in total 3.0 kg (granite=2.85 + handle=0.15)
STONE_START_XY = (0.35, 0.0)

# Relative pose of curling_stone center in right_wrist_yaw_link frame at standing pose
# Places stone flush on the ice at (0.35, 0.0, STONE_HALF_H) with zero cantilever load.
GRIP_RELPOSE_POS = (0.6384, 0.3563, 0.3045)

# Nominal pebbled curling ice parameters (perturbed deterministically on non-nominal seeds)
NOMINAL_ICE_FRICTION = 0.0092
NOMINAL_CURL_COEFF = 0.042
NOMINAL_ICE_DRIFT = 0.0

# Scoring & rule thresholds
SCORE_MAX_DIST_M = 2.5
FALL_TORSO_Z_M = 0.38
REST_SPEED_MPS = 0.015
REST_HOLD_S = 0.30
MIN_GLIDE_S = 0.35


class CurlingEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="curling",
        name="Curling",
        category="winter_precision",
        unit="pts",
        higher_is_better=True,
        max_episode_seconds=20.0,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=40.0,
        silver_threshold=68.0,
        gold_threshold=86.0,
        world_record_anchor=99.5,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) Winter Olympic Curling precision draw-to-the-button "
            "on pebbled ice with spin-induced lateral curl, opponent guard stone, and official "
            "hog-line, back-line, side-board, and balance foul rules."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.grip = GripWeldHook("stone_grip", one_shot_release=True)
        self.ice_friction: float = NOMINAL_ICE_FRICTION
        self.curl_coeff: float = NOMINAL_CURL_COEFF
        self.ice_drift: float = NOMINAL_ICE_DRIFT
        self.guard_init_xy: tuple[float, float] = (8.5, 0.62)

        self.release_speed: float = 0.0
        self.release_spin_z: float = 0.0
        self.release_pos: np.ndarray | None = None
        self.stone_rest_timer: float = 0.0
        self.stone_settled: bool = False
        self.out_of_play_time: float | None = None
        self._release_cmd: float = 0.0

        # Cached MuJoCo IDs set in on_reset
        self._stone_bid: int = -1
        self._guard_bid: int = -1
        self._wrist_bid: int = -1
        self._torso_bid: int = -1
        self._lfoot_sid: int = -1
        self._rfoot_sid: int = -1

    def _sample_ice_conditions(self, seed: int) -> tuple[float, float, float, tuple[float, float]]:
        """Deterministic per-seed ice friction, curl strength, pebble drift, and guard placement."""
        if seed == self.META.nominal_seed:
            return (NOMINAL_ICE_FRICTION, NOMINAL_CURL_COEFF, NOMINAL_ICE_DRIFT, (8.5, 0.62))
        rng = np.random.default_rng(seed + 4219)
        mu = float(rng.uniform(0.0084, 0.0102))
        curl = float(rng.uniform(0.032, 0.054))
        drift = float(rng.uniform(-0.0075, 0.0075))
        guard_x = float(rng.uniform(7.8, 9.2))
        guard_side = 1.0 if float(rng.random()) >= 0.5 else -1.0
        guard_y = guard_side * float(rng.uniform(0.55, 0.85))
        return (mu, curl, drift, (guard_x, guard_y))

    def configure_extra_actions(self) -> tuple[np.ndarray, np.ndarray]:
        # Extra channel [43]: grip release command (>0.5 releases curling_stone)
        return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def _add_stone_body(
        self,
        spec: mujoco.MjSpec,
        body_name: str,
        joint_name: str,
        geom_name: str,
        init_pos: tuple[float, float, float],
        handle_rgba: list[float],
        mu_ice: float,
    ) -> None:
        stone = spec.worldbody.add_body()
        stone.name = body_name
        stone.pos = list(init_pos)
        fj = stone.add_freejoint()
        fj.name = joint_name

        # Main granite sliding body (collides with floor/boards bit 1 & other stones bit 2)
        granite = stone.add_geom()
        granite.name = geom_name
        granite.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        granite.size = [STONE_RADIUS, STONE_HALF_H, 0.0]
        granite.mass = STONE_MASS - STONE_HANDLE_MASS
        granite.rgba = [0.27, 0.29, 0.33, 1.0]
        granite.friction = [mu_ice, 0.002, 0.0002]
        granite.solref = [0.008, 0.45]
        granite.contype = 2
        granite.conaffinity = 3

        # Lighter speckled granite striking band (visual only)
        band = stone.add_geom()
        band.name = f"{body_name}_band"
        band.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        band.size = [STONE_RADIUS + 0.001, 0.018, 0.0]
        band.pos = [0.0, 0.0, 0.0]
        band.mass = 0.0
        band.rgba = [0.56, 0.58, 0.62, 1.0]
        band.contype = 0
        band.conaffinity = 0

        # Colored top cap ring (visual only)
        cap = stone.add_geom()
        cap.name = f"{body_name}_cap"
        cap.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        cap.size = [0.072, 0.006, 0.0]
        cap.pos = [0.0, 0.0, STONE_HALF_H + 0.004]
        cap.mass = 0.05
        cap.rgba = handle_rgba
        cap.contype = 0
        cap.conaffinity = 0

        # Vertical handle stem + horizontal gooseneck grip bar (makes Z spin clearly visible)
        stem = stone.add_geom()
        stem.name = f"{body_name}_handle_stem"
        stem.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        stem.size = [0.015, 0.032, 0.0]
        stem.pos = [-0.032, 0.0, STONE_HALF_H + 0.036]
        stem.mass = 0.05
        stem.rgba = handle_rgba
        stem.contype = 0
        stem.conaffinity = 0

        grip_bar = stone.add_geom()
        grip_bar.name = f"{body_name}_handle_grip"
        grip_bar.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        grip_bar.fromto = [-0.032, 0.0, STONE_HALF_H + 0.068, 0.068, 0.0, STONE_HALF_H + 0.068]
        grip_bar.size = [0.014, 0.0, 0.0]
        grip_bar.mass = 0.05
        grip_bar.rgba = handle_rgba
        grip_bar.contype = 0
        grip_bar.conaffinity = 0

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        mu_ice, _, _, guard_xy = self._sample_ice_conditions(seed)

        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        # True isotropic circular Coulomb friction cone for authentic ice sliding & curl
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        add_standard_stadium_lighting(spec)

        # Pebbled Olympic curling ice sheet (low friction for stones; G1 gripper feet use max=0.6)
        ice = spec.worldbody.add_geom()
        ice.name = "ice_sheet"
        ice.type = mujoco.mjtGeom.mjGEOM_PLANE
        ice.size = [25.0, 12.0, 0.1]
        ice.rgba = [0.85, 0.93, 0.98, 1.0]
        ice.friction = [mu_ice, 0.002, 0.0002]

        # Side boards (navy Olympic rink bumpers outside the +/-2.2 m out-of-bounds lines)
        for side, sign in (("left", 1.0), ("right", -1.0)):
            board = spec.worldbody.add_geom()
            board.name = f"side_board_{side}"
            board.type = mujoco.mjtGeom.mjGEOM_BOX
            board.size = [9.0, 0.07, 0.11]
            board.pos = [7.0, sign * SIDE_BOARD_WALL_Y, 0.11]
            board.rgba = [0.10, 0.22, 0.42, 1.0]
            board.friction = [0.35, 0.01, 0.001]

            # Out-of-bounds sideline painted on ice at y = +/-2.2 m
            sideline = spec.worldbody.add_geom()
            sideline.name = f"sideline_{side}"
            sideline.type = mujoco.mjtGeom.mjGEOM_BOX
            sideline.size = [8.2, 0.02, 0.001]
            sideline.pos = [6.8, sign * SIDE_BOARD_OUT_Y, 0.001]
            sideline.rgba = [0.16, 0.34, 0.62, 0.85]
            sideline.contype = 0
            sideline.conaffinity = 0

        # Back bumper wall behind the back line
        back_wall = spec.worldbody.add_geom()
        back_wall.name = "back_bumper"
        back_wall.type = mujoco.mjtGeom.mjGEOM_BOX
        back_wall.size = [0.08, SIDE_BOARD_WALL_Y + 0.07, 0.14]
        back_wall.pos = [15.4, 0.0, 0.14]
        back_wall.rgba = [0.10, 0.22, 0.42, 1.0]

        # Rubber starting hacks behind the athlete (visual footholds)
        for side, y_off in (("left", 0.12), ("right", -0.12)):
            hack = spec.worldbody.add_geom()
            hack.name = f"hack_{side}"
            hack.type = mujoco.mjtGeom.mjGEOM_BOX
            hack.size = [0.06, 0.05, 0.025]
            hack.pos = [-0.32, y_off, 0.025]
            hack.rgba = [0.12, 0.12, 0.14, 1.0]
            hack.contype = 0
            hack.conaffinity = 0

        # Concentric Olympic house rings centered at (BUTTON_X, BUTTON_Y)
        house_layers = (
            ("house_12ft_blue", HOUSE_OUTER_RADIUS, 0.0005, [0.11, 0.35, 0.75, 1.0]),
            ("house_8ft_white", HOUSE_MID_RADIUS, 0.0010, [0.94, 0.97, 1.00, 1.0]),
            ("house_4ft_red", HOUSE_INNER_RADIUS, 0.0015, [0.82, 0.15, 0.18, 1.0]),
            ("house_button_white", BUTTON_RADIUS, 0.0020, [0.98, 0.99, 1.00, 1.0]),
            ("house_pin_gold", 0.028, 0.0025, [0.95, 0.78, 0.15, 1.0]),
        )
        for name, radius, z_pos, rgba in house_layers:
            ring = spec.worldbody.add_geom()
            ring.name = name
            ring.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            ring.size = [radius, 0.0004, 0.0]
            ring.pos = [BUTTON_X, BUTTON_Y, z_pos]
            ring.rgba = rgba
            ring.contype = 0
            ring.conaffinity = 0

        # Painted sheet lines: centerline, hog line, tee line, back line
        lines = (
            ("center_line", [7.6, 0.012, 0.0006], [6.8, 0.0, 0.0030], [0.12, 0.24, 0.45, 0.85]),
            ("hog_line", [0.045, SIDE_BOARD_OUT_Y, 0.0006], [HOG_LINE_X, 0.0, 0.0030], [0.84, 0.12, 0.15, 1.0]),
            ("tee_line", [0.014, SIDE_BOARD_OUT_Y, 0.0006], [BUTTON_X, 0.0, 0.0032], [0.12, 0.24, 0.45, 0.90]),
            ("back_line", [0.030, SIDE_BOARD_OUT_Y, 0.0006], [BACK_LINE_X, 0.0, 0.0030], [0.84, 0.12, 0.15, 1.0]),
        )
        for name, size, pos, rgba in lines:
            ln = spec.worldbody.add_geom()
            ln.name = name
            ln.type = mujoco.mjtGeom.mjGEOM_BOX
            ln.size = size
            ln.pos = pos
            ln.rgba = rgba
            ln.contype = 0
            ln.conaffinity = 0

        # Lightweight carbon delivery stick on G1's right hand (World Curling legal stick delivery)
        rwrist_body = spec.body("right_wrist_yaw_link")
        if rwrist_body is not None:
            stick = rwrist_body.add_geom()
            stick.name = "delivery_stick"
            stick.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            # From right palm down to the curling stone handle top
            stick.fromto = [
                0.06,
                0.0,
                0.0,
                GRIP_RELPOSE_POS[0] - 0.11,
                GRIP_RELPOSE_POS[1] - 0.03,
                GRIP_RELPOSE_POS[2],
            ]
            stick.size = [0.011, 0.0, 0.0]
            stick.mass = 0.04
            stick.rgba = [0.14, 0.15, 0.18, 1.0]
            stick.contype = 0
            stick.conaffinity = 0

        # Player red curling stone & opponent yellow guard stone
        self._add_stone_body(
            spec,
            body_name="curling_stone",
            joint_name="stone_freejoint",
            geom_name="stone_geom",
            init_pos=(STONE_START_XY[0], STONE_START_XY[1], STONE_HALF_H),
            handle_rgba=[0.88, 0.12, 0.14, 1.0],
            mu_ice=mu_ice,
        )
        self._add_stone_body(
            spec,
            body_name="guard_stone",
            joint_name="guard_freejoint",
            geom_name="guard_geom",
            init_pos=(guard_xy[0], guard_xy[1], STONE_HALF_H),
            handle_rgba=[0.95, 0.78, 0.08, 1.0],
            mu_ice=mu_ice,
        )

        # Equality weld linking right hand delivery stick to curling_stone (torquescale=0 keeps stone flat)
        eq = add_weld_equality(
            spec,
            name="stone_grip",
            body1="right_wrist_yaw_link",
            body2="curling_stone",
            anchor1=(0.0, 0.0, 0.0),
            relpose_pos=GRIP_RELPOSE_POS,
            relpose_quat=(1.0, 0.0, 0.0, 0.0),
            torquescale=0.0,
        )
        eq.solref = [0.012, 1.0]

        # Broadcast, side, and overhead cameras
        add_lookat_camera(spec, "broadcast", pos=(-2.4, -3.2, 2.8), target=(6.2, 0.0, 0.25), fovy=46.0)
        add_lookat_camera(spec, "side", pos=(5.8, -8.8, 2.3), target=(6.2, 0.0, 0.35), fovy=44.0)
        add_lookat_camera(spec, "top", pos=(7.0, 0.0, 14.5), target=(7.0, 0.0, 0.0), fovy=52.0)

        return spec

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        self.ice_friction, self.curl_coeff, self.ice_drift, self.guard_init_xy = (
            self._sample_ice_conditions(seed)
        )
        rng = np.random.default_rng(seed + 1337)

        # Slight realistic initial stance perturbation on non-nominal seeds
        dx = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.03, 0.03))
        dy = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.03, 0.03))
        dyaw = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.03, 0.03))
        j_noise = 0.0 if seed == self.META.nominal_seed else 0.008

        reset_g1_pose(model, data, xy=(dx, dy), z=0.793, yaw=dyaw, joint_noise_std=j_noise, rng=rng)
        self.grip.reset(model, data, initially_active=True)
        mujoco.mj_forward(model, data)

        self._stone_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "curling_stone")
        self._guard_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "guard_stone")
        self._wrist_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self._torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._lfoot_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self._rfoot_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")

        # Snap player curling stone flush on the ice directly at the delivery stick tip
        stone_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "stone_freejoint")
        qadr = int(model.jnt_qposadr[stone_jnt])
        if self._wrist_bid >= 0:
            wpos = data.xpos[self._wrist_bid]
            wmat = data.xmat[self._wrist_bid].reshape(3, 3)
            tip = wpos + wmat @ np.asarray(GRIP_RELPOSE_POS, dtype=np.float64)
            data.qpos[qadr : qadr + 3] = [float(tip[0]), float(tip[1]), STONE_HALF_H]
            data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]

        # Ensure opponent guard stone sits cleanly on ice with zero velocity
        guard_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "guard_freejoint")
        g_qadr = int(model.jnt_qposadr[guard_jnt])
        data.qpos[g_qadr : g_qadr + 3] = [self.guard_init_xy[0], self.guard_init_xy[1], STONE_HALF_H]
        data.qpos[g_qadr + 3 : g_qadr + 7] = [1.0, 0.0, 0.0, 0.0]

        self.release_speed = 0.0
        self.release_spin_z = 0.0
        self.release_pos = None
        self.stone_rest_timer = 0.0
        self.stone_settled = False
        self.out_of_play_time = None
        self._release_cmd = 0.0

    def apply_action(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        data.ctrl[:G1_NU] = action[:G1_NU]
        self._release_cmd = float(action[G1_NU])

    def _apply_stone_curl_and_drift(self, data: mujoco.MjData, bid: int) -> None:
        if bid < 0:
            return
        pos = data.xpos[bid]
        if pos[2] > STONE_HALF_H + 0.03:
            return
        vel = data.cvel[bid, 3:6]
        v_xy = float(math.hypot(float(vel[0]), float(vel[1])))
        omega_z = float(data.cvel[bid, 2])
        if v_xy > 0.04:
            ramp = min(1.0, v_xy / 0.25)
            vx_hat = float(vel[0]) / v_xy
            vy_hat = float(vel[1]) / v_xy
            # Left-hand perpendicular unit vector: CCW spin (omega_z > 0) curls left (+v_hat_perp)
            perp_x = -vy_hat
            perp_y = vx_hat
            spin_factor = math.tanh(omega_z / 2.0)
            f_curl = self.curl_coeff * spin_factor * ramp
            f_drift_y = STONE_MASS * self.ice_drift * ramp
            data.xfrc_applied[bid, 0] += f_curl * perp_x
            data.xfrc_applied[bid, 1] += f_curl * perp_y + f_drift_y
        # Subtle pebbled-ice rotational spin damping
        data.xfrc_applied[bid, 5] += -0.0015 * omega_z

    def pre_substep(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        was_released = self.grip.released
        is_released = self.grip.update(model, data, self._release_cmd)
        if is_released and not was_released and self._stone_bid >= 0:
            self.release_speed = float(np.linalg.norm(data.cvel[self._stone_bid, 3:6]))
            self.release_spin_z = float(data.cvel[self._stone_bid, 2])
            self.release_pos = data.xpos[self._stone_bid].copy()

        # While gripped, couple G1's wrist/handle vertical Z rotation cleanly to stone spin (no tilt)
        if not self.grip.released and self._stone_bid >= 0 and self._wrist_bid >= 0:
            wrist_wz = float(data.cvel[self._wrist_bid, 2])
            stone_wz = float(data.cvel[self._stone_bid, 2])
            tau_z = float(np.clip(0.35 * (wrist_wz - stone_wz), -1.5, 1.5))
            data.xfrc_applied[self._stone_bid, 5] += tau_z

        # Apply spin-induced lateral curl & pebble drift to any freely gliding granite stone
        if self.grip.released:
            self._apply_stone_curl_and_drift(data, self._stone_bid)
        self._apply_stone_curl_and_drift(data, self._guard_bid)

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        stone_pos = data.xpos[self._stone_bid]
        stone_vel = data.cvel[self._stone_bid, 3:6]

        # Pre-release official foul checks: hog line & fall
        if not self.grip.released:
            if self._torso_bid >= 0 and float(data.xpos[self._torso_bid, 2]) < FALL_TORSO_Z_M:
                self.record_foul(
                    "FALL_FOUL",
                    f"Athlete torso fell below {FALL_TORSO_Z_M:.2f} m before release "
                    f"(z={data.xpos[self._torso_bid, 2]:.2f} m)",
                )
            for name, sid in (("left_foot", self._lfoot_sid), ("right_foot", self._rfoot_sid)):
                if sid >= 0 and float(data.site_xpos[sid, 0]) > HOG_LINE_X:
                    self.record_foul(
                        "HOG_LINE_FOUL",
                        f"{name} crossed hog line (x={data.site_xpos[sid, 0]:.2f} m > {HOG_LINE_X:.1f} m) before release",
                    )
            if float(stone_pos[0]) > HOG_LINE_X:
                self.record_foul(
                    "HOG_LINE_FOUL",
                    f"Stone crossed hog line (x={stone_pos[0]:.2f} m > {HOG_LINE_X:.1f} m) before release",
                )
            return

        # Post-release boundary fouls: back line & side boards
        if float(stone_pos[0]) > BACK_LINE_OUT_X:
            self.record_foul(
                "BACK_LINE_FOUL",
                f"Stone crossed back line (x={stone_pos[0]:.2f} m > {BACK_LINE_OUT_X:.1f} m)",
            )
            if self.out_of_play_time is None:
                self.out_of_play_time = float(data.time)
        if abs(float(stone_pos[1])) > SIDE_BOARD_OUT_Y:
            self.record_foul(
                "OUT_OF_BOUNDS_FOUL",
                f"Stone crossed side board (|y|={abs(float(stone_pos[1])):.2f} m > {SIDE_BOARD_OUT_Y:.1f} m)",
            )
            if self.out_of_play_time is None:
                self.out_of_play_time = float(data.time)

        # Detect when stone has glided to a complete stop
        dt = float(model.opt.timestep)
        glide_elapsed = (
            float(data.time) - self.grip.release_time if self.grip.release_time is not None else 0.0
        )
        v_xy = float(math.hypot(float(stone_vel[0]), float(stone_vel[1])))
        if glide_elapsed >= MIN_GLIDE_S and v_xy < REST_SPEED_MPS:
            self.stone_rest_timer += dt
            if self.stone_rest_timer >= REST_HOLD_S:
                self.stone_settled = True
        else:
            self.stone_rest_timer = 0.0

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        obs["stone_pos"] = data.xpos[self._stone_bid].copy()
        obs["stone_vel"] = data.cvel[self._stone_bid, 3:6].copy()
        obs["stone_angvel"] = data.cvel[self._stone_bid, 0:3].copy()
        obs["guard_pos"] = data.xpos[self._guard_bid].copy()
        obs["guard_vel"] = data.cvel[self._guard_bid, 3:6].copy()
        obs["released"] = np.array([1.0 if self.grip.released else 0.0], dtype=np.float64)
        obs["target_button"] = np.array([BUTTON_X, BUTTON_Y], dtype=np.float64)
        obs["sheet_lines"] = np.array(
            [HOG_LINE_X, BACK_LINE_X, SIDE_BOARD_OUT_Y, HOUSE_OUTER_RADIUS], dtype=np.float64
        )
        obs["ice_conditions"] = np.array(
            [self.ice_friction, self.curl_coeff, self.ice_drift], dtype=np.float64
        )
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.stone_settled:
            return True
        return bool(
            self.out_of_play_time is not None
            and (float(data.time) - self.out_of_play_time) >= 0.25
        )

    def get_hud_lines(self) -> list[str]:
        if self.data is None or self._stone_bid < 0:
            return []
        spos = self.data.xpos[self._stone_bid]
        svel = self.data.cvel[self._stone_bid, 3:6]
        spd = float(math.hypot(float(svel[0]), float(svel[1])))
        dist = float(math.hypot(float(spos[0]) - BUTTON_X, float(spos[1]) - BUTTON_Y))
        status = "GLIDING" if self.grip.released else "DELIVERY"
        if self.stone_settled:
            status = "SETTLED"
        return [
            (
                f"state={status} | stone=({spos[0]:.2f}, {spos[1]:+.2f}) m | "
                f"dist={dist:.2f} m | v={spd:.2f} m/s"
            )
        ]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        stone_pos = data.xpos[self._stone_bid]
        dist_to_button = float(
            math.hypot(float(stone_pos[0]) - BUTTON_X, float(stone_pos[1]) - BUTTON_Y)
        )

        if not self.grip.released:
            self.record_foul("NO_RELEASE", "Curling stone was never released before time limit")
        elif float(stone_pos[0]) < HOG_LINE_X:
            self.record_foul(
                "HOG_LINE_FOUL",
                f"Stone failed to cross hog line (final x={stone_pos[0]:.2f} m < {HOG_LINE_X:.1f} m)",
            )

        accuracy_pts = max(0.0, 100.0 * (1.0 - dist_to_button / SCORE_MAX_DIST_M))
        valid = (not self.has_foul()) and self.grip.released

        return AttemptResult(
            event_id=self.META.event_id,
            seed=self.seed,
            valid=valid,
            raw_score=round(accuracy_pts, 4) if valid else 0.0,
            unit=self.META.unit,
            higher_is_better=self.META.higher_is_better,
            fouls=list(self.fouls),
            metrics={
                "dist_to_button_m": round(dist_to_button, 4),
                "final_stone_xy": [round(float(stone_pos[0]), 4), round(float(stone_pos[1]), 4)],
                "in_house": bool(dist_to_button <= HOUSE_OUTER_RADIUS + STONE_RADIUS),
                "on_button": bool(dist_to_button <= BUTTON_RADIUS + STONE_RADIUS),
                "release_time": self.grip.release_time,
                "release_speed_mps": round(self.release_speed, 3),
                "release_spin_rad_s": round(self.release_spin_z, 3),
                "ice_friction": round(self.ice_friction, 5),
                "curl_coeff": round(self.curl_coeff, 4),
                "ice_drift_mps2": round(self.ice_drift, 5),
            },
        )


EVENT_CLS = CurlingEvent
