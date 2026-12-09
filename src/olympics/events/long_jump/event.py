"""Olympic Long Jump event for OlympicBench (Unitree G1 43-DoF full-body humanoid)."""

from __future__ import annotations

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventMeta
from olympics.core.physics_hooks import WindField
from olympics.core.robot_loader import (
    G1_NU,
    add_lookat_camera,
    add_standard_stadium_lighting,
    get_g1_base_obs,
    load_g1_spec,
    reset_g1_pose,
)

# Arena geometry constants (meters, takeoff line at x = 0.0)
RUNWAY_X_MIN = -6.0
RUNWAY_X_MAX = 0.0
RUNWAY_HALF_WIDTH = 0.70  # Total runway width = 1.40 m

TAKEOFF_BOARD_X_MIN = -0.20
TAKEOFF_BOARD_X_MAX = 0.0

FOUL_STRIP_X_MIN = 0.0
FOUL_STRIP_X_MAX = 0.08
FOUL_ZONE_X_MIN = 0.01
FOUL_ZONE_X_MAX = 0.20

PIT_X_MIN = 0.20
PIT_X_MAX = 8.0
PIT_HALF_WIDTH = 1.40  # Total sand pit width = 2.80 m

# Initial athlete spawn behind takeoff line so toes (~+0.12 m) sit squarely on the board
START_X = -0.22
AIRBORNE_DEBOUNCE_S = 0.02
LANDING_SETTLE_WINDOW_S = 1.00

_FOOT_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
)


class LongJumpEvent(BaseOlympicEvent):
    META = EventMeta(
        event_id="long_jump",
        name="Long Jump",
        category="jumping",
        unit="m",
        higher_is_better=True,
        max_episode_seconds=5.5,
        control_dt=0.02,
        physics_dt=0.002,
        n_attempts=3,
        nominal_seed=0,
        eval_seeds=(0, 101, 202, 303, 404),
        bronze_threshold=0.60,
        silver_threshold=1.15,
        gold_threshold=1.65,
        world_record_anchor=2.40,
        description=(
            "Full-body 3D Unitree G1 (43 DoF) Olympic long jump with takeoff board, "
            "plasticine foul strip, high-damping sand pit, and rear-most mark measurement."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.wind = WindField()
        self._foot_body_ids: set[int] = set()
        self._sand_pit_gid: int = -1
        self._torso_bid: int = -1
        self._pelvis_bid: int = -1

        self._airborne: bool = False
        self._airborne_duration: float = 0.0
        self.crossed_board_airborne: bool = False
        self.takeoff_time: float | None = None
        self.takeoff_speed: float = 0.0
        self.max_pelvis_height: float = 0.0

        self.first_landing_time: float | None = None
        self.pit_touched: bool = False
        self.first_sand_touch_x: float | None = None
        self.min_sand_touch_x: float | None = None
        self.rearmost_body: str | None = None

    def get_cameras(self) -> list[str]:
        return ["broadcast", "side", "top"]

    def build_spec(self, seed: int) -> mujoco.MjSpec:
        spec = load_g1_spec(add_palm_sites=True, add_head_site=True)
        add_standard_stadium_lighting(spec)

        # Non-overlapping ground slabs around the sand pit (all top surfaces flush at z = 0.0)
        # so the soft sand pit compresses cleanly without a hard plane interfering underneath.
        turf_rgba = [0.22, 0.48, 0.25, 1.0]
        firm_friction = [1.15, 0.01, 0.002]

        ground_boxes = [
            ("ground_west", [-9.9, 0.0, -0.10], [10.1, 20.0, 0.10]),
            ("ground_east", [14.0, 0.0, -0.10], [6.0, 20.0, 0.10]),
            ("ground_north", [4.1, 10.7, -0.10], [3.9, 9.3, 0.10]),
            ("ground_south", [4.1, -10.7, -0.10], [3.9, 9.3, 0.10]),
        ]
        for name, pos, size in ground_boxes:
            g = spec.worldbody.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = pos
            g.size = size
            g.rgba = turf_rgba
            g.friction = firm_friction

        # High-damping sand pit: x in [0.20, 8.0], y in [-1.40, +1.40], top at z = 0.0
        sand = spec.worldbody.add_geom()
        sand.name = "sand_pit"
        sand.type = mujoco.mjtGeom.mjGEOM_BOX
        sand.pos = [0.5 * (PIT_X_MIN + PIT_X_MAX), 0.0, -0.10]
        sand.size = [0.5 * (PIT_X_MAX - PIT_X_MIN), PIT_HALF_WIDTH, 0.10]
        sand.rgba = [0.87, 0.77, 0.56, 1.0]
        sand.friction = [1.80, 0.05, 0.01]
        sand.solref = [0.04, 1.8]
        sand.solimp = [0.60, 0.90, 0.02, 0.5, 2.0]

        # Safety subfloor beneath pit & slabs
        subfloor = spec.worldbody.add_geom()
        subfloor.name = "safety_subfloor"
        subfloor.type = mujoco.mjtGeom.mjGEOM_PLANE
        subfloor.pos = [0.0, 0.0, -0.25]
        subfloor.size = [40.0, 40.0, 0.1]
        subfloor.rgba = [0.25, 0.20, 0.15, 1.0]

        # Visual-only overlays (contype=0, conaffinity=0) for crisp Olympic stadium markings
        def _add_visual_box(
            name: str,
            pos: list[float],
            size: list[float],
            rgba: list[float],
        ) -> None:
            vg = spec.worldbody.add_geom()
            vg.name = name
            vg.type = mujoco.mjtGeom.mjGEOM_BOX
            vg.pos = pos
            vg.size = size
            vg.rgba = rgba
            vg.contype = 0
            vg.conaffinity = 0

        # Terracotta runway surface (x in [-6.0, 0.20], width 1.40 m)
        _add_visual_box(
            "runway_track",
            [0.5 * (RUNWAY_X_MIN + PIT_X_MIN), 0.0, 0.0012],
            [0.5 * (PIT_X_MIN - RUNWAY_X_MIN), RUNWAY_HALF_WIDTH, 0.0012],
            [0.72, 0.26, 0.20, 1.0],
        )

        # White runway lane boundary lines
        for side, sign in (("left", 1.0), ("right", -1.0)):
            _add_visual_box(
                f"runway_line_{side}",
                [0.5 * (RUNWAY_X_MIN + PIT_X_MIN), sign * (RUNWAY_HALF_WIDTH - 0.02), 0.0020],
                [0.5 * (PIT_X_MIN - RUNWAY_X_MIN), 0.02, 0.0008],
                [0.96, 0.96, 0.96, 1.0],
            )

        # White takeoff board (x in [-0.20, 0.0])
        _add_visual_box(
            "takeoff_board",
            [0.5 * (TAKEOFF_BOARD_X_MIN + TAKEOFF_BOARD_X_MAX), 0.0, 0.0022],
            [0.5 * (TAKEOFF_BOARD_X_MAX - TAKEOFF_BOARD_X_MIN), RUNWAY_HALF_WIDTH, 0.0012],
            [0.97, 0.97, 0.97, 1.0],
        )

        # Red plasticine foul strip (x in [0.0, 0.08])
        _add_visual_box(
            "foul_strip",
            [0.5 * (FOUL_STRIP_X_MIN + FOUL_STRIP_X_MAX), 0.0, 0.0025],
            [0.5 * (FOUL_STRIP_X_MAX - FOUL_STRIP_X_MIN), RUNWAY_HALF_WIDTH, 0.0014],
            [0.88, 0.12, 0.12, 1.0],
        )

        # Pit border curbs (visual frame around sand pit edges)
        curb_rgba = [0.92, 0.92, 0.90, 1.0]
        pit_cx = 0.5 * (PIT_X_MIN + PIT_X_MAX)
        pit_half_l = 0.5 * (PIT_X_MAX - PIT_X_MIN)
        _add_visual_box(
            "pit_curb_north",
            [pit_cx, PIT_HALF_WIDTH + 0.03, 0.012],
            [pit_half_l + 0.06, 0.03, 0.012],
            curb_rgba,
        )
        _add_visual_box(
            "pit_curb_south",
            [pit_cx, -(PIT_HALF_WIDTH + 0.03), 0.012],
            [pit_half_l + 0.06, 0.03, 0.012],
            curb_rgba,
        )
        _add_visual_box(
            "pit_curb_east",
            [PIT_X_MAX + 0.03, 0.0, 0.012],
            [0.03, PIT_HALF_WIDTH + 0.06, 0.012],
            curb_rgba,
        )

        # Distance markers every 0.5 m along the sand pit (0.5 m .. 8.0 m)
        for idx_m in range(1, 17):
            dist = 0.5 * idx_m
            is_meter = (idx_m % 2) == 0
            tick_rgba = [0.98, 0.86, 0.20, 0.95] if is_meter else [0.95, 0.95, 0.95, 0.80]
            tick_w = 0.016 if is_meter else 0.009
            # Subtle sand edge guide lines
            _add_visual_box(
                f"dist_line_{idx_m}",
                [dist, 0.0, 0.0015],
                [tick_w, PIT_HALF_WIDTH, 0.0010],
                [tick_rgba[0], tick_rgba[1], tick_rgba[2], 0.35 if is_meter else 0.20],
            )
            # Side distance plaques outside pit boundary
            for side, sign in (("left", 1.0), ("right", -1.0)):
                _add_visual_box(
                    f"dist_marker_{idx_m}_{side}",
                    [dist, sign * (PIT_HALF_WIDTH + 0.14), 0.025 if is_meter else 0.015],
                    [0.025 if is_meter else 0.015, 0.07 if is_meter else 0.04, 0.025 if is_meter else 0.015],
                    tick_rgba,
                )

        # Broadcast, side, and overhead cameras
        add_lookat_camera(spec, "broadcast", pos=(1.6, -4.8, 2.1), target=(0.95, 0.0, 0.65))
        add_lookat_camera(spec, "side", pos=(1.0, -5.2, 1.05), target=(1.0, 0.0, 0.65))
        add_lookat_camera(spec, "top", pos=(1.2, 0.0, 6.8), target=(1.2, 0.0, 0.0))

        return spec

    def on_reset(self, model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> None:
        rng = np.random.default_rng(seed + 2027)
        self.wind = WindField.from_seed(
            seed,
            nominal_seed=self.META.nominal_seed,
            max_head_tail=1.5,
            max_cross=0.8,
            max_gust=0.35,
        )

        # Cache body & geom IDs for fast per-substep contact evaluation
        self._foot_body_ids = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in _FOOT_BODY_NAMES
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
        }
        self._sand_pit_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "sand_pit")
        self._torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

        # Mild realistic initial pose jitter on non-nominal seeds
        dx = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.03, 0.03))
        dy = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.04, 0.04))
        dyaw = 0.0 if seed == self.META.nominal_seed else float(rng.uniform(-0.04, 0.04))
        j_noise = 0.0 if seed == self.META.nominal_seed else 0.008

        reset_g1_pose(
            model,
            data,
            xy=(START_X + dx, dy),
            z=0.793,
            yaw=dyaw,
            joint_noise_std=j_noise,
            rng=rng,
        )
        mujoco.mj_forward(model, data)

        self._airborne = False
        self._airborne_duration = 0.0
        self.crossed_board_airborne = False
        self.takeoff_time = None
        self.takeoff_speed = 0.0
        self.max_pelvis_height = float(data.qpos[2])

        self.first_landing_time = None
        self.pit_touched = False
        self.first_sand_touch_x = None
        self.min_sand_touch_x = None
        self.rearmost_body = None

    def apply_action(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        data.ctrl[:G1_NU] = action[:G1_NU]

    def pre_substep(self, model: mujoco.MjModel, data: mujoco.MjData, action: np.ndarray) -> None:
        # Realistic subtle aerodynamic wind drag on torso during approach & flight
        if self._torso_bid >= 0:
            wind_vec = self.wind.sample(float(data.time))
            vel = data.cvel[self._torso_bid, 3:6]
            v_rel = vel - wind_vec
            speed = float(np.linalg.norm(v_rel))
            if speed > 1e-3:
                # 0.5 * rho * Cd * A_frontal * |v_rel| * v_rel (G1 frontal area ~0.22 m^2)
                f_drag = -0.5 * 1.225 * 1.0 * 0.22 * speed * v_rel
                data.xfrc_applied[self._torso_bid, 0:3] += f_drag

    def post_substep(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        pelvis_x = float(data.qpos[0])
        pelvis_z = float(data.qpos[2])
        self.max_pelvis_height = max(self.max_pelvis_height, pelvis_z)

        any_foot_ground = False
        for i in range(data.ncon):
            con = data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
            if (b1 == 0) == (b2 == 0):
                # Ignore robot self-collisions or world-world contacts
                continue

            robot_bid = b2 if b1 == 0 else b1
            world_gid = g1 if b1 == 0 else g2
            cx = float(con.pos[0])
            cy = float(con.pos[1])

            if robot_bid in self._foot_body_ids:
                any_foot_ground = True
                # Rule 1: TAKEOFF_FOUL — any foot touches foul zone before becoming airborne across board
                if not self.crossed_board_airborne and FOUL_ZONE_X_MIN < cx < FOUL_ZONE_X_MAX:
                    self.record_foul(
                        "TAKEOFF_FOUL",
                        f"Foot contacted foul zone at x={cx:.3f} m before takeoff",
                    )

            # Rule 2 & 3: Once airborne across x > 0.0, evaluate ALL body/limb contacts during landing
            if self.crossed_board_airborne:
                if self.first_landing_time is None:
                    self.first_landing_time = float(data.time)

                in_sand_pit = (
                    world_gid == self._sand_pit_gid
                    and PIT_X_MIN <= cx <= PIT_X_MAX
                    and abs(cy) <= PIT_HALF_WIDTH
                )
                if in_sand_pit:
                    self.pit_touched = True
                    if self.first_sand_touch_x is None:
                        self.first_sand_touch_x = cx
                    if self.min_sand_touch_x is None or cx < self.min_sand_touch_x:
                        self.min_sand_touch_x = cx
                        self.rearmost_body = (
                            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, robot_bid)
                            or f"body_{robot_bid}"
                        )
                else:
                    body_name = (
                        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, robot_bid)
                        or f"body_{robot_bid}"
                    )
                    self.record_foul(
                        "PIT_MISS_FOUL",
                        f"{body_name} contacted outside sand pit at ({cx:.3f}, {cy:.3f})",
                    )

        # Update airborne state and latch clean flight across x > 0.0
        self._airborne = not any_foot_ground
        if self._airborne:
            self._airborne_duration += self.META.physics_dt
            if (
                not self.crossed_board_airborne
                and self._airborne_duration >= AIRBORNE_DEBOUNCE_S
                and pelvis_x > 0.0
            ):
                self.crossed_board_airborne = True
                self.takeoff_time = float(data.time)
                self.takeoff_speed = float(np.linalg.norm(data.qvel[0:3]))
        else:
            self._airborne_duration = 0.0

    def get_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
        obs = get_g1_base_obs(model, data)
        pelvis_x = float(data.qpos[0])
        pelvis_y = float(data.qpos[1])
        in_pit = (
            PIT_X_MIN <= pelvis_x <= PIT_X_MAX and abs(pelvis_y) <= PIT_HALF_WIDTH
        ) or self.pit_touched
        obs["board_dist"] = np.array([0.0 - pelvis_x], dtype=np.float64)
        obs["airborne"] = np.array([1.0 if self._airborne else 0.0], dtype=np.float64)
        obs["in_pit"] = np.array([1.0 if in_pit else 0.0], dtype=np.float64)
        obs["wind"] = self.wind.sample(float(data.time))
        return obs

    def is_terminated(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.first_landing_time is not None:
            return (float(data.time) - self.first_landing_time) >= LANDING_SETTLE_WINDOW_S
        return False

    def get_hud_lines(self) -> list[str]:
        if self.pit_touched and self.min_sand_touch_x is not None:
            state = "LANDED"
            mark_str = f"mark={self.min_sand_touch_x:.2f} m ({self.rearmost_body or ''})"
        elif self.crossed_board_airborne:
            state = "FLIGHT"
            mark_str = f"v_to={self.takeoff_speed:.2f} m/s"
        else:
            state = "APPROACH"
            px = float(self.data.qpos[0]) if self.data is not None else START_X
            mark_str = f"board_dist={-px:.2f} m"
        return [f"state={state} | {mark_str}"]

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> AttemptResult:
        if (not self.crossed_board_airborne) or (not self.pit_touched) or (self.min_sand_touch_x is None):
            self.record_foul(
                "PIT_MISS_FOUL",
                "Athlete did not complete a legal jump landing inside the sand pit",
            )

        raw_dist = max(0.0, float(self.min_sand_touch_x)) if self.min_sand_touch_x is not None else 0.0
        valid = (not self.has_foul()) and self.pit_touched and raw_dist >= PIT_X_MIN

        flight_time = None
        if self.takeoff_time is not None and self.first_landing_time is not None:
            flight_time = round(max(0.0, self.first_landing_time - self.takeoff_time), 4)

        return AttemptResult(
            event_id=self.META.event_id,
            seed=self.seed,
            valid=valid,
            raw_score=round(raw_dist, 4) if valid else 0.0,
            unit=self.META.unit,
            higher_is_better=self.META.higher_is_better,
            fouls=list(self.fouls),
            metrics={
                "takeoff_time_s": round(self.takeoff_time, 4) if self.takeoff_time is not None else None,
                "first_landing_time_s": (
                    round(self.first_landing_time, 4) if self.first_landing_time is not None else None
                ),
                "flight_time_s": flight_time,
                "takeoff_speed_mps": round(self.takeoff_speed, 3),
                "max_pelvis_height_m": round(self.max_pelvis_height, 3),
                "first_sand_touch_x_m": (
                    round(self.first_sand_touch_x, 4) if self.first_sand_touch_x is not None else None
                ),
                "min_sand_touch_x_m": (
                    round(self.min_sand_touch_x, 4) if self.min_sand_touch_x is not None else None
                ),
                "rearmost_body": self.rearmost_body,
            },
        )


EVENT_CLS = LongJumpEvent
