"""Shared, deterministic physics hooks for aerodynamics, hydrodynamics, grip, and contacts."""

from __future__ import annotations

import math
from collections.abc import Callable

import mujoco
import numpy as np


class WindField:
    """Deterministic 3D wind vector w(t) = base + gust * sin(2*pi*freq*t + phase)."""

    def __init__(
        self,
        base_vec: tuple[float, float, float] = (0.0, 0.0, 0.0),
        gust_amp: float = 0.0,
        gust_freq_hz: float = 0.25,
        phase: float = 0.0,
    ) -> None:
        self.base_vec = np.asarray(base_vec, dtype=np.float64)
        self.gust_amp = float(gust_amp)
        self.gust_freq_hz = float(gust_freq_hz)
        self.phase = float(phase)

    @classmethod
    def from_seed(
        cls,
        seed: int,
        nominal_seed: int = 0,
        max_head_tail: float = 2.0,
        max_cross: float = 1.5,
        max_gust: float = 0.8,
    ) -> WindField:
        if seed == nominal_seed:
            return cls((0.0, 0.0, 0.0), 0.0, 0.25, 0.0)
        rng = np.random.default_rng(seed + 7919)
        wx = float(rng.uniform(-max_head_tail, max_head_tail))
        wy = float(rng.uniform(-max_cross, max_cross))
        gust = float(rng.uniform(0.0, max_gust))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        return cls((wx, wy, 0.0), gust, 0.25, phase)

    def sample(self, t: float) -> np.ndarray:
        if self.gust_amp <= 0.0:
            return self.base_vec.copy()
        s = math.sin(2.0 * math.pi * self.gust_freq_hz * t + self.phase)
        return self.base_vec + np.array([self.gust_amp * s, 0.5 * self.gust_amp * s, 0.0])


class ProjectileAeroHook:
    """Angle-of-attack aerodynamics (lift, drag, pitching moment) for javelin/discus/shot."""

    def __init__(
        self,
        body_name: str,
        body_axis_local: tuple[float, float, float] = (1.0, 0.0, 0.0),
        ref_area: float = 0.015,
        cd0: float = 0.25,
        cd_alpha2: float = 1.8,
        cl_alpha: float = 1.2,
        cm_alpha: float = -0.06,
        spin_lift_coeff: float = 0.0,
        air_density: float = 1.225,
        wind: WindField | None = None,
    ) -> None:
        self.body_name = body_name
        axis = np.asarray(body_axis_local, dtype=np.float64)
        self.body_axis_local = axis / (np.linalg.norm(axis) + 1e-12)
        self.ref_area = ref_area
        self.cd0 = cd0
        self.cd_alpha2 = cd_alpha2
        self.cl_alpha = cl_alpha
        self.cm_alpha = cm_alpha
        self.spin_lift_coeff = spin_lift_coeff
        self.air_density = air_density
        self.wind = wind or WindField()

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData, active: bool = True) -> None:
        if not active:
            return
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.body_name)
        if bid < 0:
            return

        # Body world linear velocity and angular velocity from cvel ([rot(3), lin(3)])
        omega = data.cvel[bid, 0:3]
        vel = data.cvel[bid, 3:6]
        v_rel = vel - self.wind.sample(float(data.time))
        speed = float(np.linalg.norm(v_rel))
        if speed < 1e-3:
            return

        v_hat = v_rel / speed
        rot = data.xmat[bid].reshape(3, 3)
        axis_world = rot @ self.body_axis_local

        # Angle of attack between body axis and relative airspeed
        cos_a = float(np.clip(np.dot(axis_world, v_hat), -1.0, 1.0))
        alpha = math.acos(cos_a)
        sin_a = math.sin(alpha)
        q_dyn = 0.5 * self.air_density * speed * speed * self.ref_area

        # Drag opposes v_hat
        cd = self.cd0 + self.cd_alpha2 * (sin_a * sin_a)
        f_drag = -q_dyn * cd * v_hat

        # Lift perpendicular to v_hat in the plane of (v_hat, axis_world)
        lift_dir = axis_world - cos_a * v_hat
        lift_norm = float(np.linalg.norm(lift_dir))
        if lift_norm > 1e-6:
            lift_dir = lift_dir / lift_norm
            cl = self.cl_alpha * math.sin(2.0 * alpha)
            f_lift = q_dyn * cl * lift_dir
        else:
            f_lift = np.zeros(3)

        # Optional Magnus / spin-induced lift
        f_magnus = np.zeros(3)
        if self.spin_lift_coeff > 0.0:
            f_magnus = self.spin_lift_coeff * self.air_density * self.ref_area * np.cross(omega, v_rel)

        # Weathercock / pitching restoring torque
        pitch_axis = np.cross(v_hat, axis_world)
        tau_pitch = q_dyn * self.cm_alpha * pitch_axis - 0.002 * speed * omega

        data.xfrc_applied[bid, 0:3] += f_drag + f_lift + f_magnus
        data.xfrc_applied[bid, 3:6] += tau_pitch


class HydrodynamicsHook:
    """Buoyancy + anisotropic quadratic drag/propulsion model for Swimming & Triathlon.

    Applies physically grounded per-body buoyancy below `water_z` and quadratic
    drag proportional to limb surface area & velocity, so arm strokes and leg kicks
    genuinely generate forward thrust through the water.
    """

    def __init__(
        self,
        water_z: float = 1.0,
        water_x_range: tuple[float, float] = (-100.0, 100.0),
        water_y_range: tuple[float, float] = (-100.0, 100.0),
        water_density: float = 1000.0,
        buoyancy_ratio: float = 1.04,
        linear_damping: float = 4.0,
        angular_damping: float = 1.2,
        current_vec: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.water_z = float(water_z)
        self.water_x_range = water_x_range
        self.water_y_range = water_y_range
        self.water_density = float(water_density)
        self.buoyancy_ratio = float(buoyancy_ratio)
        self.linear_damping = float(linear_damping)
        self.angular_damping = float(angular_damping)
        self.current_vec = np.asarray(current_vec, dtype=np.float64)

        # Effective cross-section & drag coefficients by body keyword
        # Hands/forearms/feet get higher paddle drag so strokes propel strongly.
        self._body_drag_table: dict[str, tuple[float, float]] = {
            "wrist": (0.024, 1.35),
            "hand": (0.012, 1.45),
            "elbow": (0.022, 1.15),
            "ankle": (0.030, 1.35),
            "knee": (0.028, 1.05),
            "torso": (0.085, 0.65),
            "pelvis": (0.060, 0.70),
        }

    def _drag_params(self, name: str) -> tuple[float, float]:
        for kw, params in self._body_drag_table.items():
            if kw in name:
                return params
        return (0.016, 0.90)

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        g = abs(float(model.opt.gravity[2]))
        x_lo, x_hi = self.water_x_range
        y_lo, y_hi = self.water_y_range

        for bid in range(1, model.nbody):
            mass = float(model.body_mass[bid])
            if mass <= 1e-6:
                continue
            pos = data.xipos[bid]
            if not (x_lo <= pos[0] <= x_hi and y_lo <= pos[1] <= y_hi):
                continue

            depth = self.water_z - float(pos[2])
            if depth <= -0.06:
                continue

            # Smooth submersion fraction in [0, 1] across a 12 cm surface band
            submersion = float(np.clip((depth + 0.06) / 0.12, 0.0, 1.0))

            # Buoyancy (slightly higher on torso/pelvis to mimic lung buoyancy)
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            b_mult = self.buoyancy_ratio * (1.12 if ("torso" in bname or "pelvis" in bname) else 0.95)
            f_buoy = np.array([0.0, 0.0, submersion * mass * g * b_mult], dtype=np.float64)

            # Velocity relative to water current
            omega = data.cvel[bid, 0:3]
            vel = data.cvel[bid, 3:6]
            v_rel = vel - self.current_vec
            speed = float(np.linalg.norm(v_rel))

            area, cd = self._drag_params(bname)
            f_quad = -0.5 * self.water_density * cd * area * submersion * speed * v_rel
            f_lin = -self.linear_damping * submersion * mass * v_rel
            # Clamp single-body fluid force to prevent numerical blowup
            f_drag = f_quad + f_lin
            f_norm = float(np.linalg.norm(f_drag))
            max_f = 400.0 * max(mass, 0.25)
            if f_norm > max_f:
                f_drag = f_drag * (max_f / f_norm)

            tau_drag = -self.angular_damping * submersion * max(mass, 0.1) * omega

            data.xfrc_applied[bid, 0:3] += f_buoy + f_drag
            data.xfrc_applied[bid, 3:6] += tau_drag


class IceSnowGlideHook:
    """Anisotropic ice/snow glide & edge-carving hook for Winter skating & skiing events.

    Applies low longitudinal glide resistance along the skate/ski heading, strong lateral
    edge grip perpendicular to heading, and roll-coupled carving centripetal force whenever
    tracked skate/ski bodies are on or near the ice/snow surface.
    """

    def __init__(
        self,
        body_names: tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link"),
        local_forward_axis: tuple[float, float, float] = (1.0, 0.0, 0.0),
        local_up_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
        surface_z_fn: Callable[[float, float], float] | None = None,
        contact_clearance: float = 0.085,
        mu_longitudinal: float = 0.025,
        mu_lateral: float = 0.95,
        lateral_damping: float = 18.0,
        edge_carve_gain: float = 24.0,
        effective_load_mass_kg: float = 17.5,
        max_force_n: float = 320.0,
    ) -> None:
        self.body_names = tuple(body_names)
        fwd = np.asarray(local_forward_axis, dtype=np.float64)
        self.local_forward_axis = fwd / (np.linalg.norm(fwd) + 1e-12)
        up = np.asarray(local_up_axis, dtype=np.float64)
        self.local_up_axis = up / (np.linalg.norm(up) + 1e-12)
        self.surface_z_fn = surface_z_fn
        self.contact_clearance = float(contact_clearance)
        self.mu_longitudinal = float(mu_longitudinal)
        self.mu_lateral = float(mu_lateral)
        self.lateral_damping = float(lateral_damping)
        self.edge_carve_gain = float(edge_carve_gain)
        self.effective_load_mass_kg = float(effective_load_mass_kg)
        self.max_force_n = float(max_force_n)
        self._vel6 = np.zeros(6, dtype=np.float64)

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        g = abs(float(model.opt.gravity[2])) if model.opt.gravity[2] != 0.0 else 9.81
        normal_load = self.effective_load_mass_kg * g

        for bname in self.body_names:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid < 0:
                continue
            pos = data.xpos[bid]
            surf_z = self.surface_z_fn(float(pos[0]), float(pos[1])) if self.surface_z_fn else 0.0
            if float(pos[2]) - surf_z > self.contact_clearance:
                continue

            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, bid, self._vel6, 0)
            vel = self._vel6[3:6]

            rot = data.xmat[bid].reshape(3, 3)
            fwd_w = rot @ self.local_forward_axis
            fwd_xy = np.array([fwd_w[0], fwd_w[1], 0.0], dtype=np.float64)
            fnorm = float(np.linalg.norm(fwd_xy))
            if fnorm < 1e-4:
                continue
            fwd_hat = fwd_xy / fnorm
            lat_hat = np.array([-fwd_hat[1], fwd_hat[0], 0.0], dtype=np.float64)

            v_fwd = float(np.dot(vel, fwd_hat))
            v_lat = float(np.dot(vel, lat_hat))

            # Anisotropic Coulomb-tanh glide friction + viscous lateral edge resistance
            f_long = -self.mu_longitudinal * normal_load * math.tanh(v_fwd / 0.15) * fwd_hat
            f_lat = (
                -self.mu_lateral * normal_load * math.tanh(v_lat / 0.10)
                - self.lateral_damping * v_lat
            ) * lat_hat

            # Edge-carving lateral centripetal force driven by body roll tilt into turn
            up_w = rot @ self.local_up_axis
            roll_sin = float(np.clip(np.dot(up_w, lat_hat), -0.85, 0.85))
            v_fwd_sq = min(v_fwd * v_fwd, 36.0)
            f_carve = self.edge_carve_gain * roll_sin * v_fwd_sq * lat_hat

            f_tot = f_long + f_lat + f_carve
            f_norm = float(np.linalg.norm(f_tot))
            if f_norm > self.max_force_n:
                f_tot = f_tot * (self.max_force_n / f_norm)

            data.xfrc_applied[bid, 0:3] += f_tot


def add_weld_equality(
    spec: mujoco.MjSpec,
    name: str,
    body1: str,
    body2: str,
    anchor1: tuple[float, float, float] = (0.0, 0.0, 0.0),
    relpose_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    relpose_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    torquescale: float = 1.0,
) -> mujoco.MjsEquality:
    """Create a MuJoCo 4.x compatible weld equality constraint on `spec`."""
    eq = spec.add_equality()
    eq.name = name
    eq.type = mujoco.mjtEq.mjEQ_WELD
    eq.objtype = mujoco.mjtObj.mjOBJ_BODY
    eq.name1 = body1
    eq.name2 = body2
    data = np.zeros(len(eq.data), dtype=np.float64)
    data[0:3] = anchor1
    data[3:6] = relpose_pos
    data[6:10] = relpose_quat
    data[10] = torquescale
    eq.data = data
    eq.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    eq.solref = [0.008, 1.0]
    return eq


class GripWeldHook:
    """Lawful hold-and-release wrapper around a MuJoCo equality weld constraint.

    Allows reliable initial grip of equipment (shot, javelin, discus, hammer handle,
    pole, bicycle handlebars) without numerical contact jitter, and cleanly releases
    when the policy commands release (action channel > 0.5) or force exceeds breakaway.
    """

    def __init__(self, eq_name: str, one_shot_release: bool = True) -> None:
        self.eq_name = eq_name
        self.one_shot_release = one_shot_release
        self.released = False
        self.release_time: float | None = None

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, initially_active: bool = True) -> None:
        self.released = not initially_active
        self.release_time = None
        eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, self.eq_name)
        if eq_id >= 0:
            data.eq_active[eq_id] = 1 if initially_active else 0

    def update(self, model: mujoco.MjModel, data: mujoco.MjData, release_cmd: float) -> bool:
        eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, self.eq_name)
        if eq_id < 0:
            return False
        if self.one_shot_release:
            if not self.released and release_cmd > 0.5:
                self.released = True
                self.release_time = float(data.time)
                data.eq_active[eq_id] = 0
        else:
            active = release_cmd <= 0.5
            data.eq_active[eq_id] = 1 if active else 0
            if not active and not self.released:
                self.release_time = float(data.time)
            self.released = not active
        return self.released


def iter_geom_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_a: str | None = None,
    geom_b: str | None = None,
):
    """Yield `(name1, name2, contact)` pairs matching optional geom name filters."""
    for i in range(data.ncon):
        con = data.contact[i]
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
        if geom_a is None and geom_b is None:
            yield n1, n2, con
        elif geom_b is None:
            if n1 == geom_a or n2 == geom_a:
                yield n1, n2, con
        else:
            if (n1 == geom_a and n2 == geom_b) or (n1 == geom_b and n2 == geom_a):
                yield n1, n2, con


def get_body_contact_positions(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_prefix: str,
    target_geom_name: str,
) -> list[np.ndarray]:
    """Return world contact positions where any geom on bodies matching prefix hits target geom."""
    positions: list[np.ndarray] = []
    target_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, target_geom_name)
    if target_id < 0:
        return positions
    for i in range(data.ncon):
        con = data.contact[i]
        other_geom = -1
        if con.geom1 == target_id:
            other_geom = con.geom2
        elif con.geom2 == target_id:
            other_geom = con.geom1
        if other_geom < 0:
            continue
        bid = int(model.geom_bodyid[other_geom])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if body_prefix in bname:
            positions.append(con.pos.copy())
    return positions


G1_FOOT_BODY_NAMES: frozenset[str] = frozenset(
    {
        "left_ankle_roll_link",
        "right_ankle_roll_link",
        "left_ankle_pitch_link",
        "right_ankle_pitch_link",
    }
)

_G1_BODY_TOKENS: tuple[str, ...] = (
    "pelvis",
    "torso",
    "waist",
    "hip_",
    "knee_",
    "ankle_",
    "shoulder_",
    "elbow_",
    "wrist_",
    "hand_",
    "head",
)


def is_g1_robot_body(body_name: str) -> bool:
    """Return True if `body_name` belongs to the Unitree G1 humanoid body tree."""
    return any(tok in body_name for tok in _G1_BODY_TOKENS)


def detect_non_foot_floor_contact(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    floor_geom_name: str,
    allowed_bodies: frozenset[str] = G1_FOOT_BODY_NAMES,
) -> str | None:
    """Return offending G1 body name if any non-foot robot body contacts the floor geom."""
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, floor_geom_name)
    if floor_id < 0:
        return None
    for i in range(data.ncon):
        con = data.contact[i]
        other_geom = -1
        if con.geom1 == floor_id:
            other_geom = int(con.geom2)
        elif con.geom2 == floor_id:
            other_geom = int(con.geom1)
        if other_geom < 0:
            continue
        bid = int(model.geom_bodyid[other_geom])
        if bid <= 0:
            continue
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if not is_g1_robot_body(bname):
            continue
        if bname not in allowed_bodies:
            return bname
    return None


def set_joint_damping(joint: mujoco.MjsJoint, value: float) -> None:
    """Assign `MjsJoint.damping` compatibly across MuJoCo 3.x (scalar) and 4.x (vector)."""
    cur = joint.damping
    if hasattr(cur, "__len__"):
        arr = np.zeros(len(cur), dtype=np.float64)
        arr[0] = float(value)
        joint.damping = arr
    else:
        joint.damping = float(value)


def set_joint_stiffness(joint: mujoco.MjsJoint, value: float) -> None:
    """Assign `MjsJoint.stiffness` compatibly across MuJoCo 3.x (scalar) and 4.x (vector)."""
    cur = joint.stiffness
    if hasattr(cur, "__len__"):
        arr = np.zeros(len(cur), dtype=np.float64)
        arr[0] = float(value)
        joint.stiffness = arr
    else:
        joint.stiffness = float(value)
