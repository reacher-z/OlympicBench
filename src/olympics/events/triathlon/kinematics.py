"""Shared geometric constants and analytical limb IK helpers for Olympic Triathlon.

Pure NumPy/math geometry routines with no simulator access so both the event
builder and isolated AthletePolicy implementations share exact course and
G1-bicycle kinematic coordinates.
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Unified 3-Stage Olympic Triathlon Course Geometry (along +X)
# ---------------------------------------------------------------------------
STAGE_SWIM = 0
STAGE_BIKE = 1
STAGE_RUN = 2

CORRIDOR_HALF_WIDTH_M = 2.0  # Official course corridor |y| <= 2.0 m

# Leg 1: Swim (x in [0.0, 12.0 m])
SWIM_START_WALL_X_M = -0.30
SWIM_START_X_M = 0.80
SWIM_START_Z_M = 1.35
WATER_Z_M = 1.40
SWIM_END_X_M = 12.0  # T1 swim-exit ramp trigger
BOTTOM_FOUL_Z_M = 0.25

# Leg 2: Cycling (x in [13.0, 43.0 m], 30 m sprint road)
BIKE_START_X_M = 13.0  # T1 waiting bicycle mount line
BIKE_END_X_M = 43.0  # T2 dismount line
T2_RACK_Y_M = 1.65  # Parked bike rack position inside T2 corral after dismount
BIKE_CRASH_ROLL_LIMIT_RAD = math.radians(55.0)
BIKE_CRASH_TORSO_Z_MIN_M = 0.35

# Leg 3: Run (x in [44.0, 56.0 m], 12 m final sprint)
RUN_START_X_M = 44.0
FINISH_X_M = 56.0
RUN_FALL_TORSO_Z_M = 0.36

SWIM_DIST_M = SWIM_END_X_M - SWIM_START_X_M  # 11.2 m
BIKE_DIST_M = BIKE_END_X_M - BIKE_START_X_M  # 30.0 m
RUN_DIST_M = FINISH_X_M - RUN_START_X_M  # 12.0 m
TOTAL_COURSE_DIST_M = SWIM_DIST_M + BIKE_DIST_M + RUN_DIST_M  # 53.2 m

# ---------------------------------------------------------------------------
# G1-Scaled Articulated 3D Bicycle Geometry (in bike_frame local coordinates)
# ---------------------------------------------------------------------------
WHEEL_RADIUS_M = 0.27
TIRE_HALF_WIDTH_M = 0.028
REAR_AXLE_X_M = -0.36
FRONT_AXLE_X_M = 0.37
BB_X_M = 0.00
BB_Z_M = 0.24
CRANK_LENGTH_M = 0.115
PEDAL_Y_OFFSET_M = 0.120
GEAR_RATIO = 2.80

HEAD_TUBE_ANGLE_RAD = math.radians(18.0)  # 72 deg head tube -> positive trail
FORK_PIVOT_X_M = 0.22
FORK_PIVOT_Z_M = 0.62

# Handlebar grip coordinates in bike_frame at steer_angle = 0
GRIP_X_M = 0.24
GRIP_Y_M = 0.175
GRIP_Z_M = 0.82

# Pelvis / saddle mount pose in bike_frame coordinates
SEAT_X_M = -0.15
SEAT_Z_M = 0.76
PELVIS_PITCH_RAD = math.radians(12.0)

# Unit steering axis in bike_frame coordinates
STEER_AXIS_LOCAL = np.array(
    [-math.sin(HEAD_TUBE_ANGLE_RAD), 0.0, math.cos(HEAD_TUBE_ANGLE_RAD)],
    dtype=np.float64,
)

# Running leg lengths for planar 2-link IK
RUN_L_THIGH = 0.336
RUN_L_SHIN = 0.300


def pitch_quat(rad: float) -> tuple[float, float, float, float]:
    """Return MuJoCo [w, x, y, z] quaternion for a rotation around +Y."""
    return (math.cos(0.5 * rad), 0.0, math.sin(0.5 * rad), 0.0)


def prone_quat_with_yaw(yaw_rad: float) -> np.ndarray:
    """Return [w, x, y, z] quaternion for prone face-down along +X with small world-Z yaw."""
    cy = math.cos(0.5 * yaw_rad)
    sy = math.sin(0.5 * yaw_rad)
    cp = math.cos(math.pi * 0.25)
    sp = math.sin(math.pi * 0.25)
    return np.array([cy * cp, -sy * sp, cy * sp, sy * cp], dtype=np.float64)


def rodrigues_rotate(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotate 3D vector `v` around unit `axis` by `angle` (rad)."""
    c = math.cos(angle)
    s = math.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * float(np.dot(axis, v)) * (1.0 - c)


def quat_to_euler(q: np.ndarray) -> tuple[float, float, float]:
    """Convert MuJoCo [w, x, y, z] quaternion to intrinsic ZYX (roll, pitch, yaw)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def leg_ik_for_pedal(crank_angle: float, is_left: bool) -> tuple[float, float, float]:
    """Analytical 2-link sagittal leg IK from pelvis frame to crank pedal spindle.

    Returns `(hip_pitch, knee, ankle_pitch)` in radians.
    """
    ang = crank_angle if is_left else (crank_angle + math.pi)
    px_f = BB_X_M + CRANK_LENGTH_M * math.cos(ang)
    pz_f = BB_Z_M - CRANK_LENGTH_M * math.sin(ang)

    dx_f = px_f - SEAT_X_M
    dz_f = pz_f - SEAT_Z_M
    cp = math.cos(PELVIS_PITCH_RAD)
    sp = math.sin(PELVIS_PITCH_RAD)
    px_p = cp * dx_f - sp * dz_f
    pz_p = sp * dx_f + cp * dz_f

    rx = px_p
    rz = pz_p + 0.1027
    l1 = 0.3366
    l2 = 0.3176

    d = min(max(math.hypot(rx, rz), abs(l1 - l2) + 0.02), l1 + l2 - 0.015)
    cos_knee = max(-1.0, min(1.0, (d * d - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)))
    knee = math.acos(cos_knee)

    alpha = math.atan2(rx, -rz)
    beta = math.atan2(l2 * math.sin(knee), l1 + l2 * math.cos(knee))
    hip_pitch = -(alpha + beta)
    ankle_pitch = max(-0.80, min(0.45, -(hip_pitch + knee) - PELVIS_PITCH_RAD))
    return hip_pitch, knee, ankle_pitch


def arm_ik_for_grip(
    steer_angle: float,
    waist_pitch: float,
    is_left: bool,
) -> tuple[float, float, float]:
    """Analytical 2-link sagittal arm IK from torso frame to rotated handlebar grip.

    Returns `(shoulder_pitch, shoulder_roll, elbow)` in radians.
    """
    sign = 1.0 if is_left else -1.0
    grip_rel_fork = np.array(
        [GRIP_X_M - FORK_PIVOT_X_M, sign * GRIP_Y_M, GRIP_Z_M - FORK_PIVOT_Z_M],
        dtype=np.float64,
    )
    grip_f = np.array(
        [FORK_PIVOT_X_M, 0.0, FORK_PIVOT_Z_M], dtype=np.float64
    ) + rodrigues_rotate(grip_rel_fork, STEER_AXIS_LOCAL, steer_angle)

    dx_f = float(grip_f[0]) - SEAT_X_M
    dz_f = float(grip_f[2]) - SEAT_Z_M
    cp = math.cos(PELVIS_PITCH_RAD)
    sp = math.sin(PELVIS_PITCH_RAD)
    gx_p = cp * dx_f - sp * dz_f
    gz_p = sp * dx_f + cp * dz_f

    dx_t = gx_p + 0.004
    dz_t = gz_p - 0.044
    cw = math.cos(waist_pitch)
    sw = math.sin(waist_pitch)
    gx_t = cw * dx_t - sw * dz_t
    gz_t = sw * dx_t + cw * dz_t

    rx = gx_t - 0.004
    rz = gz_t - 0.2478

    l1 = math.hypot(0.0158, 0.1865)
    l2 = math.hypot(0.2590, 0.0200)
    a1_0 = math.atan2(0.0158, 0.1865)
    a2_0 = math.atan2(0.2590, 0.0200)

    d = min(max(math.hypot(rx, rz), abs(l1 - l2) + 0.02), l1 + l2 - 0.015)
    cos_bend = max(-1.0, min(1.0, (d * d - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)))
    phi_bend = math.acos(cos_bend)
    alpha = math.atan2(rx, -rz)
    beta = math.atan2(l2 * math.sin(phi_bend), l1 + l2 * math.cos(phi_bend))
    theta1 = alpha - beta

    q_sh = a1_0 - theta1
    q_el = (a2_0 - a1_0) - phi_bend
    dy = abs(float(grip_f[1])) - 0.1486
    q_roll = sign * float(np.clip(dy / 0.25, -0.35, 0.35))
    return q_sh, q_roll, q_el


def run_leg_ik(x: float, z: float, margin: float = 0.006) -> tuple[float, float]:
    """Planar 2-link sagittal leg IK for bipedal walking/running returning (hip_pitch, knee)."""
    r_max = RUN_L_THIGH + RUN_L_SHIN - margin
    r_min = 0.16
    r = math.sqrt(max(r_min * r_min, min(r_max * r_max, x * x + z * z)))
    cos_k = max(
        -1.0,
        min(
            1.0,
            (r * r - RUN_L_THIGH * RUN_L_THIGH - RUN_L_SHIN * RUN_L_SHIN)
            / (2.0 * RUN_L_THIGH * RUN_L_SHIN),
        ),
    )
    knee = math.acos(cos_k)
    hip_pitch = -(
        math.atan2(x, max(1e-4, z))
        + math.atan2(RUN_L_SHIN * math.sin(knee), RUN_L_THIGH + RUN_L_SHIN * math.cos(knee))
    )
    return hip_pitch, knee
