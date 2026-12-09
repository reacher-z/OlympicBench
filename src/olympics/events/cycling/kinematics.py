"""Shared geometric constants and analytical limb IK helpers for G1 track cycling.

This module contains pure NumPy/math geometry routines with no simulator access, so
both the event builder and isolated AthletePolicy implementations can share exact
G1-bicycle kinematic coordinates.
"""

from __future__ import annotations

import math

import numpy as np

# Track & official rule geometry
TRACK_LENGTH_M = 60.0
LANE_HALF_WIDTH_M = 1.50
TRACK_BOUNDS_FOUL_Y_M = 1.55
CRASH_ROLL_LIMIT_RAD = math.radians(55.0)
CRASH_TORSO_Z_MIN_M = 0.35

# G1-scaled articulated track bicycle geometry (in bike_frame local coordinates)
WHEEL_RADIUS_M = 0.27
TIRE_HALF_WIDTH_M = 0.028
REAR_AXLE_X_M = -0.36
FRONT_AXLE_X_M = 0.37
BB_X_M = 0.00
BB_Z_M = 0.24
CRANK_LENGTH_M = 0.115
PEDAL_Y_OFFSET_M = 0.120
GEAR_RATIO = 2.80

HEAD_TUBE_ANGLE_RAD = math.radians(18.0)  # 72 deg head tube angle -> ~5.1 cm positive trail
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


def pitch_quat(rad: float) -> tuple[float, float, float, float]:
    """Return MuJoCo [w, x, y, z] quaternion for a rotation around +Y."""
    return (math.cos(0.5 * rad), 0.0, math.sin(0.5 * rad), 0.0)


def rodrigues_rotate(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotate 3D vector `v` around unit `axis` by `angle` (rad)."""
    c = math.cos(angle)
    s = math.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * float(np.dot(axis, v)) * (1.0 - c)


def leg_ik_for_pedal(crank_angle: float, is_left: bool) -> tuple[float, float, float]:
    """Analytical 2-link sagittal leg IK from pelvis frame to crank pedal spindle.

    Returns `(hip_pitch, knee, ankle_pitch)` in radians.
    """
    ang = crank_angle if is_left else (crank_angle + math.pi)
    px_f = BB_X_M + CRANK_LENGTH_M * math.cos(ang)
    pz_f = BB_Z_M - CRANK_LENGTH_M * math.sin(ang)

    # Transform pedal target from bike_frame into pelvis frame (pitched by PELVIS_PITCH_RAD)
    dx_f = px_f - SEAT_X_M
    dz_f = pz_f - SEAT_Z_M
    cp = math.cos(PELVIS_PITCH_RAD)
    sp = math.sin(PELVIS_PITCH_RAD)
    px_p = cp * dx_f - sp * dz_f
    pz_p = sp * dx_f + cp * dz_f

    # Hip pitch origin in pelvis frame is at (0.0, ±0.0645, -0.1027)
    rx = px_p
    rz = pz_p + 0.1027
    l1 = 0.3366  # hip_pitch -> knee
    l2 = 0.3176  # knee -> foot site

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

    # Frame -> pelvis
    dx_f = float(grip_f[0]) - SEAT_X_M
    dz_f = float(grip_f[2]) - SEAT_Z_M
    cp = math.cos(PELVIS_PITCH_RAD)
    sp = math.sin(PELVIS_PITCH_RAD)
    gx_p = cp * dx_f - sp * dz_f
    gz_p = sp * dx_f + cp * dz_f

    # Pelvis -> torso_link (offset (-0.004, 0, 0.044), pitched by waist_pitch)
    dx_t = gx_p + 0.004
    dz_t = gz_p - 0.044
    cw = math.cos(waist_pitch)
    sw = math.sin(waist_pitch)
    gx_t = cw * dx_t - sw * dz_t
    gz_t = sw * dx_t + cw * dz_t

    # Shoulder pitch origin in torso_link is at (0.004, ±0.1002, 0.2478)
    rx = gx_t - 0.004
    rz = gz_t - 0.2478

    # G1 upper arm & forearm rest geometry at q=0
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
