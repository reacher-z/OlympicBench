"""Dex3 three-finger hand grip/open pose presets for Unitree G1."""

from __future__ import annotations


def grip_close_pose(side: str = "right") -> dict[str, float]:
    """Return closed-finger joint targets for grasping spherical/cylindrical equipment."""
    p = f"{side}_hand"
    if side == "right":
        return {
            f"{p}_thumb_0_joint": 0.0,
            f"{p}_thumb_1_joint": -0.45,
            f"{p}_thumb_2_joint": -0.75,
            f"{p}_index_0_joint": 1.10,
            f"{p}_index_1_joint": 1.20,
            f"{p}_middle_0_joint": 1.10,
            f"{p}_middle_1_joint": 1.20,
        }
    return {
        f"{p}_thumb_0_joint": 0.0,
        f"{p}_thumb_1_joint": 0.45,
        f"{p}_thumb_2_joint": 0.75,
        f"{p}_index_0_joint": -1.10,
        f"{p}_index_1_joint": -1.20,
        f"{p}_middle_0_joint": -1.10,
        f"{p}_middle_1_joint": -1.20,
    }


def grip_open_pose(side: str = "right") -> dict[str, float]:
    """Return open-hand joint targets for clean equipment release."""
    p = f"{side}_hand"
    return {
        f"{p}_thumb_0_joint": 0.0,
        f"{p}_thumb_1_joint": 0.0,
        f"{p}_thumb_2_joint": 0.0,
        f"{p}_index_0_joint": 0.0,
        f"{p}_index_1_joint": 0.0,
        f"{p}_middle_0_joint": 0.0,
        f"{p}_middle_1_joint": 0.0,
    }
