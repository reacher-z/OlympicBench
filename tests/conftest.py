"""Test-session setup shared by every test package.

MuJoCo picks its OpenGL backend from MUJOCO_GL when it is first imported and defaults to GLFW, which
aborts the process on a machine without a display. On a headless machine with MUJOCO_GL unset, use
EGL so the camera tests (and the isolated subprocesses they spawn) can render offscreen. Set
MUJOCO_GL=osmesa yourself on a CPU-only machine without EGL.
"""

from __future__ import annotations

import os

if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    os.environ.setdefault("MUJOCO_GL", "egl")
