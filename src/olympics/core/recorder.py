"""Offscreen MuJoCo multi-camera video recorder with HUD overlay."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from olympics.core.base_event import BaseOlympicEvent


class ReplayRecorder:
    """Renders broadcast frames during an event rollout and exports MP4."""

    def __init__(
        self,
        width: int = 640,
        height: int = 368,
        fps: int = 25,
        camera_name: str | None = "broadcast",
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.camera_name = camera_name
        self._renderer: mujoco.Renderer | None = None
        self._frames: list[np.ndarray] = []
        self._stride: int = 1
        self._step_counter: int = 0

    def start(self, event: BaseOlympicEvent) -> None:
        assert event.model is not None
        self.close()
        self._renderer = mujoco.Renderer(event.model, height=self.height, width=self.width)
        self._frames = []
        self._step_counter = 0
        control_hz = max(1.0, 1.0 / event.META.control_dt)
        self._stride = max(1, round(control_hz / self.fps))

    def capture(self, event: BaseOlympicEvent, extra_hud: list[str] | None = None) -> None:
        assert self._renderer is not None and event.model is not None and event.data is not None
        if self._step_counter % self._stride != 0:
            self._step_counter += 1
            return
        self._step_counter += 1

        cam = -1
        if self.camera_name:
            cid = mujoco.mj_name2id(event.model, mujoco.mjtObj.mjOBJ_CAMERA, self.camera_name)
            if cid >= 0:
                cam = cid

        self._renderer.update_scene(event.data, camera=cam)
        rgb = self._renderer.render()

        lines = [
            f"{event.META.name} ({event.META.event_id}) | seed={event.seed}",
            f"t = {event.data.time:5.2f}s | fouls = {len(event.fouls)}",
        ]
        lines.extend(event.get_hud_lines())
        if extra_hud:
            lines.extend(extra_hud)

        img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(img, "RGBA")
        box_h = 12 + 16 * len(lines)
        draw.rectangle([(8, 8), (380, 8 + box_h)], fill=(12, 16, 24, 165))
        y = 14
        for line in lines:
            draw.text((16, y), line, fill=(245, 248, 255, 255))
            y += 16
        self._frames.append(np.asarray(img))

    def save(self, out_path: str | Path) -> Path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not self._frames:
            raise RuntimeError("No frames captured; cannot save video.")
        imageio.mimsave(str(out), self._frames, fps=self.fps)
        return out

    def save_keyframes(self, out_dir: str | Path, n_frames: int = 6) -> list[Path]:
        """Export evenly spaced keyframes (always including start and final/foul frame) as PNGs."""
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        total = len(self._frames)
        if total == 0:
            raise RuntimeError("No frames captured; cannot save keyframes.")
        k = max(1, min(int(n_frames), total))
        indices = sorted({round(float(i)) for i in np.linspace(0, total - 1, num=k)})
        saved: list[Path] = []
        for slot, frame_idx in enumerate(indices):
            p = dest / f"keyframe_{slot:02d}_f{frame_idx:04d}.png"
            Image.fromarray(self._frames[frame_idx]).save(p)
            saved.append(p)
        return saved

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
