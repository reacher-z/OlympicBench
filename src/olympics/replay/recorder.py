"""`TrajectoryRecorder`: records ``qpos`` per control step through the runner's recorder hook.

``core.runner.run_attempt`` and ``run_attempt_isolated`` call ``recorder.start(event)`` once
after ``reset`` and ``recorder.capture(event)`` right after it and after every control step.
This class implements that duck-typed interface (same as ``core.recorder.ReplayRecorder``),
so frame 0 is the post-reset state and ``n_frames == sim_steps + 1``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent
from olympics.core.scoring import compute_medal, compute_normalized_score
from olympics.replay.annotations import annotate
from olympics.replay.format import FORMAT_NAME, VERSION, sanitize_json
from olympics.replay.scene_export import export_cameras, export_model, export_static_geoms

AGENT_SOURCES = ("agent_submission", "baseline", "harbor_solution")


def normalize_agent(agent: dict[str, Any]) -> dict[str, Any]:
    """Fill the header ``agent`` block, defaulting to a neutral baseline preview."""
    agent_id = str(agent.get("id") or "unknown")
    source = str(agent.get("source") or "baseline")
    if source not in AGENT_SOURCES:
        raise ValueError(f"agent.source must be one of {AGENT_SOURCES}, got {source!r}")
    return {
        "id": agent_id,
        "display_name": str(agent.get("display_name") or agent_id),
        "provider": str(agent.get("provider") or "baseline"),
        "policy_name": str(agent.get("policy_name") or agent_id),
        "source": source,
        "preview": bool(agent.get("preview", source == "baseline")),
    }


def result_block(event: BaseOlympicEvent, result: AttemptResult) -> dict[str, Any]:
    """Header ``result``: the judged attempt plus its benchmark tier from ``core.scoring``."""
    meta = event.META
    valid = bool(result.valid and result.integrity_ok)
    raw = float(result.raw_score)
    return {
        "valid": valid,
        "raw_score": raw,
        "medal": compute_medal(raw, meta, valid),
        "normalized_score": round(compute_normalized_score(raw, meta, valid), 2),
        "fouls": [{"t": float(f.time), "code": f.code, "message": f.message} for f in result.fouls],
        "metrics": dict(result.metrics),
        "duration_s": float(result.duration_s),
        "sim_steps": int(result.sim_steps),
        "integrity_ok": bool(result.integrity_ok),
    }


class TrajectoryRecorder:
    """Stores ``event.data.qpos`` (float32) at reset and after each control step."""

    def __init__(self) -> None:
        self._frames: list[np.ndarray] = []
        self._times: list[float] = []
        self._dt: float = 0.0

    def start(self, event: BaseOlympicEvent) -> None:
        self._frames = []
        self._times = []
        self._dt = float(event.META.control_dt)

    def capture(self, event: BaseOlympicEvent, extra_hud: list[str] | None = None) -> None:
        assert event.data is not None
        self._frames.append(np.array(event.data.qpos, dtype=np.float32, copy=True))
        self._times.append(float(event.data.time))

    @property
    def frames(self) -> np.ndarray:
        if not self._frames:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack(self._frames).astype(np.float32, copy=False)

    @property
    def times(self) -> np.ndarray:
        return np.asarray(self._times, dtype=np.float64)

    def finish(
        self,
        event: BaseOlympicEvent,
        result: AttemptResult,
        agent: dict[str, Any],
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Build the `.olyr` header for the finished attempt; returns ``(header, frames)``."""
        assert event.model is not None
        frames = self.frames
        if frames.shape[0] == 0:
            raise RuntimeError(
                "TrajectoryRecorder captured no frames; was it passed to the runner?"
            )
        meta = event.META
        ann = annotate(event, result, frames, self.times)
        header: dict[str, Any] = {
            "format": FORMAT_NAME,
            "version": VERSION,
            "event": {
                "id": meta.event_id,
                "name": meta.name,
                "category": meta.category,
                "unit": meta.unit,
                "higher_is_better": bool(meta.higher_is_better),
            },
            "seed": int(event.seed),
            "agent": normalize_agent(agent),
            "result": result_block(event, result),
            "timing": {
                "dt": self._dt or float(meta.control_dt),
                "n_frames": int(frames.shape[0]),
                "t0": float(self._times[0]),
                "t_last": float(self._times[-1]),
            },
            "sync": ann["sync"],
            "marks": ann["marks"],
            "physics": ann["physics"],
            "model": export_model(event.model),
            "static_geoms": export_static_geoms(event.model),
            "cameras": export_cameras(event.model),
        }
        return sanitize_json(header), frames
