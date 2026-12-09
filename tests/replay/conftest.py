"""Shared fixtures for replay tests: cached baseline recordings (each attempt runs once)."""

from __future__ import annotations

import functools
import importlib
from dataclasses import dataclass

import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent
from olympics.core.registry import discover_events, make_event
from olympics.core.runner import run_attempt
from olympics.replay.recorder import TrajectoryRecorder

ALL_EVENTS: tuple[str, ...] = tuple(discover_events().keys())


@dataclass
class Recorded:
    event: BaseOlympicEvent
    result: AttemptResult
    recorder: TrajectoryRecorder
    frames: np.ndarray


def baseline_policy(event_id: str, kind: str):
    mod = importlib.import_module(f"olympics.events.{event_id}.baselines.{kind}_policy")
    return getattr(mod, f"{kind.capitalize()}Policy")()


@functools.cache
def record_baseline(event_id: str, kind: str = "reference", seed: int = 0) -> Recorded:
    event = make_event(event_id)
    rec = TrajectoryRecorder()
    result = run_attempt(event, baseline_policy(event_id, kind), seed=seed, recorder=rec)
    return Recorded(event=event, result=result, recorder=rec, frames=rec.frames)
