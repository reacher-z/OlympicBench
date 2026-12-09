"""Broadcast replay recording: compact `.olyr` motion files for the browser renderer.

Not part of the frozen benchmark: nothing here changes how events are simulated or scored.
"""

from olympics.replay.annotations import ADAPTERS, annotate
from olympics.replay.format import MAGIC, VERSION, read_olyr, write_olyr
from olympics.replay.recorder import TrajectoryRecorder
from olympics.replay.scene_export import export_cameras, export_model, export_static_geoms

__all__ = [
    "ADAPTERS",
    "MAGIC",
    "VERSION",
    "TrajectoryRecorder",
    "annotate",
    "export_cameras",
    "export_model",
    "export_static_geoms",
    "read_olyr",
    "write_olyr",
]
