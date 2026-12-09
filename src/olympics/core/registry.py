"""Zero-conflict automatic event plugin registry."""

from __future__ import annotations

import importlib
import pkgutil

import olympics.events as events_pkg
from olympics.core.base_event import BaseOlympicEvent
from olympics.core.sensor_wrapper import SensorConfig


def discover_events() -> dict[str, type[BaseOlympicEvent]]:
    """Auto-discover all event plugins under `olympics.events.<event_id>.event`."""
    found: dict[str, type[BaseOlympicEvent]] = {}
    for module_info in pkgutil.iter_modules(events_pkg.__path__):
        if not module_info.ispkg:
            continue
        event_mod_name = f"olympics.events.{module_info.name}.event"
        try:
            mod = importlib.import_module(event_mod_name)
        except ModuleNotFoundError:
            continue
        cls = getattr(mod, "EVENT_CLS", None)
        if cls is not None and issubclass(cls, BaseOlympicEvent):
            found[cls.META.event_id] = cls
    return dict(sorted(found.items()))


def get_event_class(event_id: str) -> type[BaseOlympicEvent]:
    events = discover_events()
    if event_id not in events:
        available = ", ".join(events.keys()) or "<none>"
        raise KeyError(f"Unknown event '{event_id}'. Available: {available}")
    return events[event_id]


def make_event(
    event_id: str,
    sensor_config: SensorConfig | str | None = None,
) -> BaseOlympicEvent:
    event = get_event_class(event_id)()
    if sensor_config is not None:
        event.configure_sensors(sensor_config)
    return event
