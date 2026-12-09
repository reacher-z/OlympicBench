"""Baseline policies for Olympic Triathlon Sprint (`triathlon`)."""

from olympics.events.triathlon.baselines.naive_policy import NaivePolicy
from olympics.events.triathlon.baselines.null_policy import NullPolicy
from olympics.events.triathlon.baselines.reference_policy import ReferencePolicy

__all__ = ["NaivePolicy", "NullPolicy", "ReferencePolicy"]
