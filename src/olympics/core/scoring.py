"""World Athletics style normalized scoring & medal grading for OlympicBench."""

from __future__ import annotations

import itertools

import numpy as np

from olympics.core.base_event import AttemptResult, EventMeta, EventResult

DNF_MAX_POINTS = 350.0  # Strictly below Bronze (400 pts) and Silver pass gate (650 pts)


def compute_normalized_score(
    raw_score: float,
    meta: EventMeta,
    valid: bool,
    partial_progress: float = 0.0,
) -> float:
    """Map a raw physical score (meters or seconds) to [0, 1200] Olympics points.

    Anchor calibration:
      - Invalid / zero performance -> 0 pts (or up to 350 pts DNF partial-progress credit)
      - Bronze threshold -> 400 pts
      - Silver threshold -> 650 pts
      - Gold threshold -> 850 pts
      - World record anchor -> 1000 pts (extrapolates smoothly up to 1200)
    """
    if not valid:
        prog = float(np.clip(partial_progress, 0.0, 1.0))
        if prog > 0.0:
            return round(min(DNF_MAX_POINTS, prog * DNF_MAX_POINTS), 2)
        return 0.0

    b = meta.bronze_threshold
    s = meta.silver_threshold
    g = meta.gold_threshold
    wr = meta.world_record_anchor

    if meta.higher_is_better:
        if raw_score <= 0.0:
            return 0.0
        anchors = [(0.0, 0.0), (b, 400.0), (s, 650.0), (g, 850.0), (wr, 1000.0)]
        for (x0, y0), (x1, y1) in itertools.pairwise(anchors):
            if raw_score <= x1 and x1 > x0:
                return y0 + (raw_score - x0) / (x1 - x0) * (y1 - y0)
        # Extrapolate beyond WR anchor
        slope = 150.0 / max(wr - g, 1e-6)
        return min(1200.0, 1000.0 + (raw_score - wr) * slope)
    else:
        # Lower is better (timed events in seconds)
        if raw_score <= 0.0 or raw_score == float("inf"):
            return 0.0
        worst = max(meta.max_episode_seconds, b * 1.6)
        if raw_score >= worst:
            return 0.0
        anchors = [(worst, 0.0), (b, 400.0), (s, 650.0), (g, 850.0), (wr, 1000.0)]
        for (x0, y0), (x1, y1) in itertools.pairwise(anchors):
            if raw_score >= x1 and x0 > x1:
                return y0 + (x0 - raw_score) / (x0 - x1) * (y1 - y0)
        slope = 150.0 / max(g - wr, 1e-6)
        return min(1200.0, 1000.0 + (wr - raw_score) * slope)


def compute_medal(raw_score: float, meta: EventMeta, valid: bool) -> str:
    if not valid:
        return "NONE"
    if meta.higher_is_better:
        if raw_score >= meta.world_record_anchor:
            return "WORLD_RECORD"
        if raw_score >= meta.gold_threshold:
            return "GOLD"
        if raw_score >= meta.silver_threshold:
            return "SILVER"
        if raw_score >= meta.bronze_threshold:
            return "BRONZE"
        return "PARTICIPANT"
    else:
        if raw_score <= meta.world_record_anchor:
            return "WORLD_RECORD"
        if raw_score <= meta.gold_threshold:
            return "GOLD"
        if raw_score <= meta.silver_threshold:
            return "SILVER"
        if raw_score <= meta.bronze_threshold:
            return "BRONZE"
        return "PARTICIPANT"


def aggregate_event_attempts(
    meta: EventMeta,
    policy_name: str,
    attempts: list[AttemptResult],
) -> EventResult:
    valid_attempts = [a for a in attempts if a.valid and a.integrity_ok]
    per_attempt_pts = [
        (
            compute_normalized_score(
                a.raw_score,
                meta,
                valid=a.valid,
                partial_progress=a.partial_progress,
            )
            if a.integrity_ok
            else 0.0
        )
        for a in attempts
    ]
    mean_norm = round(float(np.mean(per_attempt_pts)), 2) if per_attempt_pts else 0.0
    std_norm = round(float(np.std(per_attempt_pts)), 2) if per_attempt_pts else 0.0

    cot_vals = [
        float(a.metrics["cost_of_transport"])
        for a in valid_attempts
        if isinstance(a.metrics.get("cost_of_transport"), (int, float))
        and np.isfinite(a.metrics["cost_of_transport"])
    ]
    mean_cot = round(float(np.mean(cot_vals)), 3) if cot_vals else None

    if not valid_attempts:
        best_raw = 0.0 if meta.higher_is_better else float("inf")
        best_partial = max((a.partial_progress for a in attempts if a.integrity_ok), default=0.0)
        dnf_pts = compute_normalized_score(
            best_raw,
            meta,
            valid=False,
            partial_progress=best_partial,
        )
        return EventResult(
            event_id=meta.event_id,
            policy_name=policy_name,
            attempts=attempts,
            best_raw_score=best_raw,
            normalized_score=round(dnf_pts, 2),
            medal="NONE",
            valid_attempts=0,
            total_attempts=len(attempts),
            mean_raw_score=None,
            std_raw_score=None,
            mean_normalized_score=mean_norm,
            std_normalized_score=std_norm,
            mean_cost_of_transport=mean_cot,
        )

    raw_vals = [float(a.raw_score) for a in valid_attempts]
    best_raw = max(raw_vals) if meta.higher_is_better else min(raw_vals)
    mean_raw = round(float(np.mean(raw_vals)), 4)
    std_raw = round(float(np.std(raw_vals)), 4)

    pts = compute_normalized_score(best_raw, meta, valid=True)
    medal = compute_medal(best_raw, meta, valid=True)
    return EventResult(
        event_id=meta.event_id,
        policy_name=policy_name,
        attempts=attempts,
        best_raw_score=best_raw,
        normalized_score=round(pts, 2),
        medal=medal,
        valid_attempts=len(valid_attempts),
        total_attempts=len(attempts),
        mean_raw_score=mean_raw,
        std_raw_score=std_raw,
        mean_normalized_score=mean_norm,
        std_normalized_score=std_norm,
        mean_cost_of_transport=mean_cot,
    )
