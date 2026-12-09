"""Per-event annotation adapters: sync anchors, key-moment marks, and scene physics facts."""

from __future__ import annotations

import json
import math

import pytest

from olympics.replay.annotations import ADAPTERS, annotate

from .conftest import ALL_EVENTS, record_baseline

TIMED = {
    "sprint_100m",
    "hurdles_110m",
    "race_walk",
    "swimming",
    "cycling",
    "triathlon",
    "alpine_skiing",
}
CIRCLE_THROWS = {"discus_throw": 1.00, "hammer_throw": 0.85, "shot_put": 0.85}
DISTANCE = {"long_jump", "javelin_throw", "ski_jumping", "golf_drive", *CIRCLE_THROWS}
HEIGHT = {"high_jump", "pole_vault"}
POINTS = {"freestyle_skiing", "curling", "shooting_pistol"}
GUN_ATTR = {"sprint_100m": "go_time", "hurdles_110m": "gun_time", "race_walk": "gun_time"}


def _ann(event_id: str, kind: str = "reference", seed: int = 0) -> tuple[dict, object]:
    rec = record_baseline(event_id, kind, seed)
    ann = annotate(rec.event, rec.result, rec.frames)
    json.dumps(ann, allow_nan=False)
    return ann, rec


def _marks(ann: dict, kind: str) -> list[dict]:
    return [m for m in ann["marks"] if m["kind"] == kind]


def test_one_adapter_per_event() -> None:
    assert set(ADAPTERS) == set(ALL_EVENTS)
    assert TIMED | DISTANCE | HEIGHT | POINTS == set(ALL_EVENTS)


@pytest.mark.parametrize("seed", [0, 101])
def test_sprint_has_t_gun(seed: int) -> None:
    ann, rec = _ann("sprint_100m", "reference" if seed == 0 else "null", seed)
    assert abs(ann["sync"]["t_gun"] - rec.event.go_time) <= 1e-9
    assert ann["sync"]["t_start"] == 0.0
    gun = _marks(ann, "gun")
    assert len(gun) == 1 and abs(gun[0]["t"] - rec.event.go_time) <= 1e-9


def test_long_jump_landing_mark_matches_score() -> None:
    ann, rec = _ann("long_jump")
    assert rec.result.valid
    (mark,) = _marks(ann, "landing_mark")
    assert mark["value"] == rec.result.raw_score
    assert abs(mark["pos"][0] - rec.event.min_sand_touch_x) < 1e-6
    assert mark["pos"][2] == 0.0
    assert mark["label"] == f"{rec.result.raw_score:.2f} m"
    (takeoff,) = _marks(ann, "takeoff")
    assert takeoff["t"] == pytest.approx(rec.event.takeoff_time)
    assert takeoff["t"] < mark["t"]
    assert "t_gun" not in ann["sync"]


def test_null_policy_produces_header_without_marks() -> None:
    rec = record_baseline("long_jump", "null", 0)
    header, frames = rec.recorder.finish(
        rec.event, rec.result, {"id": "null", "source": "baseline", "preview": True}
    )
    json.dumps(header, allow_nan=False)
    assert header["result"]["valid"] is False
    assert header["result"]["medal"] == "NONE"
    assert header["result"]["normalized_score"] == 0.0
    assert [f["code"] for f in header["result"]["fouls"]] == ["PIT_MISS_FOUL"]
    assert all(m["kind"] == "foul" for m in header["marks"])
    assert header["timing"]["n_frames"] == frames.shape[0]


def test_dnf_raw_score_is_null_in_header() -> None:
    rec = record_baseline("sprint_100m", "null", 0)
    header, _ = rec.recorder.finish(rec.event, rec.result, {"id": "null"})
    text = json.dumps(header, allow_nan=False)
    assert "Infinity" not in text
    assert header["result"]["raw_score"] is None
    assert header["result"]["valid"] is False
    assert not _marks(header, "finish")
    assert _marks(header, "foul")[0]["label"] == "FALL_DNF"


@pytest.mark.parametrize("event_id", ALL_EVENTS)
def test_adapter_runs_on_reference(event_id: str) -> None:
    ann, rec = _ann(event_id)
    result = rec.result
    assert result.valid, f"reference baseline should be valid for {event_id}"
    assert set(ann) == {"sync", "marks", "physics"}
    t_last = float(rec.event.data.time)
    for m in ann["marks"]:
        assert isinstance(m["kind"], str)
        assert 0.0 <= m["t"] <= t_last + 1e-9, m
        if "pos" in m:
            assert len(m["pos"]) == 3 and all(math.isfinite(v) for v in m["pos"])
    assert [m["t"] for m in ann["marks"]] == sorted(m["t"] for m in ann["marks"])
    assert ann["sync"]["t_start"] == 0.0

    if event_id in GUN_ATTR:
        assert ann["sync"]["t_gun"] == pytest.approx(
            getattr(rec.event, GUN_ATTR[event_id]), abs=1e-9
        )
    else:
        assert "t_gun" not in ann["sync"]

    if event_id in TIMED:
        (finish,) = _marks(ann, "finish")
        assert finish["value"] == result.raw_score
        assert finish["label"] == f"{result.raw_score:.2f} s"
    elif event_id in DISTANCE:
        (mark,) = _marks(ann, "landing_mark")
        assert mark["value"] == result.raw_score
        assert mark["pos"][2] == 0.0
        if event_id in CIRCLE_THROWS:
            r = math.hypot(mark["pos"][0], mark["pos"][1]) - CIRCLE_THROWS[event_id]
            assert r == pytest.approx(result.raw_score, abs=1e-3)
        elif event_id == "javelin_throw":
            assert mark["pos"][0] == pytest.approx(result.raw_score, abs=1e-3)
        start_kind = "takeoff" if event_id in {"long_jump", "ski_jumping"} else "release"
        (release,) = _marks(ann, start_kind)
        assert release["t"] < mark["t"]
    elif event_id in POINTS:
        (res_mark,) = _marks(ann, "result")
        assert res_mark["value"] == result.raw_score
        assert res_mark["label"] == f"{result.raw_score:.2f} pts"
    else:
        (clear,) = _marks(ann, "clearance")
        assert clear["value"] == result.raw_score
        assert clear["pos"][2] == pytest.approx(result.raw_score, abs=1e-4)
        assert ann["physics"]["bar_height"] > 0.0
        assert not _marks(ann, "bar_knock")


def test_hurdles_marks_follow_hurdle_state() -> None:
    ann, rec = _ann("hurdles_110m")
    passes = _marks(ann, "hurdle_pass")
    knocks = _marks(ann, "hurdle_knock")
    assert len(passes) == sum(rec.event.hurdle_passed)
    assert len(knocks) == sum(rec.event.hurdle_knocked)
    xs = ann["physics"]["hurdle_xs"]
    assert [m["pos"][0] for m in passes] == xs[: len(passes)]


def test_triathlon_splits_sum_to_finish() -> None:
    ann, rec = _ann("triathlon")
    splits = _marks(ann, "split")
    assert [s["label"].split()[0] for s in splits] == ["SWIM", "BIKE", "RUN"]
    assert sum(s["value"] for s in splits) == pytest.approx(rec.result.raw_score, abs=1e-3)
    assert splits[0]["t"] == pytest.approx(rec.event.t1_time)
    assert splits[1]["t"] == pytest.approx(rec.event.t2_time)
    assert ann["physics"]["water_z"] == 1.40


def test_swimming_physics_has_water_surface() -> None:
    ann, _ = _ann("swimming")
    assert ann["physics"]["water_z"] == 1.40
    assert ann["physics"]["pool_length"] == 25.0


def test_foul_marks_mirror_result_fouls() -> None:
    ann, rec = _ann("pole_vault", "null")
    fouls = _marks(ann, "foul")
    assert [m["label"] for m in fouls] == [
        f.code for f in sorted(rec.result.fouls, key=lambda f: f.time)
    ]
    assert [m["t"] for m in fouls] == sorted(f.time for f in rec.result.fouls)


def test_crossing_below_bar_is_not_a_clearance() -> None:
    ann, rec = _ann("pole_vault", "null")
    assert not _marks(ann, "clearance")
    (under,) = _marks(ann, "under_bar")
    assert under["value"] < ann["physics"]["bar_height"]
    assert under["value"] == round(rec.result.metrics["clearance_height_m"], 4)
    assert _marks(ann, "bar_knock")[0]["t"] == pytest.approx(rec.event.bar_knock_time)
