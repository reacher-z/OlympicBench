"""CLI scripts: `record_replays.py` (files + index.json) and `export_golden_fk.py` (FK fixtures)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import mujoco
import numpy as np
import pytest

from olympics.core.registry import make_event
from olympics.replay.format import read_olyr

from .fk_reference import forward_kinematics, quat_angle

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
INDEX_KEYS = {
    "event",
    "agent_id",
    "display_name",
    "provider",
    "source",
    "preview",
    "seed",
    "valid",
    "raw_score",
    "unit",
    "medal",
    "normalized_score",
    "featured",
    "path",
    "bytes",
}


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_script_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_record_baselines_writes_files_and_index(tmp_path: Path) -> None:
    rr = _load("record_replays")
    assert (
        rr.main(["--baselines", "--event", "shot_put", "--seeds", "0", "--out", str(tmp_path)]) == 0
    )

    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.olyr"))
    assert files == [
        "shot_put/naive__s0.olyr",
        "shot_put/null__s0.olyr",
        "shot_put/reference__s0.olyr",
    ]

    index = json.loads((tmp_path / "index.json").read_text())
    assert isinstance(index["generated"], str)
    entries = index["entries"]
    assert len(entries) == 3
    for e in entries:
        assert set(e) == INDEX_KEYS
        header, frames = read_olyr(tmp_path / e["path"])
        assert e["bytes"] == (tmp_path / e["path"]).stat().st_size
        assert e["source"] == header["agent"]["source"] == "baseline"
        assert e["preview"] is True and header["agent"]["preview"] is True
        assert e["provider"] == header["agent"]["provider"] == "baseline"
        assert e["agent_id"] == header["agent"]["id"]
        assert e["valid"] == header["result"]["valid"]
        assert e["raw_score"] == header["result"]["raw_score"]
        assert e["medal"] == header["result"]["medal"]
        assert e["unit"] == "m"
        assert e["featured"] is True  # one seed per agent
        assert frames.shape == (header["timing"]["n_frames"], header["model"]["nq"])
    by_agent = {e["agent_id"]: e for e in entries}
    assert by_agent["null"]["valid"] is False
    assert by_agent["reference"]["valid"] is True
    assert by_agent["reference"]["display_name"] == "Reference"


def test_record_policy_isolated_merges_into_index(tmp_path: Path) -> None:
    rr = _load("record_replays")
    rr.main(["--baselines", "--kinds", "reference", "--event", "shot_put", "--out", str(tmp_path)])
    code = rr.main(
        [
            "--policy",
            "olympics.events.shot_put.baselines.naive_policy:NaivePolicy",
            "--agent-id",
            "gpt-6.1-sol_reasoning_high",
            "--event",
            "shot_put",
            "--seeds",
            "0,101",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    entries = json.loads((tmp_path / "index.json").read_text())["entries"]
    gpt = [e for e in entries if e["agent_id"] == "gpt-6.1-sol_reasoning_high"]
    assert sorted(e["seed"] for e in gpt) == [0, 101]
    assert {e["provider"] for e in gpt} == {"openai"}
    assert {e["display_name"] for e in gpt} == {"GPT 6.1 Sol"}
    assert {e["source"] for e in gpt} == {"harbor_solution"}
    assert sum(e["featured"] for e in gpt) == 1
    best = max((e for e in gpt if e["valid"]), key=lambda e: e["raw_score"])
    assert best["featured"] is True
    assert any(e["agent_id"] == "reference" for e in entries)


def test_submissions_dir_records_featured_best_seed(tmp_path: Path) -> None:
    rr = _load("record_replays")
    subs = tmp_path / "subs" / "shot_put"
    subs.mkdir(parents=True)
    policy_src = (
        "from olympics.events.shot_put.baselines.naive_policy import NaivePolicy\n\n"
        "class SubmittedPolicy(NaivePolicy):\n    name = 'submitted'\n"
    )
    (subs / "gemini-4-neon_reasoning_high.py").write_text(policy_src)
    out = tmp_path / "out"
    code = rr.main(
        [
            "--submissions-dir",
            str(tmp_path / "subs"),
            "--event",
            "shot_put",
            "--seeds",
            "0,101",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    entries = json.loads((out / "index.json").read_text())["entries"]
    assert {e["agent_id"] for e in entries} == {"gemini-4-neon_reasoning_high"}
    assert {e["source"] for e in entries} == {"agent_submission"}
    assert {e["preview"] for e in entries} == {False}
    assert {e["provider"] for e in entries} == {"google"}
    assert sum(e["featured"] for e in entries) == 1


@pytest.mark.parametrize("event_id", ["shot_put", "hammer_throw"])
def test_golden_fixture_is_self_consistent(event_id: str, tmp_path: Path) -> None:
    gf = _load("export_golden_fk")
    path = gf.export_event(event_id, tmp_path)
    fixture = json.loads(path.read_text())
    assert path.name == f"{event_id}_golden.json"
    assert fixture["event"] == event_id
    model = fixture["model"]
    n = fixture["n_frames"]
    assert [f["k"] for f in fixture["frames"]] == [0, n // 4, n // 2, 3 * n // 4, n - 1]

    event = make_event(event_id)
    event.reset(seed=0)
    nbody = event.model.nbody
    for f in fixture["frames"]:
        assert len(f["qpos"]) == model["nq"]
        assert len(f["xpos"]) == nbody and len(f["xquat"]) == nbody
        assert np.array_equal(np.float32(f["qpos"]), np.asarray(f["qpos"]))  # float32-exact values
        poses = forward_kinematics(model, np.asarray(f["qpos"]))
        for b in model["bodies"]:
            xpos, xquat = poses[b["id"]]
            assert np.allclose(xpos, f["xpos"][b["id"]], atol=1e-9)
            assert quat_angle(xquat, np.asarray(f["xquat"][b["id"]])) < 1e-7

    # The fixture's xpos is MuJoCo's own answer for that qpos.
    data = mujoco.MjData(event.model)
    data.qpos[:] = fixture["frames"][2]["qpos"]
    mujoco.mj_kinematics(event.model, data)
    assert np.allclose(data.xpos, fixture["frames"][2]["xpos"], atol=1e-12)


def test_record_policy_in_process_and_failure_reporting(tmp_path: Path) -> None:
    rr = _load("record_replays")
    spec = "olympics.events.shot_put.baselines.naive_policy:NaivePolicy"
    args = ["--event", "shot_put", "--out", str(tmp_path)]
    assert rr.main(["--policy", spec, "--in-process", "--agent-id", "local", *args]) == 0
    assert (tmp_path / "shot_put" / "local__s0.olyr").exists()

    bad = ["--policy", "olympics.events.shot_put.baselines.naive_policy:Missing", "--in-process"]
    assert rr.main([*bad, "--agent-id", "broken", *args]) == 1
    entries = json.loads((tmp_path / "index.json").read_text())["entries"]
    assert [e["agent_id"] for e in entries] == ["local"]
