"""Unit & regression tests for OlympicBench v1.3 evaluation hardening."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

from olympics.core.base_event import AttemptResult, derive_salted_seed
from olympics.core.human_records import compare_agent_to_human
from olympics.core.integrity import PhysicsIntegrityGuard
from olympics.core.physics_hooks import detect_non_foot_floor_contact
from olympics.core.recorder import ReplayRecorder
from olympics.core.registry import make_event
from olympics.core.scoring import DNF_MAX_POINTS, aggregate_event_attempts, compute_normalized_score
from olympics.events.sprint_100m.event import Sprint100mEvent

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_dnf_partial_progress_scoring_and_stability_stats() -> None:
    meta = Sprint100mEvent.META

    # Null / zero progress remains strictly 0.0
    assert compute_normalized_score(float("inf"), meta, valid=False, partial_progress=0.0) == 0.0
    # 80% progress before DNF gets 280 pts (< 400 Bronze, < 650 Silver pass gate)
    pts_80 = compute_normalized_score(float("inf"), meta, valid=False, partial_progress=0.8)
    assert abs(pts_80 - 0.8 * DNF_MAX_POINTS) < 1e-6
    assert pts_80 < 400.0

    # All-DNF event gets partial progress score from best clean attempt, medal stays NONE
    dnf_attempts = [
        AttemptResult("sprint_100m", 0, False, float("inf"), "s", False, partial_progress=0.6),
        AttemptResult("sprint_100m", 101, False, float("inf"), "s", False, partial_progress=0.2),
        # Integrity failure must receive 0 even with high partial_progress
        AttemptResult(
            "sprint_100m",
            202,
            False,
            float("inf"),
            "s",
            False,
            integrity_ok=False,
            partial_progress=0.95,
        ),
    ]
    res_dnf = aggregate_event_attempts(meta, "dnf_policy", dnf_attempts)
    assert res_dnf.valid_attempts == 0
    assert res_dnf.medal == "NONE"
    assert abs(res_dnf.normalized_score - 210.0) < 1e-6
    assert res_dnf.mean_raw_score is None
    assert res_dnf.mean_normalized_score > 0.0

    # Mixed valid + DNF computes mean/std raw across valid and mean/std normalized across all
    mixed = [
        AttemptResult(
            "sprint_100m",
            0,
            True,
            11.0,
            "s",
            False,
            partial_progress=1.0,
            metrics={"cost_of_transport": 1.2},
        ),
        AttemptResult(
            "sprint_100m",
            101,
            True,
            15.0,
            "s",
            False,
            partial_progress=1.0,
            metrics={"cost_of_transport": 1.6},
        ),
    ]
    res_mix = aggregate_event_attempts(meta, "good_policy", mixed)
    assert res_mix.valid_attempts == 2
    assert res_mix.best_raw_score == 11.0
    assert res_mix.mean_raw_score == 13.0
    assert res_mix.std_raw_score == 2.0
    assert res_mix.mean_normalized_score == 750.0
    assert res_mix.std_normalized_score == 100.0
    assert res_mix.mean_cost_of_transport == 1.4


def test_verifier_seed_salting_keeps_nominal_and_salts_heldout() -> None:
    assert derive_salted_seed(0, nominal_seed=0, salt="secret-verifier-key") == 0
    s1_a = derive_salted_seed(101, nominal_seed=0, salt="secret-verifier-key")
    s1_b = derive_salted_seed(101, nominal_seed=0, salt="secret-verifier-key")
    s1_other = derive_salted_seed(101, nominal_seed=0, salt="different-key")
    assert s1_a == s1_b
    assert s1_a != 101
    assert s1_a != 0
    assert s1_a != s1_other
    assert derive_salted_seed(101, nominal_seed=0, salt="") == 101


def test_sealed_package_scrubs_heldout_eval_seeds_and_baselines(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        from build_sealed_package import build_sealed_package  # type: ignore[import-not-found]
    finally:
        sys.path.pop(0)

    sealed_src = build_sealed_package("sprint_100m", tmp_path / "sealed")
    assert not (sealed_src / "olympics" / "events" / "sprint_100m" / "baselines").exists()
    ev_txt = (sealed_src / "olympics" / "events" / "sprint_100m" / "event.py").read_text(encoding="utf-8")
    base_txt = (sealed_src / "olympics" / "core" / "base_event.py").read_text(encoding="utf-8")
    assert "eval_seeds=(0,)" in ev_txt
    assert "101, 202, 303, 404" not in ev_txt
    assert "101, 202, 303, 404" not in base_txt


def test_rigid_penetration_guard_rejects_catapult_penetration() -> None:
    ev = make_event("sprint_100m")
    ev.reset(seed=0)
    assert ev.model is not None and ev.data is not None
    # Push pelvis deep into the rigid floor to force > 65 mm penetration
    ev.data.qpos[2] = 0.05
    mujoco.mj_forward(ev.model, ev.data)

    guard = PhysicsIntegrityGuard(max_rigid_penetration_mm=65.0, warn_rigid_penetration_mm=35.0)
    ok = guard.check_state(ev.model, ev.data)
    assert not ok
    assert guard.report.max_rigid_penetration_mm_seen > 65.0
    assert any("Rigid penetration exploit" in e for e in guard.report.errors)


def test_non_foot_floor_contact_and_cot_telemetry() -> None:
    ev = make_event("sprint_100m")
    ev.reset(seed=0)
    assert ev.model is not None and ev.data is not None
    # Standing normally has no non-foot floor contact
    assert detect_non_foot_floor_contact(ev.model, ev.data, "track_floor") is None

    # Drop robot torso/knees onto floor -> must detect non-foot floor contact
    ev.data.qpos[2] = 0.25
    mujoco.mj_forward(ev.model, ev.data)
    bad = detect_non_foot_floor_contact(ev.model, ev.data, "track_floor")
    assert bad is not None

    # Short normal rollout populates CoT, work, jitter, and penetration telemetry
    ev2 = make_event("sprint_100m")
    _, meta2 = ev2.reset(seed=0)
    zero_act = np.zeros(meta2["action_dim"], dtype=np.float64)
    for _ in range(5):
        _, done, _ = ev2.step(zero_act)
        if done:
            break
    res = ev2.finalize()
    assert "mechanical_work_j" in res.metrics
    assert "cost_of_transport" in res.metrics
    assert "action_jitter_rms" in res.metrics
    assert "max_rigid_penetration_mm" in res.metrics


def test_keyframe_export_and_public_eval_cli(tmp_path: Path) -> None:
    ev = make_event("sprint_100m")
    _, meta = ev.reset(seed=0)
    rec = ReplayRecorder(width=160, height=120, fps=25, camera_name="side")
    try:
        rec.start(ev)
        rec.capture(ev)
        zero_act = np.zeros(meta["action_dim"], dtype=np.float64)
        for _ in range(10):
            _, done, _ = ev.step(zero_act)
            rec.capture(ev)
            if done:
                break
        paths = rec.save_keyframes(tmp_path / "kf", n_frames=4)
        assert len(paths) == 4
        assert all(p.is_file() and p.stat().st_size > 100 for p in paths)
    finally:
        rec.close()

    # Verify Harbor public_eval.py CLI supports --keyframes end-to-end
    # A completed jump keeps the offscreen render short on software-only runners.
    task = REPO_ROOT / "harbor_tasks" / "olympics-long-jump"
    pub_eval = task / "environment" / "public_eval.py"
    kf_out = tmp_path / "cli_kf"
    proc = subprocess.run(
        [
            sys.executable,
            str(pub_eval),
            str(task / "solution" / "policy.py"),
            "ReferencePolicy",
            "--keyframes",
            str(kf_out),
            "--n-frames",
            "3",
            "--camera",
            "side",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert "keyframes" in payload and len(payload["keyframes"]) == 3
    assert all(Path(p).is_file() for p in payload["keyframes"])


def test_scaled_course_labels_present_in_human_comparison() -> None:
    cmp_sprint = compare_agent_to_human("sprint_100m", 10.0, valid=True)
    assert "25m G1-scaled" in cmp_sprint["scaled_course_label"]
    cmp_hurdles = compare_agent_to_human("hurdles_110m", 10.0, valid=True)
    assert "22m" in cmp_hurdles["scaled_course_label"]


def test_passive_current_drift_does_not_award_null_dnf_points() -> None:
    from olympics.core.runner import evaluate_event
    from olympics.events.swimming.baselines.null_policy import NullPolicy as SwimNull
    from olympics.events.triathlon.baselines.null_policy import NullPolicy as TriNull

    r_swim = evaluate_event("swimming", SwimNull(), seeds=[0, 101, 202, 303, 404])
    assert r_swim.valid_attempts == 0
    assert r_swim.normalized_score == 0.0

    r_tri = evaluate_event("triathlon", TriNull(), seeds=[0, 101, 202, 303, 404])
    assert r_tri.valid_attempts == 0
    assert r_tri.normalized_score == 0.0


def test_ice_snow_glide_hook_anisotropic_resistance() -> None:
    from olympics.core.physics_hooks import IceSnowGlideHook
    from olympics.core.robot_loader import load_g1_spec, reset_g1_pose

    spec = load_g1_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    reset_g1_pose(model, data, z=0.793)
    mujoco.mj_forward(model, data)

    hook = IceSnowGlideHook(contact_clearance=0.20)
    lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    assert lid >= 0

    # Pure forward velocity (+X): low longitudinal resistance
    data.qvel[0] = 3.0
    data.qvel[1] = 0.0
    mujoco.mj_forward(model, data)
    data.xfrc_applied[:] = 0.0
    hook.apply(model, data)
    fx_glide = abs(float(data.xfrc_applied[lid, 0]))

    # Pure lateral velocity (+Y): strong edge-grip resistance >> longitudinal glide drag
    data.qvel[0] = 0.0
    data.qvel[1] = 3.0
    mujoco.mj_forward(model, data)
    data.xfrc_applied[:] = 0.0
    hook.apply(model, data)
    fy_edge = abs(float(data.xfrc_applied[lid, 1]))

    assert fy_edge > fx_glide * 10.0
    assert fx_glide > 0.0
