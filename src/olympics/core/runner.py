"""Evaluation runner supporting both in-process and subprocess-isolated policy execution."""

from __future__ import annotations

import concurrent.futures
import importlib
import importlib.util
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np

from olympics.core.base_event import AttemptResult, BaseOlympicEvent, EventResult
from olympics.core.recorder import ReplayRecorder
from olympics.core.registry import make_event
from olympics.core.scoring import aggregate_event_attempts
from olympics.core.sensor_wrapper import SensorConfig
from olympics.sdk.policy_api import AthletePolicy


def load_policy_from_spec(spec: str) -> AthletePolicy:
    """Load an `AthletePolicy` from `module.path:ClassName` or `/path/to/file.py:ClassName`."""
    if ":" not in spec:
        raise ValueError(f"Policy spec must be '<module_or_file>:<ClassName>', got: {spec}")
    target, attr = spec.rsplit(":", 1)
    if target.endswith(".py") or Path(target).exists():
        path = Path(target).resolve()
        mod_spec = importlib.util.spec_from_file_location(path.stem, str(path))
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Could not load policy file: {path}")
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    cls_or_fn = getattr(mod, attr)
    policy = cls_or_fn() if callable(cls_or_fn) else cls_or_fn
    if not isinstance(policy, AthletePolicy):
        raise TypeError(f"Loaded object {spec} is not an AthletePolicy instance")
    return policy


def _policy_worker_loop(policy_spec: str, conn: Any) -> None:
    """Isolated subprocess loop: policy NEVER sees MjModel or MjData."""
    try:
        policy = load_policy_from_spec(policy_spec)
        conn.send(("ready", getattr(policy, "name", policy.__class__.__name__)))
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "reset":
                policy.reset(msg[1])
                conn.send(("ok", None))
            elif cmd == "act":
                t0 = time.perf_counter()
                act = np.asarray(policy.act(msg[1]), dtype=np.float64)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                conn.send(("act", act, dt_ms))
            elif cmd == "close":
                break
    except Exception as exc:  # noqa: BLE001  # pragma: no cover - surfaced to parent
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def run_attempt(
    event: BaseOlympicEvent,
    policy: AthletePolicy,
    seed: int | None = None,
    recorder: ReplayRecorder | None = None,
) -> AttemptResult:
    """Run a single deterministic attempt in-process."""
    try:
        obs, meta = event.reset(seed=seed)
        policy.reset(meta)

        if recorder is not None:
            recorder.start(event)
            recorder.capture(event)

        done = False
        while not done:
            t0 = time.perf_counter()
            action = policy.act(obs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            obs, done, _ = event.step(action, policy_elapsed_ms=dt_ms)
            if recorder is not None:
                recorder.capture(event)

        return event.finalize()
    finally:
        event.close()


def run_attempt_isolated(
    event: BaseOlympicEvent,
    policy_spec: str,
    seed: int | None = None,
    recorder: ReplayRecorder | None = None,
    step_timeout_s: float = 2.0,
) -> tuple[str, AttemptResult]:
    """Run a single attempt with the policy isolated in a separate process."""
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    proc = ctx.Process(target=_policy_worker_loop, args=(policy_spec, child_conn), daemon=True)
    proc.start()
    child_conn.close()

    policy_name = policy_spec
    try:
        if not parent_conn.poll(15.0):
            raise TimeoutError(f"Policy worker failed to start within 15s: {policy_spec}")
        status = parent_conn.recv()
        if status[0] == "error":
            raise RuntimeError(f"Policy init error: {status[1]}")
        policy_name = str(status[1])

        obs, meta = event.reset(seed=seed)
        parent_conn.send(("reset", meta))
        if not parent_conn.poll(10.0):
            raise TimeoutError("Policy reset timed out")
        r_msg = parent_conn.recv()
        if r_msg[0] == "error":
            raise RuntimeError(f"Policy reset error: {r_msg[1]}")

        if recorder is not None:
            recorder.start(event)
            recorder.capture(event)

        done = False
        while not done:
            parent_conn.send(("act", obs))
            if not parent_conn.poll(step_timeout_s):
                event.guard.report.ok = False
                event.guard.report.errors.append(
                    f"Isolated policy worker hung > {step_timeout_s}s"
                )
                break
            reply = parent_conn.recv()
            if reply[0] == "error":
                event.guard.report.ok = False
                event.guard.report.errors.append(f"Policy runtime error: {reply[1]}")
                break
            _, action, dt_ms = reply
            obs, done, _ = event.step(action, policy_elapsed_ms=float(dt_ms))
            if recorder is not None:
                recorder.capture(event)

        try:
            parent_conn.send(("close", None))
        except OSError:
            pass
        return policy_name, event.finalize()
    finally:
        event.close()
        parent_conn.close()
        proc.join(timeout=2.0)
        if proc.is_alive():
            proc.terminate()


def evaluate_event(
    event_id: str,
    policy: AthletePolicy | str,
    seeds: tuple[int, ...] | list[int] | None = None,
    isolated: bool = False,
    video_dir: str | Path | None = None,
    max_workers: int = 2,
    sensor_mode: str | SensorConfig | None = None,
) -> EventResult:
    """Evaluate a policy across all configured seeds for an event.

    When `isolated=True` and `video_dir is None` with multiple seeds, executes up to
    `max_workers` (default 2) independent subprocesses concurrently for ~2x speedup
    while preserving deterministic per-seed ordering and bit-exact physics.
    """
    event = make_event(event_id, sensor_config=sensor_mode)
    run_seeds = tuple(seeds) if seeds is not None else event.META.eval_seeds
    policy_name = policy if isinstance(policy, str) else getattr(policy, "name", policy.__class__.__name__)

    if isolated and video_dir is None and len(run_seeds) > 1 and max_workers > 1:
        if not isinstance(policy, str):
            raise ValueError("isolated=True requires a policy spec string '<module_or_file>:<Class>'")
        workers = min(max_workers, len(run_seeds))

        def _eval_one(seed: int) -> tuple[str, AttemptResult]:
            ev_local = make_event(event_id, sensor_config=sensor_mode)
            return run_attempt_isolated(ev_local, policy, seed=seed, recorder=None)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            paired = list(pool.map(_eval_one, run_seeds))
        policy_name = paired[-1][0]
        attempts = [res for _, res in paired]
        return aggregate_event_attempts(event.META, policy_name, attempts)

    attempts: list[AttemptResult] = []
    for idx, seed in enumerate(run_seeds):
        rec: ReplayRecorder | None = None
        if video_dir is not None and idx == 0:
            cams = event.get_cameras()
            rec = ReplayRecorder(camera_name=cams[0] if cams else None)

        if isolated:
            if not isinstance(policy, str):
                raise ValueError("isolated=True requires a policy spec string '<module_or_file>:<Class>'")
            policy_name, res = run_attempt_isolated(event, policy, seed=seed, recorder=rec)
        else:
            pol_obj = load_policy_from_spec(policy) if isinstance(policy, str) else policy
            policy_name = getattr(pol_obj, "name", pol_obj.__class__.__name__)
            res = run_attempt(event, pol_obj, seed=seed, recorder=rec)

        if rec is not None and video_dir is not None:
            rec.save(Path(video_dir) / f"{event_id}_{policy_name}_seed{seed}.mp4")
            rec.close()
        attempts.append(res)

    return aggregate_event_attempts(event.META, policy_name, attempts)
