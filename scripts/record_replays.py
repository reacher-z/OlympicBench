"""Record OlympicBench attempts as `.olyr` broadcast replays and rebuild ``index.json``.

Modes (one per run):

  --baselines                 null / naive / reference baselines (in-process ``run_attempt``),
                              ``source: baseline``, ``preview: true``.
  --policy SPEC               any policy (``file.py:Class`` or ``module:Class``), run isolated in
                              a subprocess (``run_attempt_isolated``); ``--agent-id`` names it.
  --submissions-dir DIR       agent submissions ``DIR/<event>/<agent_id>.py`` (or
                              ``DIR/<event>/<agent_id>/policy.py``), isolated,
                              ``source: agent_submission``, all eval seeds.

Files land at ``<out>/<event>/<agent_id>__s<seed>.olyr``. After recording, ``<out>/index.json`` is
rebuilt from every `.olyr` under ``<out>``; per (event, agent) the best valid seed is
``featured`` (seed 0 / the lowest seed when none is valid).

Examples::

  python scripts/record_replays.py --baselines --event all --seeds 0
  python scripts/record_replays.py --policy my_policy.py:SubmittedPolicy \\
      --agent-id my-agent --event long_jump --seeds 0,101
  python scripts/record_replays.py --submissions-dir submissions --event all
"""

from __future__ import annotations

import argparse
import functools
import importlib
import json
import math
import re
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from olympics.core.registry import discover_events, make_event
from olympics.core.runner import load_policy_from_spec, run_attempt, run_attempt_isolated
from olympics.replay.format import read_olyr, write_olyr
from olympics.replay.recorder import AGENT_SOURCES, TrajectoryRecorder
from olympics.replay.teams import team_for
from olympics.sdk.policy_api import AthletePolicy

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "web" / "public" / "replays"
BASELINE_KINDS = ("null", "naive", "reference")
INDEX_NAME = "index.json"


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def safe_id(agent_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", agent_id).strip("_") or "agent"


def replay_relpath(event_id: str, agent_id: str, seed: int) -> str:
    return f"{event_id}/{safe_id(agent_id)}__s{seed}.olyr"


def baseline_policy(event_id: str, kind: str) -> AthletePolicy:
    mod = importlib.import_module(f"olympics.events.{event_id}.baselines.{kind}_policy")
    return getattr(mod, f"{kind.capitalize()}Policy")()


def agent_info(agent_id: str, source: str, preview: bool, **overrides: Any) -> dict[str, Any]:
    team = team_for(agent_id)
    info = {
        "id": agent_id,
        "display_name": team.display_name,
        "provider": team.provider,
        "policy_name": "",
        "source": source,
        "preview": preview,
    }
    info.update({k: v for k, v in overrides.items() if v})
    return info


def record_one(
    event_id: str,
    seed: int,
    agent: dict[str, Any],
    out_dir: Path,
    policy: AthletePolicy | None = None,
    policy_spec: str | None = None,
    in_process: bool = False,
) -> Path:
    """Run one attempt with a `TrajectoryRecorder` and write its `.olyr`; returns the path.

    ``policy`` runs in-process (``run_attempt``); ``policy_spec`` runs in an isolated subprocess
    (``run_attempt_isolated``) unless ``in_process`` loads it here instead.
    """
    event = make_event(event_id)
    rec = TrajectoryRecorder()
    if policy_spec is not None and in_process:
        policy, policy_spec = load_policy_from_spec(policy_spec), None
    if policy_spec is not None:
        policy_name, result = run_attempt_isolated(event, policy_spec, seed=seed, recorder=rec)
    else:
        assert policy is not None
        policy_name = str(getattr(policy, "name", type(policy).__name__))
        result = run_attempt(event, policy, seed=seed, recorder=rec)
    agent = {**agent, "policy_name": agent.get("policy_name") or policy_name}
    header, frames = rec.finish(event, result, agent)
    path = out_dir / replay_relpath(event_id, agent["id"], seed)
    n_bytes = write_olyr(path, header, frames)
    res = header["result"]
    _log(
        f"  {event_id:14s} {agent['id']:36s} s{seed:<4d} valid={res['valid']!s:5s} "
        f"raw={res['raw_score']} frames={frames.shape[0]} -> {n_bytes / 1024:.1f} KiB"
    )
    return path


def _better(a: dict[str, Any], b: dict[str, Any], higher_is_better: bool) -> bool:
    if a["raw_score"] != b["raw_score"]:
        return (a["raw_score"] > b["raw_score"]) == higher_is_better
    return a["seed"] < b["seed"]


def build_index(out_dir: Path) -> dict[str, Any]:
    """Rebuild ``index.json`` from every `.olyr` under ``out_dir``."""
    entries: list[dict[str, Any]] = []
    hib: dict[str, bool] = {}
    for path in sorted(out_dir.rglob("*.olyr")):
        header, _ = read_olyr(path)
        agent, result, event = header["agent"], header["result"], header["event"]
        hib[event["id"]] = bool(event["higher_is_better"])
        entries.append(
            {
                "event": event["id"],
                "agent_id": agent["id"],
                "display_name": agent["display_name"],
                "provider": agent["provider"],
                "source": agent["source"],
                "preview": bool(agent["preview"]),
                "seed": int(header["seed"]),
                "valid": bool(result["valid"]),
                "raw_score": result["raw_score"],
                "unit": event["unit"],
                "medal": result["medal"],
                "normalized_score": result["normalized_score"],
                "featured": False,
                "path": path.relative_to(out_dir).as_posix(),
                "bytes": path.stat().st_size,
            }
        )

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for e in entries:
        groups.setdefault((e["event"], e["agent_id"]), []).append(e)
    for (event_id, _), group in groups.items():
        valid = [
            e
            for e in group
            if e["valid"] and e["raw_score"] is not None and math.isfinite(e["raw_score"])
        ]
        if valid:
            best = valid[0]
            for e in valid[1:]:
                if _better(e, best, hib[event_id]):
                    best = e
        else:
            best = next((e for e in group if e["seed"] == 0), min(group, key=lambda e: e["seed"]))
        best["featured"] = True

    entries.sort(key=lambda e: (e["event"], e["agent_id"], e["seed"]))
    index = {"generated": datetime.now(UTC).isoformat(timespec="seconds"), "entries": entries}
    (out_dir / INDEX_NAME).write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    return index


def discover_submissions(root: Path, events: Sequence[str]) -> list[tuple[str, str, Path]]:
    """``(event_id, agent_id, policy_file)`` for each submission under ``root``."""
    found: list[tuple[str, str, Path]] = []
    for event_id in events:
        d = root / event_id
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.py")):
            if not p.name.startswith("_"):
                found.append((event_id, p.stem, p))
        for p in sorted(d.glob("*/policy.py")):
            found.append((event_id, p.parent.name, p))
    return found


def _parse_events(arg: str) -> list[str]:
    known = list(discover_events())
    if arg == "all":
        return known
    events = [e.strip() for e in arg.split(",") if e.strip()]
    unknown = [e for e in events if e not in known]
    if unknown:
        raise SystemExit(f"unknown event(s): {', '.join(unknown)}; known: {', '.join(known)}")
    return events


def _parse_seeds(arg: str | None) -> list[int] | None:
    if arg is None:
        return None
    return [int(s) for s in arg.split(",") if s.strip()]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--baselines", action="store_true", help="record null/naive/reference baselines"
    )
    mode.add_argument("--policy", help="policy spec '<file.py|module>:<Class>'")
    mode.add_argument(
        "--submissions-dir", type=Path, help="submissions root DIR/<event>/<agent_id>.py"
    )
    ap.add_argument("--event", default="all", help="event id, comma list, or 'all'")
    ap.add_argument("--seeds", help="comma list (default: 0; submissions: the event's eval seeds)")
    ap.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="output dir (default web/public/replays)"
    )
    ap.add_argument(
        "--kinds", default=",".join(BASELINE_KINDS), help="baseline kinds for --baselines"
    )
    ap.add_argument("--agent-id", help="agent id for --policy (default: the policy spec's class)")
    ap.add_argument("--display-name", help="override the team display name")
    ap.add_argument("--provider", help="override the team provider id")
    ap.add_argument(
        "--source",
        choices=AGENT_SOURCES,
        help="agent source for --policy (default harbor_solution)",
    )
    ap.add_argument("--preview", action="store_true", help="mark --policy replays as preview data")
    ap.add_argument(
        "--in-process", action="store_true", help="run --policy in-process instead of isolated"
    )
    ap.add_argument(
        "--policy-class", default="SubmittedPolicy", help="class name in submission files"
    )
    ap.add_argument("--no-index", action="store_true", help="do not rebuild index.json")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    events = _parse_events(args.event)
    seeds = _parse_seeds(args.seeds)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, functools.partial[Path]]] = []

    if args.baselines:
        kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
        for event_id in events:
            for kind in kinds:
                agent = agent_info(kind, "baseline", True, display_name=args.display_name)
                for seed in seeds or [0]:
                    policy = baseline_policy(event_id, kind)
                    jobs.append(
                        (
                            f"{event_id}/{kind}/s{seed}",
                            functools.partial(
                                record_one, event_id, seed, agent, out_dir, policy=policy
                            ),
                        )
                    )
    elif args.policy:
        agent_id = args.agent_id or args.policy.rsplit(":", 1)[-1]
        agent = agent_info(
            agent_id,
            args.source or "harbor_solution",
            args.preview,
            display_name=args.display_name,
            provider=args.provider,
        )
        for event_id in events:
            for seed in seeds or [0]:
                run = functools.partial(
                    record_one,
                    event_id,
                    seed,
                    agent,
                    out_dir,
                    policy_spec=args.policy,
                    in_process=args.in_process,
                )
                jobs.append((f"{event_id}/{agent_id}/s{seed}", run))
    else:
        subs = discover_submissions(args.submissions_dir, events)
        if not subs:
            _log(f"no submissions found under {args.submissions_dir}")
        for event_id, agent_id, path in subs:
            agent = agent_info(
                agent_id,
                "agent_submission",
                False,
                display_name=args.display_name,
                provider=args.provider,
            )
            spec = f"{path.resolve()}:{args.policy_class}"
            for seed in seeds or list(make_event(event_id).META.eval_seeds):
                run = functools.partial(
                    record_one, event_id, seed, agent, out_dir, policy_spec=spec
                )
                jobs.append((f"{event_id}/{agent_id}/s{seed}", run))

    failures: list[str] = []
    t0 = time.monotonic()
    _log(f"recording {len(jobs)} attempt(s) into {out_dir}")
    for label, run in jobs:
        try:
            run()
        except Exception as exc:  # noqa: BLE001 - keep recording the rest, report at the end
            failures.append(f"{label}: {type(exc).__name__}: {exc}")
            _log(f"  FAILED {label}: {type(exc).__name__}: {exc}")

    if not args.no_index:
        index = build_index(out_dir)
        _log(f"index: {len(index['entries'])} entries -> {out_dir / INDEX_NAME}")
    _log(f"done in {time.monotonic() - t0:.1f}s, {len(failures)} failure(s)")
    for f in failures:
        _log(f"  {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
