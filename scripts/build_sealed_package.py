"""Build the agent-visible sealed copy of the `olympics` package for one event.

The sealed copy holds `olympics.core`, `olympics.sdk`, and the target event only: no baselines,
no tests, no other events. Held-out ``eval_seeds`` tuples in ``core/base_event.py`` and the
event's ``event.py`` are rewritten to ``(0,)``, so the agent sees only the nominal seed. The G1
assets are copied next to it so the package runs standalone:

    <out>/src/olympics/...           put <out>/src on PYTHONPATH
    <out>/assets/menagerie/unitree_g1/

    python scripts/build_sealed_package.py --event sprint_100m --out /tmp/sealed_sprint
    PYTHONPATH=/tmp/sealed_sprint/src python public_eval.py policy.py
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_EVAL_SEEDS = re.compile(r"(eval_seeds(?:\s*:\s*tuple\[int,\s*\.\.\.\])?\s*=\s*)\([^)]*\)")


def build_sealed_package(event_id: str, dest_root: Path) -> Path:
    """Write the sealed package under ``dest_root``; returns the directory to put on PYTHONPATH."""
    src = REPO_ROOT / "src" / "olympics"
    if not (src / "events" / event_id).is_dir():
        raise ValueError(f"unknown event {event_id!r}")
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    s_src = dest_root / "src" / "olympics"
    (s_src / "events").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "__init__.py", s_src / "__init__.py")
    shutil.copytree(src / "core", s_src / "core", ignore=ignore)
    shutil.copytree(src / "sdk", s_src / "sdk", ignore=ignore)
    shutil.copy2(src / "events" / "__init__.py", s_src / "events" / "__init__.py")
    shutil.copytree(
        src / "events" / event_id,
        s_src / "events" / event_id,
        ignore=shutil.ignore_patterns("baselines", "__pycache__", "*.pyc"),
    )
    for target_py in (s_src / "core" / "base_event.py", s_src / "events" / event_id / "event.py"):
        if target_py.exists():
            txt = target_py.read_text(encoding="utf-8")
            target_py.write_text(_EVAL_SEEDS.sub(r"\1(0,)", txt), encoding="utf-8")
    shutil.copytree(
        REPO_ROOT / "assets" / "menagerie" / "unitree_g1",
        dest_root / "assets" / "menagerie" / "unitree_g1",
    )
    return dest_root / "src"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--event", required=True, help="event id, e.g. sprint_100m")
    ap.add_argument("--out", type=Path, required=True, help="destination directory")
    args = ap.parse_args(argv)
    print(build_sealed_package(args.event, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
