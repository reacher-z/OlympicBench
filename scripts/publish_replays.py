"""Copy the featured replays from full recording runs into the website's replay directory.

Recording all eval seeds for every agent produces ~5x more data than the site needs. This
copies only the `featured` entry per (event, agent) of each source index (the best valid
seed, else the lowest seed) into `--to`, then rebuilds `<to>/index.json` from every `.olyr`
under `--to`.

    python scripts/publish_replays.py \
        --from /path/replays_all --from /path/replays_ref --to web/public/replays
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import record_replays


def featured_entries(src: Path) -> list[dict]:
    index = json.loads((src / "index.json").read_text(encoding="utf-8"))
    return [e for e in index["entries"] if e.get("featured")]


def publish(sources: list[Path], dest: Path) -> tuple[int, int]:
    copied = 0
    for src in sources:
        for entry in featured_entries(src):
            target = dest / entry["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / entry["path"], target)
            copied += 1
    index = record_replays.build_index(dest)
    return copied, len(index["entries"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="sources", action="append", required=True, type=Path)
    ap.add_argument("--to", dest="dest", required=True, type=Path)
    args = ap.parse_args(argv)
    copied, total = publish(args.sources, args.dest)
    print(f"copied {copied} featured replay(s); {args.dest}/index.json now lists {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
