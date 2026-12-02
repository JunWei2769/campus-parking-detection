#!/usr/bin/env python3
"""
Rename (flatten) the CNR-EXT frames from the archive's nested layout into the
project's flat, self-describing filename format — team decision, 2 Dec 2026.

Before:  dataset/cnr_ext/<WEATHER>/<date>/camera<N>/<date>_<HHMM>.jpg
After:   dataset/cnrr_ext/<numberid>_<WEATHER>_<date>_camera<N>_<date>_<HHMM>.jpg

<numberid> is REUSED from the old raw pool (dataset/training + dataset/testing,
matched by camera+date+time) so filenames inside dataset_final/ stay identical
to the previous build — the git diff of the rebuild shows only the split change.
Frames with no old counterpart (none expected — same tar) get fresh ids beyond
the old maximum and are logged.

Outputs:
  rename_map.csv   (repo root, committed) — old nested path -> new name, id source

Safety: pure moves within one folder tree, no copies, no deletions of files;
empty nested folders are removed at the end. Deterministic and re-runnable
(a second run finds nothing to do and exits cleanly).

Usage:
  python3 scripts/rename_cnrr_ext.py            # do the rename
  python3 scripts/rename_cnrr_ext.py --dry-run  # show what would happen
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DS = REPO / "dataset"
CNR = DS / "cnr_ext"
OLD_POOL = (DS / "training", DS / "testing")
MAP_OUT = REPO / "rename_map.csv"

OLD_RE = re.compile(
    r"^(\d+)_(SUNNY|OVERCAST|RAINY)_(\d{4}-\d{2}-\d{2})_camera(\d)_"
    r"(\d{4}-\d{2}-\d{2})_(\d{4})\.jpg$",
    re.IGNORECASE,
)
NESTED_RE = re.compile(
    r"^(SUNNY|OVERCAST|RAINY)/(\d{4}-\d{2}-\d{2})/camera(\d)/"
    r"(\d{4}-\d{2}-\d{2})_(\d{4})\.jpg$",
    re.IGNORECASE,
)


def fail(msg: str) -> None:
    print(f"RENAME FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def build_old_index() -> tuple[dict, int, int]:
    """(camera, date, hhmm) -> (numberid, WEATHER), plus max id and id width."""
    index, max_id, width, dups = {}, 0, 7, []
    for folder in OLD_POOL:
        if not folder.exists():
            continue
        for fn in sorted(folder.iterdir()):
            m = OLD_RE.match(fn.name)
            if not m:
                continue
            seq, wx, d1, cam, d2, hhmm = m.groups()
            if d1 != d2:
                fail(f"old pool filename has mismatched dates: {fn.name}")
            key = (int(cam), d1, hhmm)
            if key in index:
                dups.append(fn.name)
            index[key] = (int(seq), wx.upper())
            max_id = max(max_id, int(seq))
            width = max(width, len(seq))  # keep the pool's zero-padding width
    if dups:
        fail(f"old pool has duplicate camera/date/time keys: {dups[:3]}")
    return index, max_id, width


def collect_nested() -> list[tuple[Path, str, str, int, str]]:
    """All nested files as (path, WEATHER, date, camera, hhmm)."""
    out = []
    for p in sorted(CNR.rglob("*.jpg")):
        m = NESTED_RE.match(str(p.relative_to(CNR)))
        if not m:
            continue
        wx, d1, cam, d2, hhmm = m.groups()
        if d1 != d2:
            fail(f"nested file has mismatched dates: {p}")
        out.append((p, wx.upper(), d1, int(cam), hhmm))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not CNR.exists():
        fail("dataset/cnr_ext does not exist")

    nested = collect_nested()
    flat_already = [p for p in CNR.iterdir() if p.is_file() and OLD_RE.match(p.name)]
    if not nested and flat_already:
        print(f"nothing to do — {len(flat_already)} files already flat and renamed")
        return

    old_index, max_id, id_width = build_old_index()
    print(f"nested files: {len(nested)} · old-pool ids available: {len(old_index)} "
          f"(max {max_id}, width {id_width})")

    rows, seen_targets, missing_in_old = [], set(), []
    next_id = max_id
    for path, wx, d1, cam, hhmm in nested:
        key = (cam, d1, hhmm)
        if key in old_index:
            seq, old_wx = old_index[key]
            if old_wx != wx:
                fail(f"weather mismatch for {path}: old={old_wx} nested={wx}")
            src = "reused"
        else:
            next_id += 1
            seq, src = next_id, "new"
            missing_in_old.append(str(path))
        new_name = f"{seq:0{id_width}d}_{wx}_{d1}_camera{cam}_{d1}_{hhmm}.jpg"
        if new_name in seen_targets:
            fail(f"target name collision: {new_name}")
        seen_targets.add(new_name)
        rows.append({"old_path": str(path.relative_to(REPO)),
                    "new_name": new_name, "id_source": src})

    if len(rows) != len(nested):
        fail(f"planned {len(rows)} renames for {len(nested)} files")

    if args.dry_run:
        print(f"DRY RUN — would rename {len(rows)} files. Samples:")
        for r in rows[:3]:
            print(f"  {r['old_path']}  ->  {r['new_name']}  ({r['id_source']})")
        if missing_in_old:
            print(f"  {len(missing_in_old)} files have no old id; fresh ids assigned")
        return

    for (path, *_), r in zip(nested, rows):
        shutil.move(str(path), str(CNR / r["new_name"]))

    # remove the now-empty nested tree
    for p in sorted(CNR.rglob("*"), reverse=True):
        if p.is_dir():
            try:
                p.rmdir()
            except OSError:
                pass

    with open(MAP_OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["old_path", "new_name", "id_source"])
        w.writeheader()
        w.writerows(rows)

    n_flat = len([p for p in CNR.iterdir() if p.is_file()])
    n_dirs = len([p for p in CNR.iterdir() if p.is_dir()])
    print(f"renamed {len(rows)} files · cnrr_ext now holds {n_flat} files, {n_dirs} folders")
    print(f"ids reused from old pool: {len(rows) - len(missing_in_old)} · fresh: {len(missing_in_old)}")
    print(f"rename map written to {MAP_OUT.relative_to(REPO)}")
    if n_flat != len(nested) or n_dirs != 0:
        fail("post-rename verification failed (files lost or folders left behind)")


if __name__ == "__main__":
    main()
