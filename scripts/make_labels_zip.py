#!/usr/bin/env python3
"""
Colab transport — pack the small half of the frozen dataset for the Shared Drive.

Why (C4 appendix, "Running on Google Colab"): all training runs execute on
Colab (team decision, 9 Dec 2026), but the repo deliberately tracks only the
small, reviewable half of dataset_final/ — labels, dataset.yaml,
etl_report.txt, manifests. The 1.4 GB of frame copies live on the team
Shared Drive as dataset/new (jun wei)/images.zip (4,374 frames, uploaded
2 Dec 2026). Colab needs both halves unzipped into ONE dataset_final/
directory before training; this script packs the small half deterministically
and drops it next to images.zip (the Drive is mirrored locally on this
machine, so the copy is a plain file copy, not an upload).

Zip layout — top level matches dataset_final/ exactly, so
`unzip -d /content/dataset_final` in the notebook completes the tree:
  labels/{train,val,test}/*.txt     4,374 YOLO label files
  dataset.yaml                      path: '.' — resolves wherever it unzips
  etl_report.txt                    the count proof the notebook re-checks

Determinism: no randomness; sorted file order; fixed zip timestamps;
re-runs produce a byte-identical zip.
The script hard-fails if any label count deviates from the frozen ETL counts
(2,528 / 551 / 1,295 — verified 2 Dec 2026) — a regression check, not just a
pack step (same spirit as build_dataset.py).

Usage:
  python3 scripts/make_labels_zip.py --dry-run    # verify counts + plan, writes nothing
  python3 scripts/make_labels_zip.py               # build + copy to the Shared Drive
  python3 scripts/make_labels_zip.py --no-copy     # build, keep the zip in dataset_final/ only
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DS = REPO / "dataset_final"
OUT = DS / "labels_and_yaml.zip"

EXPECTED = {"train": 2528, "val": 551, "test": 1295}   # frozen ETL counts, 2 Dec 2026
ZIP_FILES = ["dataset.yaml", "etl_report.txt"]         # packed at the zip root
ZIP_TS = (2026, 12, 2, 21, 9, 0)                       # fixed: the ETL run's timestamp

DRIVE_DIR = Path.home() / (
    "GoogleDrive/um/Sem 1 - Shared/"
    "WQF7006 COMPUTER VISION AND IMAGE PROCESSING/Assignment/dataset/new (jun wei)"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--dry-run", action="store_true",
                    help="verify counts and show the plan; write nothing")
    ap.add_argument("--no-copy", action="store_true",
                    help="build the zip but skip the Shared Drive copy")
    ap.add_argument("--drive-dir", default=str(DRIVE_DIR),
                    help="destination folder (default: the team Shared Drive)")
    args = ap.parse_args()

    # ---- regression check: only the frozen tree may be packed ------------------
    if not (DS / "labels").is_dir():
        sys.exit("FATAL: dataset_final/labels/ not found — run scripts/build_dataset.py first.")
    counts = {}
    for split, expected in EXPECTED.items():
        n = len(list((DS / "labels" / split).glob("*.txt")))
        counts[split] = n
        if n != expected:
            sys.exit(f"FATAL: labels/{split} has {n} files, expected {expected} — "
                     "the tree is not the frozen one; do not pack.")
    for f in ZIP_FILES:
        if not (DS / f).is_file():
            sys.exit(f"FATAL: dataset_final/{f} missing — run scripts/build_dataset.py first.")
    total = sum(counts.values())
    print("labels verified: " + " · ".join(f"{s} {counts[s]}" for s in EXPECTED)
          + f"  (total {total}) ✓")

    entries = []
    for split in EXPECTED:                       # keep the frozen split order
        for p in sorted((DS / "labels" / split).glob("*.txt")):
            entries.append((p, f"labels/{split}/{p.name}"))
    for f in ZIP_FILES:
        entries.append((DS / f, f))
    print(f"packing: labels/ (4,374 txt) + {' + '.join(ZIP_FILES)}  →  {OUT.name}")

    if args.dry_run:
        print(f"plan: write {OUT} ({len(entries)} entries)"
              + ("" if args.no_copy else f", then copy → {args.drive_dir}/{OUT.name}"))
        return

    # ---- build: sorted, fixed timestamps → byte-identical re-runs -------------
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in entries:
            zi = zipfile.ZipInfo(arc, date_time=ZIP_TS)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, src.read_bytes())

    # ---- read back and verify before anything is copied ----------------------
    with zipfile.ZipFile(OUT) as z:
        names = z.namelist()
    n_txt = sum(1 for n in names if n.startswith("labels/") and n.endswith(".txt"))
    if n_txt != total or not all(f in names for f in ZIP_FILES):
        sys.exit(f"FATAL: zip verify failed — {n_txt} label files, "
                 f"expected {total} + {ZIP_FILES}; do not distribute.")
    print(f"zip verified: {n_txt} label files + {' + '.join(ZIP_FILES)}"
          f"  ({OUT.stat().st_size / 1e6:.1f} MB)  sha256 {sha256(OUT)}")

    # ---- drop next to images.zip on the Shared Drive --------------------------
    if not args.no_copy:
        drive_dir = Path(args.drive_dir).expanduser()
        if not drive_dir.is_dir():
            sys.exit(f"FATAL: Drive folder not found: {drive_dir} — "
                     "check the mount, or pass --drive-dir / use --no-copy.")
        dest = drive_dir / OUT.name
        shutil.copy2(OUT, dest)
        if sha256(dest) != sha256(OUT):
            sys.exit(f"FATAL: copy verify failed — {dest} differs from the built zip.")
        print(f"copied → {dest}  (sha256 verified)")
        print("note: images.zip already in that folder is the other half — "
              "the notebook unzips both into /content/dataset_final.")
    print("\nnext: open notebooks/train_colab.ipynb on Colab (T4) and run top to bottom.")


if __name__ == "__main__":
    main()
