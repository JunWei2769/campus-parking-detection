#!/usr/bin/env python3
"""
ETL — build dataset_final/ from the raw frame pool + label metadata.

Implements, per docs/pre_coding_changes.md:
  C2  day-aware 3-way split (team round-2 decision, 2 Dec 2026): 7 whole test days
      (~30%), a 3-day mini-val (one day per weather), remaining 13 days train.
      ACPDS follows its official train/valid/test lists. Model selection on val;
      test is evaluated once, at the end.
  C3  slot-state classes: 0 = free_slot, 1 = occupied_slot; emits dataset.yaml.
      Both sources' native conventions map directly (CNR occupancy 0/1,
      ACPDS boolean false/true), so no remapping logic exists to get wrong.
  C8  drops the frames the metadata cannot account for and logs them.
  C9  label conversion with all documented normalization traps:
      filename time 0747 -> CSV dot-time 07.47; camera9 -> '09' zero-padded;
      slot boxes rescaled 2592x1944 -> 1000x750; ACPDS 4-corner polygons ->
      axis-aligned bbox (min/max, clipped); per-frame occluded-slot filtering
      (a slot without a label for that frame is simply not written).

Raw inputs — read in place, never modified (C10 freeze, revised 2 Dec 2026):
  dataset/acpds/                                   293 GoPro frames (GOPR####.JPG)
  dataset/cnrr_ext/                                4,278 CNR frames, flat + renamed
                                                   (run scripts/rename_cnrr_ext.py first)
  dataset/metadata/acpds/annotations.json          GoPro ROIs + occupancy + splits
  dataset/metadata/cnr_ext/CNRPark+EXT.csv         per-slot occupancy, cameras 01-09
  dataset/metadata/cnr_ext/camera{1..9}.csv        slot boxes in 2592x1944

Outputs — all new; nothing in the source folders is touched:
  dataset_final/images/{train,val,test}/   frame copies (extension lowercased to .jpg)
  dataset_final/labels/{train,val,test}/   YOLO txt, <class> cx cy w h (normalized)
  dataset_final/dataset.yaml               nc: 2, names: [free_slot, occupied_slot]
  dataset_final/source_manifest.csv        frame -> source, date, camera, weather, split, boxes
  dataset_final/etl_drops.csv              every dropped frame with a reason (C8)
  dataset_final/etl_report.txt             run summary (counts, assertions, class/weather mix)
  dataset_final/qa_overlays/               10 frames per source with boxes drawn (C9 visual QA)

Determinism: no randomness anywhere; re-runs reproduce the identical tree.
The script hard-fails if any count deviates from the values verified on
1 Dec 2026 (see EXPECTED below) — it is a regression check, not just a build.

Usage:
  python3 scripts/build_dataset.py --dry-run    # counts + drop log, writes nothing
  python3 scripts/build_dataset.py              # full build
  python3 scripts/build_dataset.py --force     # rebuild over an existing dataset_final/
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DS = REPO / "dataset"
OUT = REPO / "dataset_final"

# --- C2 day buckets — 3-way split, team round-2 decision 2 Dec 2026 (see -------
#     docs/pre_coding_changes.md; test days unchanged from the 2-way build) ------
TEST_DAYS = {
    "2015-11-22", "2015-11-25", "2015-12-03",
    "2016-01-14", "2016-01-16", "2016-01-18", "2016-02-12",
}
# mini-val: one day per weather, reused from the original 1 Dec val assignment
VAL_DAYS = {"2015-12-18", "2015-12-22", "2016-01-13"}

# --- image geometry ------------------------------------------------------------
CNR_W, CNR_H = 1000, 750        # the extracted CNR-EXT full frames
RAW_W, RAW_H = 2592, 1944       # space the camera CSV coordinates live in
SPLITS = ("train", "val", "test")

# --- expected values, verified 2 Dec 2026 (round-2 3-way rebuild) --------------
EXPECTED = {
    "dropped": 197,
    "frames": {"train": 2528, "val": 551, "test": 1295},
    "cnr": {"train": 2297, "val": 516, "test": 1268},
    "gopro": {"train": 231, "val": 35, "test": 27},   # ACPDS official lists
    "boxes": {"train": 89438, "val": 20271, "test": 46492},
    "weather_min": 150,  # every split must have at least this many of each weather (CNR)
}

CNR_RE = re.compile(
    r"^(\d+)_(SUNNY|OVERCAST|RAINY)_(\d{4}-\d{2}-\d{2})_camera(\d)_"
    r"(\d{4}-\d{2}-\d{2})_(\d{4})\.jpg$",
    re.IGNORECASE,
)


class EtlError(RuntimeError):
    pass


def fail(msg: str) -> None:
    raise EtlError(msg)


# ------------------------------------------------------------------------------
# Loaders
# ------------------------------------------------------------------------------
def load_acpds(path: Path) -> dict:
    """filename -> (split, rois, occupancy). ACPDS 'valid' maps to our 'val'."""
    with open(path) as f:
        ann = json.load(f)
    out = {}
    # 3-way split (round 2, 2 Dec 2026): ACPDS official 'valid' maps to our val
    for key, split in (("train", "train"), ("valid", "val"), ("test", "test")):
        d = ann[key]
        if not (len(d["file_names"]) == len(d["rois_list"]) == len(d["occupancy_list"])):
            fail(f"annotations.json '{key}' lists have mismatched lengths")
        for fn, rois, occ in zip(d["file_names"], d["rois_list"], d["occupancy_list"]):
            if fn in out:
                fail(f"annotations.json lists {fn} twice")
            out[fn] = (split, rois, occ)
    return out


def load_occupancy(path: Path) -> dict:
    """(camera '01'..'09', datetime '2015-11-20_07.47') -> {slot_id: 0|1}.

    Rows for cameras A/B (the older CNRPark patch dataset) are filtered out;
    our frames are CNR-EXT full images only.
    """
    occ = defaultdict(dict)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if not row["camera"].isdigit():
                continue
            key = (row["camera"], row["datetime"])
            occ[key][row["slot_id"]] = int(row["occupancy"])
    return occ


def load_camera_boxes(folder: Path) -> dict:
    """camera '01'..'09' -> {slot_id: (X, Y, W, H)} in 2592x1944 pixels."""
    boxes = {}
    for i in range(1, 10):
        with open(folder / f"camera{i}.csv", newline="") as f:
            boxes[f"{i:02d}"] = {
                r["SlotId"]: (float(r["X"]), float(r["Y"]), float(r["W"]), float(r["H"]))
                for r in csv.DictReader(f)
            }
    return boxes


# ------------------------------------------------------------------------------
# Label conversion (C9)
# ------------------------------------------------------------------------------
def cnr_label_lines(cam_key: str, snapshot: dict, boxes: dict) -> list[str]:
    """One YOLO line per labeled slot. Class = occupancy directly (0 free, 1 occ)."""
    cam_boxes = boxes[cam_key]
    lines = []
    for slot_id, state in snapshot.items():
        if slot_id not in cam_boxes:
            fail(f"slot {slot_id} of camera {cam_key} has occupancy but no box in camera CSV")
        X, Y, W, H = cam_boxes[slot_id]
        x1 = max(0.0, X * CNR_W / RAW_W)
        y1 = max(0.0, Y * CNR_H / RAW_H)
        x2 = min(float(CNR_W), (X + W) * CNR_W / RAW_W)
        y2 = min(float(CNR_H), (Y + H) * CNR_H / RAW_H)
        if x2 <= x1 or y2 <= y1:
            fail(f"degenerate box for camera {cam_key} slot {slot_id}")
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        bw, bh = x2 - x1, y2 - y1
        lines.append(
            f"{state} {cx / CNR_W:.6f} {cy / CNR_H:.6f} {bw / CNR_W:.6f} {bh / CNR_H:.6f}"
        )
    return lines


def acpds_label_lines(rois: list, occ: list) -> tuple[list[str], int]:
    """4-corner normalized polygons -> axis-aligned bbox, clipped to [0, 1].

    Returns (lines, n_degenerate_skipped).
    """
    lines, skipped = [], 0
    for poly, occupied in zip(rois, occ):
        xs = [pt[0] for pt in poly]
        ys = [pt[1] for pt in poly]
        x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
        y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
        if x2 <= x1 or y2 <= y1:
            skipped += 1
            continue
        cls = 1 if occupied else 0  # true = occupied_slot
        lines.append(
            f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"
        )
    return lines, skipped


# ------------------------------------------------------------------------------
# Scan the raw pool
# ------------------------------------------------------------------------------
def scan_pool(acpds: dict, occupancy: dict) -> tuple[list[dict], list[dict]]:
    """Returns (kept_frames, drops). Frames carry everything needed downstream."""
    kept, drops = [], []
    seen_names = set()

    for folder in ("acpds", "cnr_ext"):
        for fn in sorted((DS / folder).iterdir()):
            if not fn.is_file():
                continue
            name = fn.name
            if name in seen_names:
                fail(f"duplicate filename across pool: {name}")
            seen_names.add(name)

            if name.upper().startswith("GOPR"):
                if name not in acpds:
                    drops.append({"filename": name, "folder": folder, "source": "acpds",
                                  "reason": "no entry in annotations.json", "weather": "",
                                  "date": "", "camera": "", "time": ""})
                    continue
                split, rois, occ = acpds[name]
                kept.append({"source": "acpds", "split": split, "src": fn, "orig_name": name,
                             "weather": "", "date": "", "camera": "", "time": "",
                             "snapshot": None, "rois": rois, "occ": occ})
                continue

            m = CNR_RE.match(name)
            if not m:
                drops.append({"filename": name, "folder": folder, "source": "cnr_ext",
                              "reason": "filename does not match the CNR pattern",
                              "weather": "", "date": "", "camera": "", "time": ""})
                continue
            _, weather, d1, cam, d2, hhmm = m.groups()
            if d1 != d2:
                fail(f"two dates disagree inside filename: {name}")
            cam_key = f"{int(cam):02d}"                     # zero-pad (C9)
            dt_key = f"{d1}_{hhmm[:2]}.{hhmm[2:]}"          # dot-time (C9)
            snapshot = occupancy.get((cam_key, dt_key))
            if snapshot is None:
                drops.append({"filename": name, "folder": folder, "source": "cnr_ext",
                              "reason": "no occupancy snapshot in CNRPark+EXT.csv (C8)",
                              "weather": weather, "date": d1, "camera": cam,
                              "time": f"{hhmm[:2]}:{hhmm[2:]}"})
                continue
            split = ("test" if d1 in TEST_DAYS
                     else "val" if d1 in VAL_DAYS else "train")
            kept.append({"source": "cnr_ext", "split": split, "src": fn, "orig_name": name,
                         "weather": weather, "date": d1, "camera": cam,
                         "time": f"{hhmm[:2]}:{hhmm[2:]}", "snapshot": snapshot,
                         "rois": None, "occ": None})
    return kept, drops


# ------------------------------------------------------------------------------
# Build labels for every kept frame
# ------------------------------------------------------------------------------
def build_labels(frames: list[dict], boxes: dict) -> dict:
    """Attach label lines + counts to each frame; returns per-frame dict updates."""
    degenerate = 0
    for fr in frames:
        if fr["source"] == "cnr_ext":
            cam_key = f"{int(fr['camera']):02d}"
            lines = cnr_label_lines(cam_key, fr["snapshot"], boxes)
        else:
            lines, sk = acpds_label_lines(fr["rois"], fr["occ"])
            degenerate += sk
        if not lines:
            fail(f"zero labeled slots for {fr['orig_name']} — frame must be dropped instead")
        n_occ = sum(int(l.split()[0]) for l in lines)
        fr["lines"] = lines
        fr["n_boxes"] = len(lines)
        fr["n_free"] = len(lines) - n_occ
        fr["n_occ"] = n_occ
    return {"degenerate_skipped": degenerate}


# ------------------------------------------------------------------------------
# Assertions (the regression contract from the 1 Dec 2026 verification)
# ------------------------------------------------------------------------------
def assert_all(frames: list[dict], drops: list[dict]) -> dict:
    stats = {s: Counter() for s in SPLITS}
    day_splits = defaultdict(set)
    for fr in frames:
        c = stats[fr["split"]]
        c["frames"] += 1
        c[fr["source"]] += 1
        c["boxes"] += fr["n_boxes"]
        c["free"] += fr["n_free"]
        c["occupied"] += fr["n_occ"]
        if fr["source"] == "cnr_ext":
            day_splits[fr["date"]].add(fr["split"])
            c[fr["weather"]] += 1

    if len(drops) != EXPECTED["dropped"]:
        fail(f"dropped {len(drops)} frames, expected {EXPECTED['dropped']}")
    for s in SPLITS:
        if stats[s]["frames"] != EXPECTED["frames"][s]:
            fail(f"split {s}: {stats[s]['frames']} frames, expected {EXPECTED['frames'][s]}")
        if stats[s]["cnr_ext"] != EXPECTED["cnr"][s]:
            fail(f"split {s}: {stats[s]['cnr_ext']} CNR frames, expected {EXPECTED['cnr'][s]}")
        if stats[s]["acpds"] != EXPECTED["gopro"][s]:
            fail(f"split {s}: {stats[s]['acpds']} GoPro frames, expected {EXPECTED['gopro'][s]}")
        if stats[s]["boxes"] != EXPECTED["boxes"][s]:
            fail(f"split {s}: {stats[s]['boxes']} boxes, expected {EXPECTED['boxes'][s]}")
        for w in ("SUNNY", "OVERCAST", "RAINY"):
            if stats[s][w] < EXPECTED["weather_min"]:
                fail(f"split {s} has only {stats[s][w]} {w} frames")
    for day, splits in day_splits.items():
        if len(splits) != 1:
            fail(f"capture day {day} leaked into splits {sorted(splits)}")
    return {s: dict(stats[s]) for s in SPLITS}


# ------------------------------------------------------------------------------
# Writers
# ------------------------------------------------------------------------------
def write_tree(frames: list[dict], drops: list[dict], degenerate: int) -> dict:
    if OUT.exists() and any(OUT.iterdir()):
        fail("dataset_final/ exists and is not empty — pass --force to rebuild it")

    for s in SPLITS:
        (OUT / "images" / s).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / s).mkdir(parents=True, exist_ok=True)
    (OUT / "qa_overlays").mkdir(parents=True, exist_ok=True)

    manifest_rows, copied = [], 0
    for fr in sorted(frames, key=lambda f: (f["source"], f["split"], f["orig_name"])):
        stem = Path(fr["orig_name"]).stem
        new_name = stem + ".jpg"            # normalize extension case (GOPRxxxx.JPG -> .jpg)
        split = fr["split"]
        shutil.copy2(fr["src"], OUT / "images" / split / new_name)
        (OUT / "labels" / split / (stem + ".txt")).write_text("\n".join(fr["lines"]) + "\n")
        copied += 1
        manifest_rows.append({
            "source": fr["source"], "split": split, "filename": new_name,
            "orig_name": fr["orig_name"], "weather": fr["weather"], "date": fr["date"],
            "camera": fr["camera"], "time": fr["time"], "n_boxes": fr["n_boxes"],
            "n_free": fr["n_free"], "n_occupied": fr["n_occ"],
        })

    with open(OUT / "source_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    with open(OUT / "etl_drops.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "folder", "source", "reason",
                                          "weather", "date", "camera", "time"])
        w.writeheader()
        w.writerows(drops)

    yaml = f"""# Generated by scripts/build_dataset.py — C3, {datetime.now():%Y-%m-%d}
# 0 = free_slot, 1 = occupied_slot
path: .            # resolved relative to this file (dataset_final/)
train: images/train
val: images/val
test: images/test
nc: 2
names: [free_slot, occupied_slot]
"""
    (OUT / "dataset.yaml").write_text(yaml)

    # verify written tree == in-memory truth
    for s in SPLITS:
        n_img = len(list((OUT / "images" / s).iterdir()))
        n_lbl = len(list((OUT / "labels" / s).iterdir()))
        if n_img != n_lbl != EXPECTED["frames"][s]:
            fail(f"written {s}: {n_img} images / {n_lbl} labels, expected {EXPECTED['frames'][s]}")
        if n_img != n_lbl:
            fail(f"written {s}: images ({n_img}) != labels ({n_lbl})")
    return {"copied": copied, "degenerate_skipped": degenerate}


def write_overlays(frames: list[dict]) -> list[str]:
    """C9 visual QA material: 10 frames per source, boxes drawn
    (green = free_slot, red = occupied_slot). Second member signs off on these."""
    from PIL import Image, ImageDraw

    cnr = sorted((f for f in frames if f["source"] == "cnr_ext"),
                 key=lambda f: f["orig_name"])
    gopro = sorted((f for f in frames if f["source"] == "acpds"),
                   key=lambda f: f["orig_name"])

    # CNR: one frame per camera (first kept per camera) + the densest frame
    # not already picked (so CNR really gets 10 *distinct* overlays)
    per_cam = {}
    for fr in cnr:
        per_cam.setdefault(fr["camera"], fr)
    picked = {fr["orig_name"] for fr in per_cam.values()}
    densest = max((f for f in cnr if f["orig_name"] not in picked),
                  key=lambda f: f["n_boxes"], default=None)
    cnr_sample = list(per_cam.values()) + ([densest] if densest else [])
    # GoPro: 10 evenly spaced across the sorted list
    n = len(gopro)
    gopro_sample = [gopro[round(k * (n - 1) / 9)] for k in range(10)]

    written = []
    for fr in cnr_sample + gopro_sample:
        img = Image.open(fr["src"]).convert("RGB")
        draw = ImageDraw.Draw(img)
        W, H = img.size
        stroke = max(2, round(W / 350))
        for line in fr["lines"]:
            cls, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = float(cx) * W, float(cy) * H, float(bw) * W, float(bh) * H
            box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
            color = (255, 0, 0) if cls == "1" else (0, 220, 0)
            draw.rectangle(box, outline=color, width=stroke)
        out = OUT / "qa_overlays" / f"{fr['source']}_{Path(fr['orig_name']).stem}.jpg"
        img.save(out, quality=85)
        written.append(out.name)
    return written


def write_report(stats: dict, drops: list[dict], extras: dict, overlays: list[str],
                 argv: str) -> str:
    lines = [
        f"ETL report — generated {datetime.now():%Y-%m-%d %H:%M}",
        f"command: python3 {argv}",
        "",
        f"frames kept : {sum(s['frames'] for s in stats.values()):,}"
        f"  (cnr_ext {sum(s['cnr_ext'] for s in stats.values()):,}"
        f" + acpds {sum(s['acpds'] for s in stats.values()):,})",
        f"frames dropped (C8): {len(drops):,}  -> etl_drops.csv",
        f"boxes written: {sum(s['boxes'] for s in stats.values()):,}",
        "",
        f"{'split':<6}{'frames':>8}{'CNR':>7}{'GoPro':>7}{'boxes':>10}"
        f"{'SUNNY':>8}{'OVERCAST':>10}{'RAINY':>8}{'free':>9}{'occupied':>10}",
    ]
    for s in SPLITS:
        st = stats[s]
        lines.append(
            f"{s:<6}{st['frames']:>8,}{st['cnr_ext']:>7,}{st['acpds']:>7,}"
            f"{st['boxes']:>10,}{st['SUNNY']:>8,}{st['OVERCAST']:>10,}{st['RAINY']:>8,}"
            f"{st['free']:>9,}{st['occupied']:>10,}"
        )
    lines += ["", "drops by folder: " + str(Counter(d["folder"] for d in drops)),
              "drops by weather: " + str(Counter(d["weather"] for d in drops)),
              f"degenerate ACPDS polygons skipped: {extras['degenerate_skipped']}",
              f"images copied: {extras['copied']:,}",
              "extensions lowercased to .jpg on copy (GOPRxxxx.JPG -> .jpg);"
              " manifest keeps orig_name.",
              "note: images copied as-is (no resize). YOLO resizes to imgsz at load;"
              " labels are normalized so any resize stays valid.",
              f"qa overlays ({len(overlays)}): " + ", ".join(sorted(overlays)),
              "", "all assertions passed against the verified counts (2 Dec 2026)."]
    report = "\n".join(lines)
    (OUT / "etl_report.txt").write_text(report + "\n")
    return report


# ------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--dry-run", action="store_true",
                    help="print counts + drop log; write nothing")
    ap.add_argument("--force", action="store_true",
                    help="rebuild even if dataset_final/ exists (wipes dataset_final only)")
    args, argv_tail = ap.parse_known_args()
    if args.force and args.dry_run:
        ap.error("--force has no effect with --dry-run")

    if args.force and OUT.exists():
        shutil.rmtree(OUT)

    print("loading metadata ...")
    acpds = load_acpds(DS / "metadata" / "acpds" / "annotations.json")
    occupancy = load_occupancy(DS / "metadata" / "cnr_ext" / "CNRPark+EXT.csv")
    boxes = load_camera_boxes(DS / "metadata" / "cnr_ext")

    print("scanning source folders (dataset/acpds + dataset/cnrr_ext) ...")
    frames, drops = scan_pool(acpds, occupancy)

    extras = build_labels(frames, boxes)
    stats = assert_all(frames, drops)          # assertions run even in dry-run

    print(f"kept {len(frames):,} frames; dropped {len(drops):,} (C8)")
    for s in SPLITS:
        st = stats[s]
        print(f"  {s:<6} frames={st['frames']:>5,} (CNR {st['cnr_ext']:>4,} + GoPro"
              f" {st['acpds']:>3,})  boxes={st['boxes']:>7,}  S/O/R"
              f" {st['SUNNY']}/{st['OVERCAST']}/{st['RAINY']}")
    print(f"  degenerate ACPDS polygons skipped: {extras['degenerate_skipped']}")
    print("first drops:")
    for d in drops[:5]:
        print(f"    {d['filename']}  [{d['reason']}]")

    if args.dry_run:
        print("\nDRY RUN — all assertions passed, nothing written.")
        return

    print("\nbuilding dataset_final/ ...")
    extras |= write_tree(frames, drops, extras["degenerate_skipped"])
    print("generating QA overlays (10 per source) ...")
    overlays = write_overlays(frames)
    report = write_report(stats, drops, extras, overlays,
                           " ".join(sys.argv[1:]))
    print(report)
    print("\nDONE — dataset_final/ is ready. Next: lock the training protocol"
          " (C4/C5), then E1 can start.")


if __name__ == "__main__":
    try:
        main()
    except EtlError as e:
        print(f"ETL FAILED: {e}", file=sys.stderr)
        sys.exit(1)
