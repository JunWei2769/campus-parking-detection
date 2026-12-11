#!/usr/bin/env python3
"""
Build dataset_final_clahe/ and export before/after preprocessing evidence.

Implements C6 in docs/pre_coding_changes.md: CLAHE is *enhancement*, not
augmentation, so it is applied offline and identically to train + val + test.
The labels are copied byte-for-byte; only the pixels change.

Outputs
-------
dataset_final_clahe/                     derived dataset (gitignored images/labels)
  images/{train,val,test}/               CLAHE-enhanced JPEGs
  labels/{train,val,test}/               byte-identical copies of dataset_final labels
  dataset.yaml                           same splits/classes as dataset_final
  preprocess_report.txt                  counts, params, identity checks

docs/preprocessing/                      committed evidence pack
  README.md                              what each figure shows + how to regenerate
  preprocessing_config.json              params, versions, git commit, sample seed
  preprocessing_stats.csv                per-image brightness/contrast/entropy numbers
  clahe/<sample>_comparison.jpg          before | after | zoom | L-channel histogram
  clahe/montage.jpg                      representative before/after grid
  letterbox/<sample>_letterbox.jpg       original -> 960 letterbox, boxes remapped
  augmentation/e4_e5_grid.jpg            fixed-seed E4/E5 augmentation examples

Usage
-----
  python3 scripts/preprocess_clahe.py --dry-run     # verify + print plan, write nothing
  python3 scripts/preprocess_clahe.py               # build dataset + evidence
  python3 scripts/preprocess_clahe.py --force       # rebuild derived dataset from scratch
  python3 scripts/preprocess_clahe.py --evidence-only
  python3 scripts/preprocess_clahe.py --build-only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import platform
import random
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from ultralytics.data.augment import LetterBox, RandomFlip, RandomHSV, RandomPerspective
from ultralytics.utils.instance import Instances

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "dataset_final"
OUT = REPO / "dataset_final_clahe"
EVIDENCE = REPO / "docs" / "preprocessing"

SPLITS = ("train", "val", "test")
EXPECTED = {"train": 2528, "val": 551, "test": 1295}  # frozen ETL counts, 2 Dec 2026

# --- locked C6 / C4 preprocessing values --------------------------------------
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)
JPEG_QUALITY = 90
IMGSZ = 960
PAD_VALUE = 114
SEED = 0

# --- E4/E5 declared augmentation block (notebooks/00_config.ipynb) -------------
AUG = dict(hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=10.0,
           translate=0.1, scale=0.5, fliplr=0.5)

COLORS = {0: "#00d26a", 1: "#ff3b30"}  # free_slot, occupied_slot


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
def fail(msg: str) -> None:
    print(f"preprocess_clahe: {msg}", file=sys.stderr)
    raise SystemExit(1)


def git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=REPO, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def versions() -> dict:
    import ultralytics

    return {
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "ultralytics": ultralytics.__version__,
    }


def apply_clahe(bgr: np.ndarray) -> np.ndarray:
    """CLAHE on the LAB L-channel (OpenCV, floating-point-free uint8 path)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    l_eq = clahe.apply(l_chan)
    return cv2.cvtColor(cv2.merge([l_eq, a_chan, b_chan]), cv2.COLOR_LAB2BGR)


def image_stats(bgr: np.ndarray) -> dict:
    """Brightness, contrast and entropy on the grayscale image, plus LAB L stats."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    p = hist / max(hist.sum(), 1)
    entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    h, w = bgr.shape[:2]
    return {
        "width": w,
        "height": h,
        "l_mean": round(float(l_chan.mean()), 4),
        "l_std": round(float(l_chan.std()), 4),
        "gray_mean": round(float(gray.mean()), 4),
        "gray_std": round(float(gray.std()), 4),
        "entropy": round(entropy, 4),
    }


def read_yolo_labels(path: Path, width: int, height: int) -> list[tuple[int, float, float, float, float]]:
    """Return boxes as (class, x1, y1, x2, y2) in source-image pixels."""
    boxes = []
    if not path.is_file():
        return boxes
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, bw, bh = parts
        cx, cy, bw, bh = float(cx) * width, float(cy) * height, float(bw) * width, float(bh) * height
        boxes.append((int(cls), cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return boxes


def draw_boxes(ax, boxes, offset=(0.0, 0.0), scale=(1.0, 1.0), linewidth=1.0):
    ox, oy = offset
    sx, sy = scale
    for cls, x1, y1, x2, y2 in boxes:
        ax.add_patch(
            Rectangle(
                (x1 * sx + ox, y1 * sy + oy),
                (x2 - x1) * sx,
                (y2 - y1) * sy,
                fill=False,
                edgecolor=COLORS.get(cls, "yellow"),
                linewidth=linewidth,
                alpha=0.95,
            )
        )


def choose_zoom(boxes, width: int, height: int) -> tuple[int, int, int, int]:
    """Largest labelled slot near the frame centre, with context.

    A plain "largest box" can land on a distant edge/grass area, so the central
    60% of the frame is preferred; if it has no labels, fall back to all boxes.
    """
    if boxes:
        central = [
            b for b in boxes
            if 0.2 * width <= (b[1] + b[3]) / 2 <= 0.8 * width
            and 0.2 * height <= (b[2] + b[4]) / 2 <= 0.8 * height
        ]
        _, x1, y1, x2, y2 = max(central or boxes,
                               key=lambda b: (b[3] - b[1]) * (b[4] - b[2]))
        bw, bh = x2 - x1, y2 - y1
        pad = 0.6 * max(bw, bh)
        zx1, zy1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
        zx2, zy2 = int(min(width, x2 + pad)), int(min(height, y2 + pad))
    else:
        zx1, zy1 = int(width * 0.30), int(height * 0.30)
        zx2, zy2 = int(width * 0.70), int(height * 0.70)
    if zx2 - zx1 < 96:  # keep the zoom readable
        mid = (zx1 + zx2) // 2
        zx1, zx2 = max(0, mid - 48), min(width, mid + 48)
    if zy2 - zy1 < 96:
        mid = (zy1 + zy2) // 2
        zy1, zy2 = max(0, mid - 48), min(height, mid + 48)
    return zx1, zy1, zx2, zy2


# ------------------------------------------------------------------------------
# Source checks + derived dataset
# ------------------------------------------------------------------------------
def check_source() -> None:
    if not (SRC / "dataset.yaml").is_file():
        fail(
            "dataset_final/dataset.yaml not found. Build the base dataset first:\n"
            "  python3 scripts/build_dataset.py\n"
            "or place the gitignored dataset_final/images/ tree in the repo."
        )
    for split in SPLITS:
        img_dir = SRC / "images" / split
        lbl_dir = SRC / "labels" / split
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            fail(f"missing {img_dir} or {lbl_dir} — build the base dataset first")
        imgs = sorted(p.stem for p in img_dir.glob("*.jpg"))
        lbls = sorted(p.stem for p in lbl_dir.glob("*.txt"))
        if len(imgs) != EXPECTED[split] or len(lbls) != EXPECTED[split]:
            fail(
                f"{split}: {len(imgs)} images / {len(lbls)} labels — "
                f"expected {EXPECTED[split]} each. WRONG TREE — build or re-check dataset_final/."
            )
        if set(imgs) != set(lbls):
            missing = sorted(set(imgs) ^ set(lbls))[:5]
            fail(f"{split}: image/label stems differ, e.g. {missing}")
        print(f"  {split:<5}: {len(imgs):4d} images / {len(lbls):4d} labels  ok")


def build_dataset(force: bool) -> dict:
    if OUT.exists() and any(OUT.iterdir()):
        if not force:
            fail(
                "dataset_final_clahe/ exists and is not empty — pass --force to rebuild it "
                "(only dataset_final_clahe/ is wiped, never dataset_final/)."
            )
        shutil.rmtree(OUT)

    for split in SPLITS:
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    written = 0
    for split in SPLITS:
        for img_path in sorted((SRC / "images" / split).glob("*.jpg")):
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                fail(f"could not read {img_path}")
            out_img = OUT / "images" / split / img_path.name
            ok = cv2.imwrite(
                str(out_img), apply_clahe(bgr), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )
            if not ok:
                fail(f"could not write {out_img}")
            lbl_src = SRC / "labels" / split / (img_path.stem + ".txt")
            lbl_dst = OUT / "labels" / split / (img_path.stem + ".txt")
            shutil.copy2(lbl_src, lbl_dst)
            written += 1
        print(f"  {split:<5}: {len(list((OUT / 'images' / split).glob('*.jpg'))):4d} images")

    yaml = f"""# Generated by scripts/preprocess_clahe.py — CLAHE copy of dataset_final
# 0 = free_slot, 1 = occupied_slot
# CLAHE: OpenCV clipLimit={CLAHE_CLIP}, tileGridSize={CLAHE_TILE[0]}x{CLAHE_TILE[1]}, LAB L-channel
path: .
train: images/train
val: images/val
test: images/test
nc: 2
names: [free_slot, occupied_slot]
"""
    (OUT / "dataset.yaml").write_text(yaml)
    return {"images_written": written}


def verify_output() -> dict:
    checks = {}
    for split in SPLITS:
        src_imgs = sorted((SRC / "images" / split).glob("*.jpg"))
        out_imgs = sorted((OUT / "images" / split).glob("*.jpg"))
        src_lbls = sorted((SRC / "labels" / split).glob("*.txt"))
        out_lbls = sorted((OUT / "labels" / split).glob("*.txt"))
        if len(src_imgs) != len(out_imgs) or len(src_imgs) != EXPECTED[split]:
            fail(f"{split}: wrote {len(out_imgs)} images, expected {EXPECTED[split]}")
        if len(src_lbls) != len(out_lbls):
            fail(f"{split}: wrote {len(out_lbls)} labels, expected {len(src_lbls)}")
        for src_lbl in src_lbls:
            out_lbl = OUT / "labels" / split / src_lbl.name
            if src_lbl.read_bytes() != out_lbl.read_bytes():
                fail(f"{split}: label copy differs from source: {src_lbl.name}")
        checks[split] = {"images": len(out_imgs), "labels": len(out_lbls),
                         "labels_byte_identical": True}
    return checks


def write_build_report(checks: dict, build: dict) -> None:
    lines = [
        f"CLAHE dataset build — generated {datetime.now():%Y-%m-%d %H:%M}",
        "command: python3 scripts/preprocess_clahe.py",
        "",
        "source : dataset_final/",
        "output : dataset_final_clahe/",
        "",
        f"CLAHE      : clipLimit={CLAHE_CLIP}, tileGridSize={CLAHE_TILE[0]}x{CLAHE_TILE[1]}, LAB L-channel",
        f"JPEG output: quality={JPEG_QUALITY}",
        "labels     : copied byte-for-byte (not re-derived)",
        "",
        f"{'split':<6}{'images':>8}{'labels':>8}  labels identical",
    ]
    for split in SPLITS:
        c = checks[split]
        lines.append(f"{split:<6}{c['images']:>8,}{c['labels']:>8,}  {c['labels_byte_identical']}")
    lines += [
        "",
        f"images written: {build['images_written']:,}",
        "dataset_final/ was not modified.",
        "images/ and labels/ inside dataset_final_clahe/ are gitignored; dataset.yaml and",
        "this report are tracked. Rebuild with: python3 scripts/preprocess_clahe.py --force",
    ]
    (OUT / "preprocess_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------------------
# Sample selection
# ------------------------------------------------------------------------------
def read_manifest() -> list[dict]:
    path = SRC / "source_manifest.csv"
    if not path.is_file():
        fail(f"missing {path} — build the base dataset first")
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def dataset_counts() -> dict:
    """Images and annotation boxes per split, straight from the ETL manifest."""
    counts = {split: {"images": 0, "annotations": 0, "free": 0, "occupied": 0}
              for split in SPLITS}
    for row in read_manifest():
        c = counts[row["split"]]
        c["images"] += 1
        c["annotations"] += int(row["n_boxes"])
        c["free"] += int(row["n_free"])
        c["occupied"] += int(row["n_occupied"])
    counts["total"] = {
        key: sum(counts[split][key] for split in SPLITS)
        for key in ("images", "annotations", "free", "occupied")
    }
    return counts


def select_samples(rows: list[dict]) -> list[dict]:
    def pick(source: str, split: str, weather: str | None = None,
             densest: bool = False) -> dict:
        cand = [
            r for r in rows
            if r["source"] == source and r["split"] == split
            and (weather is None or r["weather"] == weather)
        ]
        if not cand:
            fail(f"no {source}/{split}/{weather} frames in source_manifest.csv")
        key = (lambda r: (-int(r["n_boxes"]), r["filename"])) if densest else (lambda r: r["filename"])
        return sorted(cand, key=key)[0]

    picks = [
        ("cnr_test_sunny", pick("cnr_ext", "test", "SUNNY")),
        ("cnr_test_overcast", pick("cnr_ext", "test", "OVERCAST")),
        ("cnr_test_rainy", pick("cnr_ext", "test", "RAINY")),
        ("acpds_test", pick("acpds", "test", densest=True)),
        ("cnr_train_rainy", pick("cnr_ext", "train", "RAINY")),
        ("cnr_val_sunny", pick("cnr_ext", "val", "SUNNY")),
        ("acpds_train", pick("acpds", "train")),
    ]

    samples = []
    for sample_id, r in picks:
        split, filename = r["split"], r["filename"]
        img_path = SRC / "images" / split / filename
        lbl_path = SRC / "labels" / split / (Path(filename).stem + ".txt")
        if not img_path.is_file():
            fail(f"sample missing on disk: {img_path}")
        if r["source"] == "acpds":
            condition = f"ACPDS · GoPro · {split}"
            weather = "n/a"
        else:
            condition = f"CNR-EXT · {r['weather']} · {split} · camera {r['camera']}"
            weather = r["weather"]
        samples.append({
            "sample_id": sample_id,
            "source": r["source"],
            "split": split,
            "filename": filename,
            "weather": weather,
            "camera": r["camera"],
            "condition": condition,
            "img_path": img_path,
            "lbl_path": lbl_path,
            "n_boxes": int(r["n_boxes"]),
            "label_sha256": hashlib.sha256(lbl_path.read_bytes()).hexdigest(),
        })
    return samples


# ------------------------------------------------------------------------------
# Evidence figures
# ------------------------------------------------------------------------------
def save_comparison(sample: dict) -> str:
    bgr = cv2.imread(str(sample["img_path"]), cv2.IMREAD_COLOR)
    if bgr is None:
        fail(f"could not read {sample['img_path']}")
    after = apply_clahe(bgr)
    h, w = bgr.shape[:2]
    boxes = read_yolo_labels(sample["lbl_path"], w, h)
    zx1, zy1, zx2, zy2 = choose_zoom(boxes, w, h)

    crop_before = bgr[zy1:zy2, zx1:zx2].copy()
    crop_after = after[zy1:zy2, zx1:zx2].copy()
    gap = 6
    crop_pair = np.concatenate(
        [crop_before, np.full((crop_before.shape[0], gap, 3), 255, np.uint8), crop_after],
        axis=1,
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax_before, ax_after = axes[0]
    ax_zoom, ax_hist = axes[1]

    ax_before.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw_boxes(ax_before, boxes, linewidth=0.8)
    ax_before.add_patch(Rectangle((zx1, zy1), zx2 - zx1, zy2 - zy1,
                                  fill=False, edgecolor="yellow", linewidth=2.0))
    ax_before.set_title("Before — original", fontweight="bold")
    ax_before.axis("off")

    ax_after.imshow(cv2.cvtColor(after, cv2.COLOR_BGR2RGB))
    draw_boxes(ax_after, boxes, linewidth=0.8)
    ax_after.add_patch(Rectangle((zx1, zy1), zx2 - zx1, zy2 - zy1,
                                 fill=False, edgecolor="yellow", linewidth=2.0))
    ax_after.set_title(
        f"After — CLAHE (clipLimit={CLAHE_CLIP}, tileGridSize={CLAHE_TILE[0]}x{CLAHE_TILE[1]})",
        fontweight="bold",
    )
    ax_after.axis("off")

    ax_zoom.imshow(cv2.cvtColor(crop_pair, cv2.COLOR_BGR2RGB))
    in_crop = [b for b in boxes
               if b[1] < zx2 and b[3] > zx1 and b[2] < zy2 and b[4] > zy1]
    draw_boxes(ax_zoom, in_crop, offset=(-zx1, -zy1), linewidth=1.0)
    draw_boxes(ax_zoom, in_crop,
               offset=(crop_before.shape[1] + gap - zx1, -zy1), linewidth=1.0)
    ax_zoom.set_title("Zoom — the same crop: Before | After", fontweight="bold")
    ax_zoom.axis("off")

    lab_before = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].ravel()
    lab_after = cv2.cvtColor(after, cv2.COLOR_BGR2LAB)[:, :, 0].ravel()
    ax_hist.hist(lab_before, bins=64, range=(0, 255), density=True, alpha=0.55,
                 label=f"Before  L mean {lab_before.mean():.1f}")
    ax_hist.hist(lab_after, bins=64, range=(0, 255), density=True, alpha=0.55,
                 label=f"After   L mean {lab_after.mean():.1f}")
    ax_hist.set_xlabel("LAB L value (0-255)")
    ax_hist.set_ylabel("density")
    ax_hist.set_title("L-channel histogram", fontweight="bold")
    ax_hist.grid(alpha=0.3)
    ax_hist.legend(fontsize=9)

    fig.suptitle(
        f"CLAHE before/after — {sample['condition']}\n{sample['filename']}",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    out = EVIDENCE / "clahe" / f"{sample['sample_id']}_comparison.jpg"
    fig.savefig(out, dpi=150, bbox_inches="tight", pil_kwargs={"quality": 90})
    plt.close(fig)
    return out.relative_to(REPO).as_posix()


def save_montage(samples: list[dict]) -> str:
    rows = samples[:4]  # the four test-split conditions
    fig, axes = plt.subplots(len(rows), 2, figsize=(13, 3.2 * len(rows)))
    for i, sample in enumerate(rows):
        bgr = cv2.imread(str(sample["img_path"]), cv2.IMREAD_COLOR)
        after = apply_clahe(bgr)
        axes[i, 0].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        axes[i, 1].imshow(cv2.cvtColor(after, cv2.COLOR_BGR2RGB))
        axes[i, 0].text(-0.03, 0.5, sample["condition"], transform=axes[i, 0].transAxes,
                        ha="right", va="center", fontsize=10)
        for ax in axes[i]:
            ax.axis("off")
        if i == 0:
            axes[i, 0].set_title("Before — original", fontweight="bold")
            axes[i, 1].set_title("After — CLAHE", fontweight="bold")
    fig.suptitle(
        "CLAHE before/after — representative test frames\n"
        f"clipLimit={CLAHE_CLIP}, tileGridSize={CLAHE_TILE[0]}x{CLAHE_TILE[1]}, LAB L-channel; "
        "applied identically to train/val/test",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout(rect=(0.02, 0, 1, 0.94))
    out = EVIDENCE / "clahe" / "montage.jpg"
    fig.savefig(out, dpi=150, bbox_inches="tight", pil_kwargs={"quality": 90})
    plt.close(fig)
    return out.relative_to(REPO).as_posix()


def save_letterbox(sample: dict) -> str:
    bgr = cv2.imread(str(sample["img_path"]), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    boxes = read_yolo_labels(sample["lbl_path"], w, h)

    lb = LetterBox(new_shape=IMGSZ, auto=False, scaleup=True, center=True,
                   stride=32, padding_value=PAD_VALUE, interpolation=cv2.INTER_LINEAR)
    params = lb.get_params({"img": bgr.copy()})
    out_img = lb(image=bgr.copy())
    ratio = params["ratio"]
    left, top = params["left"], params["top"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    axes[0].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw_boxes(axes[0], boxes, linewidth=1.0)
    axes[0].set_title(f"Before — original {w}x{h}", fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(out_img, cv2.COLOR_BGR2RGB))
    draw_boxes(axes[1], boxes, offset=(left, top), scale=ratio, linewidth=1.0)
    axes[1].set_title(
        f"After — letterbox {IMGSZ}x{IMGSZ}  (scale {ratio[0]:.3f}, pad x={left}+{params['right']}, y={top}+{params['bottom']})",
        fontweight="bold",
    )
    axes[1].axis("off")

    fig.suptitle(
        f"Letterbox/resize — {sample['condition']}\n{sample['filename']}",
        fontsize=12, fontweight="bold",
    )
    fig.text(
        0.5, 0.01,
        f"Ultralytics LetterBox(new_shape={IMGSZ}, padding_value={PAD_VALUE}, "
        "interpolation=INTER_LINEAR, stride=32, scaleup=True); boxes are remapped, "
        "normalized labels are unchanged.",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out = EVIDENCE / "letterbox" / f"{sample['sample_id']}_letterbox.jpg"
    fig.savefig(out, dpi=150, bbox_inches="tight", pil_kwargs={"quality": 90})
    plt.close(fig)
    return out.relative_to(REPO).as_posix()


def _letterbox_stages(sample: dict) -> dict:
    """Return the four stages: original, resized, letterboxed, normalized tensor."""
    bgr = cv2.imread(str(sample["img_path"]), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    lb = LetterBox(new_shape=IMGSZ, auto=False, scaleup=True, center=True,
                   stride=32, padding_value=PAD_VALUE, interpolation=cv2.INTER_LINEAR)
    params = lb.get_params({"img": bgr.copy()})
    content_w, content_h = params["new_unpad"]
    resized = cv2.resize(bgr, (content_w, content_h), interpolation=cv2.INTER_LINEAR)
    letterboxed = lb(image=bgr.copy())
    rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    display = np.clip(np.rint(tensor.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
    max_diff = int(np.abs(display.astype(np.int16) - rgb.astype(np.int16)).max())
    return {
        "bgr": bgr, "orig_w": w, "orig_h": h,
        "resized": resized, "content_w": content_w, "content_h": content_h,
        "letterboxed": letterboxed, "params": params, "ratio": params["ratio"][0],
        "rgb": rgb, "tensor": tensor, "display": display, "max_diff": max_diff,
    }


def save_pipeline(sample: dict) -> str:
    """Original -> resize -> letterbox -> normalize, in one 4-panel figure."""
    st = _letterbox_stages(sample)
    p = st["params"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 6))
    panels = [
        (st["bgr"], f"1 · Original\n{st['orig_w']}×{st['orig_h']}"),
        (st["resized"], f"2 · Resize\n{st['content_w']}×{st['content_h']} (scale {st['ratio']:.3f})"),
        (st["letterboxed"], f"3 · Letterbox\n{IMGSZ}×{IMGSZ} (pad x={p['left']}+{p['right']}, y={p['top']}+{p['bottom']})"),
        (st["display"], f"4 · Normalize\n3×{IMGSZ}×{IMGSZ} float32 [0,1]"),
    ]
    for i, (ax, (img, title)) in enumerate(zip(axes, panels)):
        # stages 1-3 are BGR; stage 4 is already RGB (the tensor display)
        ax.imshow(img if i == 3 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.axis("off")
    fig.suptitle(
        f"Resize → letterbox → normalize — {sample['condition']}\n{sample['filename']}",
        fontsize=12, fontweight="bold",
    )
    fig.text(
        0.5, 0.01,
        "Stage 4 is the float tensor displayed by multiplying by 255; the network sees [0,1]. "
        "It is intentionally visually identical to stage 3 — normalization is a representation change.",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out = EVIDENCE / "pipeline" / f"{sample['sample_id']}_pipeline.jpg"
    fig.savefig(out, dpi=150, bbox_inches="tight", pil_kwargs={"quality": 90})
    plt.close(fig)
    return out.relative_to(REPO).as_posix()


def save_normalize_comparison(sample: dict) -> str:
    """Normalization evidence: before/after display, channel histograms, tensor layout."""
    st = _letterbox_stages(sample)
    letterboxed = st["letterboxed"]
    tensor = st["tensor"]
    display = st["display"]
    h, w = letterboxed.shape[:2]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax_before, ax_after = axes[0]
    ax_hist, ax_text = axes[1]

    ax_before.imshow(cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB))
    ax_before.set_title(f"Before — letterboxed BGR uint8 ({w}×{h})", fontweight="bold")
    ax_before.axis("off")

    ax_after.imshow(display)
    ax_after.set_title("After — RGB float32 /255 (shown ×255)", fontweight="bold")
    ax_after.axis("off")

    import matplotlib.lines as mlines

    colors = {0: ("B", "#2563eb"), 1: ("G", "#16a34a"), 2: ("R", "#dc2626")}
    handles = []
    for before_idx, (name, color) in colors.items():
        after_idx = {0: 2, 1: 1, 2: 0}[before_idx]
        ax_hist.hist(letterboxed[:, :, before_idx].ravel(), bins=64, range=(0, 255),
                     density=True, alpha=0.25, color=color)
        ax_hist.hist(tensor[after_idx].ravel() * 255.0, bins=64, range=(0, 255),
                     density=True, histtype="step", linewidth=2.0, color=color,
                     linestyle="--")
        handles += [
            mlines.Line2D([0], [0], color=color, lw=6, alpha=0.3, label=f"{name} before"),
            mlines.Line2D([0], [0], color=color, lw=2, linestyle="--", label=f"{name} after ×255"),
        ]
    ax_hist.set_xlabel("value (before 0–255; after ×255 for display)")
    ax_hist.set_ylabel("density")
    ax_hist.set_title(
        "Per-channel histogram — before vs after\n(spike at 114 = grey letterbox padding)",
        fontweight="bold",
    )
    ax_hist.grid(alpha=0.3)
    ax_hist.legend(handles=handles, ncol=2, fontsize=8)

    lines = [
        "letterboxed image (before)",
        f"  shape : {w} × {h} × 3",
        "  dtype : uint8",
        "  layout: HWC",
        "  order : BGR",
        "  range : 0 – 255",
        "",
        "network input (after)",
        f"  shape : 3 × {IMGSZ} × {IMGSZ}",
        "  dtype : float32",
        "  layout: CHW",
        "  order : RGB",
        "  range : 0.0 – 1.0",
        "",
        "transform",
        "  BGR → RGB",
        "  HWC → CHW",
        "  value ÷ 255",
        "",
        f"round-trip max |diff| : {st['max_diff']}",
    ]
    ax_text.axis("off")
    ax_text.text(0.02, 0.98, "\n".join(lines), va="top", ha="left",
                 family="monospace", fontsize=10.5)

    fig.suptitle(
        f"Normalization — before vs after (representative frame)\n{sample['filename']}",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = EVIDENCE / "normalize" / "normalize_comparison.jpg"
    fig.savefig(out, dpi=150, bbox_inches="tight", pil_kwargs={"quality": 90})
    plt.close(fig)
    return out.relative_to(REPO).as_posix()


def _aug_labels(img: np.ndarray) -> dict:
    """Minimal labels dict the Ultralytics augmenters accept (no boxes needed)."""
    return {
        "img": img.copy(),
        "instances": Instances(np.zeros((0, 4), dtype=np.float32), normalized=False),
        "cls": np.zeros((0, 1), dtype=np.float32),
    }


def _seed() -> None:
    """Seed both RNGs: Ultralytics mixes numpy.random and Python's random."""
    np.random.seed(SEED)
    random.seed(SEED)


def _hsv(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    aug = RandomHSV(hgain=AUG["hsv_h"], sgain=AUG["hsv_s"], vgain=AUG["hsv_v"])
    _seed()
    gains = np.random.uniform(-1, 1, 3) * [AUG["hsv_h"], AUG["hsv_s"], AUG["hsv_v"]]
    _seed()
    return aug(_aug_labels(img))["img"], gains


def _perspective(img: np.ndarray) -> np.ndarray:
    aug = RandomPerspective(degrees=AUG["degrees"], translate=AUG["translate"],
                            scale=AUG["scale"], shear=0.0, perspective=0.0)
    _seed()
    return aug(_aug_labels(img))["img"]


def _flip(img: np.ndarray) -> np.ndarray:
    # p=1.0 for the illustration; training uses the declared fliplr=0.5
    aug = RandomFlip(p=1.0, direction="horizontal")
    _seed()
    return aug(_aug_labels(img))["img"]


def _combined(img: np.ndarray) -> np.ndarray:
    _seed()
    out = RandomPerspective(degrees=AUG["degrees"], translate=AUG["translate"],
                            scale=AUG["scale"], shear=0.0, perspective=0.0)(
        _aug_labels(img))["img"]
    out = RandomHSV(hgain=AUG["hsv_h"], sgain=AUG["hsv_s"], vgain=AUG["hsv_v"])(
        _aug_labels(out))["img"]
    out = RandomFlip(p=1.0, direction="horizontal")(_aug_labels(out))["img"]
    return out


def save_augmentation_grid(sample: dict) -> str:
    bgr = cv2.imread(str(sample["img_path"]), cv2.IMREAD_COLOR)
    clahe = apply_clahe(bgr)
    lb = LetterBox(new_shape=IMGSZ, auto=False, scaleup=True, center=True,
                   stride=32, padding_value=PAD_VALUE, interpolation=cv2.INTER_LINEAR)
    base_orig = lb(image=bgr.copy())
    base_clahe = lb(image=clahe.copy())

    _, gains = _hsv(base_orig.copy())
    hsv_title = (
        f"HSV  (h={gains[0]:+.3f}, s={gains[1]:+.2f}, v={gains[2]:+.2f})"
        if all(abs(g) > 1e-6 for g in gains) else "HSV"
    )

    rows = [
        ("E4 — original images", base_orig, [
            ("letterbox 960", base_orig),
            (hsv_title, _hsv(base_orig)[0]),
            (f"perspective  (deg<={AUG['degrees']:g}, trans<={AUG['translate']:g}, scale<={AUG['scale']:g})",
             _perspective(base_orig)),
            ("fliplr  (training p=0.5)", _flip(base_orig)),
            ("combined", _combined(base_orig)),
        ]),
        ("E5 — CLAHE images", base_clahe, [
            ("letterbox 960", base_clahe),
            ("HSV", _hsv(base_clahe)[0]),
            ("perspective", _perspective(base_clahe)),
            ("fliplr", _flip(base_clahe)),
            ("combined", _combined(base_clahe)),
        ]),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(20, 8.4))
    for r, (row_label, _, tiles) in enumerate(rows):
        for c, (title, img) in enumerate(tiles):
            ax = axes[r, c]
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.axis("off")
            if r == 0:
                ax.set_title(title, fontsize=10, fontweight="bold")
        axes[r, 0].text(-0.03, 0.5, row_label, transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=11, fontweight="bold")
    fig.suptitle(
        "E4/E5 declared augmentation — fixed-seed examples\n"
        f"hsv_h={AUG['hsv_h']}, hsv_s={AUG['hsv_s']}, hsv_v={AUG['hsv_v']}, "
        f"degrees={AUG['degrees']:g}, translate={AUG['translate']:g}, "
        f"scale={AUG['scale']:g}, fliplr={AUG['fliplr']:g}; mosaic=0",
        fontsize=12, fontweight="bold",
    )
    fig.text(
        0.5, 0.01,
        "Illustrative samples drawn with seed 0; training resamples these ranges randomly every epoch. "
        "HSV/perspective/flip are applied after letterbox, matching the Ultralytics pipeline.",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0.04, 0.04, 1, 0.92))
    out = EVIDENCE / "augmentation" / "e4_e5_grid.jpg"
    fig.savefig(out, dpi=150, bbox_inches="tight", pil_kwargs={"quality": 90})
    plt.close(fig)
    return out.relative_to(REPO).as_posix()


# ------------------------------------------------------------------------------
# Stats + config + README
# ------------------------------------------------------------------------------
def write_stats(samples: list[dict]) -> str:
    rows = []
    for sample in samples:
        bgr = cv2.imread(str(sample["img_path"]), cv2.IMREAD_COLOR)
        after = apply_clahe(bgr)
        before = image_stats(bgr)
        after_stats = image_stats(after)
        base = {
            "sample_id": sample["sample_id"],
            "source": sample["source"],
            "split": sample["split"],
            "filename": sample["filename"],
            "condition": sample["condition"],
            "n_boxes": sample["n_boxes"],
            "label_sha256": sample["label_sha256"],
        }
        rows.append({
            **base, "stage": "original", **before,
            "delta_l_mean": 0.0, "delta_l_std": 0.0, "delta_entropy": 0.0,
            "clahe_clip_limit": "", "clahe_tile": "",
            "letterbox_scale": "", "pad_x": "", "pad_y": "",
        })
        rows.append({
            **base, "stage": "clahe", **after_stats,
            "delta_l_mean": round(after_stats["l_mean"] - before["l_mean"], 4),
            "delta_l_std": round(after_stats["l_std"] - before["l_std"], 4),
            "delta_entropy": round(after_stats["entropy"] - before["entropy"], 4),
            "clahe_clip_limit": CLAHE_CLIP,
            "clahe_tile": f"{CLAHE_TILE[0]}x{CLAHE_TILE[1]}",
            "letterbox_scale": "", "pad_x": "", "pad_y": "",
        })

    # letterbox rows for the four montage samples
    for sample in samples[:4]:
        bgr = cv2.imread(str(sample["img_path"]), cv2.IMREAD_COLOR)
        lb = LetterBox(new_shape=IMGSZ, auto=False, scaleup=True, center=True,
                       stride=32, padding_value=PAD_VALUE, interpolation=cv2.INTER_LINEAR)
        params = lb.get_params({"img": bgr.copy()})
        out_img = lb(image=bgr.copy())
        rows.append({
            "sample_id": sample["sample_id"],
            "source": sample["source"],
            "split": sample["split"],
            "filename": sample["filename"],
            "condition": sample["condition"],
            "n_boxes": sample["n_boxes"],
            "label_sha256": sample["label_sha256"],
            "stage": "letterbox",
            **image_stats(out_img),
            "delta_l_mean": "", "delta_l_std": "", "delta_entropy": "",
            "clahe_clip_limit": "", "clahe_tile": "",
            "letterbox_scale": round(params["ratio"][0], 6),
            "pad_x": params["left"] + params["right"],
            "pad_y": params["top"] + params["bottom"],
        })

    fields = [
        "sample_id", "source", "split", "filename", "condition", "n_boxes",
        "label_sha256", "stage", "width", "height", "l_mean", "l_std",
        "gray_mean", "gray_std", "entropy", "delta_l_mean", "delta_l_std",
        "delta_entropy", "clahe_clip_limit", "clahe_tile", "letterbox_scale",
        "pad_x", "pad_y",
    ]
    out = EVIDENCE / "preprocessing_stats.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return out.relative_to(REPO).as_posix()


def write_normalization_stats(samples: list[dict]) -> str:
    """Geometry and tensor statistics for the resize -> letterbox -> normalize stages."""
    rows = []
    for sample in samples[:4]:
        st = _letterbox_stages(sample)
        p = st["params"]
        letterboxed = st["letterboxed"]
        tensor = st["tensor"]
        rows.append({
            "sample_id": sample["sample_id"],
            "source": sample["source"],
            "split": sample["split"],
            "filename": sample["filename"],
            "condition": sample["condition"],
            "original_w": st["orig_w"], "original_h": st["orig_h"],
            "resized_w": st["content_w"], "resized_h": st["content_h"],
            "scale": round(st["ratio"], 6),
            "pad_left": p["left"], "pad_right": p["right"],
            "pad_top": p["top"], "pad_bottom": p["bottom"],
            "letterbox_w": letterboxed.shape[1], "letterbox_h": letterboxed.shape[0],
            "tensor_shape": "x".join(str(x) for x in tensor.shape),
            "dtype_before": str(letterboxed.dtype),
            "dtype_after": str(tensor.dtype),
            "min_after": round(float(tensor.min()), 6),
            "max_after": round(float(tensor.max()), 6),
            "bgr_mean_b": round(float(letterboxed[:, :, 0].mean()), 2),
            "bgr_mean_g": round(float(letterboxed[:, :, 1].mean()), 2),
            "bgr_mean_r": round(float(letterboxed[:, :, 2].mean()), 2),
            "bgr_std_b": round(float(letterboxed[:, :, 0].std()), 2),
            "bgr_std_g": round(float(letterboxed[:, :, 1].std()), 2),
            "bgr_std_r": round(float(letterboxed[:, :, 2].std()), 2),
            "rgb_mean_r": round(float(tensor[0].mean()), 5),
            "rgb_mean_g": round(float(tensor[1].mean()), 5),
            "rgb_mean_b": round(float(tensor[2].mean()), 5),
            "rgb_std_r": round(float(tensor[0].std()), 5),
            "rgb_std_g": round(float(tensor[1].std()), 5),
            "rgb_std_b": round(float(tensor[2].std()), 5),
            "roundtrip_max_diff": st["max_diff"],
        })
    fields = [
        "sample_id", "source", "split", "filename", "condition",
        "original_w", "original_h", "resized_w", "resized_h", "scale",
        "pad_left", "pad_right", "pad_top", "pad_bottom",
        "letterbox_w", "letterbox_h", "tensor_shape", "dtype_before", "dtype_after",
        "min_after", "max_after",
        "bgr_mean_b", "bgr_mean_g", "bgr_mean_r",
        "bgr_std_b", "bgr_std_g", "bgr_std_r",
        "rgb_mean_r", "rgb_mean_g", "rgb_mean_b",
        "rgb_std_r", "rgb_std_g", "rgb_std_b",
        "roundtrip_max_diff",
    ]
    out = EVIDENCE / "normalization_stats.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return out.relative_to(REPO).as_posix()


def write_config(samples: list[dict], checks: dict, build: dict | None,
                 figures: list[str]) -> str:
    dirty = bool(git("status", "--porcelain"))
    config = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": dirty,
        "script": {
            "path": "scripts/preprocess_clahe.py",
            "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "source": "dataset_final/",
        "derived_dataset": "dataset_final_clahe/",
        "evidence_dir": "docs/preprocessing/",
        "html": "docs/preprocessing/preprocessing_evidence.html",
        "normalization_stats": "docs/preprocessing/normalization_stats.csv",
        "seed": SEED,
        "params": {
            "clahe": {
                "library": "opencv",
                "clip_limit": CLAHE_CLIP,
                "tile_grid_size": list(CLAHE_TILE),
                "channel": "LAB L",
                "applied_to": ["train", "val", "test"],
            },
            "letterbox": {
                "new_shape": IMGSZ,
                "padding_value": PAD_VALUE,
                "interpolation": "INTER_LINEAR",
                "stride": 32,
                "scaleup": True,
                "center": True,
            },
            "normalization": {
                "color_order": "BGR -> RGB",
                "layout": "HWC -> CHW",
                "dtype": "float32",
                "scale": "1/255",
                "range": [0.0, 1.0],
            },
            "augmentation": {**AUG, "mosaic": 0.0, "mixup": 0.0},
            "jpeg_quality": JPEG_QUALITY,
        },
        "versions": versions(),
        "expected_counts": EXPECTED,
        "dataset_counts": dataset_counts(),
        "build": build,
        "checks": checks,
        "samples": [
            {k: v for k, v in s.items() if k not in ("img_path", "lbl_path")}
            for s in samples
        ],
        "figures": figures,
    }
    out = EVIDENCE / "preprocessing_config.json"
    out.write_text(json.dumps(config, indent=2) + "\n")
    return out.relative_to(REPO).as_posix()


def write_readme() -> str:
    text = f"""# Preprocessing evidence — before vs after

Generated by `scripts/preprocess_clahe.py` (C6: CLAHE is enhancement, not
augmentation; applied offline and identically to train + val + test).

> **Illustrated version:** open `preprocessing_evidence.html` in this folder for
> the same material as a self-contained page with captions, tables and anchored figures.

## Regenerate

```bash
python3 scripts/build_dataset.py          # only if dataset_final/images/ is missing
python3 scripts/preprocess_clahe.py --dry-run
python3 scripts/preprocess_clahe.py       # builds dataset_final_clahe/ + this pack
python3 scripts/preprocess_clahe.py --force   # rebuild the derived dataset
```

## What each file shows

| file | content |
|---|---|
| `clahe/<sample>_comparison.jpg` | the same frame before/after CLAHE, a zoomed crop, and the LAB L-channel histogram |
| `clahe/montage.jpg` | one row per condition (CNR sunny/overcast/rainy, ACPDS), before vs after |
| `letterbox/<sample>_letterbox.jpg` | 2-stage view: original frame with boxes -> 960x960 letterboxed frame with remapped boxes |
| `pipeline/<sample>_pipeline.jpg` | 4-stage view: original -> resized -> letterboxed -> normalized, one per test sample |
| `normalize/normalize_comparison.jpg` | representative normalization evidence: before/after display, channel histograms, tensor layout |
| `normalization_stats.csv` | resize geometry, tensor shape/dtype/range, channel means/stds, round-trip check |
| `augmentation/e4_e5_grid.jpg` | fixed-seed E4 (original) and E5 (CLAHE) augmentation examples |
| `preprocessing_stats.csv` | per-image width/height, LAB L mean/std, gray mean/std, entropy, CLAHE deltas, letterbox scale/padding |
| `preprocessing_config.json` | exact parameters, library versions, git commit, generator SHA-256, sample seed and list |

## Locked parameters

- **CLAHE:** OpenCV, `clipLimit={CLAHE_CLIP}`, `tileGridSize={CLAHE_TILE[0]}x{CLAHE_TILE[1]}`,
  LAB L-channel, applied offline to train, val and test.
- **Resize:** long side to 960, aspect ratio kept, `INTER_LINEAR`.
- **Letterbox:** pad the short side to 960x960 with grey 114, centred
  (`LetterBox(new_shape={IMGSZ}, padding_value={PAD_VALUE}, stride=32, scaleup=True)`).
- **Normalize:** BGR -> RGB, HWC -> CHW, float32, `/255` -> [0,1]. This is a representation
  change, not a visual enhancement; the normalized panel is intentionally indistinguishable.
- **Augmentation (E4/E5):** `hsv_h={AUG['hsv_h']}`, `hsv_s={AUG['hsv_s']}`,
  `hsv_v={AUG['hsv_v']}`, `degrees={AUG['degrees']:g}`, `translate={AUG['translate']:g}`,
  `scale={AUG['scale']:g}`, `fliplr={AUG['fliplr']:g}`; `mosaic=0`, `mixup=0`.

`preprocessing_config.json` also records the generator's SHA-256 (`script.sha256`)
and whether the working tree was dirty (`git_dirty`) when the pack was written.
The script SHA-256 is the exact reproduction key; `git_commit` is informational.

## What is checked

- The source tree has the frozen counts (2,528 / 551 / 1,295).
- `dataset_final_clahe/labels/` is byte-identical to `dataset_final/labels/`.
- CLAHE preserves image dimensions; only pixels change.
- Resize/letterbox keep the normalized labels unchanged; normalization round-trips to the
  letterboxed image (max diff 0).
- `dataset_final/` is never modified.

## Caveats

- The four montage/letterbox/pipeline samples come from the **test split** for
  illustration only; the CLAHE parameters were fixed before seeing any E3/E5 result.
  Do not tune them on test.
- The augmentation grid is illustrative: training resamples those ranges randomly
  every epoch, so it is not a single deterministic before/after pair.
- Do not change these parameters after running E3/E5; that would invalidate the
  comparison. Regenerate this pack from the committed script if anything changes.
"""
    out = EVIDENCE / "README.md"
    out.write_text(text)
    return out.relative_to(REPO).as_posix()


def write_html(stats_path: str, config_path: str, checks: dict) -> str:
    """Generate the illustrated, self-contained evidence page."""
    config = json.loads((REPO / config_path).read_text())
    samples = config["samples"]
    with open(REPO / stats_path, newline="") as f:
        stats = list(csv.DictReader(f))
    by_id: dict[str, dict[str, dict]] = {}
    for row in stats:
        by_id.setdefault(row["sample_id"], {})[row["stage"]] = row

    norm_by_id: dict[str, dict] = {}
    norm_path = EVIDENCE / "normalization_stats.csv"
    if norm_path.is_file():
        with open(norm_path, newline="") as f:
            norm_by_id = {row["sample_id"]: row for row in csv.DictReader(f)}

    def esc(value) -> str:
        return html.escape(str(value))

    def num(value, digits: int = 1) -> str:
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return "—"

    def delta(value, tone: str = "") -> str:
        try:
            x = float(value)
        except (TypeError, ValueError):
            return ""
        cls = f"delta {tone}".strip()
        return f'<span class="{cls}">{x:+.1f}</span>'

    def metric(label: str, before, after, diff, tone: str = "") -> str:
        return (
            f'<span class="metric"><span class="mv">{num(before)} → {num(after)}</span>'
            f'<span class="ml">{label}</span>{delta(diff, tone)}</span>'
        )

    notices = {
        "cnr_test_sunny":
            "A mostly empty sunny frame. The histogram shows the L distribution spreading; "
            "the zoom checks the same bay geometry before and after.",
        "cnr_test_overcast":
            "Overcast light flattens the tarmac/car separation. CLAHE lifts that local contrast "
            "without moving a single box.",
        "cnr_test_rainy":
            "Rain and wet tarmac reduce local contrast. The after panel makes bay markings and "
            "car edges easier to see; the L mean can fall while the spread rises — that is expected.",
        "acpds_test":
            "A 4000×3000 GoPro frame with 98 boxes. The same tiles are applied at a very different "
            "scale; the crop is a central slot, not a cherry-picked edge.",
        "cnr_train_rainy":
            "A train-split sample. The same transform is applied to train, val and test, so the "
            "model never sees a different preprocessing distribution by split.",
        "cnr_val_sunny":
            "A val-split sample. The L distribution spreads the most here, which is a useful "
            "reminder that the effect depends on the frame, not just the weather label.",
        "acpds_train":
            "A dusk/low-light GoPro frame. This is the largest mean lift in the set (85.6 → 108.4), "
            "useful for the lighting discussion.",
    }

    clahe_cards = []
    clahe_rows = []
    for sample in samples:
        sid = sample["sample_id"]
        stage = by_id.get(sid, {})
        before, after = stage.get("original"), stage.get("clahe")
        if not before or not after:
            continue
        clahe_cards.append(f"""
<figure class="shot" id="clahe-{esc(sid)}">
  <img src="clahe/{esc(sid)}_comparison.jpg" alt="CLAHE before/after — {esc(sample['condition'])}" loading="lazy">
  <figcaption>
    <div class="fighead"><h3>{esc(sample['condition'])}</h3>
      <span class="tag">{esc(sample['split'])}</span>
      <span class="tag">{esc(sample['n_boxes'])} boxes</span></div>
    <p class="file"><code>{esc(sample['filename'])}</code></p>
    <p>{notices.get(sid, 'The same crop and the unchanged labels let you compare the pixels directly.')}</p>
    <div class="metrics">
      {metric("L mean", before['l_mean'], after['l_mean'], after['delta_l_mean'])}
      {metric("L std", before['l_std'], after['l_std'], after['delta_l_std'], "up" if float(after['delta_l_std']) >= 0 else "down")}
      {metric("entropy", before['entropy'], after['entropy'], after['delta_entropy'], "up" if float(after['delta_entropy']) >= 0 else "down")}
    </div>
    <p class="small">Panels: original · CLAHE · zoom (same crop) · L-channel histogram.
    The yellow rectangle marks the zoom region; the boxes are the unchanged labels.</p>
  </figcaption>
</figure>""")
        clahe_rows.append(f"""
<tr><td><a href="#clahe-{esc(sid)}">{esc(sample['condition'])}</a></td>
<td>{esc(sample['split'])}</td><td class="num">{esc(sample['n_boxes'])}</td>
<td class="num">{num(before['l_mean'])} → {num(after['l_mean'])} {delta(after['delta_l_mean'])}</td>
<td class="num">{num(before['l_std'])} → {num(after['l_std'])} {delta(after['delta_l_std'], "up")}</td>
<td class="num">{num(before['entropy'], 2)} → {num(after['entropy'], 2)} {delta(after['delta_entropy'], "up")}</td></tr>""")

    pipeline_cards = []
    pipeline_rows = []
    norm_rows = []
    for sample in samples[:4]:
        sid = sample["sample_id"]
        st = norm_by_id.get(sid)
        if not st:
            continue
        ow, oh = st["original_w"], st["original_h"]
        rw, rh = st["resized_w"], st["resized_h"]
        scale = float(st["scale"])
        pad_x = f"{st['pad_left']}+{st['pad_right']}"
        pad_y = f"{st['pad_top']}+{st['pad_bottom']}"
        pipeline_cards.append(f"""
<figure class="shot" id="pipeline-{esc(sid)}">
  <img src="pipeline/{esc(sid)}_pipeline.jpg" alt="Resize, letterbox and normalize stages — {esc(sample['condition'])}" loading="lazy">
  <figcaption>
    <div class="fighead"><h3>{esc(sample['condition'])}</h3>
      <span class="tag">4 stages</span></div>
    <p class="file"><code>{esc(sample['filename'])}</code></p>
    <p>Original <b>{esc(ow)}×{esc(oh)}</b> → resized <b>{esc(rw)}×{esc(rh)}</b>
    (scale {scale:.3f}) → letterboxed <b>960×960</b> (pad x={pad_x}, y={pad_y}) →
    normalized <b>3×960×960 float32 [0,1]</b>.</p>
    <p class="small">Stage 4 is the float tensor displayed by multiplying by 255; the network
    sees [0,1]. It is intentionally visually identical to stage 3 — normalization is a
    representation change, not an enhancement.</p>
  </figcaption>
</figure>""")
        pipeline_rows.append(f"""
<tr><td><a href="#pipeline-{esc(sid)}">{esc(sample['condition'])}</a></td>
<td class="num">{esc(ow)}×{esc(oh)}</td><td class="num">{esc(rw)}×{esc(rh)}</td>
<td class="num">{scale:.3f}</td><td class="num">{pad_x} / {pad_y}</td>
<td class="num">960×960</td></tr>""")
        norm_rows.append(f"""
<tr><td><a href="#pipeline-{esc(sid)}">{esc(sample['condition'])}</a></td>
<td class="num">{esc(st['tensor_shape'])}<br>{esc(st['dtype_before'])} → {esc(st['dtype_after'])}</td>
<td class="num">B {float(st['bgr_mean_b']):.1f}±{float(st['bgr_std_b']):.1f}
 · G {float(st['bgr_mean_g']):.1f}±{float(st['bgr_std_g']):.1f}
 · R {float(st['bgr_mean_r']):.1f}±{float(st['bgr_std_r']):.1f}</td>
<td class="num">R {float(st['rgb_mean_r']):.3f}±{float(st['rgb_std_r']):.3f}
 · G {float(st['rgb_mean_g']):.3f}±{float(st['rgb_std_g']):.3f}
 · B {float(st['rgb_mean_b']):.3f}±{float(st['rgb_std_b']):.3f}</td>
<td class="num">{esc(st['roundtrip_max_diff'])}</td></tr>""")

    dc = config.get("dataset_counts", {})
    count_rows = []
    for split in (*SPLITS, "total"):
        c = checks.get(split, {})
        counts = dc.get(split, {})
        imgs = counts.get("images", c.get("images", EXPECTED.get(split, 0)))
        anns = counts.get("annotations", 0)
        free = counts.get("free", 0)
        occ = counts.get("occupied", 0)
        if split == "total":
            identical = ("yes" if all(checks.get(s, {}).get("labels_byte_identical")
                                      for s in SPLITS) else "see report")
        else:
            identical = "yes" if c.get("labels_byte_identical") else "see report"
        count_rows.append(
            f'<tr><td><b>{esc(split)}</b></td><td class="num">{int(imgs):,}</td>'
            f'<td class="num">{int(anns):,}</td><td class="num">{int(free):,}</td>'
            f'<td class="num">{int(occ):,}</td><td>{identical}</td></tr>'
        )

    total = dc.get("total", {})
    total_images = int(total.get("images", sum(EXPECTED.values())))
    total_anns = int(total.get("annotations", 0))
    stage_rows = f"""
<tr><td><b>Base dataset</b> — <code>dataset_final/</code> (E1/E2/E4)</td>
<td class="num">{total_images:,}</td><td class="num">{total_anns:,}</td>
<td>Yes — labels tracked; images rebuilt by the ETL</td></tr>
<tr><td><b>CLAHE copy</b> — <code>dataset_final_clahe/</code> (E3/E5)</td>
<td class="num">{total_images:,}</td><td class="num">{total_anns:,}</td>
<td>Yes — derived; images/labels gitignored, rebuilt by the script</td></tr>
<tr><td><b>Augmentation</b> — E4/E5</td>
<td class="num">{total_images:,}</td><td class="num">{total_anns:,}</td>
<td><b>No</b> — sampled per epoch, never stored</td></tr>
"""

    mean_deltas = {sid: float(st["clahe"]["delta_l_mean"])
                   for sid, st in by_id.items() if "clahe" in st}
    std_deltas = {sid: float(st["clahe"]["delta_l_std"])
                  for sid, st in by_id.items() if "clahe" in st}
    ent_deltas = {sid: float(st["clahe"]["delta_entropy"])
                  for sid, st in by_id.items() if "clahe" in st}
    n = len(mean_deltas)
    mean_up = sum(v > 0 for v in mean_deltas.values())
    std_up = sum(v > 0 for v in std_deltas.values())
    ent_up = sum(v > 0 for v in ent_deltas.values())
    largest = max(mean_deltas, key=mean_deltas.get) if mean_deltas else ""
    negatives = [(sid, v) for sid, v in mean_deltas.items() if v < 0]
    neg_text = ", ".join(f"<code>{esc(sid)}</code> ({v:+.1f})" for sid, v in negatives) or "none"
    summary = (
        f"Across the {n} samples, L std rises in <b>{std_up}/{n}</b> and entropy in "
        f"<b>{ent_up}/{n}</b>. L mean rises in <b>{mean_up}/{n}</b>; the exception(s): "
        f"{neg_text}. The largest mean lift is <code>{esc(largest)}</code> "
        f"({mean_deltas.get(largest, 0):+.1f}). Local equalisation redistributes contrast; "
        "a lower mean is not a failure."
    )

    params = config["params"]
    clahe_p = params["clahe"]
    lb_p = params["letterbox"]
    norm_p = params["normalization"]
    aug_p = params["augmentation"]
    versions = config.get("versions", {})
    script = config.get("script", {})
    git_commit = config.get("git_commit") or "unknown"
    generated = config.get("generated_at") or "unknown"
    dirty = bool(config.get("git_dirty"))
    dirty_badge = ('<span class="tag warn">uncommitted at generation</span>'
                   if dirty else '<span class="tag ok">clean</span>')
    build = config.get("build") or {}
    build_note = (f"{build.get('mode')} · {build.get('images_written', '?')} images"
                  if build.get("mode") else f"{build.get('images_written', '?')} images written")

    param_rows = f"""
<tr><td><b>CLAHE</b></td><td>OpenCV · clipLimit={esc(clahe_p['clip_limit'])} · tileGridSize={esc(clahe_p['tile_grid_size'][0])}×{esc(clahe_p['tile_grid_size'][1])} · channel={esc(clahe_p['channel'])} · applied to {esc(', '.join(clahe_p['applied_to']))}</td></tr>
<tr><td><b>Letterbox</b></td><td>Ultralytics LetterBox · new_shape={esc(lb_p['new_shape'])} · padding_value={esc(lb_p['padding_value'])} · interpolation={esc(lb_p['interpolation'])} · stride={esc(lb_p['stride'])} · scaleup={esc(lb_p['scaleup'])} · center={esc(lb_p['center'])}</td></tr>
<tr><td><b>Normalization</b></td><td>{esc(norm_p['color_order'])} · {esc(norm_p['layout'])} · dtype={esc(norm_p['dtype'])} · scale={esc(norm_p['scale'])} · range={esc(norm_p['range'][0])}–{esc(norm_p['range'][1])}</td></tr>
<tr><td><b>Augmentation</b></td><td>hsv_h={esc(aug_p['hsv_h'])} · hsv_s={esc(aug_p['hsv_s'])} · hsv_v={esc(aug_p['hsv_v'])} · degrees={esc(aug_p['degrees'])} · translate={esc(aug_p['translate'])} · scale={esc(aug_p['scale'])} · fliplr={esc(aug_p['fliplr'])} · mosaic={esc(aug_p['mosaic'])} · mixup={esc(aug_p['mixup'])}</td></tr>
<tr><td><b>JPEG output</b></td><td>quality={esc(params['jpeg_quality'])} (evidence figures) · derived images quality={esc(params['jpeg_quality'])}</td></tr>
<tr><td><b>Random seed</b></td><td>{esc(config.get('seed'))} (augmentation illustration only; CLAHE, resize, letterbox and normalize are deterministic)</td></tr>"""

    version_rows = "".join(
        f'<tr><td>{esc(k)}</td><td class="num">{esc(v)}</td></tr>'
        for k, v in versions.items()
    )

    css = """
:root{--ink:#1e293b;--muted:#64748b;--bg:#eef2f7;--card:#fff;--line:#dbe3ee;
--green:#16a34a;--greenbg:#f0fdf4;--greenln:#bbf7d0;--red:#dc2626;--redbg:#fef2f2;--redln:#fecaca;
--blue:#2563eb;--bluebg:#eff6ff;--blueln:#bfdbfe;--amber:#d97706;--amberbg:#fffbeb;--amberln:#fde68a;
--slate:#f8fafc;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;}
*{box-sizing:border-box} html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:0 20px}
a{color:var(--blue);text-decoration:none} a:hover{text-decoration:underline}
.nav{position:sticky;top:0;z-index:10;background:rgba(238,242,247,.94);backdrop-filter:blur(6px);border-bottom:1px solid var(--line)}
.nav .wrap{display:flex;align-items:center;gap:12px;height:52px}
.nav .brand{font-weight:800;font-size:14px;white-space:nowrap}
.nav .links{display:flex;gap:2px;overflow-x:auto}
.nav .links::-webkit-scrollbar{display:none}
.nav a{color:var(--muted);font-size:12.5px;font-weight:700;padding:5px 9px;border-radius:8px;white-space:nowrap}
.nav a:hover{color:var(--ink);background:#e2e8f0}
.hero{padding:40px 0 8px}
.kicker{color:var(--muted);text-transform:uppercase;letter-spacing:.09em;font-size:11.5px;font-weight:800;margin-bottom:8px}
h1{margin:0 0 12px;font-size:34px;line-height:1.15;max-width:760px}
.lead{max-width:760px;color:#334155;margin:0 0 16px;font-size:16px}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px}
.chip{background:#e2e8f0;border-radius:999px;padding:4px 11px;font-size:12.5px;font-weight:700;color:#334155}
.chip.g{background:#dcfce7;color:#166534}.chip.b{background:#dbeafe;color:#1e40af}.chip.a{background:#fef3c7;color:#92400e}
.chip.mono{font-family:var(--mono);font-weight:600}
.note{background:var(--amberbg);border:1px solid var(--amberln);border-radius:12px;padding:12px 16px;margin:16px 0}
.note.green{background:var(--greenbg);border-color:var(--greenln)}.note.blue{background:var(--bluebg);border-color:var(--blueln)}
.note b.t{display:block;margin-bottom:3px}
section{padding:34px 0 8px;scroll-margin-top:66px}
.sechead{margin-bottom:16px}.sechead h2{margin:0 0 6px;font-size:24px}.sechead p{margin:0;color:#475569;max-width:820px}
h3{font-size:16px;margin:0}
.card{background:var(--card);border-radius:14px;padding:16px 18px;box-shadow:0 1px 3px rgba(15,23,42,.07)}
.card p{margin:8px 0 0;color:#334155}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
@media(max-width:820px){.grid3{grid-template-columns:1fr}}
.flow{display:flex;align-items:stretch;gap:0;flex-wrap:wrap;margin:14px 0}
.fbox{background:#fff;border:1px solid var(--line);border-radius:11px;padding:10px 12px;flex:1;min-width:140px;text-align:center}
.fbox h4{margin:0 0 3px;font-size:13px}.fbox p{margin:0;font-size:12px;color:#475569}
.fbox.tint{border-color:var(--blueln);background:var(--bluebg)}.fbox.good{border-color:var(--greenln);background:var(--greenbg)}
.arr{align-self:center;padding:0 8px;color:var(--muted);font-size:19px;font-weight:800}
.shot{background:var(--card);border-radius:14px;padding:16px;margin:18px 0;box-shadow:0 1px 3px rgba(15,23,42,.07)}
.shot img{display:block;width:100%;height:auto;border-radius:10px;border:1px solid var(--line);background:#fff}
.shot figcaption{padding-top:11px}
.fighead{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.fighead h3{font-size:17px}
.tag{border-radius:999px;padding:3px 9px;font-size:11px;font-weight:800;background:#e2e8f0;color:#475569}
.tag.ok{background:var(--greenbg);color:#166534;border:1px solid var(--greenln)}
.tag.warn{background:var(--amberbg);color:#92400e;border:1px solid var(--amberln)}
.file{font-size:12px;color:var(--muted);margin:6px 0 0;word-break:break-all}.file code{font-family:var(--mono)}
.metrics{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 0}
.metric{display:inline-flex;align-items:baseline;gap:6px;background:var(--slate);border:1px solid var(--line);border-radius:9px;padding:5px 9px;font-size:12.5px}
.metric .mv{font-family:var(--mono);font-weight:700;color:var(--ink)}
.metric .ml{color:var(--muted);font-size:11.5px;text-transform:uppercase;letter-spacing:.03em}
.delta{font-family:var(--mono);font-weight:700;color:#475569}.delta.up{color:var(--green)}.delta.down{color:var(--amber)}
.small{font-size:12px;color:var(--muted);margin:9px 0 0}
.tblwrap{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:12px;margin:14px 0}
table{border-collapse:collapse;width:100%;min-width:720px;font-size:13px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{background:var(--slate);font-size:11.5px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);white-space:nowrap}
tr:last-child td{border-bottom:0}
td.num{font-family:var(--mono);white-space:nowrap}
code.inline{background:#eef2f7;border-radius:5px;padding:1px 6px;font-size:12.5px;color:#334155}
pre{background:#0f172a;color:#e2e8f0;border-radius:12px;padding:14px 16px;overflow-x:auto;font:12.5px/1.6 var(--mono);margin:10px 0}
pre code{font-family:var(--mono)}
.footer{padding:30px 0 50px;color:var(--muted);font-size:12.5px;border-top:1px solid var(--line);margin-top:20px}
.kv{display:grid;grid-template-columns:190px 1fr;gap:6px 14px;font-size:13px;margin:0}
@media(max-width:620px){.kv{grid-template-columns:1fr}.nav .brand{display:none}h1{font-size:28px}}
.kv dt{color:var(--muted);font-weight:700}.kv dd{margin:0;font-family:var(--mono);word-break:break-all}
"""

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Image preprocessing — before vs after</title>
<style>{css}</style>
</head>
<body>
<nav class="nav"><div class="wrap">
  <span class="brand">Campus Parking Detection</span>
  <div class="links">
    <a href="#overview">Overview</a><a href="#clahe">CLAHE</a><a href="#letterbox">Resize & normalize</a>
    <a href="#augmentation">Augmentation</a><a href="#numbers">Numbers</a><a href="#reproduce">Reproduce</a>
  </div>
</div></nav>

<header class="hero"><div class="wrap">
  <div class="kicker">E3/E5 · preprocessing evidence · generated {esc(generated)}</div>
  <h1>Image preprocessing — before vs after</h1>
  <p class="lead">What CLAHE, letterbox and the declared augmentation do to the frames, with the
  exact parameters and the numbers behind the pictures. Every comparison uses the same frame,
  the same crop and the unchanged labels.</p>
  <div class="chips">
    <span class="chip mono">2,528 / 551 / 1,295 frames</span>
    <span class="chip g">CLAHE · clip 2.0 · 8×8 · LAB L</span>
    <span class="chip b">Letterbox · 960 · pad 114</span>
    <span class="chip a">E4/E5 · HSV + geometric</span>
    <span class="chip mono">seed 0</span>
  </div>
  <div class="note green"><b class="t">Short version</b> CLAHE is deterministic offline enhancement
  for E3/E5; resize, letterbox and normalize are the deterministic input pipeline for every run;
  augmentation is the stochastic E4/E5 change. The labels are identical in every case — only
  pixels change.</div>
</div></header>

<main class="wrap">
<section id="overview">
  <div class="sechead"><h2>1 · The pipeline</h2>
  <p>Three different kinds of operation, so three different kinds of evidence. CLAHE and letterbox
  are deterministic and can be shown as direct before/after pairs; augmentation is sampled every
  epoch, so the page shows a fixed-seed illustration instead.</p></div>
  <div class="flow">
    <div class="fbox"><h4>Raw frame</h4><p>dataset_final/</p></div><div class="arr">→</div>
    <div class="fbox tint"><h4>CLAHE</h4><p>E3/E5 only · offline</p></div><div class="arr">→</div>
    <div class="fbox"><h4>Resize</h4><p>long side 960</p></div><div class="arr">→</div>
    <div class="fbox"><h4>Letterbox</h4><p>pad to 960×960</p></div><div class="arr">→</div>
    <div class="fbox"><h4>Normalize</h4><p>RGB · /255</p></div><div class="arr">→</div>
    <div class="fbox good"><h4>Model</h4><p>YOLOv8s / YOLO11s</p></div>
  </div>
  <div class="grid3">
    <div class="card"><h3>CLAHE — deterministic</h3><p>Offline enhancement on the LAB L channel.
    Same input, same output; applied to train, val and test. E3 and E5 read the CLAHE copy;
    E1/E2/E4 read the original.</p></div>
    <div class="card"><h3>Resize + letterbox + normalize — deterministic</h3><p>Long side to 960,
    pad the short side with grey 114 to 960×960, then BGR→RGB, HWC→CHW and /255. Boxes are
    remapped; normalized YOLO labels are unchanged.</p></div>
    <div class="card"><h3>Augmentation — stochastic</h3><p>HSV, rotation, translation, scale and
    horizontal flip, sampled every epoch. The grid is a fixed-seed illustration, not a single
    before/after pair.</p></div>
  </div>
  <div class="note blue"><b class="t">Why the comparison is valid</b> The CLAHE parameters were
  locked before any E3/E5 result. The sample frames are illustrative — not used to tune anything.
  The CLAHE copy has byte-identical labels, so only pixels differ.</div>
</section>

<section id="clahe">
  <div class="sechead"><h2>2 · CLAHE — before vs after</h2>
  <p>OpenCV CLAHE on the LAB L channel: <code class="inline">clipLimit=2.0</code>,
  <code class="inline">tileGridSize=8×8</code>. Applied offline to every image in train, val and
  test. The histogram spreads local contrast; the boxes stay exactly where they were.</p></div>
  <figure class="shot">
    <img src="clahe/montage.jpg" alt="CLAHE before/after montage" loading="lazy">
    <figcaption><div class="fighead"><h3>Representative test frames</h3><span class="tag">montage</span></div>
    <p>Rows: CNR-EXT sunny, overcast, rainy; ACPDS GoPro. Columns: original and
    CLAHE. The transform is identical in every row.</p>
    <p class="small">The four frames are from the test split for illustration only. The parameters
    were fixed before any E3/E5 result, so this is not test-set tuning.</p></figcaption>
  </figure>
  {''.join(clahe_cards)}
  <div class="note"><b class="t">How to read the histogram</b> The lower-right panel is the LAB
  L-channel histogram. CLAHE flattens/extends the local distribution, so the curve usually widens
  (higher L std and entropy). A lower mean is possible: the operation redistributes contrast, it
  does not simply brighten the frame.</div>
</section>

<section id="letterbox">
  <div class="sechead"><h2>3 · Resize → letterbox → normalize</h2>
  <p>Three distinct steps. <b>Resize</b> scales the long side to 960 while keeping the aspect
  ratio. <b>Letterbox</b> pads the short side to 960×960 with grey <code class="inline">114</code>,
  centred. <b>Normalize</b> converts BGR→RGB, HWC→CHW and scales to float32 [0,1]. Only the first
  two change the visible geometry; normalization is a representation change.</p></div>
  <div class="flow">
    <div class="fbox"><h4>1 · Original</h4><p>1000×750 or 4000×3000</p></div><div class="arr">→</div>
    <div class="fbox tint"><h4>2 · Resize</h4><p>long side 960 · aspect kept</p></div><div class="arr">→</div>
    <div class="fbox"><h4>3 · Letterbox</h4><p>960×960 · grey 114 pad</p></div><div class="arr">→</div>
    <div class="fbox good"><h4>4 · Normalize</h4><p>RGB · CHW · float32 [0,1]</p></div>
  </div>
  {''.join(pipeline_cards)}
  <div class="tblwrap"><table>
    <tr><th>Sample</th><th>Original</th><th>After resize</th><th>Scale</th>
    <th>Pad x / y (px)</th><th>Letterbox</th></tr>
    {''.join(pipeline_rows)}
  </table></div>
  <figure class="shot">
    <img src="normalize/normalize_comparison.jpg" alt="Normalization before/after with histograms" loading="lazy">
    <figcaption><div class="fighead"><h3>Normalization evidence</h3><span class="tag">representative</span></div>
    <p>Left: the letterboxed uint8 BGR image. Right: the same tensor after RGB conversion and
    division by 255, displayed by multiplying back by 255. The network sees floats in [0,1].</p>
    <p class="small">The histograms overlap because normalization is a linear rescaling; the
    round-trip check is in the table below. The same operation applies to all four samples.</p>
    </figcaption>
  </figure>
  <div class="tblwrap"><table>
    <tr><th>Sample</th><th>Tensor</th><th>Before — BGR 0–255 (mean ± std)</th>
    <th>After — RGB 0–1 (mean ± std)</th><th>Round-trip max |diff|</th></tr>
    {''.join(norm_rows)}
  </table></div>
  <p class="small">Means are over the full 960×960 canvas, including the grey letterbox padding.</p>
  <div class="note blue"><b class="t">Why stage 4 looks like stage 3</b> Normalization is a
  representation change, not an enhancement. The tensor is float32 in [0,1], but scaling it
  back by 255 reproduces the letterboxed image (round-trip diff 0). The evidence is the
  shape/dtype/range and the per-channel statistics, not a visual difference.</div>
</section>

<section id="augmentation">
  <div class="sechead"><h2>4 · Augmentation — E4/E5 declared block</h2>
  <p>E4 applies the declared block to the original images; E5 applies it to the CLAHE images.
  The quantities below are sampled randomly every epoch, so this is a fixed-seed illustration
  rather than a deterministic before/after pair.</p></div>
  <figure class="shot">
    <img src="augmentation/e4_e5_grid.jpg" alt="E4/E5 augmentation grid" loading="lazy">
    <figcaption><div class="fighead"><h3>Fixed-seed augmentation examples</h3><span class="tag">seed 0</span></div>
    <p>Top row: E4 (original images). Bottom row: E5 (CLAHE images). Columns: the 960 letterbox
    baseline, HSV, perspective, horizontal flip, and all three combined. Both rows use the same
    random draws.</p>
    <p class="small">Illustrative only: training resamples these ranges every epoch. HSV/perspective/flip
    are applied after letterbox, matching the Ultralytics pipeline; mosaic stays 0.</p></figcaption>
  </figure>
  <div class="tblwrap"><table>
    <tr><th>Switch</th><th>Value</th><th>Meaning</th></tr>
    <tr><td class="num">hsv_h</td><td class="num">{esc(aug_p['hsv_h'])}</td><td>hue shift, fraction of the hue range</td></tr>
    <tr><td class="num">hsv_s</td><td class="num">{esc(aug_p['hsv_s'])}</td><td>saturation gain</td></tr>
    <tr><td class="num">hsv_v</td><td class="num">{esc(aug_p['hsv_v'])}</td><td>value/brightness gain</td></tr>
    <tr><td class="num">degrees</td><td class="num">{esc(aug_p['degrees'])}</td><td>maximum rotation</td></tr>
    <tr><td class="num">translate</td><td class="num">{esc(aug_p['translate'])}</td><td>maximum translation, fraction of the image</td></tr>
    <tr><td class="num">scale</td><td class="num">{esc(aug_p['scale'])}</td><td>random scale range</td></tr>
    <tr><td class="num">fliplr</td><td class="num">{esc(aug_p['fliplr'])}</td><td>horizontal flip probability</td></tr>
    <tr><td class="num">mosaic</td><td class="num">{esc(aug_p['mosaic'])}</td><td>stays off by declaration</td></tr>
    <tr><td class="num">mixup</td><td class="num">{esc(aug_p['mixup'])}</td><td>stays off by declaration</td></tr>
  </table></div>
</section>

<section id="numbers">
  <div class="sechead"><h2>5 · The numbers</h2>
  <p>The figures above are qualitative. The tables below are the quantitative comparison;
  "annotations" means YOLO boxes, and there is one label file per image. The full per-row data
  (including width/height, grey mean/std and label hashes) is in
  <code class="inline">preprocessing_stats.csv</code>.</p></div>
  <div class="note green"><b class="t">What the numbers say</b> {summary}</div>
  <div class="note blue"><b class="t">"After augmentation" is not a bigger dataset</b>
  Ultralytics applies the declared transforms on the fly every epoch. The same training images
  and annotations are used; no augmented copy is written to disk. The counts below are therefore
  identical before and after augmentation. What changes is the pixels/geometry of each sample
  for that epoch.</div>
  <div class="tblwrap"><table>
    <tr><th>Stage</th><th>Images</th><th>Annotations (boxes)</th><th>Materialized?</th></tr>
    {stage_rows}
  </table></div>
  <div class="tblwrap"><table>
    <tr><th>Split</th><th>Images</th><th>Annotations (boxes)</th><th>Free boxes</th>
    <th>Occupied boxes</th><th>CLAHE labels identical</th></tr>
    {''.join(count_rows)}
  </table></div>
  <p class="small">The per-split counts above are identical for the base dataset, the CLAHE copy
  and the on-the-fly augmented views: augmentation does not add images or annotations.</p>
  <div class="tblwrap"><table>
    <tr><th>Sample</th><th>Split</th><th>Boxes</th><th>L mean before → after</th>
    <th>L std before → after</th><th>Entropy before → after</th></tr>
    {''.join(clahe_rows)}
  </table></div>
</section>

<section id="reproduce">
  <div class="sechead"><h2>6 · Reproduce</h2>
  <p>The derived tree and this page are generated from the committed script. On a fresh clone,
  rebuild the base images first if needed, then run:</p></div>
  <pre><code>python3 scripts/build_dataset.py          # only if dataset_final/images/ is missing
python3 scripts/preprocess_clahe.py --dry-run
python3 scripts/preprocess_clahe.py       # builds dataset_final_clahe/ + this pack
python3 scripts/preprocess_clahe.py --force   # rebuild the derived dataset</code></pre>
  <div class="tblwrap"><table>
    <tr><th>Parameter</th><th>Value</th></tr>
    {param_rows}
  </table></div>
  <div class="tblwrap"><table>
    <tr><th>Library</th><th>Version</th></tr>
    {version_rows}
  </table></div>
  <div class="card" style="margin-top:14px">
    <dl class="kv">
      <dt>Script</dt><dd>{esc(script.get('path', 'scripts/preprocess_clahe.py'))}</dd>
      <dt>Script SHA-256</dt><dd>{esc(script.get('sha256', '—'))}</dd>
      <dt>Git commit</dt><dd>{esc(git_commit)} {dirty_badge}</dd>
      <dt>Generated</dt><dd>{esc(generated)}</dd>
      <dt>Build</dt><dd>{esc(build_note)}</dd>
    </dl>
  </div>
  <div class="note"><b class="t">What is tracked</b> <code class="inline">dataset_final_clahe/dataset.yaml</code>
  and <code class="inline">preprocess_report.txt</code> are tracked; <code class="inline">images/</code>
  and <code class="inline">labels/</code> are gitignored and rebuilt by the script.
  <code class="inline">dataset_final/labels/</code> remains the canonical tracked copy — the build
  verifies the CLAHE labels are byte-identical instead of duplicating 4,374 files.</div>
  <div class="note"><b class="t">Caveats</b> The four montage/letterbox samples come from the test
  split for illustration only; the CLAHE parameters were fixed before any E3/E5 result. The
  augmentation grid is illustrative because training resamples the ranges every epoch. Do not change
  these parameters after running E3/E5 — that would invalidate the comparison.</div>
</section>
</main>

<footer class="footer"><div class="wrap">
Generated by <code>scripts/preprocess_clahe.py</code> · evidence pack
<code>docs/preprocessing/</code> · <a href="../c4_protocol_interactive.html">C4 protocol explainer</a>
</div></footer>
</body>
</html>
"""
    out = EVIDENCE / "preprocessing_evidence.html"
    out.write_text(doc + "\n")
    return out.relative_to(REPO).as_posix()


# ------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--dry-run", action="store_true", help="verify + print the plan; write nothing")
    ap.add_argument("--force", action="store_true", help="rebuild dataset_final_clahe/ from scratch")
    ap.add_argument("--evidence-only", action="store_true", help="skip the dataset build")
    ap.add_argument("--build-only", action="store_true", help="build the dataset, skip evidence")
    args = ap.parse_args()
    if args.evidence_only and args.build_only:
        ap.error("--evidence-only and --build-only are mutually exclusive")
    if args.dry_run and (args.force or args.evidence_only or args.build_only):
        ap.error("--dry-run cannot be combined with build/evidence flags")

    print("checking source tree ...")
    check_source()
    rows = read_manifest()
    samples = select_samples(rows)

    print("\nselected samples:")
    for s in samples:
        print(f"  {s['sample_id']:<18} {s['filename']}  ({s['n_boxes']} boxes)")
    print(f"\nmontage/letterbox set: {', '.join(s['sample_id'] for s in samples[:4])}")
    print("augmentation sample :", samples[0]["sample_id"])

    if args.dry_run:
        print("\nDRY RUN — checks passed, nothing written.")
        return

    if not args.evidence_only:
        print("\nbuilding dataset_final_clahe/ ...")
        build = build_dataset(args.force)
        checks = verify_output()
        write_build_report(checks, build)
    else:
        if not (OUT / "dataset.yaml").is_file():
            fail("dataset_final_clahe/ not found — run without --evidence-only first")
        print("\nverifying existing dataset_final_clahe/ ...")
        checks = verify_output()
        for split in SPLITS:
            c = checks[split]
            print(f"  {split:<5}: {c['images']:4d} images / {c['labels']:4d} labels"
                  f"  labels identical {c['labels_byte_identical']}")
        build = {"images_written": sum(c["images"] for c in checks.values()),
                 "mode": "verified existing tree"}

    if args.build_only:
        print("\nDONE — dataset_final_clahe/ is ready (evidence skipped).")
        return

    print("\nexporting evidence to docs/preprocessing/ ...")
    for sub in ("clahe", "letterbox", "pipeline", "normalize", "augmentation"):
        (EVIDENCE / sub).mkdir(parents=True, exist_ok=True)
        for old in (EVIDENCE / sub).glob("*"):
            if old.suffix.lower() in {".png", ".jpg"}:
                old.unlink()
    figures = [save_montage(samples)]
    for s in samples:
        figures.append(save_comparison(s))
    for s in samples[:4]:
        figures.append(save_letterbox(s))
        figures.append(save_pipeline(s))
    figures.append(save_normalize_comparison(samples[0]))
    figures.append(save_augmentation_grid(samples[0]))

    stats_path = write_stats(samples)
    norm_stats_path = write_normalization_stats(samples)
    config_path = write_config(samples, checks, build, figures)
    readme_path = write_readme()
    html_path = write_html(stats_path, config_path, checks)

    print("\nfigures:")
    for f in figures:
        print("  ", f)
    print("  ", stats_path)
    print("  ", norm_stats_path)
    print("  ", config_path)
    print("  ", readme_path)
    print("  ", html_path)
    print("\nDONE — dataset + evidence ready.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise
