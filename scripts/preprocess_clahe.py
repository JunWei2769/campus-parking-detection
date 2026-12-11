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
            "augmentation": {**AUG, "mosaic": 0.0, "mixup": 0.0},
            "jpeg_quality": JPEG_QUALITY,
        },
        "versions": versions(),
        "expected_counts": EXPECTED,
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
| `letterbox/<sample>_letterbox.jpg` | original frame with boxes -> 960x960 letterboxed frame with remapped boxes |
| `augmentation/e4_e5_grid.jpg` | fixed-seed E4 (original) and E5 (CLAHE) augmentation examples |
| `preprocessing_stats.csv` | per-image width/height, LAB L mean/std, gray mean/std, entropy, CLAHE deltas, letterbox scale/padding |
| `preprocessing_config.json` | exact parameters, library versions, git commit, generator SHA-256, sample seed and list |

## Locked parameters

- **CLAHE:** OpenCV, `clipLimit={CLAHE_CLIP}`, `tileGridSize={CLAHE_TILE[0]}x{CLAHE_TILE[1]}`,
  LAB L-channel, applied offline to train, val and test.
- **Letterbox:** Ultralytics `LetterBox(new_shape={IMGSZ}, padding_value={PAD_VALUE},
  interpolation=INTER_LINEAR, stride=32, scaleup=True, center=True)`.
- **Augmentation (E4/E5):** `hsv_h={AUG['hsv_h']}`, `hsv_s={AUG['hsv_s']}`,
  `hsv_v={AUG['hsv_v']}`, `degrees={AUG['degrees']:g}`, `translate={AUG['translate']:g}`,
  `scale={AUG['scale']:g}`, `fliplr={AUG['fliplr']:g}`; `mosaic=0`, `mixup=0`.
- **Normalization:** Ultralytics BGR -> RGB and `/255` at load; not a visual operation.

`preprocessing_config.json` also records the generator's SHA-256 (`script.sha256`)
and whether the working tree was dirty (`git_dirty`) when the pack was written.
The script SHA-256 is the exact reproduction key; `git_commit` is informational.

## What is checked

- The source tree has the frozen counts (2,528 / 551 / 1,295).
- `dataset_final_clahe/labels/` is byte-identical to `dataset_final/labels/`.
- CLAHE preserves image dimensions; only pixels change.
- `dataset_final/` is never modified.

## Caveats

- The four montage/letterbox samples come from the **test split** for illustration
  only; the CLAHE parameters were fixed before seeing any E3/E5 result. Do not tune
  them on test.
- The augmentation grid is illustrative: training resamples those ranges randomly
  every epoch, so it is not a single deterministic before/after pair.
- Do not change these parameters after running E3/E5; that would invalidate the
  comparison. Regenerate this pack from the committed script if anything changes.
"""
    out = EVIDENCE / "README.md"
    out.write_text(text)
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
        build = None
        checks = {}

    if args.build_only:
        print("\nDONE — dataset_final_clahe/ is ready (evidence skipped).")
        return

    print("\nexporting evidence to docs/preprocessing/ ...")
    for sub in ("clahe", "letterbox", "augmentation"):
        (EVIDENCE / sub).mkdir(parents=True, exist_ok=True)
        for old in (EVIDENCE / sub).glob("*"):
            if old.suffix.lower() in {".png", ".jpg"}:
                old.unlink()
    figures = [save_montage(samples)]
    for s in samples:
        figures.append(save_comparison(s))
    for s in samples[:4]:
        figures.append(save_letterbox(s))
    figures.append(save_augmentation_grid(samples[0]))

    stats_path = write_stats(samples)
    config_path = write_config(samples, checks, build, figures)
    readme_path = write_readme()

    print("\nfigures:")
    for f in figures:
        print("  ", f)
    print("  ", stats_path)
    print("  ", config_path)
    print("  ", readme_path)
    print("\nDONE — dataset + evidence ready.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise
