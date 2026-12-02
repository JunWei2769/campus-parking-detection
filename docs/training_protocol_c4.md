# C4 — Training Protocol: every knob to lock before E1

**Purpose:** the brief requires a *documented protocol* (and explicitly rejects "download and
run a pretrained model"). Every experiment E1–E5 is **this table plus exactly one declared
change** — so the values below must be locked once, before the first run, and never re-tuned
mid-comparison. If a number ever changes, both runs of the affected comparison are re-run.

**How to use this file:** it is the team's decision form. The `Proposed` column is the
recommendation for our setup — RTX 4050 Laptop (6 GB), dataset 3,079 train / 1,295 test frames,
median slot box 65×65 px, ~36 boxes per frame. Fill the `Decision` column in one team sitting;
the filled column then becomes the protocol section of the report, verbatim.

**Round-2 vote resolved (2 Dec 2026):** three sets. The §1 **val key** row is decided:
`val: images/val` — best.pt and early stopping have a real signal again, and test is evaluated
once, at the end.

**Legend:** 🔴 genuinely needs a team decision · 🟡 default kept but recorded for
reproducibility (deviating needs a reason)

---

## §1 · Model & data

| Knob | What it is | How training uses it | Why it must be explicit | Proposed | Decision |
|---|---|---|---|---|---|
| 🔴 Base weights | The COCO-pretrained checkpoint we start from | The backbone loads 80-class COCO features; the detection head is re-built for our 2 classes and learns from our labels | C4's mandate is fine-tuning / transfer learning — the report must say so, and E1/E2 are *defined* by which checkpoint they start from | E1 → `yolov8s.pt` · E2 → `yolo11s.pt` | ☐ |
| 🟡 `pretrained` | Flag confirming the checkpoint loads | Same as above | Silence it and the run trains from scratch — a different experiment wearing the same name | `True` | ☐ |
| 🟡 Data config | The yaml YOLO reads for paths + classes | Locates `images/{train,test}`, the label files, `nc: 2`, `names: [free_slot, occupied_slot]` | Points training at the frozen `dataset_final/` tree — any other yaml is a different dataset | `dataset_final/dataset.yaml` | ☐ |
| 🔴 val key | What Ultralytics validates against **every epoch** — it also uses this signal to save `best.pt` and (if enabled) to early-stop | With `val = test`, `best.pt` is silently chosen **on the test set** → inflated results; the val split exists precisely so that never happens | Decided by the round-2 vote: model selection on val, test once at the end | **✅ `val: images/val`** (3-way rebuild verified 2 Dec: 551 frames / 20,271 boxes) | ✅ decided |

## §2 · Input size & hardware

| Knob | What it is | How training uses it | Why it must be explicit | Proposed | Decision |
|---|---|---|---|---|---|
| 🔴 `imgsz` | The square edge length every image is resized (letterboxed) to during training and inference | The network sees 960×960 inputs; our 65×65 px median slot stays ≈62 px instead of the ≈42 px it would become at the 640 default. Detection heads predict at fixed strides of this canvas, so small objects need a large canvas | 640 is the silent default — too small for our slots; and E1/E2 must share the same size or the comparison is unfair | **960** | ☐ |
| 🔴 `batch` | Images processed per optimizer step | Bigger batch = smoother gradients but more VRAM; 960 px inputs on 6 GB cap us at ~8 with AMP on | `batch=-1` (autobatch) *sounds* smart but sizes itself to free memory — different runs, different batch, not reproducible | **8** | ☐ |
| 🟡 AMP | Mixed-precision training (fp16 where safe) | ~Halves VRAM at negligible accuracy cost — this is what makes imgsz 960 feasible on 6 GB | Tiny numeric differences vs fp32 are accepted and documented; turning it off would force imgsz/batch down | `True` | ☐ |
| 🟡 `device` | Which GPU | — | — | `0` (the RTX 4050) | ☐ |

## §3 · Schedule

| Knob | What it is | How training uses it | Why it must be explicit | Proposed | Decision |
|---|---|---|---|---|---|
| 🔴 `epochs` | Full passes over the training split | 60 epochs × ~375 iterations ≈ 22k optimizer steps — comfortably past where s-sized models converge on ~2.5k images | The default is 100 *with* early stopping — the number silently varies run to run. Early stopping on val is now available, but fixed epochs remain the simplest guarantee that E1 vs E2 see an identical schedule | **60, fixed** *(if the loss curves show clear underfit, re-lock and re-run both)* | ☐ |
| 🟡 `patience` | Epochs without **val** improvement before auto-stop | With val restored this signal is real again — patience may be lowered (e.g. 25) to save time, but E1 and E2 must then use the same value | Either choice is fine; it must simply be identical across the comparison | **≥ epochs (off) — or 25 if the team prefers early stop** | ☐ |

## §4 · Optimizer (defaults kept, locked by writing them down)

| Knob | What it is | How training uses it | Why it must be explicit | Proposed | Decision |
|---|---|---|---|---|---|
| 🟡 `optimizer` | The gradient-descent variant | Updates weights from each batch's loss | Ultralytics' `auto` mode *picks* an optimizer (and LR) by heuristics — a batch-size change could flip it mid-project and quietly confound comparisons | `SGD` | ☐ |
| 🟡 `lr0` / `lrf` | Initial learning rate / final-epoch factor | LR starts at 0.01 and decays to `lr0×lrf` (0.0001) across the run | Defaults are sane; recording them prevents "we tuned it later" drift | `0.01` / `0.01` | ☐ |
| 🟡 `momentum` | SGD's velocity term | Smooths gradient steps | Same as above | `0.937` | ☐ |
| 🟡 `weight_decay` | L2 regularisation | Penalises large weights — mild overfitting protection | Same as above | `0.0005` | ☐ |
| 🟡 warmup | 3 epochs where LR/momentum ramp from tiny values to `lr0` | Prevents destructive early steps on a freshly rebuilt head | Same as above | `3.0` epochs | ☐ |
| 🟡 `cos_lr` | Cosine vs linear decay curve | Shape of the LR schedule | Same as above | `False` (linear) | ☐ |
| 🟡 Loss gains `box/cls/dfl` | The three loss terms' weights (box location, class, distribution focal) | How much each error type pulls the gradients | Our classes are near-balanced (53/47) → defaults need no adjustment | `7.5 / 0.5 / 1.5` | ☐ |

## §5 · Augmentation — C5, the one that sinks projects if left alone

**The trap:** Ultralytics trains with augmentation **on by default** — silently. If E1/E2/E3
run with defaults, then E4 ("add augmentation") measures *nothing*, because the "baseline"
already had it; the entire comparison matrix loses credibility. Every one of the twelve
switches below is forced to **0** for E1/E2/E3.

| Knob | What it does to each training image | Why 0 for baselines | Decision |
|---|---|---|---|
| `hsv_h / hsv_s / hsv_v` | Random hue / saturation / brightness shifts (defaults 0.015 / 0.7 / 0.4) | Weather realism is our dataset's strength — don't distort it before E4 deliberately tests robustness | ☐ 0 |
| `degrees` | Random rotation (default 0.0) | Aerial slots never rotate in our data | ☐ 0 |
| `translate` | Random shift up to 10% (default 0.1) | Slot geometry is fixed in each camera view | ☐ 0 |
| `scale` | Random zoom 0.5×–1.5× (default 0.5) | Changes slot pixel size — our smallest slots can't afford it | ☐ 0 |
| `shear` / `perspective` | Skew / 3D-tilt warps (defaults 0) | Already 0; locked so it stays 0 | ☐ 0 |
| `flipud` / `fliplr` | Vertical / horizontal mirror (defaults 0 / 0.5) | A mirrored parking lot is a different lot; vertical flips are nonsense here | ☐ 0 |
| `mosaic` | Stitches 4 images into one training sample (default 1.0!) | Composites break the "one camera view, fixed slot geometry" assumption — and E4 keeps it 0 too (declared) | ☐ 0 |
| `mixup` / `copy_paste` | Blends two images / pastes objects (defaults 0) | Already 0; locked | ☐ 0 |

**E4's declared values** (the *only* sanctioned change, per `project_plan.md`):
`hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=10, translate=0.1, scale=0.5, fliplr=0.5` —
`mosaic` stays 0.

## §6 · Reproducibility & run artifacts

| Knob | What it is | How training uses it | Why it must be explicit | Proposed | Decision |
|---|---|---|---|---|---|
| 🔴 `seed` | The RNG seed for init + data shuffling | Same seed + same inputs → same shuffled order; the report's reproducibility claim | Avoids "which run was the good one?" — and the brief demands a stated protocol | **0** | ☐ |
| 🟡 `project` / `name` | Where the run folder goes | Ultralytics writes `weights/`, `args.yaml`, `results.csv`, curve plots, `train_batch*.jpg` here | Naming convention keeps E1–E5 results tables findable; `runs/` is gitignored, tables get copied into the report | `runs/e1_yolov8s`, `runs/e2_yolo11s`, `runs/e3_clahe`, … | ☐ |
| 🟡 `save_period` | Checkpoint interval | -1 → saves `best.pt` + `last.pt` only | Enough; periodic snapshots waste disk | `-1` | ☐ |
| 🟡 `cache` | Pre-loads images in RAM | Speeds epochs, no effect on results | Perf only; laptop RAM is shared | `False` | ☐ |
| 🟡 `workers` | Dataloader processes | Throughput only — no effect on results | Perf only | `8` | ☐ |
| 🟡 `rect` | Rectangular (aspect-preserving) batches | Our frames are 4:3 (1000×750); rect could help but changes batching vs GoPro's 4:3 4000×3000 — same ratio, actually fine, but keep the simple square canvas for comparability | Default off; deviation needs a reason | `False` | ☐ |
| 🟡 `plots` | Auto-figures (labels, curves, batches, confusion) | The report's evidence base — free figures | On | `True` | ☐ |

## §7 · Decision rules that ride on top of the knobs

1. **Winner criterion (E1 vs E2):** higher **test** mAP@0.5 (2-set decision — this is the
   documented caveat) → tiebreak mAP@0.5:0.95 → then FPS. Under a 3-set decision, selection
   happens on **val** and the test pass happens once, at the very end.
2. **One-variable rule:** E3/E4/E5 each change exactly one thing vs the winning baseline
   (E3 → CLAHE images; E4 → the declared augmentation block; E5 → both).
3. **Re-lock rule:** any protocol number changed mid-project re-runs every affected comparison.
4. **C5 proof:** after the first run, open `runs/e1_yolov8s/args.yaml` and confirm all twelve
   augmentation values are 0 — that file is the checklist's C5 evidence.

---

## Appendix · What the first run will produce (and what we check)

`runs/e1_yolov8s/` will contain: `weights/{best,last}.pt` · `args.yaml` (the protocol proof) ·
`results.csv` (per-epoch metrics) · loss/PR/confusion figures · `train_batch*.jpg` mosaics.
Immediate post-run checks: (1) `args.yaml` shows the twelve zeros → tick C5; (2) loss curves
sane and converged → epochs confirmed; (3) prediction overlays on a handful of test frames →
the first honest look at the model. Then E2 repeats with `yolo11s.pt` and identical everything.
