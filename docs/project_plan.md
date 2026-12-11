# Campus Parking Space Availability Detection — Overall Project Plan

**Course:** WQF7006 Computer Vision and Image Processing — Group Assignment (Semester 1, 2026/2027)
**Track:** 2 — Smart Campus Facilities & Student Convenience
**Task framing:** Route A — *slot-state detection* (object detection of parking slots with occupancy class)
**Deadline:** Week 14, 17 January 2027, 11:59 PM, submission via Spectrum
**Bonus target:** functional prototype (up to 5 marks)

---

## 1. Project summary

We detect parking space availability by treating each parking slot as a detection target with one of
two classes — `free_slot` (0) or `occupied_slot` (1) — in full parking-lot frames. We fine-tune two
YOLO variants (YOLOv8s, YOLO11s) on a combined dataset built from two public sources, run a
five-experiment ablation (E1–E5) over image processing and augmentation techniques, evaluate with
object-detection metrics plus an application-level vacant-count metric, and package the winner as a
Gradio web app with a recorded demo.

**Why this framing:** both chosen datasets are *slot-occupancy* datasets — their labels live on
parking-slot regions (polygons / bounding boxes + occupied/free), not on vehicles. Slot-state
detection uses those official labels directly, keeps every planned metric (mAP, IoU-based
precision/recall, confusion matrix, vacant-count MAE) valid, and requires no manual annotation.

### Data sources

| Source | Content | Labels (where they come from) | License |
|---|---|---|---|
| ACPDS (martin-marek/parking-space-occupancy) | 293 GoPro frames, 4000×3000, ~10 m aerial, multiple lots | `annotations.json`: per-frame slot polygons (`rois_list`) + occupancy (`occupancy_list`) + official train/valid/test splits | MIT |
| CNR-EXT (cnrpark.it) | ~4,278 CCTV frames, 1000×750, 9 cameras, 23 capture days (sunny/overcast/rainy) | 9 per-camera CSVs of slot boxes (inside the FULL_IMAGE tar) + per-slot occupancy from `CNRPark+EXT.csv` | ODbL v1.0 |

**Current local state (`dataset/training` + `dataset/testing`):** 3,199 + 1,372 full frames
(4,278 CNR + all 293 GoPro), **no label files**. The existing 70/30 random split is unusable
(see `pre_coding_changes.md`) — the split will be redone as part of Phase 1.

### Class map (locked, used everywhere — training, evaluation, app, report)

```
0 = free_slot
1 = occupied_slot
```

---

## 2. Phases

### Phase 0 — Label source acquisition  `Week 2 · Owner: Dataset member`

**Objective:** have every label/annotation file needed for the ETL on disk.

| File | Gives us | Where to get it |
|---|---|---|
| `rois_gopro.zip` → `annotations.json` | GoPro slot polygons + occupancy + official splits | `https://pub-e8bbdcbe8f6243b2a9933704a9b1d8bc.r2.dev/parking%2Frois_gopro.zip` (check the machine that extracted the 293 frames first — the zip may still be there) |
| `CNRPark+EXT.csv` (18.1 MB) | Per-patch occupancy labels (0/1) for all ~150k patches | `https://github.com/fabiocarrara/deep-parking/releases/download/archive/CNRPark+EXT.csv` |
| 9 per-camera slot CSVs | Slot bounding boxes per camera (2592×1944 coords) | Inside `CNR-EXT_FULL_IMAGE_1000x750.tar` — likely already on the teammate's machine; otherwise re-download (1.1 GB) |

**Done when:** all three sources are present and openable (parse one record from each).

### Phase 1 — Data preparation (label ETL + re-split)  `Week 2 · Owner: Dataset member + Project lead`

**Objective:** a labeled, correctly split YOLO dataset.

1. **ACPDS labels:** parse `annotations.json` → per frame, convert each 4-corner slot polygon to an
   axis-aligned bbox (min/max of corners, clipped to image bounds) → YOLO format
   `<class> x_center y_center w h` (normalized). Join to local frames by filename.
2. **CNR labels:** per camera, load the slot CSV and rescale boxes by `1000/2592` (x), `750/1944` (y).
   For each frame, parse weather/date/camera/time **from the existing filename**, normalize the time
   format, look up each slot's occupancy in `CNRPark+EXT.csv`, and write the YOLO txt.
3. **Visual QA (mandatory before training):** overlay boxes (green = free, red = occupied) on ≥ 10
   frames per source; save these figures — they also go in the report (dataset + preprocessing
   sections).
4. **Day-aware re-split** (replaces the current random split):

| Split | Capture days (weather) | Frames (3-way, round-2 decision 2 Dec 2026) |
|---|---|---|
| Test | 2015-11-22 (sunny), 2015-11-25 (overcast), 2015-12-03 (overcast), 2016-01-14 (rainy), 2016-01-16 (sunny), 2016-01-18 (sunny), 2016-02-12 (rainy) | 1,268 |
| Val | 2015-12-18 (overcast), 2015-12-22 (rainy), 2016-01-13 (sunny) — one day per weather, reused from the original val | 516 |
| Train | Remaining 13 days (6 sunny, 4 overcast, 3 rainy) | 2,297 |
| ACPDS | Official train/valid/test from `annotations.json` (test = unseen parking lots) | 293 (231/35/27) |

   Every weather appears in every split; the test set is *unseen days* — exactly the claim a
   parking availability system must support. **Round-2 decision (2 Dec 2026): val restored** —
   3 days, one per weather. Model selection and early stopping run on val; **test is evaluated
   once, at the end.**
5. **Assemble the tree** (freeze these paths — stop renaming folders):

```
dataset_final/
  images/{train,val,test}     # jpg files
  labels/{train,val,test}     # txt files
  dataset.yaml                  # nc: 2, names: [free_slot, occupied_slot]
  source_manifest.csv           # frame -> source, date, camera, weather

dataset_final_clahe/            # derived by scripts/preprocess_clahe.py (Phase 3)
  images/{train,val,test}     # CLAHE-enhanced copies
  labels/{train,val,test}     # byte-identical to dataset_final/labels
  dataset.yaml                  # same splits/classes as dataset_final
```

6. **Distribution stats** (report §4 requires them): frames per split, boxes per class per source,
   weather table, per-camera counts. The `source_manifest.csv` drives the per-source analysis later.

**Done when:** `model.val()` runs on val without errors, and 10 randomly sampled labeled frames
look correct to two separate members.

### Phase 2 — Baseline experiments (E1, E2)  `Week 3 · Owner: Model member`

**Objective:** fair architecture comparison with all confounds removed.

- E1: fine-tune `yolov8s.pt` (COCO-pretrained) — baseline.
- E2: fine-tune `yolo11s.pt` — identical data, preprocessing and settings.
- **Fixed protocol, identical across E1–E5:** fine-tuning (transfer learning, *not* pretrained-as-is),
  `imgsz=1280`, fixed epochs (target 50; if GPU-bound, `imgsz=960` documented as a fallback — never
  vary it between experiments), fixed seed, batch sized to the GPU, one `dataset.yaml`.
- **Augmentation OFF for baselines:** explicitly set `hsv_h, hsv_s, hsv_v, degrees, translate, scale,
  shear, perspective, flipud, fliplr, mosaic, mixup, copy_paste = 0`. Ultralytics defaults already
  apply HSV/mosaic/flip augmentation — if left on, E4 later measures nothing.
- Keep each run's `args.yaml`, `results.csv`, `train_batch*.jpg` (auto-saved) — report evidence.
- **Model selection:** winner by **val** mAP@0.5 (tiebreak: mAP@0.5:0.95, then FPS). Record the
  decision rationale; test is evaluated once, at the end.

**Done when:** E1 and E2 results tables exist with val metrics for both.

### Phase 3 — Ablation experiments (E3–E5)  `Week 4 · Owner: Model + Dataset members`

| Exp | Model | Images | Train-time augmentation | Question |
|---|---|---|---|---|
| E1 | YOLOv8s | original | all OFF | baseline |
| E2 | YOLO11s | original | all OFF | which architecture is better? |
| E3 | winner | CLAHE-enhanced | all OFF | does CLAHE help? |
| E4 | winner | original | HSV + geometric | does augmentation improve generalisation? |
| E5 | winner | CLAHE-enhanced | HSV + geometric | does the combination beat each alone? |

- **CLAHE (E3/E5):** OpenCV, `clipLimit=2.0`, `tileGridSize=(8,8)` on the LAB L-channel, applied
  **offline to train + val + test identically** (enhancement, not augmentation). Build the derived
  tree with `python3 scripts/preprocess_clahe.py`; the same script writes the before/after evidence
  pack to `docs/preprocessing/` (pairs, montage, letterbox, augmentation grid, stats CSV, config).
- **E4/E5 augmentation:** `hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=10, translate=0.1, scale=0.5,
  fliplr=0.5`; keep `mosaic=0` so only the declared techniques are tested.
- One variable per experiment; everything else identical to the winning baseline.

**Done when:** five complete results tables (val metrics) + the `docs/preprocessing/` evidence pack.

### Phase 4 — Final evaluation & error analysis  `Week 5 · Owner: Evaluation member`

Evaluate the best configuration on the untouched test set:

- mAP@0.5, mAP@0.5:0.95, per-class precision/recall → F1 at IoU 0.5.
- Confusion matrix: IoU-match detections to ground truth at conf 0.25 → free/occupied table.
- **Vacant-count MAE per frame:** count `free_slot` detections vs GT free slots — per split, per
  weather day, per source.
- FPS / latency: same GPU, batch=1, ~200 frames, report mean.
- **Per-source test analysis:** winner on ACPDS test (unseen *lots*) vs CNR test (unseen *days*) —
  the cross-domain generalisation discussion.
- **Error analysis:** visualize the 10 worst frames (rain / shadows / occlusion); connect to
  limitations and future work.
- Expect modest mAP@0.5:0.95 on small dense slots — state and discuss it, do not hide it.

**Done when:** results chapter tables/figures are final; every metric in the matrix has a number.

### Phase 5 — Prototype & demo video (bonus, +5)  `Week 5 · Owner: Integration member`

- **Gradio app:** upload or pick an image → run the winning model → overlay boxes (green = free,
  red = occupied) → show total / free / occupied / occupancy % / inference time.
- **Demo video:** timelapse assembled from a test day's frames (e.g., 2015-11-25, sorted by
  timestamp) with live per-frame predictions and counts — the video itself runs on unseen data.
- Bonus rubric coverage: functional app + real model integration + result visualisation +
  usability demonstration. A static interface or simulated output earns nothing.
- Timebox: ~2 days maximum. The bonus is 5 marks; the report is 75.

**Done when:** app runs end-to-end with the real model and the demo video is recorded.

### Phase 6 — Report & submission  `Weeks 5–6 · Owner: Integration member + all`

Report sections → sources of content:

| Report section | Fed by |
|---|---|
| 3 Literature review | idea.xlsx (P1–P6) + the dataset papers (Marek 2021; Amato et al. 2016/2017) |
| 4 Dataset description | Phase 1 stats, ETL description, distribution tables |
| 5 Image processing | resize/letterbox/normalization + CLAHE + HSV/geometric augmentation, before/after figures |
| 6–8 Methodology, development, results | E1–E5 configs, results tables, evaluation protocol |
| 9 Discussion & limitations | per-source analysis, error analysis, mAP@0.5:0.95 discussion |
| 10 Social impact & responsible AI | privacy (CNR-EXT downsampled frames for privacy — cite), weather bias, no surveillance misuse, accessibility/time-saving impact |
| 11 Google certificate skills | each member's own reflection |

Non-coding deliverables that must not be forgotten: individual contribution records (all 5, mapped to
phases above), group AI usage log, each member's Google AI Professional Certificate + 300–500-word
individual reflection (complete progressively, not in Week 6).

---

## 3. Timeline & responsibilities

| Week | Focus | Primary owner (brief's role table) |
|---|---|---|
| 2 (now) | Phase 0–1: label files, ETL, re-split, distribution stats; add dataset papers to lit review | Dataset member + Project lead |
| 3 | Phase 2: E1 + E2, pick winner; build evaluation scripts (confusion, MAE, FPS) | Model member + Evaluation member |
| 4 | Phase 3: CLAHE copy, E3–E5, comparison tables | Model + Dataset members |
| 5 | Phase 4: final test evaluation, per-source + error analysis; Phase 5: app + video; report drafting | Evaluation + Integration members, all |
| 6 | Phase 6: report assembly, contribution records, AI log, certificates, submission | Integration member + all |

## 4. Requirements compliance (assignment brief §4)

| Requirement | Plan coverage |
|---|---|
| Problem identification | Track 2 suggested idea; campus relevance argued |
| Literature review (≥5, 2021–26) | 6 papers in idea.xlsx + 3 dataset/benchmark papers |
| Dataset preparation | Two public datasets combined; ETL + distribution stats |
| ≥2 image processing techniques | resize/letterbox/normalize + CLAHE + HSV + geometric augmentation (exceeds minimum) |
| Model development | YOLOv8s & YOLO11s, fine-tuned (transfer learning) |
| Compare ≥2 models/configs | E1–E5 ablation with pre-registered questions |
| Quantitative evaluation | P / R / F1 / mAP@0.5 / mAP@0.5:0.95 / MAE / FPS / confusion matrix |
| Critical analysis + responsible AI | Per-source analysis, error analysis, privacy section |

## 5. Risks & mitigations

| Risk | Mitigation |
|---|---|
| ETL join bugs (time format, coordinate rescale) | Visual QA on ≥10 frames per source before training |
| Local CNR count (4,278) vs official (4,081) | Drop any frame the metadata cannot account for; record drops |
| GPU limits (imgsz 1280 ≈ 2–5 h/run on free Colab T4) | Fallback imgsz=960, documented; 5-epoch smoke test first to calibrate |
| Small dense slots → low mAP@0.5:0.95 | Expected; discuss honestly in the report |
| Schedule slip on prototype | Hard 2-day timebox; bonus is only 5 marks |
| Folder/structure churn breaking pipelines | Frozen directory layout (§ Phase 1.5); changes only by agreement |
