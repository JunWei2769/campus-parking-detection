# Required Changes Before Coding Starts

**Companion to:** `project_plan.md` — read that first for the full phase plan.
**Purpose:** the review of our original brief plan found issues that would break training or sink
marks if we start coding on the current state. Fix these first; everything else in the plan depends
on them.

**Status legend:** 🔴 blocker (nothing can run until fixed) · 🟠 must-fix (wrong results or lost marks
if skipped) · 🟡 decision (lock it now so we don't relitigate mid-project) · ✅ resolved (verified done)

---

## Summary of what the review found

1. `dataset/training` (3,199 files) and `dataset/testing` (1,372 files) contain **only unlabeled
   full frames** — 4,278 CNR-EXT frames (1000×750) and all 293 GoPro frames (4000×3000). No
   annotation, label, or metadata file exists anywhere in the workspace.
2. The random 70/30 shuffle put **all 23 capture days and all 9 cameras in both splits** — test
   results would be inflated by near-duplicate leakage.
3. The plan's metrics (mAP@0.5, IoU) assume object detection, but neither dataset ships vehicle
   bounding boxes — both are slot-occupancy datasets. Resolved by **Route A: slot-state detection**
   (classes `free_slot` / `occupied_slot`), agreed 1 Dec 2026.

---

## Changes

### C1 ✅ — Fetch the missing label files (resolved 1 Dec 2026)

- **Problem:** we cannot train or evaluate anything on the current folders; they are raw frames.
- **Action (Phase 0):**
  - ACPDS: get `rois_gopro.zip` → keep `annotations.json` (slot polygons + occupancy + official
    train/valid/test splits). Check the machine that extracted the 293 frames first.
  - CNR: download `CNRPark+EXT.csv` (per-slot occupancy, ~150k rows) and extract the 9 per-camera
    slot-box CSVs from the `CNR-EXT_FULL_IMAGE_1000x750.tar` (already on a teammate's machine?).
- **Owner:** Dataset member. **Done when:** one record from each source parses cleanly.
- **Resolved — verified 1 Dec 2026** (files now in `dataset/metadata/`, see C10): `annotations.json`
  → `dataset/metadata/acpds/` · `CNRPark+EXT.csv` + `camera1–9.csv` → `dataset/metadata/cnr_ext/`.
  - `annotations.json`: train 231 / valid 35 / test 27 = 293 frames, per-frame 4-corner polygons +
    occupancy lists; all 293 filenames match the local GoPro frames, splits disjoint, no orphans.
  - `CNRPark+EXT.csv`: 157,549 rows (144,965 CNR-EXT, cameras 01–09); exactly 4,081 distinct
    (camera, datetime) snapshots — the official count (see C8).
  - `camera1–9.csv`: 320 slot boxes, all inside 2592×1944; slot-id coverage vs the occupancy CSV
    is 100% both ways per camera.
  - End-to-end join proven on a real frame: `0000003_OVERCAST_2015-11-20_camera9_2015-11-20_0747.jpg`
    → 28 labeled slots (23 free / 5 occupied) → boxes rescaled to 1000×750.
  - Note: ACPDS + CNR frames mixed across `training/`/`testing/` does **not** affect these files —
    the join is by filename/metadata, not folder. C2's day-aware re-split supersedes the folders.

### C2 ✅ — Discard the current 70/30 split; re-split by capture day (resolved 1 Dec 2026)

- **Problem:** all 23 days and 9 cameras appear in both splits. Frames within the same day/camera
  are minutes apart (same cars, same shadows) → leakage → inflated, meaningless test results. Our
  own reviewed paper P1 shows scores drop under strict data separation; that is the honest setting.
- **Action (Phase 1.4):** split by day, not by frame: **Test = 2015-11-25, 2016-01-18, 2016-02-12
  (552 frames)** · **Val = 2015-12-18, 2015-12-22, 2016-01-13, 2016-01-15 (695)** ·
  **Train = remaining 16 days (2,834)**. Keep ACPDS's official train/valid/test for the GoPro
  portion (231/35/27 → totals 3,065 / 730 / 579 frames, 108,566 / 26,617 / 21,018 boxes).
  Filenames already carry date/camera/weather, so no re-download is needed.
- **Counts corrected 1 Dec 2026:** the original figures (2,990/720/568) assumed all 4,278 CNR
  frames; after the 197 C8 drops the joinable counts are 2,834/695/552. Verified post-drop weather
  mix — train S/O/R 1,251/889/694 · val 350/174/171 · test 179/181/192; every day is a single
  weather and the 16/4/3-day assignment is unchanged. Test is slightly rain-heavy (2016-02-12 is a
  rainy day) — that is the honest setting; report the mix in the §4 distribution stats.
- **Also:** there is currently **no validation set** — add one. It is required for fine-tuning and
  for the E1/E2 "take the better model" decision. Test is evaluated once, at the end.
- **Implemented 1 Dec 2026:** `scripts/build_dataset.py` → `dataset_final/` — 3,065/730/579
  frames, 108,566/26,617/21,018 boxes, all assertions green (counts, day disjointness, weather
  presence); drop log at `dataset_final/etl_drops.csv`; QA overlays at `dataset_final/qa_overlays/`
  awaiting second-member sign-off.
- **Revised 2 Dec 2026 (team decision — supersedes the val-set bullets above):** two sets only,
  day-aware ~70/30. **Test = 7 whole days** — 2015-11-22, 2015-11-25, 2015-12-03, 2016-01-14,
  2016-01-16, 2016-01-18, 2016-02-12 (1,268 CNR frames, S/O/R 542/360/366) · **Train = the
  remaining 16 days (2,813)**; ACPDS official train+valid fold into train (266) vs test (27) →
  totals **3,079 / 1,295** (109,709 / 46,492 boxes). No validation set: `dataset.yaml` points
  val at train; protocol = fixed epochs (no early stopping) + `last.pt`; the single final test
  evaluation settles both the E1/E2 architecture choice and the reported numbers — stated as a
  limitation in the report. Raw layout reorganized by the team: frames now in `dataset/acpds/`
  and a flattened, renamed `dataset/cnrr_ext/` (ids reused from the old pool — filenames inside
  `dataset_final/` unchanged; map in `rename_map.csv`); `dataset/training/` + `dataset/testing/`
  deleted after the rebuild verified.
- **Round-2 decision (2 Dec 2026, supersedes the no-val part above):** validation restored —
  3-way day-aware split. **Val = 3 days, one per weather, reused from the original 1 Dec val
  assignment** — 2015-12-18 (overcast), 2015-12-22 (rainy), 2016-01-13 (sunny) = 516 CNR
  frames + ACPDS official valid (35) → **551 frames / 20,271 boxes**. Train = remaining 13
  days (2,297 CNR + 231 GoPro = 2,528 / 89,438); Test unchanged (1,295 / 46,492). Model
  selection on val — best.pt and early stopping have a real signal again; test is evaluated
  once, at the end. The val-key row of `docs/training_protocol_c4.md` is resolved.

### C3 ✅ — Reframe the task: slot-state detection, not generic vehicle detection (resolved 1 Dec 2026)

- **Problem:** neither dataset provides vehicle bounding boxes; as distributed they are
  slot-occupancy datasets. A "detect cars" plan has no training data.
- **Action:** two classes, `0 = free_slot`, `1 = occupied_slot`, boxes built from the official slot
  coordinates + occupancy. Every planned metric stays valid: mAP@0.5 / mAP@0.5:0.95, IoU-based P/R,
  confusion matrix after matching, vacant count = number of `free_slot` detections.
- **Note for the report:** our reviewed P3 (ROI-based smart parking) supports this framing.
- **Implemented 1 Dec 2026:** labels written with 0/1; `dataset_final/dataset.yaml` generated with
  `nc: 2, names: [free_slot, occupied_slot]`.

### C4 🟠 — Commit to fine-tuning, and say so

- **Problem:** the brief explicitly states that downloading and running a pretrained model without
  further technical investigation does **not** meet Master's requirements.
- **Action:** every experiment is transfer learning from COCO-pretrained `yolov8s.pt` / `yolo11s.pt`
  on our combined dataset, with a documented protocol (epochs, imgsz, seed, batch). Use the words
  "fine-tuning / transfer learning" in the report, never "we used pretrained YOLO".
- **Decision form (2 Dec 2026):** `docs/training_protocol_c4.md` — every training knob with
  what it is / how training uses it / why it must be explicit, split into genuinely-decide 🔴 vs
  recorded-default 🟡 rows. Fill the Decision column in one team sitting; it becomes the report's
  protocol section verbatim. **Environment-independent by design (3 Dec):** protocol knobs are
  identical on every machine (high-spec local or Google Colab); only runtime knobs adapt, each
  head-to-head pair runs on one environment, and a Colab recipe is included. The val-key row is
  already resolved (round 2).

### C5 🟠 — Turn OFF Ultralytics default augmentation for all baselines

- **Problem:** Ultralytics silently trains with HSV shifts, mosaic, scale/translate and flips by
  default. If E1/E2 "baselines" run with defaults, E4's "add augmentation" measures nothing and
  E3 vs E4 is confounded — the whole comparison matrix loses credibility.
- **Action:** for E1/E2/E3 explicitly set `hsv_h, hsv_s, hsv_v, degrees, translate, scale, shear,
  perspective, flipud, fliplr, mosaic, mixup, copy_paste = 0`. E4/E5 then enable only the declared
  techniques (`hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=10, translate=0.1, scale=0.5,
  fliplr=0.5`, `mosaic=0`).

### C6 🟠 — Fix the CLAHE policy before coding it

- **Decision:** CLAHE is *enhancement*, not augmentation — apply it **offline to train + val + test
  identically** in E3/E5 (OpenCV, `clipLimit=2.0`, `tileGridSize=(8,8)`, LAB L-channel). Applying it
  to training only would make train/test distributions differ and invalidate E3's question.
- **Also:** save before/after sample pairs from day one — they are report figures for the
  image-processing criterion.

### C7 🟠 — Add the dataset papers to the literature review; acknowledge sources

- **Problem:** we use two public datasets but our reviewed list (P1–P6) does not cite them; the brief
  requires acknowledging all datasets and external resources.
- **Action:** add Marek (2021, arXiv 2107.12207 — our GoPro dataset's paper, with a 98%-accuracy
  baseline), Amato et al. (2016 ISCC; 2017 ESWA — the CNRPark+EXT benchmark, mAlexNet baseline).
  They also give published baselines to position our results against. Note licenses: ACPDS = MIT,
  CNRPark+EXT = ODbL v1.0.

### C8 ✅ — Reconcile the frame count during the ETL (resolved 1 Dec 2026)

- **Problem:** local CNR frames = 4,278, the official table says 4,081. Unaccounted frames would
  either fail the label join or (worse) slip through with wrong labels.
- **Action:** during the join, drop any frame the metadata cannot account for; log the drops and
  report the final counts.
- **Confirmed 1 Dec 2026:** the occupancy CSV holds exactly 4,081 snapshots; 197 local frames have
  no occupancy row (144 in `training/`, 53 in `testing/`; 83 rainy / 63 overcast / 51 sunny; 144 of
  them taken at hour 17). Drop + log them in the ETL before the day-aware split so the 16/4/3 day
  counts stay honest.
- **Logged 1 Dec 2026:** `dataset_final/etl_drops.csv` (197 rows, one per dropped frame with
  reason); final counts in `dataset_final/etl_report.txt`.

### C9 ✅ — Normalize metadata in the join (resolved 1 Dec 2026)

- Patch times are written `09.47`, frame times `0747` — normalize before matching.
- Slot CSV coordinates are in 2592×1944; rescale by 1000/2592 (x) and 750/1944 (y).
- ACPDS ROIs are 4-corner polygons → take min/max for an axis-aligned bbox, clip to image bounds.
- Slots with no patch label for a frame are dropped from that frame's labels (the CNR pipeline
  filtered occluded slots); frames with zero labeled slots are dropped entirely.
- **Visual QA:** overlay converted boxes on ≥ 10 frames per source before any training.
- **QA passed 1 Dec 2026:** ETL-generated overlays (`dataset_final/qa_overlays/`, 10 per source)
  reviewed by Jun Wei — boxes sit on bays, colors match occupancy. A second member's glance
  before E1 closes the box's formality.

### C10 ✅ — Freeze the directory structure (resolved 1 Dec 2026)

- **Problem:** the dataset folders have been renamed/re-nested several times already; scripts and
  paths keep breaking, and splits become ambiguous.
- **Action:** adopt the frozen layout in `project_plan.md` (Phase 1.5: `dataset_final/` with
  `images/`, `labels/`, `clahe/`, `dataset.yaml`, `source_manifest.csv`). Changes only by team
  agreement.
- **Frozen 1 Dec 2026 — raw source files:** label sources live in `dataset/metadata/`, grouped by
  origin: `metadata/acpds/annotations.json` (MIT) · `metadata/cnr_ext/{CNRPark+EXT.csv, camera1–9.csv}`
  (ODbL). Frames stay in `dataset/training/` + `dataset/testing/` until the ETL pools them into
  `dataset_final/`. Do not move or rename any of these again without team agreement.
- **Committed 1 Dec 2026:** git initialized and pushed to
  `github.com/JunWei2769/campus-parking-detection` (main) — scripts, docs, labels, manifests and
  QA overlays tracked; raw datasets and frame copies excluded via `.gitignore` (fetch notes in
  `README.md`). Future changes only by team agreement.
- **Layout revised 2 Dec 2026 (team agreement):** raw frames live in `dataset/acpds/` (293 GoPro,
  original names) and `dataset/cnrr_ext/` (flattened + renamed by `scripts/rename_cnrr_ext.py`);
  `dataset/training/` + `dataset/testing/` deleted 2 Dec after the rebuild verified. Metadata
  folders unchanged.

### C11 🟡 — Lock the prototype framework now

- **Problem:** "Streamlit / Gradio / not yet decided" left open invites a Week-5 scramble.
- **Recommendation:** **Gradio** — fastest path to "upload image → boxes → counts" with the real
  model inside; the bonus rubric rewards function, not looks. Streamlit only if we want a
  dashboard-style layout and have the time.

### C12 🟡 — Schedule the non-coding deliverables (they carry real marks)

- **Responsible AI & social impact section** (report §10): privacy — CNR-EXT downsampled its frames
  to 1000×750 specifically for privacy (cite it); no surveillance misuse; weather-bias failure
  modes; student time-saving and reduced circling/emissions.
- **Individual contribution records** for all five members, mapped to the phases in
  `project_plan.md` (Component C = 10 marks).
- **Group AI usage log** (required appendix).
- **Google AI Professional Certificate** — individual, 15 marks; the brief says complete it
  progressively, not in the final week. Track progress from Week 2.

### C13 🟡 — No third dataset: coverage gaps become documented limitations

- **Decision (locked 1 Dec 2026):** stay on the two verified sources. They are sufficient —
  4,374 usable frames, 156,201 box labels, 53/47 occupancy balance, all three weathers in every
  split. A third source would add a new label format, license, ETL path and QA surface for
  marginal gain (C7/C8/C9-style work multiplied for little rubric credit).
- **Accepted gaps and how we handle them:**
  - **No night data** (capture hours are 07:00–17:00) → state it in the report's failure-modes /
    responsible-AI section (C12 already schedules this). Optional report figure: one
    out-of-distribution night photo through the prototype, shown honestly as a failure case.
    Do not oversell CLAHE — it is contrast enhancement, not illumination invariance.
  - **Single season** (all capture days are Nov 2015–Feb 2016) → mention alongside night
    coverage.
  - **Test weather mix** (7-day test, S/O/R 542/360/366, see C2 revision) tracks the global mix
    closely → the honest setting; still report a per-weather mAP breakdown (driven by
    `source_manifest.csv`).
- **Escape hatch (only if both hold):** rainy-day mAP collapses AND schedule slack exists — then
  go deeper, not wider: more frames from the same two sources **with official labels**. Note
  CNR-EXT is already exhausted locally (all 23 days, 4,081 labeled snapshots), and ACPDS's
  `annotations.json` covers exactly our 293 frames.

---

## Pre-coding checklist (all boxes ticked before E1 runs)

- [x] `annotations.json`, `CNRPark+EXT.csv`, 9 slot CSVs present and parsed (C1)
- [x] YOLO txt labels written for every kept frame; drops logged (C8, C9)
- [x] Visual QA passed on ≥ 10 frames per source, signed off by a second member (C9)
- [x] Day-aware 3-way split in place: 13/3/7 train/val/test days + ACPDS official splits; val exists (C2)
- [x] `dataset.yaml` with `nc: 2, names: [free_slot, occupied_slot]` (C3)
- [ ] Augmentation-off config verified in a training run's `args.yaml` (C5)
- [ ] Fixed protocol written down: imgsz, epochs, seed, batch (C4)
- [x] Frozen folder layout committed; no more renames (C10)
- [ ] Prototype framework decided (C11)
- [ ] Roles, contribution log, AI usage log and certificate progress tracker created (C12)
- [x] Dataset scope locked: no third source; night/season/rain-heavy covered as report limitations (C13)
