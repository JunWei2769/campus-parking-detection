# C4 — Training Protocol: every knob to lock before E1

**Purpose:** the brief requires a *documented protocol* (and explicitly rejects "download and
run a pretrained model"). Every experiment in the study — E1–E5 plus the three YOLO11s
companion runs — is **this table plus exactly one declared change** (the companions change
only the checkpoint) — so the values below must be locked once, before the first run, and never re-tuned
mid-comparison. If a number ever changes, both runs of the affected comparison are re-run.

**How to use this file:** it is the team's decision form. The `Proposed` column is based on our
dataset — 2,528 train / 551 val / 1,295 test frames, median slot box 65×65 px, ~36 boxes per
frame — and is deliberately **environment-independent** (see §0): the same values apply whether
a run executes on a high-spec local GPU or on Google Colab. Fill the `Decision` column in one
team sitting; the filled column then becomes the protocol section of the report, verbatim.

**Round-2 vote resolved (2 Dec 2026):** three sets. The §1 **val key** row is decided:
`val: images/val` — best.pt and early stopping have a real signal again, and test is evaluated
once, at the end.

**Legend:** 🔴 genuinely needs a team decision · 🟡 default kept but recorded for
reproducibility (deviating needs a reason)

---

## §0 · Run environments — one protocol, several machines

Teammates will train on different hardware: high-spec local GPUs *or* Google Colab on
low/mid-spec laptops. Two knob classes keep that fair:

| Class | Rule | Knobs |
|---|---|---|
| **Protocol knobs** | **Identical in every run, on every machine** — they define the experiment; changing one means running a different experiment (the re-lock rule applies) | imgsz, epochs, batch, optimizer + LR family, augmentation block, seed, AMP, loss gains |
| **Runtime knobs** | Adapt freely per machine — speed and memory only, never results | device, workers, cache |

Two additional rules:

1. **A head-to-head comparison runs on ONE environment.** E1 and E2 — and each E3/E4/E5 pair
   (YOLOv8s vs YOLO11s) against its baseline — must execute on the same machine; never split a comparison pair
   across GPUs. If the team must move environments mid-project, the baseline re-runs in the
   new environment first.
2. **Record the environment per run.** Every results table gains an `environment` label
   (e.g. `colab-T4`, `local-RTX4050`) so the report can state where each number came from.

Note on `batch`: it belongs to the *protocol* class — it shapes optimization (gradient noise),
not just memory — so the team fixes ONE value that the weakest training environment can hold
(§2 proposes **8**: fits a 6 GB laptop GPU at imgsz 960 with AMP, and is trivial for Colab's
free T4 or any high-spec local GPU). Stronger machines simply finish faster; they do **not**
raise batch. See the Colab appendix for the full online recipe.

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
| 🔴 `imgsz` | The square edge length every image is resized (letterboxed) to during training and inference | The network sees 960×960 inputs; our 65×65 px median slot stays ≈62 px instead of the ≈42 px it would become at the 640 default. Detection heads predict at fixed strides of this canvas, so small objects need a large canvas | 640 is the silent default — too small for our slots; and **every run on every machine must share the same size** or the comparison is unfair | **960** — same value locally and on Colab | ☐ |
| 🔴 `batch` | Images processed per optimizer step | Shapes optimization (gradient noise), not just memory — so it is a **protocol knob: one value for every run on every machine** | Autobatch (`-1`) sizes itself to whatever GPU it sees — different machines would silently train different experiments. Fix one value the *weakest* training environment can hold | **8** — fits a 6 GB laptop GPU at imgsz 960 with AMP; trivial for Colab's free T4 (16 GB) or any high-spec local GPU | ☐ |
| 🟡 AMP | Mixed-precision training (fp16 where safe) | ~Halves VRAM at negligible accuracy cost; the default on every modern GPU, local or Colab | Tiny numeric differences vs fp32 are accepted and documented — part of the protocol, same setting on every machine | `True` (everywhere) | ☐ |
| 🟡 `device` | Which GPU | Runtime knob — whatever CUDA device the current machine exposes | Adapts per environment; recorded in the run's environment label (§0 rule 2) | `cuda:0` locally · assigned automatically on Colab | ☐ |

## §3 · Schedule

| Knob | What it is | How training uses it | Why it must be explicit | Proposed | Decision |
|---|---|---|---|---|---|
| 🔴 `epochs` | Full passes over the training split | 60 epochs × ~316 iterations (2,528 images ÷ batch 8) ≈ 19k optimizer steps — comfortably past where s-sized models converge on ~2.5k images | The default is 100 *with* early stopping — the number silently varies run to run. Early stopping on val is now available, but fixed epochs remain the simplest guarantee that every run, on every machine, sees an identical schedule | **60, fixed** *(if the loss curves show clear underfit, re-lock and re-run both)* | ☐ |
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
| 🟡 `project` / `name` | Where the run folder goes | Ultralytics writes `weights/`, `args.yaml`, `results.csv`, curve plots, `train_batch*.jpg` here | Naming convention keeps all eight runs findable; every results table additionally records the run's environment label (§0 rule 2) | `runs/e1_yolov8s`, `runs/e2_yolo11s`, `runs/e3_clahe`, `runs/e3_yolo11s_clahe`, `runs/e4_yolo11s_aug`, `runs/e5_yolo11s_clahe_aug` | ☐ |
| 🟡 `save_period` | Checkpoint interval | -1 → saves `best.pt` + `last.pt` only | Enough; periodic snapshots waste disk | `-1` | ☐ |
| 🟡 `cache` | Pre-loads images in RAM | Speeds epochs, no effect on results | Runtime knob — enable on machines with spare RAM, off otherwise | `False` (local) · optional `True` on Colab | ☐ |
| 🟡 `workers` | Dataloader processes | Throughput only — no effect on results | Perf only | `8` | ☐ |
| 🟡 `rect` | Rectangular (aspect-preserving) batches | Our frames are 4:3 (1000×750); rect could help but changes batching vs GoPro's 4:3 4000×3000 — same ratio, actually fine, but keep the simple square canvas for comparability | Default off; deviation needs a reason | `False` | ☐ |
| 🟡 `plots` | Auto-figures (labels, curves, batches, confusion) | The report's evidence base — free figures | On | `True` | ☐ |

## §7 · Decision rules that ride on top of the knobs

1. **Winner criterion (E1 vs E2):** higher **test** mAP@0.5 (2-set decision — this is the
   documented caveat) → tiebreak mAP@0.5:0.95 → then FPS. Under a 3-set decision, selection
   happens on **val** and the test pass happens once, at the very end.
2. **One-variable rule:** E3/E4/E5 each change exactly one thing vs the winning baseline
   (E3 → CLAHE images; E4 → the declared augmentation block; E5 → both). The E3·11/E4·11/E5·11
   companions then change only the checkpoint to YOLO11s.
3. **Re-lock rule:** any protocol number changed mid-project re-runs every affected comparison.
4. **C5 proof:** open `docs/results/e1_yolov8s/args.yaml` (the committed evidence copy) and
   confirm all twelve augmentation values are 0 — that file is the checklist's C5 evidence.

---

## Appendix · What the first run will produce (and what we check)

The full `runs/e1_yolov8s/` archive on Drive contains: `weights/{best,last}.pt` · `args.yaml`
(the protocol proof) · `results.csv` (per-epoch metrics) · loss/PR/confusion figures ·
`train_batch*.jpg` mosaics. The committed evidence in `docs/results/e1_yolov8s/` keeps
`args.yaml`, `results.csv` and `results.png`.
Immediate post-run checks: (1) `args.yaml` shows the twelve zeros → tick C5; (2) loss curves
sane and converged → epochs confirmed; (3) prediction overlays on a handful of validation
frames → the first honest look at the model. Then E2 repeats with `yolo11s.pt` and identical
everything.

---

## Appendix · Running on Google Colab (low/mid-spec laptops)

1. **Environment:** first cell — `pip install -r requirements.txt` (or plain
   `pip install ultralytics`). Free tier gives a T4 (16 GB), comfortably above the protocol's
   needs at imgsz 960 / batch 8 / AMP.
2. **Data up:** the repo carries labels and manifests but not the 1.4 GB of frame copies.
   Rebuild locally once (`python3 scripts/build_dataset.py`), zip `dataset_final/`
   (images + labels + `dataset.yaml`), upload the zip to Google Drive; in Colab, mount Drive
   and unzip. Rebuilding rather than hand-copying keeps repo labels and local images in sync.
3. **Weights:** `yolov8s.pt` / `yolo11s.pt` auto-download on first use.
4. **Runs down:** point `project` at a **Drive** path so weights, `args.yaml`,
   `results.csv` and plots survive the session — Colab sessions die after ~12 h, and a
   60-epoch run at our size finishes comfortably inside that.
5. **Reproducibility:** same seed, same knobs — the run's environment label is `colab-T4`
   (or the actual tier), recorded per §0 rule 2. If a comparison's baseline ran locally,
   re-run the baseline on Colab first (§0 rule 1).
