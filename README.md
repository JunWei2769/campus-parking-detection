# Campus Parking Detection

Master's group project (WQF7006): **slot-state detection** — fine-tuning YOLO on two public
parking datasets (CNR-EXT + ACPDS) with classes `free_slot` / `occupied_slot`.

## Layout

| path | what lives there |
|---|---|
| `scripts/` | dataset ETL, CNR-EXT flattening/renaming, and the CLAHE preprocessing/evidence generator |
| `notebooks/` | training notebooks for the eight-run factorial study, the E1/E2 validation decision, and the single E5·11 held-out test pass |
| `docs/` | project plan, pre-coding review, ETL slides, protocol (C4), preprocessing evidence, and the results package |
| `dataset/` | raw frames in source folders (`acpds/`, `cnr_ext/`) + label sources (`metadata/`) — **not in git** |
| `dataset_final/` | ETL output: labels, `dataset.yaml`, manifest, drop log, report and QA overlays are tracked; `images/` is rebuilt by the ETL |
| `dataset_final_clahe/` | derived CLAHE tree: `dataset.yaml` + `preprocess_report.txt` tracked; images/labels regenerated |
| `runs/` | gitignored local workspace; after cleanup it keeps only the two finalist `best.pt` weights. The full run archive is on the team Drive |

## Get the raw data (excluded from the repo)

1. **ACPDS** — download `rois_gopro.zip`, keep `annotations.json` → `dataset/metadata/acpds/`;
   the 293 GoPro frames (original `GOPR####.JPG` names) → `dataset/acpds/`
2. **CNR-EXT** — extract the full-image tar into `dataset/cnrr_ext/` (nested
   `<WEATHER>/<date>/camera<N>/`), then flatten + rename: `python3 scripts/rename_cnrr_ext.py`;
   `CNRPark+EXT.csv` and the nine `cameraN.csv` slot sheets → `dataset/metadata/cnr_ext/`

Exactly which files, and why, is documented in `docs/pre_coding_changes.md` (C1).

## Set up the environment

```bash
python3.14 -m venv .venv     # 3.14: mature CUDA-torch wheel support
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Sanity check: `python -c "import torch; print(torch.cuda.is_available())"` → `True`
(any CUDA GPU works — verified on an RTX 4050 Laptop with torch 2.15.0+cu132; the same
requirements install cleanly on Google Colab — see `docs/training_protocol_c4.md` for the
one-protocol-many-machines rule and the Colab recipe).

## Build the training dataset

```bash
python3 scripts/build_dataset.py --dry-run   # counts + drop log, writes nothing
python3 scripts/build_dataset.py             # full build + QA overlays
```

The script is deterministic and **hard-fails** if any count deviates from the verified
values — see `dataset_final/etl_report.txt` for the run record.

## Build the CLAHE copy

E3/E5 and their companion runs read the derived `dataset_final_clahe/` tree (same labels,
CLAHE-enhanced pixels). The same script writes the committed before/after evidence pack in
`docs/preprocessing/` — open `docs/preprocessing/preprocessing_evidence.html` for the
illustrated version.

```bash
python3 scripts/preprocess_clahe.py --dry-run   # verify counts + print the sample plan
python3 scripts/preprocess_clahe.py             # build the tree + evidence pack
```

## Experiment notebooks

The reported study is a **2×2×2 factorial matrix** — architecture (YOLOv8s / YOLO11s) ×
CLAHE (off / on) × augmentation (off / on) — plus the single held-out test pass for the
validation winner.

| notebook | role |
|---|---|
| `compare_e1_e2.ipynb` | validation-only E1 vs E2 decision (YOLOv8s vs YOLO11s) |
| `compare_all_experiments.ipynb` | eight-run validation leaderboard, factorial contrasts, and test-model selection |
| `e1_yolov8s.ipynb` | E1 — YOLOv8s baseline, original images, all augmentation off |
| `e2_yolo11s.ipynb` | E2 — YOLO11s baseline |
| `e3_clahe.ipynb` | E3 — YOLOv8s + CLAHE |
| `e4_aug.ipynb` | E4 — YOLOv8s + declared augmentation |
| `e4_yolo11s_aug.ipynb` | E4 companion — YOLO11s + augmentation |
| `e5_clahe_aug.ipynb` | E5 — YOLOv8s + CLAHE + augmentation |
| `e5_yolo11s_clahe_aug.ipynb` | E5 companion — YOLO11s + CLAHE + augmentation |
| `e5_yolo11s_testpass.ipynb` | the single pre-declared held-out test pass for E5·11 |

The E3·11 companion notebook is pending the teammate's latest revision; its run and
evidence are already included. The E4/E5 notebooks mount the team Drive; the full run
archive lives there. Exact executed configurations are recorded in
`docs/results/<run>/args.yaml` — more reliable than any notebook revision.

The locked C4 protocol is documented in `docs/training_protocol_c4.md` and
`docs/c4_protocol_interactive.html`.

## Results package

- **`docs/results_analysis.html`** — the main results page: 8-run validation leaderboard,
  2×2×2 ablation, training curves, overfitting analysis, and the E5·11 held-out test section.
- **`docs/results/<run>/`** — validation evidence: `args.yaml`, `results.csv`, `results.png`.
- **`docs/results/e5_yolo11s_clahe_aug/`** — additionally holds the held-out test evidence:
  `test_summary.json`, `test_summary.csv`, confusion matrix and PR/F1 curves.
- **Team Drive `Assignment/runs/`** — full run archive, including `best.pt`, `last.pt`,
  batch images and the complete `e5_yolo11s_clahe_aug_testpass` folder. Local `runs/`
  keeps only the two finalist weights after cleanup.

Headline result: **E5·11** (YOLO11s + CLAHE + augmentation) is the validation winner
(`0.8984` mAP@50–95) and scored **`0.9194` mAP@50–95 / `0.9891` mAP@50** on the
1,295-image held-out test split. E4·11 is the validation-only simplicity fallback
(`0.8966`). The test result was used once and not for selection or tuning; test > val is
explained by the easier/more balanced test split, as documented on the results page.

## Status

Complete: all eight validation runs, the E1/E2 validation decision, and the single E5·11
held-out test pass. Results and test evidence are in `docs/results/`; the full run archive
is on the team Drive. The E3/E3·11 notebook revision is still pending from the teammate.
