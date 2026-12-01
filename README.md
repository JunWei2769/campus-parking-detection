# Campus Parking Detection

Master's group project (WQF7006): **slot-state detection** — fine-tuning YOLO on two public
parking datasets (CNR-EXT + ACPDS) with classes `free_slot` / `occupied_slot`.

## Layout

| path | what lives there |
|---|---|
| `scripts/` | ETL and (later) training code |
| `docs/` | project plan, pre-coding review, ETL walkthrough slides |
| `dataset/` | raw frames + label sources — **not in git**, see below |
| `dataset_final/` | ETL output: labels, manifest, drop log, report, QA overlays tracked; `images/` is rebuilt by the ETL |

## Get the raw data (excluded from the repo)

1. **ACPDS** — download `rois_gopro.zip`, keep `annotations.json` → `dataset/metadata/acpds/`
2. **CNR-EXT** — full-image frames (1000×750) go to `dataset/training/` + `dataset/testing/`;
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
(verified on the RTX 4050 Laptop GPU, torch 2.15.0+cu132).

## Build the training dataset

```bash
python3 scripts/build_dataset.py --dry-run   # counts + drop log, writes nothing
python3 scripts/build_dataset.py             # full build + QA overlays
```

The script is deterministic and **hard-fails** if any count deviates from the verified
values — see `dataset_final/etl_report.txt` for the run record.

## Status

Pre-coding checklist: `docs/pre_coding_changes.md`.
Next: QA sign-off (C9) → protocol lock (C4) → E1, the first fine-tuning run.
