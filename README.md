# Campus Parking Detection

Master's group project (WQF7006): **slot-state detection** — fine-tuning YOLO on two public
parking datasets (CNR-EXT + ACPDS) with classes `free_slot` / `occupied_slot`.

## Layout

| path | what lives there |
|---|---|
| `scripts/` | ETL and (later) training code |
| `docs/` | project plan, pre-coding review, ETL walkthrough slides, interactive C4 protocol explainer (`c4_protocol_interactive.html`) |
| `dataset/` | raw frames in source folders (`acpds/`, `cnr_ext/`) + label sources (`metadata/`) — **not in git**, see below |
| `dataset_final/` | ETL output: labels, manifest, drop log, report, QA overlays tracked; `images/` is rebuilt by the ETL |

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

## Status

Pre-coding checklist: `docs/pre_coding_changes.md`.
Next: QA sign-off (C9) → protocol lock (C4) → E1, the first fine-tuning run.
