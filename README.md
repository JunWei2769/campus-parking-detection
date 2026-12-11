# Campus Parking Detection

Master's group project (WQF7006): **slot-state detection** — fine-tuning YOLO on two public
parking datasets (CNR-EXT + ACPDS) with classes `free_slot` / `occupied_slot`.

## Layout

| path | what lives there |
|---|---|
| `scripts/` | ETL and (later) training code |
| `notebooks/` | segmented training workflow: `00_config` (protocol record) · `01_smoke` · one notebook per experiment (E1–E5) · `compare_e1_e2` (val-only winner) · `results_all` (single test pass + audit) — all repo-relative |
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

## Build the CLAHE copy (Phase 3)

E3/E5 read the derived `dataset_final_clahe/` tree (same labels, CLAHE-enhanced pixels).
The same script also writes the committed before/after evidence pack in
`docs/preprocessing/` — open `docs/preprocessing/preprocessing_evidence.html`
for the illustrated version. Build it with:

```bash
python3 scripts/preprocess_clahe.py --dry-run   # verify counts + print the sample plan
python3 scripts/preprocess_clahe.py             # build the tree + evidence pack
```

## Run the experiments (E1–E5)

The notebooks are **pure repo-relative code** — they work wherever the repo lives:
locally on a CUDA GPU, or on a remote GPU session where the repo folder has been
placed; each notebook locates the repo root itself. The team decision (9 Dec) stands:
the *reported* comparisons (E1–E5) all execute on one environment, and every results
table records its label (e.g. `colab-T4`, `local-RTX4050`).

1. **Read `notebooks/00_config.ipynb` first** — the protocol record: the locked C4
   values and every experiment's one declared change. Training notebooks copy that
   block verbatim; `results_all` audits each run's `args.yaml` against it.
2. **The dataset lives in the repo** (`dataset_final/`): labels, `dataset.yaml` and
   the ETL reports are tracked in git; the 1.4 GB `images/` tree is rebuilt by
   `python3 scripts/build_dataset.py` when absent. Every notebook hard-verifies the
   frozen counts (2,528 / 551 / 1,295) before anything trains.
3. **`01_smoke` first** (2 epochs, never reported), then `e1_yolov8s` and
   `e2_yolo11s` — same environment, one sitting. Runs land in the repo's gitignored
   `runs/` folder.
4. **`compare_e1_e2`** picks the winner on **val only**; record it by setting
   `WINNER` in `00_config` and the e3–e5 notebooks (one-line edit each) and
   committing — that edit is the Phase-3 decision.
5. **Phase 3:** `e3_clahe`, `e4_aug`, `e5_clahe_aug` (e3/e5 need
   `dataset_final_clahe/` — built by `python3 scripts/preprocess_clahe.py`).
6. **`results_all`** runs the single test pass on the declared runs, audits protocol
   identity across the runs' `args.yaml`, prints the overall table (and FPS if a mAP
   tie needs it).
7. **Evidence → repo:** after each run, copy `args.yaml`, `results.csv` and the
   curve plot from `runs/<name>/` into `docs/results/<name>/` and commit with the
   environment label. On a remote VM, `runs/` is ephemeral — copy artifacts out
   before the session ends.

The C4 protocol values live in `notebooks/00_config.ipynb` — every experiment
notebook is that block plus exactly one declared change; `docs/c4_protocol_interactive.html`
explains each knob and the team decisions behind it.

## Status

Pre-coding checklist: `docs/pre_coding_changes.md` · protocol: **locked** (C4 —
decisions recorded 2 + 9 Dec 2026, see `docs/c4_protocol_interactive.html`).
Next: smoke → **E1**, the first fine-tuning run.
