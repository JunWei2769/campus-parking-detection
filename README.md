# Campus Parking Detection

Master's group project (WQF7006): **slot-state detection** — fine-tuning YOLO on two public
parking datasets (CNR-EXT + ACPDS) with classes `free_slot` / `occupied_slot`.

## Layout

| path | what lives there |
|---|---|
| `scripts/` | ETL and (later) training code |
| `notebooks/` | segmented Colab workflow: `00_config` (protocol record) · `01_smoke` · one notebook per experiment (E1–E5) · `compare_e1_e2` (val-only winner) · `results_all` (single test pass + audit) |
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

## Run the experiments (E1–E5) on Google Colab

All training runs execute on Colab (team decision, 9 Dec 2026) — one environment, so
every comparison is same-machine by construction; record `colab-T4` as each run's
environment label.

Division of labor (team convention, 9 Dec): the **Shared Drive holds only what git
can't** — `images.zip` (4,374 frames, in `dataset/new (jun wei)/`). Everything small —
labels, `dataset.yaml`, the ETL reports — is tracked in this repo and travels with it.

1. **Read `notebooks/00_config.ipynb` first** — the protocol record: the locked C4
   values and every experiment's one declared change. Training notebooks copy that
   block verbatim; `results_all` audits each run's `args.yaml` against it.
2. **Open the notebook for the step you're on** via Colab's GitHub tab (authorize
   with your collaborator account) or the VS Code Colab extension.
   Runtime → **T4 GPU**.
3. **Place the data manually (the notebooks mount and fetch nothing).** Download
   `images.zip` from the Shared Drive and `repo.zip` (GitHub → Code → Download ZIP),
   then upload both to `/content/` via the Files panel. The setup cells unpack them
   into `/content/dataset_final/` and hard-fail if the counts aren't
   2,528 / 551 / 1,295 — nobody can train a wrong tree by accident.
4. **`01_smoke` first** (2 epochs, never reported), then `e1_yolov8s` and
   `e2_yolo11s` — same person, one sitting.
5. **`compare_e1_e2`** picks the winner on **val only**; record it by setting
   `WINNER` in `00_config` and the e3–e5 notebooks (one-line edit each) and
   committing — that edit is the Phase-3 decision.
6. **Phase 3:** `e3_clahe`, `e4_aug`, `e5_clahe_aug` (e3/e5 need the CLAHE dataset —
   built by a repo script, uploaded manually like `images.zip`).
7. **`results_all`** runs the single test pass on the declared runs, audits protocol
   identity across the runs' `args.yaml`, prints the overall table (and FPS if a mAP
   tie needs it).
8. **Artifacts are VM-local and ephemeral** — after each run, download `args.yaml`,
   `results.csv`, the curve plot (and `best.pt` when a later step needs it) before
   the session ends; the three small files go into `docs/results/<name>/` with the
   environment label.

The C4 protocol values live in `notebooks/00_config.ipynb` — every experiment
notebook is that block plus exactly one declared change; `docs/c4_protocol_interactive.html`
explains each knob and the team decisions behind it.

## Status

Pre-coding checklist: `docs/pre_coding_changes.md` · protocol: **locked** (C4 —
decisions recorded 2 + 9 Dec 2026, see `docs/c4_protocol_interactive.html`).
Next: smoke → **E1**, the first fine-tuning run, on Colab.
