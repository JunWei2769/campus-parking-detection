# Campus Parking Detection

Master's group project (WQF7006): **slot-state detection** — fine-tuning YOLO on two public
parking datasets (CNR-EXT + ACPDS) with classes `free_slot` / `occupied_slot`.

## Layout

| path | what lives there |
|---|---|
| `scripts/` | ETL and (later) training code |
| `notebooks/` | Colab working notebook — setup, verified dataset, C4 config, training (E1–E5) |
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
can't** — `images.zip` (4,374 frames, in `dataset/new (jun wei)/`) and the training
outputs under `runs/`. Everything small — labels, `dataset.yaml`, the ETL reports —
is tracked in this repo and travels with it.

1. **One-time per teammate:** create a classic GitHub PAT with `repo` scope (you're a
   collaborator) and add it in Colab as a secret named `GITHUB_TOKEN` (sidebar key
   icon → Add new secret → grant this notebook access). The notebook reads it through
   Colab's secrets manager — it is never stored in the notebook or the repo.
2. **Open the working notebook** — `notebooks/train_colab.ipynb` via Colab's GitHub
   tab (authorize with your collaborator account) or the VS Code Colab extension.
   Runtime → **T4 GPU**.
3. **Run top to bottom.** Setup unzips the Drive's `images.zip`, shallow-clones the
   repo for the labels/`dataset.yaml` half (the clone — and the token inside its
   `.git/config` — is deleted right after the copy), then hard-fails if the counts
   aren't 2,528 / 551 / 1,295 — nobody can train a wrong tree by accident.
4. **Smoke first** — `RUN = "smoke"` (2 epochs, scratch name, never reported) to shake
   out mount/VRAM issues. Then `RUN = "e1"`, then `"e2"` — same person, one sitting.
5. **Evidence back to the repo.** After each real run, copy `args.yaml`,
   `results.csv` and the curve plot from the Drive's `runs/<name>/` into
   `docs/results/<name>/` and commit with the environment label. Weights live only
   on the Drive.

The C4 protocol values live in the notebook's config cell — every run is that cell
plus exactly one declared change; `docs/c4_protocol_interactive.html` explains each
knob and the team decisions behind it.

## Status

Pre-coding checklist: `docs/pre_coding_changes.md` · protocol: **locked** (C4 —
decisions recorded 2 + 9 Dec 2026, see `docs/c4_protocol_interactive.html`).
Next: smoke → **E1**, the first fine-tuning run, on Colab.
