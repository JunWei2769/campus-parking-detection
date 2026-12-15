# Calibrated Parking Monitor — experimental demo

This is a **separate** demo from `prototype/app.py`. It does not modify or replace the
original prototype. It tests one idea: let E5·11 propose a first slot layout as boxes, then
correct the slot geometry by hand with rectangle/polygon edits, and use the model's
**occupied** detections to decide which slots are occupied. Free slots are derived from the
calibrated layout, not from the model's free-slot boxes.

This does **not** retrain the model. Manual edits supply geometry; the model still does the
occupancy decision inside those slots.

## Run

From the project root:

```bash
.venv/bin/python prototype_calibrated/calibrated_demo.py \
  --weights prototype/best.pt --device 0 --port 7862
```

Then open:

**http://127.0.0.1:7862**

If Gradio is missing from the environment:

```bash
.venv/bin/python -m pip install -r prototype/requirements.txt
```

If the checkpoint is in `prototype_calibrated/best.pt`, you can omit `--weights`.
Use `--device cpu` if CUDA is unavailable.

Files:

- `calibrated_demo.py` — Gradio app, manual slot editing, and occupancy logic.
- `README.md` — this file.

## Layout

- Centered interface with the uploaded-image preview on the left and the calibration /
  occupancy canvas on the right.
- **Auto-detect** sits above the canvas; the **Drawing toolbox** is beside the canvas, and
  **Run occupancy** is below it.
- The toolbox uses icon-only buttons with labels shown on hover/focus.

## Calibration workflow

1. Upload a parking-lot image on the left.
2. Click **Auto-detect slots with E5·11** above the calibration canvas. The model uses a
   fixed auto-detect sensitivity (`0.05`) and proposes rough boxes from both its free and
   occupied detections, shown as rectangles. This is a *starting layout*, not a guaranteed
   slot map.
3. Correct the layout with the **Drawing toolbox** beside the calibration canvas (hover an
   icon to see its label):
   - **Rectangle tool** — click two opposite corners; a dashed rubber-band rectangle follows
     the pointer live.
   - **Polygon tool** — click the corners; pending points connect and a dashed preview
     follows the pointer. Then click **Finish polygon**.
   - **Remove slot tool** — click inside a false proposed slot or box to delete it.
   - **Toggle OKU tool** — click the OKU bay to exclude it from the count. You can also
     draw an OKU polygon and click **Finish polygon as OKU**.
   - **Undo point**, **Undo last slot**, and **Clear slots** use the remaining toolbox icons.

Pending rectangle/polygon points are drawn as a **client-side overlay** over the calibration
image. Corner clicks are handled entirely in the browser and **do not call the server or
re-render the page**; the dashed rubber-band preview updates live with pointer movement.
The calibration image is redrawn only when a change is committed
(add/remove/toggle/clear/auto-detect/run). Native image dragging is disabled on the
calibration canvas, so slight pointer movement while clicking a slot corner does not drag
the image.
4. Click **Run occupancy**. Occupancy uses a fixed confidence (`0.50`).

### Calibration colors

Before occupancy is run:

- **Blue** = auto-detected box / slot.
- **Purple** = manually added slot.
- **Amber** = OKU / excluded slot.

After **Run occupancy**, every counted slot — auto or manual — becomes **green (free)** or
**red (occupied)**; the OKU bay stays amber. The four cards show counted slots, free,
occupied, and occupancy.

## How the result is computed

- The image is CLAHE-enhanced exactly like the E5·11 training preprocessing.
- Auto-detect runs E5·11 at `imgsz=960`, `iou=0.70`, with fixed sensitivity `0.05`, keeps
  both classes, removes heavily overlapping duplicates, and turns the surviving boxes into
  rectangle slots.
- Occupancy runs E5·11 at `imgsz=960`, `iou=0.70`, with fixed confidence `0.50`.
- Only **occupied_slot** detections are used for occupancy.
- A detection is assigned to a slot when its box centre falls inside the slot polygon; if
  the centre misses, a box that overlaps the slot strongly can still be assigned.
- `occupied` = slots with an assigned occupied detection.
- `free` = counted slots without one.
- Excluded/OKU slots are never counted.

This is why the app can still show a sensible count when the model's free-slot boxes are
poor on a new camera: free is derived from the manually calibrated map, not from the free
class.

## Limitations

- Calibration is per image here. A fixed CCTV camera could reuse one saved layout; this
  demo does not yet persist layouts.
- Auto-detected boxes are axis-aligned rectangles. On an oblique smartphone photo they are
  loose and need manual replacement with tight rectangles/polygons.
- The human must draw or correct slot polygons; the model is not trained to trace slot
  border lines.
- The model was trained on CNR-EXT/ACPDS views. A smartphone photo is out of distribution;
  calibration helps with geometry, not with domain shift.
- The result depends on cars being detected at the fixed confidence. If a car is missed,
  its slot can be marked free.
- This is a demo, not a validated deployment system, and it does not use the held-out test
  set for tuning.

## Why this is not cheating

The human sets or corrects **slot geometry once**; the model proposes rough boxes and then
performs the per-slot occupancy prediction. Manually drawing the green/red occupancy labels
every time would be different and is not what this demo does.

For a fixed camera, this is a standard human-in-the-loop setup step; for arbitrary
smartphone photos it is a semi-automatic demo. The honest framing is:

> camera calibration / slot setup + model-driven occupancy prediction.
