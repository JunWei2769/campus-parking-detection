"""Local Gradio dashboard for the CVIP parking-slot detector."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import logging
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "sample" / "cnr_overcast.png"
DEFAULT_WEIGHTS = ROOT.parent / "runs/e5_yolo11s_clahe_aug/weights/best.pt"
E5_SHA256 = "dac514043fa41c3a89147c9e4c33305703a734102b2144bd037b8155f1136176"
CLASSES = {0: "free_slot", 1: "occupied_slot"}
COLORS = {0: (25, 214, 146), 1: (255, 94, 107)}
DEFAULT_CONFIDENCE = 0.10
MAX_UPLOAD_BYTES = 330_000
OVERSIZE_MESSAGE = "Your uploaded image is too large. Please upload an image under 300 KB!"


@dataclass(frozen=True)
class Slot:
    kind: int
    xyxy: tuple[float, float, float, float]


def enhance(rgb):
    # Match scripts/preprocess_clahe.py, using OpenCV's BGR input for YOLO.
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    light, a, b = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB))
    light = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(light)
    return cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_LAB2BGR)


@lru_cache(maxsize=1)
def load_detector(weights):
    if not weights.is_file():
        raise ValueError("E5·11 weights missing. Put the team best.pt in the documented location or use --weights.")
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != E5_SHA256:
            raise ValueError("Checkpoint checksum differs from the team's tested E5·11 best.pt.")
    from ultralytics import YOLO

    detector = YOLO(str(weights), task="detect")
    if dict(detector.names) != CLASSES:
        raise ValueError("Checkpoint classes must be free_slot and occupied_slot in that order.")
    return detector


def detect(detector, rgb, confidence, device):
    result = detector.predict(
        enhance(rgb), imgsz=960, conf=confidence, iou=0.70, max_det=300,
        device=device, verbose=False,
    )[0]
    boxes = result.boxes
    slots = [Slot(int(kind), tuple(xyxy)) for kind, xyxy in
             zip(boxes.cls.cpu().tolist(), boxes.xyxy.cpu().tolist(), strict=True)]
    return slots, result.speed["inference"]


def load_sample():
    with Image.open(SAMPLE) as image:
        return np.array(image.convert("RGB"))


def sample_labels(width, height):
    slots = []
    for line in SAMPLE.with_suffix(".txt").read_text().splitlines():
        kind, cx, cy, w, h = line.split()
        cx, cy, w, h = map(float, (cx, cy, w, h))
        slots.append(Slot(int(kind), (
            (cx - w / 2) * width, (cy - h / 2) * height,
            (cx + w / 2) * width, (cy + h / 2) * height,
        )))
    return slots


def summarize(slots):
    free = sum(slot.kind == 0 for slot in slots)
    occupied = sum(slot.kind == 1 for slot in slots)
    total = free + occupied
    return total, free, occupied, f"{occupied / total:.1%}" if total else "—"


def annotate(rgb, slots):
    height, width = rgb.shape[:2]
    thickness = max(2, round(width / 500))
    output = rgb.copy()
    for slot in slots:
        x1, y1, x2, y2 = map(round, slot.xyxy)
        x1, x2 = np.clip([x1, x2], 0, width - 1)
        y1, y2 = np.clip([y1, y2], 0, height - 1)
        cv2.rectangle(output, (x1, y1), (x2, y2), COLORS[slot.kind], thickness)
    return output


def cards(values=("—",) * 4):
    labels = ("Total slots", "Free slots", "Occupied slots", "Occupancy")
    return '<div class="metrics">' + "".join(
        f'<div class="metric metric-{i}"><span>{label}</span><strong>{value}</strong></div>'
        for i, (label, value) in enumerate(zip(labels, values, strict=True))
    ) + "</div>"


CSS = """
.gradio-container {max-width: 1280px !important; padding: clamp(16px, 3vw, 44px) !important}
#header {border-bottom: 1px solid #334155; padding-bottom: 18px; margin-bottom: 6px}
#header h1 {font-size: clamp(28px, 4vw, 46px); letter-spacing: -.04em; margin-bottom: 4px}
.metrics {display: grid; grid-template-columns: repeat(4,1fr); gap: 12px; margin: 8px 0 12px}
.metric {background: #ffffff; color: #172235; border: 1px solid #d4dce8; border-radius: 12px; padding: 14px 16px}
.metric span {display: block; color: #475569; font-size: 13px}
.metric strong {display: block; font-size: 30px; font-variant-numeric: tabular-nums}
.metric-1 strong, .free {color: #087653}
.metric-2 strong, .occupied {color: #b42338}
#views {align-items: start}
.legend {display: flex; gap: 16px; padding: 5px 0}
@media (max-width: 700px) {.metrics {grid-template-columns: repeat(2, 1fr)}}
"""


def read_upload(filepath):
    path = Path(filepath)
    if path.stat().st_size >= MAX_UPLOAD_BYTES:
        raise ValueError(OVERSIZE_MESSAGE)
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"))


def build_app(weights, device):
    def predict(filepath, sample_selected):
        if not filepath and not sample_selected:
            return None, cards(), "Upload an image or load the labeled sample."
        try:
            rgb = read_upload(filepath) if filepath else load_sample()
        except ValueError as error:
            return None, cards(), str(error)
        except OSError:
            return None, cards(), "Could not open the image. Please upload a valid image file."
        try:
            detector = load_detector(weights)
            slots, milliseconds = detect(detector, rgb, DEFAULT_CONFIDENCE, device)
        except ValueError as error:
            return None, cards(), str(error)
        except Exception:
            logging.exception("E5·11 inference failed")
            return None, cards(), "Inference failed. Check the terminal for details."
        total, free, occupied, occupancy = summarize(slots)
        status = "No slots detected." if not total else "E5·11 prediction"
        if not filepath and sample_selected:
            _, label_free, label_occupied, _ = summarize(sample_labels(rgb.shape[1], rgb.shape[0]))
            status += (f"  ·  Sample reference: {label_free} free / {label_occupied} occupied"
                       f"  ·  Absolute free-count error: {abs(free - label_free)}")
        return annotate(rgb, slots), cards((total, free, occupied, occupancy)), (
            f"{status}  ·  Model inference: {milliseconds:.1f} ms"
        )

    def show_reference():
        rgb = load_sample()
        slots = sample_labels(rgb.shape[1], rgb.shape[0])
        return None, rgb, True, annotate(rgb, slots), cards(summarize(slots)), (
            "Reference view · Human annotations for the CNR-EXT sample"
        )

    hint = ("Checkpoint found. Its checksum is verified on first inference."
            if weights.is_file() else
            "E5·11 checkpoint missing. The labeled sample and its reference view are available.")
    def preview_upload(filepath):
        if not filepath:
            return None, False, None, cards(), hint
        try:
            rgb = read_upload(filepath)
        except ValueError as error:
            return None, False, None, cards(), str(error)
        except OSError:
            return None, False, None, cards(), "Could not open the image. Please upload a valid image file."
        return rgb, False, None, cards(), hint

    with gr.Blocks(title="Campus Parking Monitor", analytics_enabled=False) as app:
        gr.Markdown("# Campus Parking Monitor\nWQF7006 · E5·11 / YOLO11s + CLAHE", elem_id="header")
        metrics = gr.HTML(cards())
        sample_selected = gr.State(False)
        with gr.Row(elem_id="views"):
            with gr.Column():
                source = gr.File(label="Upload an image (under 300 KB)", file_types=["image"],
                                 file_count="single", type="filepath", height=110)
                preview = gr.Image(label="Input preview", interactive=False, height=250, format="png")
                with gr.Row():
                    sample = gr.Button("Load labeled sample")
                    reference = gr.Button("View sample labels")
                run = gr.Button("Run detection", variant="primary")
            with gr.Column():
                result = gr.Image(label="Annotated image", interactive=False, height=360, format="png")
                gr.HTML('<div class="legend"><span class="free">■ Free</span>'
                        '<span class="occupied">■ Occupied</span></div>')
                status = gr.Markdown(hint)
        outputs = [result, metrics, status]
        preview_outputs = [preview, sample_selected, *outputs]
        source.upload(preview_upload, inputs=source, outputs=preview_outputs, queue=False)
        source.clear(lambda: preview_upload(None), outputs=preview_outputs, queue=False)
        sample.click(lambda: (None, load_sample(), True, None, cards(), hint),
                     outputs=[source, *preview_outputs], api_name="load_sample")
        reference.click(show_reference, outputs=[source, *preview_outputs], api_name="view_reference")
        run.click(predict, inputs=[source, sample_selected], outputs=outputs, api_name="detect")
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default=None, help="Ultralytics device, e.g. cpu or 0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_app(args.weights.expanduser().resolve(), args.device).launch(
        server_name="127.0.0.1", server_port=args.port, share=False,
        css=CSS, theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
    )


if __name__ == "__main__":
    main()
