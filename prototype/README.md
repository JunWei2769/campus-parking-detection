# Campus Parking Monitor

WQF7006 · Gradio desktop browser dashboard for the team's E5·11 checkpoint.

## Add to the project repository

Extract the ZIP into the root of `campus-parking-detection`, then commit the
extracted `prototype/` directory. Retrieve the model checkpoint from the team
Drive and keep it local.

## Run on Windows

Open PowerShell in `prototype/`. Use Python 3.14 or newer. The commands
below select Python 3.14 explicitly. If you have a newer version installed,
replace `-3.14` with its version selector.

```powershell
py -3.14 --version
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copy `Assignment/runs/e5_yolo11s_clahe_aug/weights/best.pt` from the team Drive
into that directory. Launch the app and open http://127.0.0.1:7860.

```powershell
.\.venv\Scripts\python.exe app.py --weights .\best.pt --device cpu
```

For an existing CUDA-enabled PyTorch environment, use `--device 0` for the first GPU.
When running from the project repository, `python prototype/app.py` looks for
`runs/e5_yolo11s_clahe_aug/weights/best.pt` by default.
The app checks the file against the SHA-256 recorded in the team's
[test summary](https://github.com/JunWei2769/campus-parking-detection/blob/main/docs/results/e5_yolo11s_clahe_aug/test_summary.json).
The checkpoint is loaded on the first detection request.

## Demo and check

1. Click **Load labeled sample** to load the parking image.
2. Click **Run detection** to display E5·11 predictions. Verify that the green
   and red boxes agree with the free and occupied cards. Compare the sample's
   predicted free count with its reference count and read the absolute error.
3. Click **View sample labels** to display the sample's human annotations.
   Expect **9 total, 3 free, 6 occupied, 66.7% occupancy**. This view works
   without the checkpoint and is explicitly marked as a reference.
4. Upload another parking image to run inference on it. The displayed occupancy
   uses detections that pass the internal confidence threshold of 0.10.
   The upload box asks for images under 300 KB. The app checks the original
   file before decoding and blocks detection at 330,000 bytes or larger.

## Implementation

The app applies CLAHE on LAB luminance with clip limit 2.0 and an 8×8 grid.
Ultralytics predicts at input size 960 with an internal confidence threshold of 0.10,
IoU 0.70 for non-maximum suppression, and a maximum of 300 detections.
The training augmentation stays in training. The app draws predictions in
original image coordinates. Timing is Ultralytics' model inference time,
excluding upload, CLAHE, and rendering.

The bundled image is the first panel cropped from the project’s
[CNR-EXT preprocessing figure](https://github.com/JunWei2769/campus-parking-detection/blob/main/docs/preprocessing/pipeline/cnr_test_overcast_pipeline.jpg).
Its matching YOLO labels come from the
[original test annotation](https://github.com/JunWei2769/campus-parking-detection/blob/main/dataset_final/labels/test/0000008_OVERCAST_2015-11-25_camera2_2015-11-25_1314.txt).
The cropped panel has been resized and JPEG-compressed in the source figure.
It is suitable for a UI demo. To reproduce evaluation metrics, use the full
test split and the original test notebook.
