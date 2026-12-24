# Automatic Phone-Screen Detection and Perspective Rectification

An OpenCV application that automatically locates a display in a phone photograph and rectifies it to a standard `4:3` image without manual corner clicking or hard-coded coordinates.

## Features

- Generates candidate screen regions from adaptive edges, brightness thresholds, and boundary features.
- Fits candidate convex quadrilaterals and filters them by area, fill ratio, rectilinearity, internal brightness, and border contrast.
- Computes a four-point homography and applies one high-quality perspective warp.
- Supports optional checkerboard camera calibration and lens-distortion correction.
- Writes debug masks, detected quadrilateral, homography matrix, and the rectified result.

## Demo

![Rectified sample](sample/rectified.png)

The sample input is `sample/input.jpg`, a generic 4096 x 3072 capture of a display showing "NO SIGNAL".

## Recorded Result

- Input resolution: `4096 x 3072`
- Output resolution: `1600 x 1200`, aspect ratio `4:3`
- Approximate processing time on the original test machine: `1.3 s`

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r screen_rectifier\requirements.txt
```

## Usage

```powershell
python screen_rectifier\main.py sample\input.jpg --debug
```

Results are written to `output/`:

- `rectified.png`
- `detected_screen.png`
- `homography.txt`
- debug masks under `output/masks/`

Optional calibration:

```powershell
python screen_rectifier\calibrate_camera.py calibration_photos --columns 9 --rows 6
python screen_rectifier\main.py sample\input.jpg --camera camera_calibration.npz --debug
```

## Notes

- If segmentation fails, the program raises an error rather than silently falling back to manual clicks.
- The detector expects the complete screen boundary to be visible and sufficiently contrasted from its surroundings.
- For a different capture setup, collect representative samples and tune detector weights instead of hard-coding corners.
