# Droplet Complete Analysis

Python desktop app for analysing a droplet resting on a surface from a sequence of photos taken at regular intervals (e.g. during evaporation). For each image it segments the droplet, measures its geometry, and produces an annotated video plus a CSV with the measurements. Optionally, it syncs the images with a balance (scale) log to compare mass and volume over time.

## Features

- **Graphical interface (Tkinter)** with image browser, live preview and a side-by-side view of the original and processed image.
- **Image adjustments** before processing: brightness, exposure, contrast and shadows.
- **Crop selection** with the mouse to focus on the droplet.
- **Droplet segmentation** by comparing each image with a *base image* (the surface without the droplet), followed by thresholding, blur and morphological operations.
- **Measurements per image:**
  - volume (µL), computed by revolving the droplet profile (Pappus–Guldinus theorem)
  - surface area in contact with air (mm²) and base area
  - base length and maximum height (mm)
  - form factor
  - concentration, estimated from the volume change and the initial concentration
- **Balance data (optional):** reads a CSV from a scale and matches each image to the closest mass reading by timestamp, then plots mass vs. volume.
- **Outputs:** annotated video (`.mp4`) and measurements spreadsheet (`.csv`).

## How it works

1. Load a folder of sequential images and a base image of the empty surface.
2. Crop the region of interest and adjust the image until the droplet stands out clearly.
3. For each image, the program subtracts the base image, isolates the droplet contour, and computes the measurements using the pixel-to-mm calibration.
4. Each frame is annotated with the results and assembled into a video.

## Requirements

- Python 3.8+
- Packages: `opencv-python`, `numpy`, `pandas`, `matplotlib`, `pillow`

```bash
pip install opencv-python numpy pandas matplotlib pillow
```

## Usage

```bash
python main.py
```

1. **Select file:** choose the folder with the sequential images (`.jpg`, `.png`, `.tif`).
2. **Select base image:** choose the photo of the surface without the droplet.
3. **Select balance data file** *(optional)*: choose the scale's CSV log.
4. **Define the crop:** drag a rectangle around the droplet.
5. Adjust the sliders and use **Show processed image** to check the segmentation.
6. Click **Process and generate video**.

Results are saved in the `output/` folder:
- `processed_droplet_video.mp4`
- `droplet_measurements.csv`

### File formats

- **Image names** must contain the capture date and time, as `dd-mm-yyyy hh_mm_ss.ext` (e.g. `17-07-2025 10_02_29.jpg`). This is used to sync with the balance data.
- **Balance CSV:** `;` separator, decimal comma, 8 header lines, with date (`dd/mm/yyyy`) and time (`hh:mm:ss`) in the first two columns and the mass (g) in the fourth.

## Configuration

Calibration and processing parameters are in `config/settings.py`:

| Parameter | Description |
|---|---|
| `PX_PER_MM` | image calibration (pixels per millimetre) |
| `INITIAL_CONC` | initial concentration of the droplet (%) |
| `VIDEO_FPS` | frame rate of the output video |
| `THRESHOLD_VALUE_DIFFERENCE` | threshold used to separate the droplet from the background |
| `KERNEL_BLUR_SIZE`, `KERNEL_MORPH_SIZE` | filter sizes for noise removal |

> Set `PX_PER_MM` for your own camera setup (e.g. by photographing a ruler), otherwise volumes and areas will be wrong.

## Project structure

```
main.py                    entry point
config/settings.py         calibration and default parameters
gui/                       main window and image editor
processing/                segmentation, measurements, image adjustments, video and CSV utilities
```
