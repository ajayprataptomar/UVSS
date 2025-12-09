# UVSS Image Stitching Script

A Python script that intelligently stitches consecutive image frames into a panoramic image using camera calibration, adaptive motion filtering, and seam-based blending.

## Overview

This script processes a sequence of overlapping images to create a seamless panoramic result. It handles:
- Fisheye lens distortion correction (if calibration data is provided)
- Adaptive motion filtering for duplicate frame removal
- Seam-based blending for clean transitions between strips

## Requirements

- Python 3.7+
- OpenCV (`cv2`)
- NumPy

Install dependencies:
```bash
pip install opencv-python numpy
```

## Prerequisites

Before running the script, ensure you have:

1.  **Input images** in the `images/` folder (JPG format, sorted by sequence).
2.  **Optional: Camera calibration file** (`calibration_values.npz`) containing `K` (intrinsic matrix) and `D` (distortion coefficients) if fisheye correction is needed.

## Usage

Tunable parameters are located in `config.py`. Modify this file to adjust processing settings.

```bash
python3 stitching.py
```

### What it does:

1.  **Loads configuration** from `config.py`.
2.  **Loads and preprocesses strips** from the `cropped/` folder.
3.  **Filters frames** based on content difference.
4.  **Builds panorama** using seam-based blending.
5.  **Outputs** the final panorama to the `output_configs/` directory with a dynamically generated filename.

## Configuration (`config.py`)

All tunable parameters for the stitching process are centralized in `config.py`. This includes:

-   **File Paths**: `SOURCE_FOLDER`, `CROP_FOLDER`, `CALIBRATION_FILE`
-   **Processing Flags**: `USE_MULTIPROCESSING`
-   **Image Preprocessing**: `TARGET_WIDTH`, `TARGET_HEIGHT`, `CROP_RECTANGLE`, `STRIP_CROP_LEFT`, `STRIP_CROP_RIGHT`, `VERTICAL_CROP_TOP`, `VERTICAL_CROP_BOTTOM`
-   **Feature Detection and Matching**: `ORB_FEATURES`, `LOWE_RATIO_THRESH`, `RANSAC_REPROJ_THRESH`
-   **Stitching**: `STITCHING_DIRECTION`
-   **Post-processing**: `BRIGHTNESS_ADJUSTMENT`, `CONTRAST_ADJUSTMENT`, `SATURATION_ADJUSTMENT`

**To modify parameters**, simply edit the corresponding values in `config.py`.

## Output Management (`output_configs/`)

All generated stitched images and the `config.py` file used to produce them are saved in the `output_configs/` directory.

### Output Naming Convention

Output files are named dynamically to reflect the key tunable parameters used for their generation. This ensures traceability and reproducibility.

**Example Filename:**
`stitched_SCL15_SCR15_VCT0.16_VCB0.2_OF2000_LRT0.7_RRT5.0.jpg`

A corresponding configuration file, e.g., `config_SCL15_SCR15_VCT0.16_VCB0.2_OF2000_LRT0.7_RRT5.0.py`, is also saved, containing the exact `config.py` content used for that specific run.

### Tracking Configurations

The `output_configs/README.md` file within this directory provides a log of all generated outputs and the specific parameter configurations used for each.

## Technical Details

### Seam-Based Blending
Uses optimal seam finding in overlap regions to create clean, artifact-free transitions between image strips. Each pixel in the final panorama comes from exactly one source strip, avoiding blurring.

### Perceptual Difference Filtering
Removes duplicate or highly similar frames by computing normalized differences, ensuring only unique visual information is stitched.

## Author Notes

This script is optimized for vehicle camera footage stitching. Adjustments may be needed for different camera types or scenarios.