# UVSS Output Configuration Log

This directory contains UVSS stitching outputs, with filenames reflecting the tunable parameters used for their generation. This README tracks the mapping between parameter values and the generated outputs.

## Current Tunable Parameters (from `config.py`)

| Parameter Name          | Value       | Description                                                 |
| :---------------------- | :---------- | :---------------------------------------------------------- |
| `SOURCE_FOLDER`         | 'images'    | Input folder for raw image frames.                          |
| `CROP_FOLDER`           | 'cropped'   | Output folder for pre-processed (cropped) image strips.     |
| `OUTPUT_IMAGE_NAME`     | 'stitched_output.jpg' | Default name for the final stitched image.                  |
| `FINAL_OUTPUT_IMAGE_NAME` | 'final_corrected.jpg' | Default name for the final corrected image.                 |
| `CALIBRATION_FILE`      | 'calibration_values.npz' | File containing camera calibration data.                    |
| `USE_MULTIPROCESSING`   | True        | Whether to use multiprocessing for image loading.           |
| `TARGET_WIDTH`          | 1920        | Target width for image resizing.                            |
| `TARGET_HEIGHT`         | 1080        | Target height for image resizing.                           |
| `CROP_RECTANGLE`        | (0, 0, 1920, 1080) | Coordinates for initial image cropping.                     |
| `STRIP_CROP_LEFT`       | 15          | Pixels to crop from the left of each strip.                 |
| `STRIP_CROP_RIGHT`      | 15          | Pixels to crop from the right of each strip.                |
| `VERTICAL_CROP_TOP`     | 0.16        | Proportion of image height to crop from the top.            |
| `VERTICAL_CROP_BOTTOM`  | 0.20        | Proportion of image height to crop from the bottom.         |
| `ORB_FEATURES`          | 2000        | Number of ORB features to detect for matching.              |
| `LOWE_RATIO_THRESH`     | 0.7         | Threshold for Lowe's ratio test in feature matching.        |
| `RANSAC_REPROJ_THRESH`  | 5.0         | RANSAC reprojection threshold for homography estimation.    |
| `STITCHING_DIRECTION`   | 'horizontal' | Direction of image stitching ('horizontal' or 'vertical').  |
| `BRIGHTNESS_ADJUSTMENT` | 1.0         | Multiplier for brightness adjustment (1.0 = no change).     |
| `CONTRAST_ADJUSTMENT`   | 1.0         | Multiplier for contrast adjustment (1.0 = no change).       |
| `SATURATION_ADJUSTMENT` | 1.0         | Multiplier for saturation adjustment (1.0 = no change).     |

## Output Naming Convention

Generated output images and their corresponding configuration files will be named using a pattern that includes key tunable parameters. This allows for easy identification and reproduction of results.

**Filename Pattern:**

`stitched_SCL<STRIP_CROP_LEFT>_SCR<STRIP_CROP_RIGHT>_VCT<VERTICAL_CROP_TOP>_VCB<VERTICAL_CROP_BOTTOM>_OF<ORB_FEATURES>_LRT<LOWE_RATIO_THRESH>_RRT<RANSAC_REPROJ_THRESH>.jpg`

Where:
- `SCL`: `STRIP_CROP_LEFT`
- `SCR`: `STRIP_CROP_RIGHT`
- `VCT`: `VERTICAL_CROP_TOP`
- `VCB`: `VERTICAL_CROP_BOTTOM`
- `OF`: `ORB_FEATURES`
- `LRT`: `LOWE_RATIO_THRESH`
- `RRT`: `RANSAC_REPROJ_THRESH`

For example, an output file named `stitched_SCL15_SCR15_VCT0.16_VCB0.20_OF2000_LRT0.7_RRT5.0.jpg` would indicate the use of the default parameters for these values.

A corresponding `config_SCL15_SCR15_VCT0.16_VCB0.20_OF2000_LRT0.7_RRT5.0.py` file will also be saved alongside the image, containing the exact `config.py` content used for that specific run.

## Used Parameter Configurations

This section provides a log of the parameter configurations that have been used to generate outputs. Each entry corresponds to a generated image and its associated configuration file.

| `STRIP_CROP_LEFT` | `STRIP_CROP_RIGHT` | `VERTICAL_CROP_TOP` | `VERTICAL_CROP_BOTTOM` | `ORB_FEATURES` | `LOWE_RATIO_THRESH` | `RANSAC_REPROJ_THRESH` | Output File |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 15   | 15   | 0.16 | 0.2  | 2000 | 0.7  | 5.0  | [stitched_SCL15_SCR15_VCT0.16_VCB0.2_OF2000_LRT0.7_RRT5.0.jpg](stitched_SCL15_SCR15_VCT0.16_VCB0.2_OF2000_LRT0.7_RRT5.0.jpg) |