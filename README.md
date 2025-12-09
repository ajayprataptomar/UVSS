# Image Stitching Script (stiching2.py)

A Python script that intelligently stitches consecutive image frames into a panoramic image using camera calibration, adaptive motion filtering, and feather blending.

## Overview

This script processes a sequence of overlapping images to create a seamless panoramic result. It handles:
- Fisheye lens distortion correction
- Perspective and skew transformation
- Smart duplicate frame removal using perceptual hashing
- Motion-aware frame filtering
- Feather-blended image stitching

## Requirements

- Python 3.7+
- OpenCV (`cv2`)
- NumPy

Install dependencies:
```bash
pip install opencv-python numpy
```

## Prerequisites

Before running the script, you need:

1. **Input images** in the `images/` folder (JPG format, sorted by sequence)
2. **Camera calibration file** (`calibration_values.npz`) containing:
   - `K`: Camera intrinsic matrix
   - `D`: Distortion coefficients
   - `angle`: Rotation angle
   - `scale`: Scale factor
   - `skewx`, `skewy`: Perspective skew parameters

## Usage

```bash
python3 stiching2.py
```

### What it does:

1. **Loads calibration** from `calibration_values.npz`
2. **Filters frames** using perceptual hashing and adaptive thresholding
3. **Processes images**:
   - Applies rotation and perspective transform
   - Removes fisheye distortion
   - Crops black borders
4. **Stitches frames** with feather blending
5. **Outputs** final panorama to `stitched_result_final_25.jpg`

## Configuration

Edit these variables in the script to customize:

```python
input_folder = "images"                    # Input image directory
output_folder = "cropped"                  # Output cropped images
stitched_output = "stitched_result_final_25.jpg"  # Final output filename
```

## Key Functions

### `phash(image, size=16)`
Computes a 16x16 perceptual hash using DCT (Discrete Cosine Transform) to identify duplicate or similar frames.

### `hash_diff(h1, h2)`
Calculates the Hamming distance between two perceptual hashes as a normalized difference (0-1).

### `adaptive_threshold(prev_img, curr_img, base_thresh=0.015)`
Dynamically adjusts the duplicate detection threshold based on motion level between frames:
- Higher motion → higher threshold (keep more frames)
- Lower motion → lower threshold (remove duplicates)

### `apply_transform(image)`
Applies the full image transformation pipeline:
1. Rotation and scale
2. Perspective transform (skew correction)
3. Fisheye lens undistortion

### `crop_black_borders(image)`
Removes black borders created by the transformation and undistortion processes.

### `blend_images(img1, img2, overlap=14)`
Blends two overlapping images using feather blending:
- Uses cosine-weighted alpha curve for smooth transitions
- Overlap region (default 14 pixels) is blended smoothly
- Produces seamless panorama without visible seams

## Output

The script generates:

- **`cropped/` folder**: Individual processed frames (cropped_000.jpg, cropped_001.jpg, etc.)
- **`stitched_result_final_25.jpg`**: Final stitched panoramic image

## Example Output

```
Loaded calibration:
  Angle=2.5, Scale=1.0, SkewX=0.1, SkewY=0.05
Frame 1: phash_diff=0.1234, motion=0.0450, threshold=0.0142
Frame 2: phash_diff=0.0089, motion=0.0025, threshold=0.0150
Skipped duplicate/static frame: images/frame_002.jpg
...
Kept 38 / 50 unique frames (motion-aware filtering)
Saved corrected: cropped/cropped_000.jpg
...
Final stitched image saved as: stitched_result_final_25.jpg
```

## Parameters Explained

| Parameter | Default | Description |
|-----------|---------|-------------|
| `base_thresh` | 0.015 | Base perceptual hash difference threshold |
| `motion_level` | 0.02 | Maximum motion level to skip frame |
| `overlap` | 14 | Pixels of overlap for blending |
| `margin` | 3 | Border margin when cropping black edges |

## Tuning Tips

### For better stitching quality:
- Increase `overlap` value (use 20-30 for more blending)
- Ensure images have 20-50% overlap between frames
- Check calibration parameters are accurate

### For faster processing:
- Decrease `overlap` value
- Reduce input image resolution
- Filter out more frames (lower `base_thresh`)

### For different motion scenarios:
- Static scenes: Lower `base_thresh` to remove duplicates
- Fast motion: Raise `base_thresh` to keep more frames
- Adjust `motion_level` threshold accordingly

## Troubleshooting

| Issue | Solution |
|-------|----------|
| FileNotFoundError: calibration_values.npz | Generate calibration file first using calibration tool |
| No images found | Place JPG images in `images/` folder |
| Poor stitching quality | Check frame overlap, verify calibration, increase `overlap` parameter |
| Visible seams in output | Increase `overlap` value for more blending |
| Black borders in output | Adjust `margin` parameter in `crop_black_borders()` |

## Technical Details

### Perceptual Hashing
Uses DCT-based hashing to create image fingerprints that are robust to minor variations while detecting significant changes.

### Adaptive Thresholding
Automatically adjusts duplicate detection sensitivity based on inter-frame motion, preventing loss of important frames during fast motion while eliminating true duplicates.

### Feather Blending
Uses cosine-weighted alpha curves in the overlap region for mathematically smooth transitions without visible blending artifacts.

## Performance Notes

- Processing time depends on image count and resolution
- Memory usage scales with image dimensions and overlap size
- Output quality improves with calibration accuracy

## Author Notes

This script is optimized for vehicle camera footage stitching with fisheye lens correction. It may need adjustment for other camera types or scenarios.
