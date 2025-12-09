#!/usr/bin/env python3
"""
UVSS Stitching - Pre-calibration approach
Stitch raw frames first (where motion is horizontal), then apply calibration.
"""

import cv2
import numpy as np
import os
from glob import glob

INPUT_FOLDER = "images"

def load_calibration(calib_file="calibration_values.npz"):
    calib = np.load(calib_file)
    return {
        'K': calib["K"], 'D': calib["D"],
        'angle': float(calib["angle"]), 'scale': float(calib["scale"]),
        'skewx': float(calib["skewx"]), 'skewy': float(calib["skewy"])
    }

def apply_calibration(image, calib):
    """Apply full calibration transform."""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, calib['angle'], calib['scale'])
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    skewx, skewy = calib['skewx'], calib['skewy']
    src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    dst = np.float32([[skewx*50, skewy*50], [w-skewx*50, -skewy*50],
                      [-skewx*50, h+skewy*50], [w+skewx*50, h-skewy*50]])
    P = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(rotated, P, (w, h), borderMode=cv2.BORDER_CONSTANT)
    return cv2.fisheye.undistortImage(warped, calib['K'], calib['D'], Knew=calib['K'])

def find_bounds(image, threshold=30):
    """Find illuminated region bounds."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    coords = cv2.findNonZero(mask)
    if coords is None:
        return 0, 0, image.shape[1], image.shape[0]
    return cv2.boundingRect(coords)

def measure_horizontal_shift(gray1, gray2, search_range=100):
    """Measure horizontal shift between two raw frames using template matching."""
    h = min(gray1.shape[0], gray2.shape[0])
    w = min(gray1.shape[1], gray2.shape[1])

    # Use center portion for matching
    margin_y = int(h * 0.3)
    g1 = gray1[margin_y:h-margin_y, :]
    g2 = gray2[margin_y:h-margin_y, :]

    # Template from left side of g2
    template_w = min(100, w // 4)
    template = g2[:, :template_w].astype(np.float32)

    # Search in right portion of g1
    search_start = max(0, w - search_range - template_w)
    search = g1[:, search_start:].astype(np.float32)

    if search.shape[1] <= template_w:
        return 0, 0

    result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    # Overlap = how much template overlaps with search region
    overlap = search.shape[1] - max_loc[0]
    return overlap, max_val

def stitch_raw_then_transform(input_folder, output_path, calib):
    """
    Strategy: Stitch raw images horizontally first, then apply calibration.
    Raw images have clear horizontal motion that's easier to detect.
    """
    image_paths = sorted(glob(os.path.join(input_folder, "*.jpg")))
    if not image_paths:
        raise FileNotFoundError(f"No images in '{input_folder}'")

    print(f"Loading {len(image_paths)} raw frames...")

    # Load raw frames
    raw_frames = []
    for path in image_paths:
        img = cv2.imread(path)
        if img is not None:
            raw_frames.append(img)

    print(f"Loaded {len(raw_frames)} frames")

    # Find illuminated region in first frame to determine crop bounds
    x, y, w, h = find_bounds(raw_frames[0])
    print(f"Illuminated region: {w}x{h} at ({x},{y})")

    # Crop to illuminated region for all frames
    cropped = []
    for f in raw_frames:
        fx, fy, fw, fh = find_bounds(f)
        cropped.append(f[fy:fy+fh, fx:fx+fw])

    # Normalize heights
    heights = [c.shape[0] for c in cropped]
    target_h = int(np.median(heights))

    normalized = []
    for c in cropped:
        h = c.shape[0]
        if h > target_h:
            c = c[(h-target_h)//2:(h-target_h)//2+target_h]
        elif h < target_h:
            pad = (target_h - h) // 2
            c = cv2.copyMakeBorder(c, pad, target_h-h-pad, 0, 0, cv2.BORDER_REPLICATE)
        normalized.append(c)

    # Measure shifts between consecutive frames
    print("Measuring frame-to-frame shifts...")
    grays = [cv2.cvtColor(n, cv2.COLOR_BGR2GRAY) for n in normalized]

    shifts = [0]
    for i in range(1, len(grays)):
        overlap, conf = measure_horizontal_shift(grays[i-1], grays[i])
        shifts.append(overlap)
        if i < 10 or i >= len(grays) - 3:
            print(f"  Frame {i}: overlap={overlap}px, conf={conf:.3f}")

    avg_shift = np.mean([s for s in shifts if s > 10])
    print(f"Average overlap: {avg_shift:.1f}px")

    # Stitch with measured overlaps
    print("\nStitching raw frames...")
    result = normalized[0]

    for i in range(1, len(normalized)):
        frame = normalized[i]
        overlap = shifts[i]

        # Clamp overlap to reasonable values
        if overlap < 10 or overlap > frame.shape[1] - 20:
            overlap = int(avg_shift) if avg_shift > 10 else frame.shape[1] // 3

        # Simple hard-cut stitch at overlap midpoint
        cut = overlap // 2
        if cut > 0 and cut < frame.shape[1]:
            result = np.hstack([result[:, :-cut], frame[:, cut:]])
        else:
            result = np.hstack([result, frame])

    print(f"Raw stitched: {result.shape[1]}x{result.shape[0]}")

    # Now apply calibration to the stitched result
    print("\nApplying calibration transform...")
    final = apply_calibration(result, calib)

    # Crop to illuminated region of final result
    fx, fy, fw, fh = find_bounds(final)
    if fw > 0 and fh > 0:
        final = final[fy:fy+fh, fx:fx+fw]

    cv2.imwrite(output_path, final, [cv2.IMWRITE_JPEG_QUALITY, 98])
    print(f"Saved: {output_path} ({final.shape[1]}x{final.shape[0]})")
    return final

def stitch_post_calibration(input_folder, output_path, calib, strip_width=50):
    """
    Standard approach: calibrate each frame, then stitch.
    Uses fixed center strips without alignment (simplest, sharpest).
    """
    image_paths = sorted(glob(os.path.join(input_folder, "*.jpg")))
    print(f"Processing {len(image_paths)} frames...")

    strips = []
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue

        corrected = apply_calibration(img, calib)
        x, y, w, h = find_bounds(corrected)
        full = corrected[y:y+h, x:x+w]

        # Take center strip
        margin = (full.shape[1] - strip_width) // 2
        if margin > 0:
            strips.append(full[:, margin:margin+strip_width])
        else:
            strips.append(full)

    # Normalize heights
    heights = [s.shape[0] for s in strips]
    target_h = int(np.median(heights))

    normalized = []
    for s in strips:
        h = s.shape[0]
        if h > target_h:
            s = s[(h-target_h)//2:(h-target_h)//2+target_h]
        elif h < target_h:
            pad = (target_h - h) // 2
            s = cv2.copyMakeBorder(s, pad, target_h-h-pad, 0, 0, cv2.BORDER_REPLICATE)
        normalized.append(s)

    result = np.hstack(normalized)
    cv2.imwrite(output_path, result, [cv2.IMWRITE_JPEG_QUALITY, 98])
    print(f"Saved: {output_path} ({result.shape[1]}x{result.shape[0]})")
    return result

if __name__ == "__main__":
    print("=" * 60)
    print("UVSS Stitching Comparison")
    print("=" * 60)

    calib = load_calibration()
    print(f"Calibration: angle={calib['angle']}, scale={calib['scale']}")

    print("\n=== Method 1: Stitch Raw, Then Calibrate ===")
    stitch_raw_then_transform(INPUT_FOLDER, "stitched_raw_first.jpg", calib)

    print("\n=== Method 2: Calibrate, Then Stitch (50px centers) ===")
    stitch_post_calibration(INPUT_FOLDER, "stitched_calib_first.jpg", calib, strip_width=50)

    print("\n" + "=" * 60)
    print("Outputs:")
    print("  stitched_raw_first.jpg   - Raw stitch then calibrate")
    print("  stitched_calib_first.jpg - Calibrate then stitch")
    print("=" * 60)
