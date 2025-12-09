#!/usr/bin/env python3
"""
UVSS Strip Stitcher - Seam-Based Approach

Uses optimal seam finding in overlap regions for clean transitions.
Each pixel comes from exactly one source strip - no blurring.
"""

import cv2
import numpy as np
import os
from multiprocessing import Pool
from glob import glob
import config

# =============================================================================
# CONFIGURATION
# =============================================================================
INPUT_FOLDER = config.CROP_FOLDER
OUTPUT_FILE = config.OUTPUT_IMAGE_NAME

# Strip preprocessing
STRIP_CROP_LEFT = config.STRIP_CROP_LEFT
STRIP_CROP_RIGHT = config.STRIP_CROP_RIGHT

# Vertical cropping - focus on vehicle, remove background more aggressively
VERTICAL_CROP_TOP = config.VERTICAL_CROP_TOP
VERTICAL_CROP_BOTTOM = config.VERTICAL_CROP_BOTTOM


def load_strip(path):
    """Load and preprocess a single strip."""
    img = cv2.imread(path)
    if img is None:
        return None

    h, w = img.shape[:2]

    # Crop horizontal edges
    x1 = STRIP_CROP_LEFT
    x2 = w - STRIP_CROP_RIGHT
    if x2 <= x1:
        return None
    img = img[:, x1:x2]

    # Crop vertical
    h = img.shape[0]
    y1 = int(h * VERTICAL_CROP_TOP)
    y2 = h - int(h * VERTICAL_CROP_BOTTOM)
    if y2 <= y1:
        return None
    img = img[y1:y2, :]

    return img


def find_shift_ssd(panorama, new_strip, search_range=(8, 25)):
    """Find shift between panorama's right edge and new strip."""
    h = min(panorama.shape[0], new_strip.shape[0])
    strip_w = new_strip.shape[1]

    y1, y2 = int(h * 0.25), int(h * 0.75)

    # Take right edge of panorama (same width as strip)
    pan_edge = panorama[y1:y2, -strip_w:]
    strip_region = new_strip[y1:y2, :]

    g1 = cv2.cvtColor(pan_edge, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(strip_region, cv2.COLOR_BGR2GRAY).astype(np.float32)

    best_shift = search_range[0]
    best_score = float('inf')

    for shift in range(search_range[0], min(search_range[1] + 1, strip_w - 10)):
        overlap = strip_w - shift
        if overlap < 10:
            continue

        r1 = g1[:, -overlap:]
        r2 = g2[:, :overlap]

        if r1.shape != r2.shape:
            continue

        ssd = np.mean((r1 - r2) ** 2)
        if ssd < best_score:
            best_score = ssd
            best_shift = shift

    return best_shift


def find_optimal_seam(img1_overlap, img2_overlap):
    """
    Find optimal vertical seam through overlap region using dynamic programming.
    Returns: array of x-coordinates for each row indicating seam position.
    """
    h, w = img1_overlap.shape[:2]

    # Compute difference/cost image
    g1 = cv2.cvtColor(img1_overlap, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(img2_overlap, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Cost is absolute difference
    cost = np.abs(g1 - g2)

    # Add gradient cost to prefer seams at edges
    grad1 = cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3)
    grad2 = cv2.Sobel(g2, cv2.CV_32F, 1, 0, ksize=3)
    cost += 0.5 * (np.abs(grad1) + np.abs(grad2))

    # Dynamic programming to find minimum cost path
    dp = np.full((h, w), float('inf'), dtype=np.float32)
    dp[0, :] = cost[0, :]

    for y in range(1, h):
        for x in range(w):
            dp[y, x] = cost[y, x] + min(
                dp[y-1, max(0, x-1)],
                dp[y-1, x],
                dp[y-1, min(w-1, x+1)]
            )

    # Backtrack to find seam
    seam = np.zeros(h, dtype=np.int32)
    seam[h-1] = np.argmin(dp[h-1, :])

    for y in range(h-2, -1, -1):
        x = seam[y+1]
        candidates = [max(0, x-1), x, min(w-1, x+1)]
        seam[y] = candidates[np.argmin([dp[y, c] for c in candidates])]

    return seam


def blend_with_seam(panorama, new_strip, shift):
    """Blend panorama with new strip using optimal seam in overlap region."""
    h = min(panorama.shape[0], new_strip.shape[0])
    panorama = panorama[:h]
    new_strip = new_strip[:h]

    pan_w = panorama.shape[1]
    strip_w = new_strip.shape[1]

    # Overlap is: strip_w - shift (new content = shift pixels)
    overlap = strip_w - shift

    if overlap <= 5 or overlap > strip_w:
        # No meaningful overlap, just append new content
        new_content = new_strip[:, max(0, overlap):]
        return np.concatenate([panorama, new_content], axis=1)

    overlap = min(overlap, strip_w)

    # Get overlap regions
    pan_overlap = panorama[:, -overlap:]
    strip_overlap = new_strip[:, :overlap]

    # Find optimal seam
    seam = find_optimal_seam(pan_overlap, strip_overlap)

    # New content from strip (right part that doesn't overlap)
    new_content = new_strip[:, overlap:]

    # Create blended overlap region with feathering around seam
    blended_overlap = np.zeros((h, overlap, 3), dtype=np.float32)
    feather_width = 3  # Pixels to feather on each side of seam

    for y in range(h):
        seam_x = min(max(seam[y], feather_width), overlap - feather_width - 1)

        # Hard copy far from seam
        blended_overlap[y, :max(0, seam_x - feather_width)] = pan_overlap[y, :max(0, seam_x - feather_width)]
        blended_overlap[y, seam_x + feather_width:] = strip_overlap[y, seam_x + feather_width:]

        # Feathered blend near seam
        for dx in range(-feather_width, feather_width + 1):
            x = seam_x + dx
            if 0 <= x < overlap:
                alpha = (dx + feather_width) / (2 * feather_width)  # 0 to 1
                blended_overlap[y, x] = (1 - alpha) * pan_overlap[y, x] + alpha * strip_overlap[y, x]

    blended_overlap = np.clip(blended_overlap, 0, 255).astype(np.uint8)

    # Build result: panorama (without overlap) + blended overlap + new content
    result = np.concatenate([
        panorama[:, :-overlap],
        blended_overlap,
        new_content
    ], axis=1)

    return result


def normalize_brightness(img, reference):
    """Match brightness of img to reference."""
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB).astype(np.float32)

    img_mean = img_lab[:, :, 0].mean()
    ref_mean = ref_lab[:, :, 0].mean()

    if img_mean > 5:
        ratio = ref_mean / img_mean
        ratio = np.clip(ratio, 0.75, 1.33)
        img_lab[:, :, 0] = np.clip(img_lab[:, :, 0] * ratio, 0, 255)

    return cv2.cvtColor(img_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def compute_difference(f1, f2):
    """Compute normalized difference."""
    h = min(f1.shape[0], f2.shape[0])
    w = min(f1.shape[1], f2.shape[1])
    g1 = cv2.cvtColor(f1[:h, :w], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(f2[:h, :w], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.abs(g1 - g2).mean() / 255.0


def main():
    print("=" * 70)
    print("UVSS Strip Stitcher - Seam-Based")
    print("=" * 70)

    # Load strips
    paths = sorted(glob(os.path.join(INPUT_FOLDER, "cropped_*.jpg")))
    if not paths:
        raise FileNotFoundError(f"No images in '{INPUT_FOLDER}'")

    print(f"\n[1/4] Loading {len(paths)} strips...")
    strips = []
    for p in paths:
        s = load_strip(p)
        if s is not None:
            strips.append(s)
    print(f"      Loaded {len(strips)} strips")

    # Normalize heights and widths
    target_h = min(s.shape[0] for s in strips)
    target_w = min(s.shape[1] for s in strips)
    strips = [s[:target_h, :target_w] for s in strips]
    print(f"      Strip dimensions: {target_w}w x {target_h}h")

    # Filter duplicates
    print(f"\n[2/4] Filtering duplicates...")
    filtered = [strips[0]]
    for i in range(1, len(strips)):
        diff = compute_difference(filtered[-1], strips[i])
        if diff > 0.01:
            filtered.append(strips[i])
    print(f"      Kept {len(filtered)}/{len(strips)} unique frames")
    strips = filtered

    # Build panorama
    print(f"\n[3/4] Building panorama with seam-based blending...")
    panorama = strips[0].copy()
    shifts = []

    for i in range(1, len(strips)):
        # Normalize brightness
        strips[i] = normalize_brightness(strips[i], panorama[:, -50:])

        # Find optimal shift
        shift = find_shift_ssd(panorama, strips[i])
        shifts.append(shift)

        # Blend with seam
        panorama = blend_with_seam(panorama, strips[i], shift)

        if (i + 1) % 10 == 0:
            print(f"    Processed {i+1}/{len(strips)}, width: {panorama.shape[1]}px")

    if shifts:
        print(f"      Shift range: {min(shifts)}-{max(shifts)}px")
        print(f"      Average: {sum(shifts)/len(shifts):.1f}px")

    # Post-processing
    print(f"\n[4/4] Post-processing...")
    panorama = cv2.bilateralFilter(panorama, 5, 25, 25)

    # Save
    # Generate dynamic filename
    output_filename = (
        f"stitched_SCL{config.STRIP_CROP_LEFT}_SCR{config.STRIP_CROP_RIGHT}_"
        f"VCT{config.VERTICAL_CROP_TOP}_VCB{config.VERTICAL_CROP_BOTTOM}_"
        f"OF{config.ORB_FEATURES}_LRT{config.LOWE_RATIO_THRESH}_RRT{config.RANSAC_REPROJ_THRESH}.jpg"
    )
    output_path = os.path.join("output_configs", output_filename)
    
    cv2.imwrite(output_path, panorama, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # Save a copy of the config.py used for this run
    config_filename = (
        f"config_SCL{config.STRIP_CROP_LEFT}_SCR{config.STRIP_CROP_RIGHT}_"
        f"VCT{config.VERTICAL_CROP_TOP}_VCB{config.VERTICAL_CROP_BOTTOM}_"
        f"OF{config.ORB_FEATURES}_LRT{config.LOWE_RATIO_THRESH}_RRT{config.RANSAC_REPROJ_THRESH}.py"
    )
    config_path = os.path.join("output_configs", config_filename)
    with open("config.py", "r") as f_in:
        config_content = f_in.read()
    with open(config_path, "w") as f_out:
        f_out.write(config_content)

    print(f"\n{'=' * 70}")
    print(f"SUCCESS: {output_path}")
    print(f"Config saved: {config_path}")
    print(f"Final size: {panorama.shape[1]} x {panorama.shape[0]}px")
    print("=" * 70)


if __name__ == "__main__":
    main()
