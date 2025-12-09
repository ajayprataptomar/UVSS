#!/usr/bin/env python3
"""
UVSS Strip Stitcher - Advanced, Motion-Based Approach

This script implements an intelligent, motion-aware stitching pipeline for UVSS
(Under-Vehicle Surveillance System) imagery. It uses optical flow to track
vehicle movement and a cumulative displacement filter to select only frames
that show new sections of the vehicle. This prevents the common issue of
vehicle repetition in the final panorama.

Key features:
- Optical Flow-Based Displacement Tracking
- Cumulative Displacement Filtering
- Feature-Based Dynamic Overlap Detection
- Seam-Based Blending for Clean Transitions
"""

import cv2
import numpy as np
import os
from glob import glob
import config

def calculate_displacement(prev_img, curr_img):
    """
    Calculates the horizontal displacement between two images using Lucas-Kanade
    optical flow.

    Args:
        prev_img (np.ndarray): The previous image (in grayscale).
        curr_img (np.ndarray): The current image (in grayscale).

    Returns:
        tuple: A tuple containing:
            - float: The median horizontal displacement in pixels.
            - float: The confidence of the tracking (0 to 1).
    """
    # Define ROI to focus on the vehicle (20% to 80% of height)
    h, w = prev_img.shape
    roi_y1, roi_y2 = int(h * 0.2), int(h * 0.8)

    # Find good features to track in the previous image's ROI
    p0 = cv2.goodFeaturesToTrack(
        prev_img[roi_y1:roi_y2, :],
        maxCorners=200,
        qualityLevel=0.01,
        minDistance=10,
        blockSize=7
    )

    if p0 is None:
        return 0, 0

    # Adjust feature coordinates to be relative to the full image
    p0[:, :, 1] += roi_y1

    # Calculate optical flow
    p1, st, err = cv2.calcOpticalFlowPyrLK(
        prev_img,
        curr_img,
        p0,
        None,
        winSize=config.LK_WIN_SIZE,
        maxLevel=config.LK_MAX_LEVEL
    )

    # Select good points
    good_new = p1[st == 1]
    good_old = p0[st == 1]

    if len(good_new) < 5:
        return 0, 0

    # Calculate displacement
    displacements = good_new - good_old
    dx = displacements[:, 0]
    
    # Calculate confidence based on the number of tracked points
    confidence = len(good_new) / len(p0)

    return np.median(dx), confidence

def phash(image, size=16):
    """
    Computes a perceptual hash of an image.

    Args:
        image (np.ndarray): The input image.
        size (int): The size of the hash.

    Returns:
        np.ndarray: The perceptual hash.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    dct_low_freq = dct[:8, :8]
    median = np.median(dct_low_freq)
    hash_bits = (dct_low_freq > median).flatten()
    return hash_bits

def hash_diff(h1, h2):
    """
    Calculates the normalized difference between two perceptual hashes.

    Args:
        h1 (np.ndarray): The first hash.
        h2 (np.ndarray): The second hash.

    Returns:
        float: The normalized difference (0 to 1).
    """
    return np.count_nonzero(h1 != h2) / len(h1)


def detect_overlap(img1, img2):
    """
    Detects the horizontal overlap between two images using ORB features and
    RANSAC homography.

    Args:
        img1 (np.ndarray): The first image.
        img2 (np.ndarray): The second image.

    Returns:
        int: The detected overlap in pixels, or a default value if detection fails.
    """
    orb = cv2.ORB_create(
        nfeatures=config.ORB_FEATURES,
        scaleFactor=config.SCALE_FACTOR,
        nlevels=config.N_LEVELS
    )
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return config.DEFAULT_OVERLAP

    # Use FLANN-based matcher
    FLANN_INDEX_LSH = 6
    index_params = dict(algorithm=FLANN_INDEX_LSH,
                        table_number=6,
                        key_size=12,
                        multi_probe_level=1)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)

    # Apply Lowe's ratio test
    good_matches = []
    for match in matches:
        if len(match) == 2:
            m, n = match
            if m.distance < config.LOWE_RATIO_THRESH * n.distance:
                good_matches.append(m)

    if len(good_matches) > 10:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        
        if M is not None:
            # Calculate overlap from the homography matrix
            return int(img1.shape[1] - M[0, 2])

    return config.DEFAULT_OVERLAP
    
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

def blend_with_seam(panorama, new_strip, overlap):
    """
    Blends a new strip into a panorama using an optimal seam in the overlap
    region.

    Args:
        panorama (np.ndarray): The current panorama.
        new_strip (np.ndarray): The new strip to add.
        overlap (int): The width of the overlap region in pixels.

    Returns:
        np.ndarray: The updated panorama.
    """
    h = min(panorama.shape[0], new_strip.shape[0])
    panorama = panorama[:h]
    new_strip = new_strip[:h]
    
    overlap = min(overlap, new_strip.shape[1])

    if overlap <= 5:
        return np.concatenate([panorama, new_strip[:,-int(new_strip.shape[1]-overlap):]], axis=1)

    pan_overlap = panorama[:, -overlap:]
    strip_overlap = new_strip[:, :overlap]

    seam = find_optimal_seam(pan_overlap, strip_overlap)

    # Create the blended overlap region
    blended_overlap = np.zeros_like(pan_overlap, dtype=np.float32)
    for y in range(h):
        seam_x = seam[y]
        blended_overlap[y, :seam_x] = pan_overlap[y, :seam_x]
        blended_overlap[y, seam_x:] = strip_overlap[y, seam_x:]

    blended_overlap = np.clip(blended_overlap, 0, 255).astype(np.uint8)

    # Combine parts to form the new panorama
    new_panorama = np.concatenate([
        panorama[:, :-overlap],
        blended_overlap,
        new_strip[:, overlap:]
    ], axis=1)

    return new_panorama

def main():
    """Main function to run the stitching pipeline."""
    print("=" * 70)
    print("UVSS Strip Stitcher - Advanced, Motion-Based")
    print("=" * 70)

    # Load all strip paths
    paths = sorted(glob(os.path.join(config.CROP_FOLDER, "cropped_*.jpg")))
    if not paths:
        raise FileNotFoundError(f"No images found in '{config.CROP_FOLDER}'")

    print(f"\n[1/4] Loading and preprocessing {len(paths)} strips...")
    strips = [cv2.imread(p) for p in paths]
    strips = [s for s in strips if s is not None]

    # Normalize heights and widths
    target_h = min(s.shape[0] for s in strips)
    target_w = min(s.shape[1] for s in strips)
    strips = [s[:target_h, :target_w] for s in strips]
    print(f"      Loaded {len(strips)} strips")
    print(f"      Strip dimensions: {target_w}w x {target_h}h")

    # Frame selection using multi-layer filtering
    print("\n[2/4] Filtering frames based on similarity and vehicle movement...")
    kept_frames = [strips[0]]
    cumulative_displacement = 0
    prev_gray = cv2.cvtColor(strips[0], cv2.COLOR_BGR2GRAY)
    prev_hash = phash(strips[0])

    for i in range(1, len(strips)):
        curr_gray = cv2.cvtColor(strips[i], cv2.COLOR_BGR2GRAY)
        curr_hash = phash(strips[i])
        
        # 1. Exact duplicate check
        similarity = 1 - hash_diff(prev_hash, curr_hash)
        if similarity > config.PHASH_SIMILARITY_THRESHOLD:
            print(f"  Frame {i:02d}: SKIPPED (phash similarity: {similarity:.2f})")
            continue

        # 2. Displacement check
        displacement, confidence = calculate_displacement(prev_gray, curr_gray)
        cumulative_displacement += displacement
        
        print(f"  Frame {i:02d}: Moved {displacement:.1f}px (Confidence: {confidence:.2f}), Cumulative: {cumulative_displacement:.1f}px")

        if abs(cumulative_displacement) >= config.MIN_DISPLACEMENT_THRESHOLD and confidence > config.CONFIDENCE_THRESHOLD:
            kept_frames.append(strips[i])
            cumulative_displacement = 0
            print(f"    -> KEPT frame {i}")
        
        prev_gray = curr_gray
        prev_hash = curr_hash
    
    print(f"      Kept {len(kept_frames)} / {len(strips)} unique frames.")
    strips = kept_frames

    # Build panorama
    print("\n[3/4] Building panorama with dynamic overlap and seam blending...")
    panorama = strips[0].copy()

    for i in range(1, len(strips)):
        overlap = detect_overlap(panorama, strips[i])
        print(f"    Processing frame {i+1}/{len(strips)}... Detected overlap: {overlap}px")
        
        panorama = blend_with_seam(panorama, strips[i], overlap)

    # Post-processing
    print("\n[4/4] Post-processing...")
    panorama = cv2.bilateralFilter(panorama, 5, 25, 25)

    # Save output
    output_filename = (
        f"stitched_MD{config.MIN_DISPLACEMENT_THRESHOLD}_CT{config.CONFIDENCE_THRESHOLD}_"
        f"OF{config.ORB_FEATURES}_LRT{config.LOWE_RATIO_THRESH}.jpg"
    )
    output_path = os.path.join(config.OUTPUT_DIR, output_filename)
    
    cv2.imwrite(output_path, panorama, [cv2.IMWRITE_JPEG_QUALITY, config.IMAGE_QUALITY])

    # Save a copy of the config.py used for this run
    config_filename = (
        f"config_MD{config.MIN_DISPLACEMENT_THRESHOLD}_CT{config.CONFIDENCE_THRESHOLD}_"
        f"OF{config.ORB_FEATURES}_LRT{config.LOWE_RATIO_THRESH}.py"
    )
    config_path = os.path.join(config.OUTPUT_DIR, config_filename)
    with open("config.py", "r") as f_in:
        config_content = f_in.read()
    with open(config_path, "w") as f_out:
        f_out.write(config_content)

    print(f"\n{'=' * 70}")
    print(f"SUCCESS: Panorama saved to {output_path}")
    print(f"Config saved: {config_path}")
    print(f"Final size: {panorama.shape[1]} x {panorama.shape[0]}px")
    print("=" * 70)

if __name__ == "__main__":
    main()