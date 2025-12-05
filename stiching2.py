import cv2
import numpy as np
import os
from glob import glob

# Paths
input_folder = "images"
output_folder = "cropped"
stitched_output = "stitched_result_final_25.jpg"
os.makedirs(output_folder, exist_ok=True)

# Load calibration parameters
calib_file = "calibration_values.npz"
if not os.path.exists(calib_file):
    raise FileNotFoundError("⚠️ Run the GUI calibration tool first to save calibration_values.npz")

calib = np.load(calib_file)
K, D = calib["K"], calib["D"]
angle, scale, skewx, skewy = map(float, (calib["angle"], calib["scale"], calib["skewx"], calib["skewy"]))

print(f"Loaded calibration:")
print(f"  Angle={angle}, Scale={scale}, SkewX={skewx}, SkewY={skewy}")

# Safe perceptual hash
def phash(image, size=16):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # force even dimensions (OpenCV DCT bug fix)
    even_w = (size + 1) if (size + 1) % 2 == 0 else (size + 2)
    even_h = size if size % 2 == 0 else (size + 1)
    gray = cv2.resize(gray, (even_w, even_h))
    dct = cv2.dct(np.float32(gray))
    dct = dct[:size, 1:size + 1]
    avg = dct.mean()
    return (dct > avg).flatten()

def hash_diff(h1, h2):
    return np.count_nonzero(h1 != h2) / len(h1)

def adaptive_threshold(prev_img, curr_img, base_thresh=0.015):
    gray1 = cv2.cvtColor(prev_img, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(curr_img, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray1, gray2)
    motion_level = np.mean(diff) / 255.0
    adaptive = np.clip(base_thresh - (motion_level * 0.008), 0.006, 0.03)
    return adaptive, motion_level

# Image transform
def apply_transform(image):
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    src = np.float32([[0,0],[w,0],[0,h],[w,h]])
    dst = np.float32([
        [0+skewx*50, 0+skewy*50],
        [w-skewx*50, 0-skewy*50],
        [0-skewx*50, h+skewy*50],
        [w+skewx*50, h-skewy*50]
    ])
    P = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(rotated, P, (w, h), borderMode=cv2.BORDER_REPLICATE)
    corrected = cv2.fisheye.undistortImage(warped, K, D, Knew=K)
    return corrected

# Crop black borders 
def crop_black_borders(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 27, 255, cv2.THRESH_BINARY)
    x, y, w, h = cv2.boundingRect(mask)
    margin = 3
    x = min(max(x + margin, 0), image.shape[1]-1)
    y = min(max(y + margin, 0), image.shape[0]-1)
    w = max(w - 2*margin, 1)
    h = max(h - 2*margin, 1)
    return image[y:y+h, x:x+w]

# Feather blending 
def blend_images(img1, img2, overlap=14):
    h = min(img1.shape[0], img2.shape[0])
    img1, img2 = img1[:h, :], img2[:h, :]
    if len(img1.shape) == 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    if len(img2.shape) == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    w1, w2 = img1.shape[1], img2.shape[1]
    overlap = min(overlap, w1, w2)
    zone1 = img1[:, w1 - overlap:w1].astype(np.float32)
    zone2 = img2[:, :overlap].astype(np.float32)
    alpha_curve = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, overlap))
    for i in range(overlap):
        alpha = alpha_curve[i]
        zone1[:, i] = cv2.addWeighted(zone1[:, i], 1 - alpha, zone2[:, i], alpha, 0)
    return np.hstack((img1[:, :w1 - overlap], zone1, img2[:, overlap:]))

# === Load all images ===
image_paths = sorted(glob(os.path.join(input_folder, "*.jpg")))
if not image_paths:
    raise FileNotFoundError(f"⚠️ No images found in '{input_folder}'")

# === Smart duplicate filtering ===
unique_images = []
unique_paths = []
prev_hash = None
prev_img = None

for i, path in enumerate(image_paths):
    img = cv2.imread(path)
    if img is None:
        continue
    h = phash(img)
    if prev_hash is not None:
        diff = hash_diff(prev_hash, h)
        adaptive_thresh, motion_level = adaptive_threshold(prev_img, img)
        print(f"Frame {i}: phash_diff={diff:.4f}, motion={motion_level:.4f}, threshold={adaptive_thresh:.4f}")
        if diff < adaptive_thresh and motion_level < 0.02:
            print(f"Skipped duplicate/static frame: {path}")
            continue
    unique_images.append(img)
    unique_paths.append(path)
    prev_hash = h
    prev_img = img

print(f"\nKept {len(unique_images)} / {len(image_paths)} unique frames (motion-aware filtering)")

# === Process and save cropped frames ===
cropped_images = []
for i, img in enumerate(unique_images):
    corrected = apply_transform(img)
    cropped = crop_black_borders(corrected)
    if i < len(unique_images) - 1:
        cropped = cropped[:, :-2]
    out_path = os.path.join(output_folder, f"cropped_{i:03d}.jpg")
    cv2.imwrite(out_path, cropped)
    cropped_images.append(cropped)
    print(f"Saved corrected: {out_path}")

# === Stitch ===
stitched = cropped_images[0]
for i in range(1, len(cropped_images)):
    stitched = blend_images(stitched, cropped_images[i], overlap=14)

cv2.imwrite(stitched_output, stitched)
print(f"\nFinal stitched image saved as: {stitched_output}")

