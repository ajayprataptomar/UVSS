"""
Tunable parameters for the UVSS image stitching pipeline.
"""

# --- File Paths ---
SOURCE_FOLDER = 'images'
CROP_FOLDER = 'cropped'
OUTPUT_IMAGE_NAME = 'stitched_output.jpg'
FINAL_OUTPUT_IMAGE_NAME = 'final_corrected.jpg'
CALIBRATION_FILE = 'calibration_values.npz'

# --- Processing Flags ---
USE_MULTIPROCESSING = True

# --- Image Preprocessing ---
TARGET_WIDTH = 1920
TARGET_HEIGHT = 1080
CROP_RECTANGLE = (0, 0, 1920, 1080)  # (x_start, y_start, x_end, y_end)
STRIP_CROP_LEFT = 15
STRIP_CROP_RIGHT = 15
VERTICAL_CROP_TOP = 0.16
VERTICAL_CROP_BOTTOM = 0.20


# --- Feature Detection and Matching ---
ORB_FEATURES = 2000
LOWE_RATIO_THRESH = 0.7
RANSAC_REPROJ_THRESH = 5.0

# --- Stitching ---
STITCHING_DIRECTION = 'horizontal' # 'horizontal' or 'vertical'

# --- Post-processing ---
BRIGHTNESS_ADJUSTMENT = 1.0  # Multiplier (1.0 = no change)
CONTRAST_ADJUSTMENT = 1.0   # Multiplier (1.0 = no change)
SATURATION_ADJUSTMENT = 1.0 # Multiplier (1.0 = no change)