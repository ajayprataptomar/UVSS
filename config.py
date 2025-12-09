"""
Tunable parameters for the UVSS image stitching pipeline.
"""

# --- File Paths ---
SOURCE_FOLDER = 'images'
CROP_FOLDER = 'cropped'
CALIBRATION_FILE = 'calibration_values.npz'

# --- Frame Filtering ---
MIN_DISPLACEMENT_THRESHOLD = 30  # pixels
CONFIDENCE_THRESHOLD = 0.25
PHASH_SIMILARITY_THRESHOLD = 0.95

# --- Feature Detection (ORB) ---
ORB_FEATURES = 1000
SCALE_FACTOR = 1.2
N_LEVELS = 8
LOWE_RATIO_THRESH = 0.75

# --- Optical Flow (Lucas-Kanade) ---
LK_WIN_SIZE = (21, 21)
LK_MAX_LEVEL = 3

# --- Image Preprocessing ---
STRIP_CROP_LEFT = 15
STRIP_CROP_RIGHT = 15
VERTICAL_CROP_TOP = 0.16
VERTICAL_CROP_BOTTOM = 0.20

# --- Blending ---
DEFAULT_OVERLAP = 14
FEATHER_WIDTH = 5

# --- Output ---
OUTPUT_DIR = "output_configs"
IMAGE_QUALITY = 95