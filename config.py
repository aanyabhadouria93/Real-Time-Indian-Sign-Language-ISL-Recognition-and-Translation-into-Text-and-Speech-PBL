from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATASET_DIR = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LOGS_DIR = PROJECT_ROOT / "logs"

MODEL_PATH = MODELS_DIR / "best_isl_lstm.keras"
LABEL_MAP_PATH = MODELS_DIR / "label_map.json"
CACHE_PATH = PROCESSED_DIR / "isl_sequences.npz"

SEQUENCE_LENGTH = 30
FEATURE_DIM = 252  # 2 hands * 21 landmarks * 3 coords (126) + motion deltas (126)
IMAGE_SIZE = 224
CONFIDENCE_THRESHOLD = 0.70
STABILITY_FRAMES = 5
CAMERA_INDEX = 0
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

for d in (RAW_DATASET_DIR, PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)
