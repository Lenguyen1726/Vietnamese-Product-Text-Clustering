"""Shared project configuration. TV1 maintains common paths and seeds."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

RANDOM_SEED = 42
TRAIN_RATIO = 0.70
DEV_RATIO = 0.15
TEST_RATIO = 0.15
