"""Folder locations used by the code. Everything under data/ is git-ignored."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
CRISISMMD_DIR = DATA_DIR / "crisismmd"
CHECKSUMS_DIR = REPO_ROOT / "checksums"
FEATURES_FILE = DATA_DIR / "features" / "clip_vit_b32.npz"
RESULTS_DIR = REPO_ROOT / "results"
