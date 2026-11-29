"""Centralized path configuration for cxr-flow-tta."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("CXR_DATA_ROOT", "/mnt/data/dataset"))
SPLIT_DIR = Path(os.environ.get("CXR_SPLIT_DIR", str(REPO_ROOT / "datafiles/chexpert")))
OUTPUT_ROOT = Path(os.environ.get("CXR_OUTPUT_ROOT", str(REPO_ROOT / "runs")))
WEIGHTS_CACHE = Path(os.environ.get("CXR_WEIGHTS_CACHE", str(REPO_ROOT / "cache/weights_cache")))
