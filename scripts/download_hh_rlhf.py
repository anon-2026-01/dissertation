#!/usr/bin/env python3
"""
scripts/download_hh_rlhf.py

Downloads and exports the HH-RLHF dataset used by the real-data experiments.

Output location:
  data/raw/hh_rlhf_train.jsonl and data/raw/hh_rlhf_test.jsonl
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.set_seed import custom_set_seed

DATASET_SCRIPT = PROJECT_ROOT / "src" / "datasets" / "access_hh_rlhf.py"
LOCAL_DATASET_FILES = (
    PROJECT_ROOT / "data" / "raw" / "hh_rlhf_train.jsonl",
    PROJECT_ROOT / "data" / "raw" / "hh_rlhf_test.jsonl",
)


def local_dataset_exists() -> bool:
    return all(path.is_file() and path.stat().st_size > 0 for path in LOCAL_DATASET_FILES)

def main() -> None:
    if local_dataset_exists():
        print("HH-RLHF dataset already exists locally:")
        for path in LOCAL_DATASET_FILES:
            print(f"- {path.relative_to(PROJECT_ROOT)}")
        print("Skipping dataset download/export.")
        return

    print("HH-RLHF dataset not found locally. Downloading/exporting now.")
    original_argv = sys.argv[:]
    try:
        for split in ("train", "test"):
            sys.argv = [str(DATASET_SCRIPT), "--split", split, "--limit", "0"]
            runpy.run_path(str(DATASET_SCRIPT), run_name="__main__")
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    custom_set_seed(seed=1098534)
    main()
