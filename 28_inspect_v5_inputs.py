#!/usr/bin/env python3
"""Inspect Experiment 7 files and NPZ schemas before V5 development."""
from pathlib import Path
import numpy as np
import pandas as pd
from config import PROJECT_ROOT, TRANSITION_EXPERIMENT_DIR, EXPERIMENT7_LANDMARKS_DIR, EXPERIMENT7_V4_RESULTS_DIR, LETTER_A_METADATA_DIR
import json

ROOT = PROJECT_ROOT
BASE = TRANSITION_EXPERIMENT_DIR
LANDMARK_ROOT = EXPERIMENT7_LANDMARKS_DIR
FILES = [
    LANDMARK_ROOT / "experiment7_extraction_summary.json",
    EXPERIMENT7_V4_RESULTS_DIR / "experiment7_v4_selected_frames.csv",
    LETTER_A_METADATA_DIR / "dynamic_frame_analysis.csv",
    LETTER_A_METADATA_DIR / "dynamic_frame_selection.csv",
]
print("Smart Samvada — V5 input inspection")
print("=" * 45)
for path in FILES:
    print(f"\nFILE: {path.relative_to(ROOT)}")
    if not path.exists():
        print("  MISSING")
        continue
    try:
        if path.suffix.lower() == ".json":
            print(json.dumps(json.loads(path.read_text(encoding="utf-8")), indent=2)[:5000])
        else:
            df = pd.read_csv(path)
            print("  Rows:", len(df))
            print("  Columns:", list(df.columns))
            print(df.head(5).to_string(index=False))
    except Exception as exc:
        print("  Read error:", exc)

print("\nLANDMARK NPZ INSPECTION")
if LANDMARK_ROOT.exists():
    for npz_path in sorted(LANDMARK_ROOT.glob("*/hand_landmarks.npz")):
        print(f"\n  {npz_path.parent.name}/hand_landmarks.npz")
        try:
            with np.load(npz_path, allow_pickle=True) as data:
                for key in data.files:
                    arr = data[key]
                    print(f"    {key}: shape={arr.shape}, dtype={arr.dtype}")
        except Exception as exc:
            print("    NPZ read error:", exc)
else:
    print("  Landmark root missing:", LANDMARK_ROOT)
print("\nInspection complete. No files were modified.")
