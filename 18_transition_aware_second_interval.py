#!/usr/bin/env python3
"""
Smart Samvada — second transition-aware frame-selection experiment.

Tests the Bird phrase interval 966–992. Reads existing CSVs only and writes
new reports in a separate experiment directory. Does not modify source data.

Run from the project root:
    python 18_transition_aware_second_interval.py
"""

from pathlib import Path
import json
import sys
import pandas as pd
from config import LETTER_A_METADATA_DIR, TRANSITION_EXPERIMENT_DIR

ANALYSIS = LETTER_A_METADATA_DIR / "dynamic_frame_analysis.csv"
BASELINE = LETTER_A_METADATA_DIR / "dynamic_frame_selection.csv"

VIDEO = "A_bird_in_the_hand_is_worth_two_in_the_bush.mp4"
START, END = 966, 992

# Visual-review candidates selected to represent different points in the
# observed hand movement. These are not yet expert-validated labels.
CANDIDATES = [966, 970, 974, 978, 982, 986, 990, 992]

OUT = TRANSITION_EXPERIMENT_DIR / "bird_966_992"


def fail(message):
    print(f"\nERROR: {message}")
    sys.exit(1)


def main():
    print("Smart Samvada — Second transition-aware experiment")
    print("-" * 56)

    if not ANALYSIS.exists():
        fail(f"Missing analysis CSV: {ANALYSIS}")
    if not BASELINE.exists():
        fail(f"Missing baseline selection CSV: {BASELINE}")

    analysis = pd.read_csv(ANALYSIS)
    baseline = pd.read_csv(BASELINE)

    required_a = {
        "video", "frame_index", "timestamp_seconds", "optical_flow",
        "hand_change", "hand_count", "combined_score"
    }
    required_b = {"video", "frame_index"}

    if required_a - set(analysis.columns):
        fail(f"Analysis CSV missing columns: {sorted(required_a - set(analysis.columns))}")
    if required_b - set(baseline.columns):
        fail(f"Baseline CSV missing columns: {sorted(required_b - set(baseline.columns))}")

    part = analysis[
        (analysis["video"] == VIDEO)
        & (analysis["frame_index"] >= START)
        & (analysis["frame_index"] <= END)
    ].copy().sort_values("frame_index")

    if part.empty:
        fail("No analysis rows found for frames 966–992.")

    base_frames = set(
        baseline.loc[baseline["video"] == VIDEO, "frame_index"]
        .dropna().astype(int).tolist()
    )
    part["baseline_selected"] = part["frame_index"].astype(int).isin(base_frames)
    part["transition_aware_candidate"] = part["frame_index"].astype(int).isin(CANDIDATES)

    part["hand_count_changed"] = (
        part["hand_count"].fillna(-1).ne(part["hand_count"].shift(1).fillna(-1))
    )
    if len(part):
        part.iloc[0, part.columns.get_loc("hand_count_changed")] = False

    columns = [
        "frame_index", "timestamp_seconds", "optical_flow", "hand_change",
        "hand_count", "combined_score", "hand_count_changed",
        "baseline_selected", "transition_aware_candidate"
    ]
    OUT.mkdir(parents=True, exist_ok=True)

    comparison_path = OUT / "bird_interval_selection_comparison.csv"
    part[columns].to_csv(comparison_path, index=False)

    candidate_rows = part[part["transition_aware_candidate"]]
    candidate_path = OUT / "transition_aware_candidate_frames.csv"
    candidate_rows[columns].to_csv(candidate_path, index=False)

    baseline_here = sorted(
        part.loc[part["baseline_selected"], "frame_index"].astype(int).tolist()
    )
    hand_change_frames = part.loc[
        part["hand_count_changed"], "frame_index"
    ].astype(int).tolist()

    summary = {
        "video": VIDEO,
        "interval": [START, END],
        "analysed_frame_count": int(len(part)),
        "baseline_selected_frames_in_interval": baseline_here,
        "baseline_selected_count": len(baseline_here),
        "transition_aware_candidates": candidate_rows["frame_index"].astype(int).tolist(),
        "candidate_count": int(len(candidate_rows)),
        "hand_count_change_frames": hand_change_frames,
        "note": (
            "Candidates were chosen for visual review. Motion scores and hand "
            "count changes are not proof of linguistically meaningful signs. "
            "No original dataset files were modified."
        )
    }

    summary_path = OUT / "experiment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Analysed frames: {len(part)}")
    print(f"Baseline selected frames: {baseline_here}")
    print(f"Experimental candidates: {summary['transition_aware_candidates']}")
    print(f"Hand-count change frames: {hand_change_frames}")
    print("\nReports created:")
    print(comparison_path)
    print(candidate_path)
    print(summary_path)
    print("\nOriginal files were not changed.")


if __name__ == "__main__":
    main()
