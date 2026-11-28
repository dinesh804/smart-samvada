#!/usr/bin/env python3
"""
Transition-aware frame-selection pilot for Smart Samvada.

This is a NON-DESTRUCTIVE experiment for one interval in the Bird phrase video.
It reads the existing frame-analysis and baseline-selection CSV files, then
writes comparison reports to a new output directory. It does not modify videos,
landmarks, or existing metadata.

Run from the project root:
    python 17_transition_aware_selection_experiment.py
"""

from pathlib import Path
import json
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
ANALYSIS_CSV = PROJECT_ROOT / "metadata" / "A" / "dynamic_frame_analysis.csv"
BASELINE_CSV = PROJECT_ROOT / "metadata" / "A" / "dynamic_frame_selection.csv"

VIDEO_NAME = "A_bird_in_the_hand_is_worth_two_in_the_bush.mp4"
START_FRAME = 806
END_FRAME = 842

# Experimental candidates to inspect more densely in this interval.
# These are candidates for human review, not automatically validated signs.
TRANSITION_AWARE_CANDIDATES = [806, 810, 816, 822, 824, 828, 834, 838, 842]

OUTPUT_DIR = PROJECT_ROOT / "transition_aware_experiment" / "bird_806_842"


def stop(message: str) -> None:
    print(f"\nERROR: {message}")
    sys.exit(1)


def main() -> None:
    print("Smart Samvada — Transition-aware selection pilot")
    print("-" * 55)

    if not ANALYSIS_CSV.exists():
        stop(f"Analysis CSV not found:\n{ANALYSIS_CSV}")
    if not BASELINE_CSV.exists():
        stop(f"Baseline selection CSV not found:\n{BASELINE_CSV}")

    analysis = pd.read_csv(ANALYSIS_CSV)
    baseline = pd.read_csv(BASELINE_CSV)

    required_analysis = {
        "video", "frame_index", "timestamp_seconds", "optical_flow",
        "hand_change", "hand_count", "combined_score"
    }
    required_baseline = {"video", "frame_index"}

    missing_analysis = required_analysis - set(analysis.columns)
    missing_baseline = required_baseline - set(baseline.columns)

    if missing_analysis:
        stop(f"Analysis CSV is missing columns: {sorted(missing_analysis)}")
    if missing_baseline:
        stop(f"Baseline CSV is missing columns: {sorted(missing_baseline)}")

    interval = analysis[
        (analysis["video"] == VIDEO_NAME)
        & (analysis["frame_index"] >= START_FRAME)
        & (analysis["frame_index"] <= END_FRAME)
    ].copy()

    if interval.empty:
        stop("No rows found for the requested video and frame interval.")

    baseline_frames = set(
        baseline.loc[baseline["video"] == VIDEO_NAME, "frame_index"]
        .dropna().astype(int).tolist()
    )
    candidate_set = set(TRANSITION_AWARE_CANDIDATES)

    interval["baseline_selected"] = interval["frame_index"].astype(int).isin(
        baseline_frames
    )
    interval["transition_aware_candidate"] = (
        interval["frame_index"].astype(int).isin(candidate_set)
    )

    # Mark changes in the detected number of hands between analysed frames.
    interval = interval.sort_values("frame_index").reset_index(drop=True)
    interval["hand_count_changed"] = (
        interval["hand_count"].fillna(-1).ne(
            interval["hand_count"].shift(1).fillna(-1)
        )
    )
    if not interval.empty:
        interval.loc[0, "hand_count_changed"] = False

    # Save a focused comparison table.
    columns = [
        "frame_index", "timestamp_seconds", "optical_flow", "hand_change",
        "hand_count", "combined_score", "hand_count_changed",
        "baseline_selected", "transition_aware_candidate"
    ]
    comparison = interval[columns].copy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison_path = OUTPUT_DIR / "bird_interval_selection_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    baseline_in_interval = sorted(
        set(interval.loc[interval["baseline_selected"], "frame_index"]
        .astype(int).tolist())
    )
    candidate_rows = interval[
        interval["transition_aware_candidate"]
    ].copy()
    candidate_path = OUTPUT_DIR / "transition_aware_candidate_frames.csv"
    candidate_rows[columns].to_csv(candidate_path, index=False)

    summary = {
        "video": VIDEO_NAME,
        "interval_start_frame": START_FRAME,
        "interval_end_frame": END_FRAME,
        "analysed_frame_count": int(len(interval)),
        "baseline_selected_frames_in_interval": baseline_in_interval,
        "baseline_selected_count": len(baseline_in_interval),
        "transition_aware_candidate_frames": sorted(candidate_set),
        "candidate_count_present_in_analysis": int(len(candidate_rows)),
        "hand_count_change_frames": interval.loc[
            interval["hand_count_changed"], "frame_index"
        ].astype(int).tolist(),
        "note": (
            "Candidates are for visual review only. Motion scores and hand "
            "count changes are not proof of linguistically meaningful signs. "
            "No source data was modified."
        ),
        "outputs": [
            str(comparison_path.relative_to(PROJECT_ROOT)),
            str(candidate_path.relative_to(PROJECT_ROOT)),
        ],
    }

    summary_path = OUTPUT_DIR / "experiment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Video: {VIDEO_NAME}")
    print(f"Analysed frames in interval: {len(interval)}")
    print(f"Baseline selected frames: {baseline_in_interval}")
    print(
        "Transition-aware candidates present: "
        f"{candidate_rows['frame_index'].astype(int).tolist()}"
    )
    print(
        "Hand-count change frames: "
        f"{summary['hand_count_change_frames']}"
    )
    print("\nFiles created:")
    print(f"  {comparison_path}")
    print(f"  {candidate_path}")
    print(f"  {summary_path}")
    print("\nNo original files were changed.")
    print("\nNext: share the terminal output so we can review the comparison.")


if __name__ == "__main__":
    main()
