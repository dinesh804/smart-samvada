#!/usr/bin/env python3
"""
Smart Samvada — Landmark-aware frame selector V4.

V4 improves peak detection by comparing each valid landmark score with the
nearest valid scores on either side, rather than treating NaN neighbours as
automatic peak failures. It also guarantees inclusion of the strongest valid
landmark transition before applying spacing to additional candidates.

This is an experiment, not a production selector or semantic ISL recognizer.

Run from project root:
    python 24_landmark_aware_transition_selector_v4.py

Input:
    transition_aware_experiment/corrected_landmark_audit/
        corrected_interval_transition_scores.csv

Output:
    transition_aware_experiment/selector_v4/

No original files or earlier experiment reports are modified.
"""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT = (
    ROOT / "transition_aware_experiment" / "corrected_landmark_audit"
    / "corrected_interval_transition_scores.csv"
)
OUT = ROOT / "transition_aware_experiment" / "selector_v4"

MAX_SELECTED_PER_INTERVAL = 8
MIN_ROW_GAP = 2
PEAK_PERCENTILE = 55
NEIGHBOUR_RADIUS = 2


def fail(message):
    print(f"\nERROR: {message}")
    sys.exit(1)


def find_local_peaks(scores):
    """Find peaks among valid scores, ignoring missing observations."""
    valid_positions = [
        i for i, value in enumerate(scores) if np.isfinite(value)
    ]
    if not valid_positions:
        return []

    peaks = []
    threshold = float(np.nanpercentile(scores, PEAK_PERCENTILE))

    for pos in valid_positions:
        value = scores[pos]
        if value < threshold:
            continue

        left_positions = [p for p in valid_positions if 0 < pos - p <= NEIGHBOUR_RADIUS]
        right_positions = [p for p in valid_positions if 0 < p - pos <= NEIGHBOUR_RADIUS]

        left_max = max((scores[p] for p in left_positions), default=-np.inf)
        right_max = max((scores[p] for p in right_positions), default=-np.inf)

        if value >= left_max and value >= right_max:
            peaks.append(pos)

    return peaks


def select_interval(part):
    part = part.sort_values("frame_index").reset_index(drop=True).copy()
    n = len(part)
    if n == 0:
        return [], [], []

    scores = pd.to_numeric(
        part["landmark_transition_score"], errors="coerce"
    ).to_numpy(dtype=float)

    valid_positions = [i for i, x in enumerate(scores) if np.isfinite(x)]
    if not valid_positions:
        # Only temporal anchors; no motion-only fallback.
        anchors = {0, n - 1}
        if n >= 5:
            anchors.add(n // 2)
        selected = sorted(int(part.loc[i, "frame_index"]) for i in anchors)
        return selected, [], []

    peaks = find_local_peaks(scores)

    # Mandatory temporal coverage anchors.
    mandatory = {0, n - 1}
    if n >= 5:
        mandatory.add(n // 2)

    # Guarantee the strongest valid landmark transition is retained.
    strongest = max(valid_positions, key=lambda i: scores[i])
    chosen = set(mandatory)
    chosen.add(strongest)

    # Add peak candidates by score, enforcing minimum spacing.
    ranked_peaks = sorted(peaks, key=lambda i: scores[i], reverse=True)
    for idx in ranked_peaks:
        if len(chosen) >= MAX_SELECTED_PER_INTERVAL:
            break
        if idx in chosen:
            continue
        if all(abs(idx - existing) >= MIN_ROW_GAP for existing in chosen):
            chosen.add(idx)

    # If there is still capacity, add strongest remaining valid scores.
    ranked_valid = sorted(valid_positions, key=lambda i: scores[i], reverse=True)
    for idx in ranked_valid:
        if len(chosen) >= MAX_SELECTED_PER_INTERVAL:
            break
        if idx in chosen:
            continue
        if all(abs(idx - existing) >= MIN_ROW_GAP for existing in chosen):
            chosen.add(idx)

    selected = sorted(int(part.loc[i, "frame_index"]) for i in chosen)
    peak_frames = sorted(int(part.loc[i, "frame_index"]) for i in peaks)
    strongest_frame = int(part.loc[strongest, "frame_index"])
    return selected, peak_frames, strongest_frame


def main():
    print("Smart Samvada — landmark-aware selector Version 4")
    print("-" * 58)

    if not INPUT.exists():
        fail(f"Corrected landmark audit CSV not found: {INPUT}")

    data = pd.read_csv(INPUT)
    required = {
        "interval", "frame_index", "timestamp_seconds",
        "landmark_transition_score"
    }
    missing = required - set(data.columns)
    if missing:
        fail(f"Input CSV missing columns: {sorted(missing)}")

    OUT.mkdir(parents=True, exist_ok=True)
    reports = []
    summaries = []

    for interval, part in data.groupby("interval", sort=True):
        part = part.sort_values("frame_index").reset_index(drop=True)
        selected, peaks, strongest = select_interval(part)

        part["v4_selected"] = part["frame_index"].astype(int).isin(selected)
        part["v4_local_peak"] = part["frame_index"].astype(int).isin(peaks)
        part["v4_strongest_landmark_transition"] = (
            part["frame_index"].astype(int) == strongest
        )
        reports.append(part)

        summaries.append({
            "interval": interval,
            "analysed_frames": int(len(part)),
            "valid_landmark_score_frames": int(
                part["landmark_transition_score"].notna().sum()
            ),
            "strongest_landmark_frame": strongest,
            "local_peak_frames": peaks,
            "selected_frames": selected,
            "selected_count": len(selected),
            "note": (
                "V4 uses landmark-score peaks with NaN-aware neighbourhoods, "
                "temporal anchors, strongest-score retention, and spacing. "
                "Scores are geometric proxies, not semantic ISL labels."
            )
        })

        print(f"\n{interval}")
        print(f"  Valid landmark scores: {part['landmark_transition_score'].notna().sum()}")
        print(f"  Strongest landmark frame: {strongest}")
        print(f"  Local peak frames: {peaks}")
        print(f"  V4 selected frames: {selected}")

    combined = pd.concat(reports, ignore_index=True)
    details_path = OUT / "v4_selection_details.csv"
    selected_path = OUT / "v4_selected_frames.csv"
    summary_path = OUT / "v4_selection_summary.json"

    combined.to_csv(details_path, index=False)
    combined[combined["v4_selected"]].to_csv(selected_path, index=False)
    summary_path.write_text(json.dumps({
        "method": (
            "NaN-aware landmark transition peak detection, strongest valid "
            "landmark transition retention, interval endpoints, midpoint, "
            "and temporal spacing."
        ),
        "max_selected_per_interval": MAX_SELECTED_PER_INTERVAL,
        "minimum_analysis_row_gap": MIN_ROW_GAP,
        "peak_percentile": PEAK_PERCENTILE,
        "neighbour_radius": NEIGHBOUR_RADIUS,
        "interval_results": summaries,
        "caution": (
            "Experimental geometric heuristic. Review selected frames "
            "visually and with ISL experts before production use."
        )
    }, indent=2), encoding="utf-8")

    print("\nReports created:")
    print(details_path)
    print(selected_path)
    print(summary_path)
    print("\nOriginal data and earlier experiment reports were not modified.")


if __name__ == "__main__":
    main()
