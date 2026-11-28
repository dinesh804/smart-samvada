#!/usr/bin/env python3
"""
Smart Samvada — Version 3 landmark-aware transition selector.

Uses the corrected landmark audit CSV. Selects interval endpoints, a midpoint
coverage anchor, and high-scoring local transition peaks with temporal
non-maximum suppression. Scores are relative diagnostic values, not ISL
semantic labels.

Run from project root:
    python 23_landmark_aware_transition_selector_v3.py

Writes only to:
    transition_aware_experiment/selector_v3/

No source data or previous reports are modified.
"""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "transition_aware_experiment" / "corrected_landmark_audit" / "corrected_interval_transition_scores.csv"
OUT = ROOT / "transition_aware_experiment" / "selector_v3"

MAX_SELECTED_PER_INTERVAL = 8
MIN_ROW_GAP = 2  # at least two analysed rows between selected candidates
PEAK_PERCENTILE = 55


def fail(message):
    print(f"\nERROR: {message}")
    sys.exit(1)


def select_interval(part):
    part = part.sort_values("frame_index").reset_index(drop=True).copy()
    n = len(part)
    if n == 0:
        return [], []

    # Endpoints and midpoint preserve temporal coverage.
    mandatory = {0, n - 1}
    if n >= 5:
        mandatory.add(n // 2)

    score = pd.to_numeric(
        part["landmark_transition_score"], errors="coerce"
    )
    valid = score.dropna()
    if len(valid) == 0:
        return sorted(int(part.loc[i, "frame_index"]) for i in mandatory), []

    threshold = float(valid.quantile(PEAK_PERCENTILE / 100.0))
    values = score.to_numpy(dtype=float)

    # Candidate peaks must have a valid landmark score and be local maxima.
    peaks = []
    for i in range(n):
        if not np.isfinite(values[i]) or values[i] < threshold:
            continue
        left = values[i - 1] if i > 0 else -np.inf
        right = values[i + 1] if i < n - 1 else -np.inf
        if values[i] >= left and values[i] >= right:
            peaks.append(i)

    # Add strongest peaks first, separated by at least MIN_ROW_GAP rows.
    chosen = set(mandatory)
    ranked = sorted(peaks, key=lambda i: values[i], reverse=True)
    for idx in ranked:
        if len(chosen) >= MAX_SELECTED_PER_INTERVAL:
            break
        if all(abs(idx - existing) >= MIN_ROW_GAP for existing in chosen):
            chosen.add(idx)

    chosen_rows = sorted(chosen)
    selected_frames = [int(part.loc[i, "frame_index"]) for i in chosen_rows]
    peak_frames = [int(part.loc[i, "frame_index"]) for i in peaks]
    return selected_frames, peak_frames


def main():
    print("Smart Samvada — landmark-aware selector Version 3")
    print("-" * 58)

    if not INPUT.exists():
        fail(f"Corrected audit CSV not found: {INPUT}")

    data = pd.read_csv(INPUT)
    required = {
        "interval", "frame_index", "timestamp_seconds",
        "landmark_transition_score", "combined_diagnostic_score"
    }
    missing = required - set(data.columns)
    if missing:
        fail(f"Input CSV missing columns: {sorted(missing)}")

    OUT.mkdir(parents=True, exist_ok=True)
    selected_rows = []
    summaries = []

    for interval, part in data.groupby("interval", sort=True):
        part = part.sort_values("frame_index").reset_index(drop=True)
        selected, peaks = select_interval(part)
        selected_set = set(selected)
        part["v3_selected"] = part["frame_index"].astype(int).isin(selected_set)
        part["v3_peak_candidate"] = part["frame_index"].astype(int).isin(set(peaks))
        selected_rows.append(part)

        valid_count = int(part["landmark_transition_score"].notna().sum())
        summaries.append({
            "interval": interval,
            "analysed_frames": int(len(part)),
            "valid_landmark_score_frames": valid_count,
            "selected_frames": selected,
            "selected_count": len(selected),
            "local_peak_candidates": peaks,
            "note": "Selection is a geometric heuristic requiring visual and ISL-expert validation."
        })

        print(f"\n{interval}")
        print(f"  Analysed frames: {len(part)}")
        print(f"  Valid landmark scores: {valid_count}")
        print(f"  Local peak candidates: {peaks}")
        print(f"  V3 selected frames: {selected}")

    full = pd.concat(selected_rows, ignore_index=True)
    details_path = OUT / "v3_selection_details.csv"
    selected_path = OUT / "v3_selected_frames.csv"
    summary_path = OUT / "v3_selection_summary.json"

    full.to_csv(details_path, index=False)
    full[full["v3_selected"]].to_csv(selected_path, index=False)
    summary_path.write_text(json.dumps({
        "method": "Interval-wise landmark transition score peaks + endpoints + midpoint + temporal non-maximum suppression",
        "max_selected_per_interval": MAX_SELECTED_PER_INTERVAL,
        "minimum_analysis_row_gap": MIN_ROW_GAP,
        "peak_percentile_threshold": PEAK_PERCENTILE,
        "interval_results": summaries,
        "caution": (
            "Scores are geometric proxies and do not establish sign meaning. "
            "Do not replace production selection until visual review and "
            "ISL-expert validation are completed."
        )
    }, indent=2), encoding="utf-8")

    print("\nReports created:")
    print(details_path)
    print(selected_path)
    print(summary_path)
    print("\nOriginal data and previous experiment reports were not modified.")


if __name__ == "__main__":
    main()
