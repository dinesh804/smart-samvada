#!/usr/bin/env python3
"""
Smart Samvada — automatic transition-aware selection prototype.

This prototype operates on existing per-frame analysis CSV data. It does NOT
claim to understand ISL meaning or hand shape. It combines motion/hand-change
signals, hand-count transitions, temporal anchors, and minimum spacing to
propose frames for visual review.

Run from the project root:
    python 19_auto_transition_aware_selector.py

Outputs are written to:
    transition_aware_experiment/automatic_prototype/

No original data is modified.
"""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from config import LETTER_A_METADATA_DIR, TRANSITION_EXPERIMENT_DIR

ANALYSIS = LETTER_A_METADATA_DIR / "dynamic_frame_analysis.csv"
BASELINE = LETTER_A_METADATA_DIR / "dynamic_frame_selection.csv"
OUT = TRANSITION_EXPERIMENT_DIR / "automatic_prototype"

VIDEO = "A_bird_in_the_hand_is_worth_two_in_the_bush.mp4"
INTERVALS = {
    "bird_806_842": (806, 842, [806, 810, 816, 822, 824, 828, 834, 838, 842]),
    "bird_966_992": (966, 992, [966, 970, 974, 978, 982, 986, 990, 992]),
}
MIN_ANALYSED_ROW_GAP = 2  # 2 analysis rows = 4 source video frames


def fail(message):
    print(f"\nERROR: {message}")
    sys.exit(1)


def choose_frames(part):
    """Choose interval anchors, hand-count transitions and separated score peaks."""
    part = part.sort_values("frame_index").reset_index(drop=True).copy()
    n = len(part)
    if n <= 2:
        return [int(x) for x in part["frame_index"]]

    # Normalize each signal robustly to [0, 1] using percentile scaling.
    signals = []
    for col in ("combined_score", "optical_flow", "hand_change"):
        values = pd.to_numeric(part[col], errors="coerce").fillna(0).to_numpy(float)
        lo = np.nanpercentile(values, 10)
        hi = np.nanpercentile(values, 90)
        if hi > lo:
            scaled = np.clip((values - lo) / (hi - lo), 0, 1)
        else:
            scaled = np.zeros(n)
        signals.append(scaled)

    combined, flow, hand_change = signals
    part["prototype_score"] = (
        0.45 * combined + 0.25 * flow + 0.30 * hand_change
    )

    # Detect hand-count changes as event candidates.
    counts = pd.to_numeric(part["hand_count"], errors="coerce").fillna(-1)
    changed = counts.ne(counts.shift(1))
    changed.iloc[0] = False
    transition_indices = set(np.flatnonzero(changed.to_numpy()).tolist())

    # Detect local maxima in the fused score.
    scores = part["prototype_score"].to_numpy(float)
    peak_indices = set()
    for i in range(1, n - 1):
        if scores[i] >= scores[i - 1] and scores[i] >= scores[i + 1]:
            if scores[i] >= np.percentile(scores, 60):
                peak_indices.add(i)

    # Endpoints and hand-count changes are mandatory; peaks are added by score.
    selected = {0, n - 1} | transition_indices
    ranked_peaks = sorted(peak_indices, key=lambda i: scores[i], reverse=True)

    for idx in ranked_peaks:
        if all(abs(idx - chosen) >= MIN_ANALYSED_ROW_GAP for chosen in selected):
            selected.add(idx)

    # Ensure a compact result: cap at 12 frames, preserving endpoints and
    # transition frames first, then highest-scoring remaining candidates.
    mandatory = {0, n - 1} | transition_indices
    if len(mandatory) > 12:
        # Keep endpoints plus transitions with strongest neighbouring score.
        trans_ranked = sorted(
            transition_indices,
            key=lambda i: scores[i],
            reverse=True
        )
        mandatory = {0, n - 1} | set(trans_ranked[:10])
    final = set(mandatory)
    remaining = sorted(
        (i for i in selected if i not in final),
        key=lambda i: scores[i],
        reverse=True
    )
    for idx in remaining:
        if len(final) >= 12:
            break
        if all(abs(idx - chosen) >= MIN_ANALYSED_ROW_GAP for chosen in final):
            final.add(idx)

    return sorted(int(part.loc[i, "frame_index"]) for i in final), part, transition_indices


def main():
    print("Smart Samvada — Automatic transition-aware selector")
    print("-" * 58)

    if not ANALYSIS.exists():
        fail(f"Missing input: {ANALYSIS}")
    if not BASELINE.exists():
        fail(f"Missing input: {BASELINE}")

    data = pd.read_csv(ANALYSIS)
    baseline = pd.read_csv(BASELINE)
    required = {
        "video", "frame_index", "timestamp_seconds", "optical_flow",
        "hand_change", "hand_count", "combined_score"
    }
    missing = required - set(data.columns)
    if missing:
        fail(f"Analysis CSV missing columns: {sorted(missing)}")

    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    summaries = []

    for label, (start, end, reference_candidates) in INTERVALS.items():
        part = data[
            (data["video"] == VIDEO)
            & (data["frame_index"] >= start)
            & (data["frame_index"] <= end)
        ].copy()

        if part.empty:
            fail(f"No rows found for interval {label}")

        chosen, scored_part, transition_indices = choose_frames(part)
        scored_part["automatic_selected"] = (
            scored_part["frame_index"].astype(int).isin(chosen)
        )
        scored_part["reference_candidate"] = (
            scored_part["frame_index"].astype(int).isin(reference_candidates)
        )

        base = sorted(
            baseline.loc[
                (baseline["video"] == VIDEO)
                & (baseline["frame_index"] >= start)
                & (baseline["frame_index"] <= end),
                "frame_index"
            ].dropna().astype(int).tolist()
        )

        scored_part["baseline_selected"] = (
            scored_part["frame_index"].astype(int).isin(base)
        )
        scored_part["interval"] = label
        all_rows.append(scored_part)

        chosen_set = set(chosen)
        ref_set = set(reference_candidates)
        summaries.append({
            "interval": label,
            "analysed_frames": int(len(part)),
            "baseline_frames": base,
            "baseline_count": len(base),
            "automatic_frames": chosen,
            "automatic_count": len(chosen),
            "reference_candidate_frames": reference_candidates,
            "reference_candidates_captured": sorted(chosen_set & ref_set),
            "reference_candidate_recall": round(
                len(chosen_set & ref_set) / len(ref_set), 3
            ),
            "hand_count_transition_frames": [
                int(scored_part.loc[i, "frame_index"])
                for i in sorted(transition_indices)
            ],
            "note": (
                "Reference candidates are visual-review examples, not ground "
                "truth. This prototype uses proxy signals from the CSV and "
                "does not measure ISL semantic correctness."
            )
        })

        print(f"\n{label}")
        print(f"  Analysed rows: {len(part)}")
        print(f"  Baseline: {base}")
        print(f"  Automatic: {chosen}")
        print(
            "  Reference candidate coverage: "
            f"{len(chosen_set & ref_set)}/{len(ref_set)}"
        )

    combined = pd.concat(all_rows, ignore_index=True)
    report_path = OUT / "automatic_selection_details.csv"
    combined.to_csv(report_path, index=False)

    summary_path = OUT / "automatic_selection_summary.json"
    summary_path.write_text(
        json.dumps({
            "video": VIDEO,
            "method": (
                "Fused percentile-normalized combined score, optical flow, "
                "hand-change, hand-count transitions, temporal anchors, "
                "minimum spacing, and a 12-frame cap per interval."
            ),
            "interval_results": summaries,
            "caution": (
                "Experimental proposal only. Validate candidate frames "
                "visually and with ISL expertise before changing production "
                "frame selection."
            )
        }, indent=2),
        encoding="utf-8"
    )

    print("\nReports created:")
    print(report_path)
    print(summary_path)
    print("\nNo original dataset files were changed.")


if __name__ == "__main__":
    main()
