#!/usr/bin/env python3
"""
Smart Samvada — corrected, interval-aware landmark transition audit.

Fixes in this version:
1. Processes the two frame intervals independently.
2. Never computes a transition across the gap between intervals.
3. Keeps landmark-transition scores separate from original motion scores.
4. Does not rank a frame using a motion score when landmark features are NaN.
5. Reports the number of valid hand-to-hand consecutive comparisons.

This is still a diagnostic prototype, not a validated ISL selector.

Run from project root:
    python 22_corrected_landmark_transition_audit.py
"""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from config import LETTER_A_METADATA_DIR, TRANSITION_EXPERIMENT_DIR

NPZ_PATH = TRANSITION_EXPERIMENT_DIR / "landmark_extraction" / "bird_transition_interval_hand_landmarks.npz"
ANALYSIS_CSV = LETTER_A_METADATA_DIR / "dynamic_frame_analysis.csv"
OUT = TRANSITION_EXPERIMENT_DIR / "corrected_landmark_audit"
VIDEO = "A_bird_in_the_hand_is_worth_two_in_the_bush.mp4"
INTERVALS = {"bird_806_842": (806, 842), "bird_966_992": (966, 992)}


def fail(message):
    print(f"\nERROR: {message}")
    sys.exit(1)


def unit(v):
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    return v / norm


def hand_features(hand):
    if hand.shape != (21, 3) or not np.isfinite(hand).all():
        return None
    wrist = hand[0]
    scale = np.linalg.norm(hand[9] - wrist)
    if not np.isfinite(scale) or scale < 1e-5:
        return None
    shape = (hand - wrist) / scale
    centre = np.mean(hand[[0, 5, 9, 13, 17]], axis=0)
    normal = unit(np.cross(hand[5] - wrist, hand[17] - wrist))
    return {"shape": shape, "centre": centre, "normal": normal}


def angle_between(a, b):
    if a is None or b is None:
        return np.nan
    return float(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))


def robust_scale(series):
    s = pd.to_numeric(series, errors="coerce")
    valid = s.dropna()
    if len(valid) < 2:
        return pd.Series(np.nan, index=series.index)
    lo, hi = valid.quantile(0.10), valid.quantile(0.90)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return pd.Series(np.nan, index=series.index)
    return ((s - lo) / (hi - lo)).clip(0, 1)


def main():
    print("Smart Samvada — corrected landmark transition audit")
    print("-" * 58)

    if not NPZ_PATH.exists():
        fail(f"Missing NPZ: {NPZ_PATH}")
    if not ANALYSIS_CSV.exists():
        fail(f"Missing analysis CSV: {ANALYSIS_CSV}")

    z = np.load(NPZ_PATH, allow_pickle=False)
    indices = z["frame_indices"].astype(int)
    times = z["timestamps_seconds"].astype(float)
    hands = z["hand_landmarks"].astype(float)
    identities = z["hand_identity_status"].astype(str)

    motion = pd.read_csv(ANALYSIS_CSV)
    motion = motion[motion["video"] == VIDEO].copy()
    motion = motion.set_index("frame_index")

    OUT.mkdir(parents=True, exist_ok=True)
    all_reports = []
    summaries = []

    for label, (start, end) in INTERVALS.items():
        positions = np.where((indices >= start) & (indices <= end))[0]
        if len(positions) == 0:
            fail(f"No NPZ frames found for {label}")

        rows = []
        feature_cache = []
        for p in positions:
            left = hand_features(hands[p, 0])
            right = hand_features(hands[p, 1])
            feature_cache.append((left, right))
            rows.append({
                "interval": label,
                "frame_index": int(indices[p]),
                "timestamp_seconds": float(times[p]),
                "identity_status": identities[p],
                "left_available": left is not None,
                "right_available": right is not None,
                "both_hands_available": left is not None and right is not None,
                "inter_hand_distance": (
                    float(np.linalg.norm(left["centre"] - right["centre"]))
                    if left is not None and right is not None else np.nan
                ),
            })

        report = pd.DataFrame(rows)
        transition_rows = []
        for j, p in enumerate(positions):
            out = {
                "interval": label,
                "frame_index": int(indices[p]),
                "timestamp_seconds": float(times[p]),
                "previous_frame_index": np.nan,
                "delta_seconds": np.nan,
                "left_shape_change": np.nan,
                "right_shape_change": np.nan,
                "left_centre_speed": np.nan,
                "right_centre_speed": np.nan,
                "left_palm_rotation_rad": np.nan,
                "right_palm_rotation_rad": np.nan,
                "inter_hand_distance_change_per_sec": np.nan,
                "valid_hand_transition_count": 0,
            }
            if j > 0:
                prev_p = positions[j - 1]
                dt = float(times[p] - times[prev_p])
                out["previous_frame_index"] = int(indices[prev_p])
                out["delta_seconds"] = dt
                prev_l, prev_r = feature_cache[j - 1]
                curr_l, curr_r = feature_cache[j]
                valid_count = 0

                if dt > 0 and prev_l is not None and curr_l is not None:
                    out["left_shape_change"] = float(
                        np.linalg.norm(curr_l["shape"] - prev_l["shape"])
                        / np.sqrt(curr_l["shape"].size)
                    )
                    out["left_centre_speed"] = float(
                        np.linalg.norm(curr_l["centre"] - prev_l["centre"]) / dt
                    )
                    out["left_palm_rotation_rad"] = angle_between(
                        prev_l["normal"], curr_l["normal"]
                    )
                    valid_count += 1

                if dt > 0 and prev_r is not None and curr_r is not None:
                    out["right_shape_change"] = float(
                        np.linalg.norm(curr_r["shape"] - prev_r["shape"])
                        / np.sqrt(curr_r["shape"].size)
                    )
                    out["right_centre_speed"] = float(
                        np.linalg.norm(curr_r["centre"] - prev_r["centre"]) / dt
                    )
                    out["right_palm_rotation_rad"] = angle_between(
                        prev_r["normal"], curr_r["normal"]
                    )
                    valid_count += 1

                if (
                    dt > 0 and prev_l is not None and prev_r is not None
                    and curr_l is not None and curr_r is not None
                ):
                    prev_d = np.linalg.norm(prev_l["centre"] - prev_r["centre"])
                    curr_d = np.linalg.norm(curr_l["centre"] - curr_r["centre"])
                    out["inter_hand_distance_change_per_sec"] = float(
                        abs(curr_d - prev_d) / dt
                    )
                out["valid_hand_transition_count"] = valid_count
            transition_rows.append(out)

        trans = pd.DataFrame(transition_rows)
        report = report.merge(trans, on=["interval", "frame_index", "timestamp_seconds"])
        if "combined_score" in motion.columns:
            report["original_motion_score"] = report["frame_index"].map(motion["combined_score"])
        else:
            report["original_motion_score"] = np.nan

        feature_cols = [
            "left_shape_change", "right_shape_change",
            "left_centre_speed", "right_centre_speed",
            "left_palm_rotation_rad", "right_palm_rotation_rad",
            "inter_hand_distance_change_per_sec"
        ]
        scaled_cols = []
        for col in feature_cols:
            scaled_name = col + "_scaled"
            report[scaled_name] = robust_scale(report[col])
            scaled_cols.append(scaled_name)

        # Landmark score exists only when at least one geometric transition
        # feature is available. It never silently falls back to motion-only.
        report["landmark_transition_score"] = report[scaled_cols].mean(axis=1, skipna=True)
        no_landmark = report[scaled_cols].notna().sum(axis=1) == 0
        report.loc[no_landmark, "landmark_transition_score"] = np.nan

        report["original_motion_score_scaled"] = robust_scale(report["original_motion_score"])
        report["combined_diagnostic_score"] = (
            0.75 * report["landmark_transition_score"]
            + 0.25 * report["original_motion_score_scaled"]
        )
        report.loc[report["landmark_transition_score"].isna(), "combined_diagnostic_score"] = np.nan

        valid = report.dropna(subset=["landmark_transition_score"])
        top = valid.nlargest(
            min(8, len(valid)), "combined_diagnostic_score"
        )[["frame_index", "landmark_transition_score", "combined_diagnostic_score"]]

        summaries.append({
            "interval": label,
            "frames": int(len(report)),
            "frames_with_landmark_transition_score": int(report["landmark_transition_score"].notna().sum()),
            "valid_consecutive_hand_transitions": int((report["valid_hand_transition_count"] > 0).sum()),
            "frames_with_both_hands": int(report["both_hands_available"].sum()),
            "top_frames_with_valid_landmark_score": top.to_dict("records"),
            "note": "Scores are geometric proxies, not semantic ISL labels."
        })
        all_reports.append(report)

        print(f"\n{label}")
        print(f"  Frames: {len(report)}")
        print(f"  Frames with valid landmark score: {report['landmark_transition_score'].notna().sum()}")
        print(f"  Valid consecutive hand transitions: {(report['valid_hand_transition_count'] > 0).sum()}")
        print("  Top frames (landmark score required):")
        if len(top):
            print(top.to_string(index=False))
        else:
            print("  No valid landmark transition scores in this interval.")

    combined = pd.concat(all_reports, ignore_index=True)
    csv_path = OUT / "corrected_interval_transition_scores.csv"
    combined.to_csv(csv_path, index=False)
    summary_path = OUT / "corrected_audit_summary.json"
    summary_path.write_text(json.dumps({
        "video": VIDEO,
        "interval_results": summaries,
        "method": "Independent interval scoring; landmark features required for ranking; motion score only contributes when landmark score exists.",
        "caution": "Prototype diagnostic only. Validate visually and with ISL experts."
    }, indent=2), encoding="utf-8")

    print("\nReports created:")
    print(csv_path)
    print(summary_path)
    print("\nNo original files were modified.")


if __name__ == "__main__":
    main()
