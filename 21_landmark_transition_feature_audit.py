#!/usr/bin/env python3
"""
Smart Samvada — landmark transition feature audit (Version 2 preparation).

Reads the new 33-frame experimental NPZ and the original per-frame motion CSV.
Computes per-hand:
- normalized wrist-relative finger configuration
- hand-centre movement
- palm orientation proxy
- left/right hand distance when both hands are available

Then computes consecutive-frame changes and a fused transition score.
This is an audit/report only: it does not select production frames or alter
existing files.

Run from the project root:
    python 21_landmark_transition_feature_audit.py
"""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from config import LETTER_A_METADATA_DIR, TRANSITION_EXPERIMENT_DIR

NPZ_PATH = (
    TRANSITION_EXPERIMENT_DIR / "landmark_extraction"
    / "bird_transition_interval_hand_landmarks.npz"
)
ANALYSIS_CSV = LETTER_A_METADATA_DIR / "dynamic_frame_analysis.csv"
OUT = TRANSITION_EXPERIMENT_DIR / "landmark_feature_audit"

VIDEO = "A_bird_in_the_hand_is_worth_two_in_the_bush.mp4"


def fail(message):
    print(f"\nERROR: {message}")
    sys.exit(1)


def unit(v):
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    return v / norm


def hand_features(hand):
    """Return scale-normalized shape, centre, and palm normal for one hand."""
    if hand.shape != (21, 3) or not np.isfinite(hand).all():
        return None

    # MediaPipe hand landmark convention: wrist 0; MCP joints 5, 9, 13, 17.
    wrist = hand[0]
    palm_scale = np.linalg.norm(hand[9] - wrist)
    if not np.isfinite(palm_scale) or palm_scale < 1e-5:
        return None

    relative = (hand - wrist) / palm_scale
    centre = np.mean(hand[[0, 5, 9, 13, 17]], axis=0)

    # Palm normal estimated from wrist-to-index-MCP and wrist-to-little-MCP.
    v1 = hand[5] - wrist
    v2 = hand[17] - wrist
    normal = unit(np.cross(v1, v2))

    return {
        "shape": relative.astype(np.float32),
        "centre": centre.astype(np.float32),
        "normal": normal,
        "scale": float(palm_scale),
    }


def cosine_angle(a, b):
    if a is None or b is None:
        return np.nan
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return float(np.arccos(dot))


def main():
    print("Smart Samvada — landmark transition feature audit")
    print("-" * 58)

    if not NPZ_PATH.exists():
        fail(f"Landmark NPZ not found: {NPZ_PATH}")
    if not ANALYSIS_CSV.exists():
        fail(f"Analysis CSV not found: {ANALYSIS_CSV}")

    data = np.load(NPZ_PATH, allow_pickle=False)
    required_npz = {
        "frame_indices", "timestamps_seconds", "hand_landmarks",
        "hand_landmarks_raw", "hand_identity_status"
    }
    missing = required_npz - set(data.files)
    if missing:
        fail(f"NPZ missing keys: {sorted(missing)}")

    frame_indices = data["frame_indices"].astype(int)
    timestamps = data["timestamps_seconds"].astype(float)
    hands = data["hand_landmarks"].astype(float)
    identity = data["hand_identity_status"].astype(str)

    if hands.shape != (len(frame_indices), 2, 21, 3):
        fail(f"Unexpected hand_landmarks shape: {hands.shape}")

    motion = pd.read_csv(ANALYSIS_CSV)
    motion = motion[
        (motion["video"] == VIDEO)
        & (motion["frame_index"].isin(frame_indices))
    ][["frame_index", "optical_flow", "hand_change", "combined_score"]]

    rows = []
    cached = []
    for i, frame_no in enumerate(frame_indices):
        left = hand_features(hands[i, 0])
        right = hand_features(hands[i, 1])

        both = left is not None and right is not None
        inter_distance = (
            float(np.linalg.norm(left["centre"] - right["centre"]))
            if both else np.nan
        )

        rows.append({
            "frame_index": int(frame_no),
            "timestamp_seconds": float(timestamps[i]),
            "identity_status": identity[i],
            "left_available": left is not None,
            "right_available": right is not None,
            "both_hands_available": both,
            "left_palm_scale": left["scale"] if left else np.nan,
            "right_palm_scale": right["scale"] if right else np.nan,
            "left_centre_x": left["centre"][0] if left else np.nan,
            "left_centre_y": left["centre"][1] if left else np.nan,
            "left_centre_z": left["centre"][2] if left else np.nan,
            "right_centre_x": right["centre"][0] if right else np.nan,
            "right_centre_y": right["centre"][1] if right else np.nan,
            "right_centre_z": right["centre"][2] if right else np.nan,
            "inter_hand_distance": inter_distance,
        })
        cached.append((left, right))

    features = pd.DataFrame(rows).sort_values("frame_index").reset_index(drop=True)

    # Compute consecutive valid-frame feature changes. If a hand is absent or
    # identity is ambiguous, the corresponding change remains NaN.
    changes = []
    for i in range(len(features)):
        row = {
            "frame_index": int(frame_indices[i]),
            "timestamp_seconds": float(timestamps[i]),
            "interval_seconds": np.nan,
            "left_shape_change": np.nan,
            "right_shape_change": np.nan,
            "left_centre_speed": np.nan,
            "right_centre_speed": np.nan,
            "left_palm_rotation_rad": np.nan,
            "right_palm_rotation_rad": np.nan,
            "inter_hand_distance_change": np.nan,
        }
        if i > 0:
            dt = float(timestamps[i] - timestamps[i - 1])
            row["interval_seconds"] = dt
            prev_l, prev_r = cached[i - 1]
            curr_l, curr_r = cached[i]

            if dt > 0 and prev_l and curr_l:
                row["left_shape_change"] = float(
                    np.linalg.norm(curr_l["shape"] - prev_l["shape"])
                    / np.sqrt(curr_l["shape"].size)
                )
                row["left_centre_speed"] = float(
                    np.linalg.norm(curr_l["centre"] - prev_l["centre"]) / dt
                )
                angle = cosine_angle(prev_l["normal"], curr_l["normal"])
                row["left_palm_rotation_rad"] = angle

            if dt > 0 and prev_r and curr_r:
                row["right_shape_change"] = float(
                    np.linalg.norm(curr_r["shape"] - prev_r["shape"])
                    / np.sqrt(curr_r["shape"].size)
                )
                row["right_centre_speed"] = float(
                    np.linalg.norm(curr_r["centre"] - prev_r["centre"]) / dt
                )
                angle = cosine_angle(prev_r["normal"], curr_r["normal"])
                row["right_palm_rotation_rad"] = angle

            prev_both = prev_l is not None and prev_r is not None
            curr_both = curr_l is not None and curr_r is not None
            if prev_both and curr_both:
                prev_dist = np.linalg.norm(prev_l["centre"] - prev_r["centre"])
                curr_dist = np.linalg.norm(curr_l["centre"] - curr_r["centre"])
                row["inter_hand_distance_change"] = float(
                    abs(curr_dist - prev_dist) / dt
                )
        changes.append(row)

    change_df = pd.DataFrame(changes)
    report = features.merge(change_df, on=["frame_index", "timestamp_seconds"])
    report = report.merge(motion, on="frame_index", how="left")

    # Fused score is a diagnostic rank score, not a calibrated probability.
    components = [
        "left_shape_change", "right_shape_change",
        "left_centre_speed", "right_centre_speed",
        "left_palm_rotation_rad", "right_palm_rotation_rad",
        "inter_hand_distance_change", "combined_score"
    ]
    normalized = {}
    for col in components:
        values = pd.to_numeric(report[col], errors="coerce")
        lo = values.quantile(0.10)
        hi = values.quantile(0.90)
        if pd.isna(lo) or pd.isna(hi) or hi <= lo:
            normalized[col] = pd.Series(np.nan, index=report.index)
        else:
            normalized[col] = ((values - lo) / (hi - lo)).clip(0, 1)

    # Average only available components per frame.
    norm_df = pd.DataFrame(normalized)
    report["landmark_transition_score"] = norm_df[
        [
            "left_shape_change", "right_shape_change",
            "left_centre_speed", "right_centre_speed",
            "left_palm_rotation_rad", "right_palm_rotation_rad",
            "inter_hand_distance_change"
        ]
    ].mean(axis=1, skipna=True)
    report["diagnostic_fusion_score"] = pd.concat(
        [
            report["landmark_transition_score"],
            norm_df["combined_score"]
        ],
        axis=1
    ).mean(axis=1, skipna=True)

    OUT.mkdir(parents=True, exist_ok=True)
    feature_path = OUT / "per_frame_hand_features.csv"
    transition_path = OUT / "per_transition_landmark_changes.csv"
    summary_path = OUT / "landmark_feature_audit_summary.json"

    report.to_csv(feature_path, index=False)
    change_df.to_csv(transition_path, index=False)

    summary = {
        "video": VIDEO,
        "frames_processed": int(len(frame_indices)),
        "mapped_identity_frames": int(np.sum(identity == "mapped")),
        "ambiguous_identity_frames": int(np.sum(identity == "ambiguous_identity")),
        "no_hand_frames": int(np.sum(identity == "no_hands")),
        "frames_with_both_hands": int(features["both_hands_available"].sum()),
        "frames_with_left_hand": int(features["left_available"].sum()),
        "frames_with_right_hand": int(features["right_available"].sum()),
        "mean_landmark_transition_score": (
            float(report["landmark_transition_score"].mean())
            if report["landmark_transition_score"].notna().any() else None
        ),
        "top_transition_frames": report.nlargest(
            min(10, len(report)), "diagnostic_fusion_score"
        )[["frame_index", "diagnostic_fusion_score"]].to_dict("records"),
        "outputs": [str(feature_path), str(transition_path)],
        "caution": (
            "These are geometric proxies. Landmark motion, normalized shape "
            "distance, and palm-normal angle are not semantic ISL labels. "
            "Interpret results alongside video review and signer expertise."
        )
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Frames processed: {len(frame_indices)}")
    print(f"Mapped identity frames: {summary['mapped_identity_frames']}")
    print(f"Ambiguous identity frames: {summary['ambiguous_identity_frames']}")
    print(f"No-hand frames: {summary['no_hand_frames']}")
    print(f"Frames with both hands: {summary['frames_with_both_hands']}")
    print("\nTop candidate transition frames:")
    print(report.nlargest(
        min(10, len(report)), "diagnostic_fusion_score"
    )[["frame_index", "landmark_transition_score", "diagnostic_fusion_score"]]
      .to_string(index=False))
    print("\nReports created:")
    print(feature_path)
    print(transition_path)
    print(summary_path)
    print("\nNo original project files were modified.")


if __name__ == "__main__":
    main()
