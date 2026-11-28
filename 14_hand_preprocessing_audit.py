#!/usr/bin/env python3
"""
Hand preprocessing audit for the ISL_AI_System pilot.

Reads existing v2 landmark NPZ files and produces CSV/JSON reports.
It does NOT modify, clip, normalize, delete, or overwrite landmark data.

Expected input:
  landmark_data/A/<video_name>/landmarks.npz

Expected NPZ keys (from 06_extract_multimodal_landmarks_v2.py):
  hand_landmarks              (N, 2, 21, 3), fixed slots: 0=Left, 1=Right
  hand_landmarks_raw          (N, D, 21, 3), raw detections
  hand_identity_status        (N,), strings

Outputs:
  quality_reports/A_v2/hand_preprocessing_audit/
    frame_hand_readiness.csv
    video_hand_readiness.csv
    hand_preprocessing_summary.json

Run from project root:
  python 14_hand_preprocessing_audit.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_ROOT = PROJECT_ROOT / "landmark_data" / "A"
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "quality_reports"
    / "A_v2"
    / "hand_preprocessing_audit"
)

# Conservative thresholds. These are audit labels, not deletion rules.
MIN_LANDMARKS_FOR_USABLE_HAND = 15
MIN_IN_FRAME_RATIO_FOR_RETAIN = 0.90
MIN_IN_FRAME_RATIO_FOR_REVIEW = 0.70
MIN_WRIST_PALM_POINTS = 4

# MediaPipe Hands landmark indices:
# 0 wrist; 1,5,9,13,17 palm/base anchors; 4,8,12,16,20 fingertips.
WRIST_INDEX = 0
PALM_BASE_INDICES = [0, 1, 5, 9, 13, 17]
FINGERTIP_INDICES = [4, 8, 12, 16, 20]
FINGER_JOINT_INDICES = [
    2, 3, 6, 7, 10, 11, 14, 15, 18, 19
]


def decode_strings(values: np.ndarray) -> list[str]:
    result: list[str] = []
    for value in values:
        if isinstance(value, bytes):
            result.append(value.decode("utf-8", errors="replace"))
        else:
            result.append(str(value))
    return result


def finite_xy(points: np.ndarray) -> np.ndarray:
    return np.isfinite(points[..., 0]) & np.isfinite(points[..., 1])


def safe_float(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def analyze_hand(hand: np.ndarray) -> dict[str, Any]:
    """Analyze one hand array shaped (21, 3), without changing its values."""
    xy_valid = finite_xy(hand)
    valid_count = int(xy_valid.sum())

    if valid_count:
        xy = hand[xy_valid, :2]
        in_bounds = (
            (xy[:, 0] >= 0.0)
            & (xy[:, 0] <= 1.0)
            & (xy[:, 1] >= 0.0)
            & (xy[:, 1] <= 1.0)
        )
        in_bounds_count = int(in_bounds.sum())
        out_count = valid_count - in_bounds_count
        in_ratio = in_bounds_count / valid_count
    else:
        in_bounds_count = 0
        out_count = 0
        in_ratio = 0.0

    palm_valid = int(xy_valid[PALM_BASE_INDICES].sum())
    fingertip_valid = int(xy_valid[FINGERTIP_INDICES].sum())
    finger_joint_valid = int(xy_valid[FINGER_JOINT_INDICES].sum())
    wrist_valid = bool(xy_valid[WRIST_INDEX])

    if valid_count == 0:
        completeness = "missing"
    elif valid_count == 21:
        completeness = "complete"
    else:
        completeness = "partial"

    return {
        "valid_landmarks": valid_count,
        "completeness": completeness,
        "in_frame_landmarks": in_bounds_count,
        "out_of_frame_landmarks": out_count,
        "in_frame_ratio": in_ratio,
        "wrist_available": wrist_valid,
        "palm_base_available": palm_valid,
        "fingertips_available": fingertip_valid,
        "finger_joints_available": finger_joint_valid,
        "usable_hand": (
            valid_count >= MIN_LANDMARKS_FOR_USABLE_HAND
            and wrist_valid
            and palm_valid >= MIN_WRIST_PALM_POINTS
        ),
    }


def classify_frame(
    left: dict[str, Any],
    right: dict[str, Any],
    identity_status: str,
    raw_detection_count: int,
) -> tuple[str, str]:
    usable_hands = int(left["usable_hand"]) + int(right["usable_hand"])
    any_mapped = left["valid_landmarks"] > 0 or right["valid_landmarks"] > 0

    if not any_mapped and raw_detection_count == 0:
        return "exclude_candidate", "No mapped or raw hand detection; verify manually"
    if not any_mapped and raw_detection_count > 0:
        return "review", "Raw hand detection exists but identity was not mapped"
    if identity_status.lower() in {"ambiguous", "ambiguous_identity"}:
        return "review", "Hand identity is ambiguous; raw detections preserved"
    if usable_hands == 0:
        return "review", "No hand has enough valid landmarks and palm/wrist anchors"

    ratios = [
        h["in_frame_ratio"]
        for h in (left, right)
        if h["valid_landmarks"] > 0
    ]
    min_ratio = min(ratios) if ratios else 0.0
    partial = any(
        h["completeness"] != "complete"
        for h in (left, right)
        if h["valid_landmarks"] > 0
    )
    has_oob = any(h["out_of_frame_landmarks"] > 0 for h in (left, right))

    if min_ratio < MIN_IN_FRAME_RATIO_FOR_REVIEW:
        return "review", "A detected hand has substantial out-of-frame landmarks"
    if partial or has_oob or min_ratio < MIN_IN_FRAME_RATIO_FOR_RETAIN:
        return "review", "Partial hand or boundary-truncation flag"
    return "retain", "Usable hand landmarks with acceptable in-frame coverage"


def main() -> None:
    if not INPUT_ROOT.exists():
        raise FileNotFoundError(
            f"Input folder not found: {INPUT_ROOT}\n"
            "Run this script from the project directory after landmark extraction."
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    npz_files = sorted(INPUT_ROOT.glob("*/landmarks.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No landmarks.npz files found under {INPUT_ROOT}")

    frame_rows: list[dict[str, Any]] = []
    video_rows: list[dict[str, Any]] = []
    total_frames = 0
    total_raw_detections = 0
    overall_counts = {"retain": 0, "review": 0, "exclude_candidate": 0}

    for npz_path in npz_files:
        video_name = npz_path.parent.name
        try:
            with np.load(npz_path, allow_pickle=False) as data:
                required = {"hand_landmarks", "hand_landmarks_raw", "hand_identity_status"}
                missing = required.difference(data.files)
                if missing:
                    raise KeyError(f"Missing NPZ keys: {sorted(missing)}")

                mapped = np.asarray(data["hand_landmarks"])
                raw = np.asarray(data["hand_landmarks_raw"])
                statuses = decode_strings(np.asarray(data["hand_identity_status"]))

            if mapped.ndim != 4 or mapped.shape[1:] != (2, 21, 3):
                raise ValueError(
                    f"Unexpected hand_landmarks shape {mapped.shape}; expected (N,2,21,3)"
                )
            n_frames = mapped.shape[0]
            if len(statuses) != n_frames or raw.shape[0] != n_frames:
                raise ValueError("Frame counts differ across NPZ arrays")

            counts = {"retain": 0, "review": 0, "exclude_candidate": 0}
            video_raw = 0
            video_oob = 0
            video_valid = 0
            video_left_frames = 0
            video_right_frames = 0
            video_both_frames = 0

            for i in range(n_frames):
                left = analyze_hand(mapped[i, 0])
                right = analyze_hand(mapped[i, 1])
                raw_count = int(
                    np.isfinite(raw[i, :, :, :2]).all(axis=-1).any(axis=-1).sum()
                ) if raw.ndim == 4 and raw.shape[1] > 0 else 0

                decision, reason = classify_frame(
                    left, right, statuses[i], raw_count
                )
                counts[decision] += 1
                overall_counts[decision] += 1

                left_present = left["valid_landmarks"] > 0
                right_present = right["valid_landmarks"] > 0
                video_left_frames += int(left_present)
                video_right_frames += int(right_present)
                video_both_frames += int(left_present and right_present)

                frame_oob = (
                    left["out_of_frame_landmarks"]
                    + right["out_of_frame_landmarks"]
                )
                frame_valid = left["valid_landmarks"] + right["valid_landmarks"]
                video_oob += frame_oob
                video_valid += frame_valid
                video_raw += raw_count

                frame_rows.append({
                    "video": video_name,
                    "frame_index": i,
                    "identity_status": statuses[i],
                    "raw_hand_detections": raw_count,
                    "left_valid_landmarks": left["valid_landmarks"],
                    "left_completeness": left["completeness"],
                    "left_in_frame_ratio": round(left["in_frame_ratio"], 4),
                    "left_out_of_frame_landmarks": left["out_of_frame_landmarks"],
                    "left_wrist_available": left["wrist_available"],
                    "left_palm_base_available": left["palm_base_available"],
                    "left_fingertips_available": left["fingertips_available"],
                    "left_finger_joints_available": left["finger_joints_available"],
                    "left_usable_hand": left["usable_hand"],
                    "right_valid_landmarks": right["valid_landmarks"],
                    "right_completeness": right["completeness"],
                    "right_in_frame_ratio": round(right["in_frame_ratio"], 4),
                    "right_out_of_frame_landmarks": right["out_of_frame_landmarks"],
                    "right_wrist_available": right["wrist_available"],
                    "right_palm_base_available": right["palm_base_available"],
                    "right_fingertips_available": right["fingertips_available"],
                    "right_finger_joints_available": right["finger_joints_available"],
                    "right_usable_hand": right["usable_hand"],
                    "total_valid_hand_landmarks": frame_valid,
                    "total_out_of_frame_hand_landmarks": frame_oob,
                    "decision": decision,
                    "decision_reason": reason,
                })

            total_frames += n_frames
            total_raw_detections += video_raw
            overall_video_valid = video_valid
            overall_video_oob = video_oob
            video_rows.append({
                "video": video_name,
                "frames": n_frames,
                "retain_frames": counts["retain"],
                "review_frames": counts["review"],
                "exclude_candidate_frames": counts["exclude_candidate"],
                "left_hand_frames": video_left_frames,
                "right_hand_frames": video_right_frames,
                "both_hands_frames": video_both_frames,
                "raw_hand_detections": video_raw,
                "mapped_valid_landmarks": overall_video_valid,
                "mapped_out_of_frame_landmarks": overall_video_oob,
                "mapped_in_frame_ratio": round(
                    (overall_video_valid - overall_video_oob) / overall_video_valid, 4
                ) if overall_video_valid else None,
            })
            print(
                f"{video_name}: {n_frames} frames | "
                f"retain={counts['retain']} review={counts['review']} "
                f"exclude-candidate={counts['exclude_candidate']}"
            )

        except Exception as exc:
            print(f"ERROR {video_name}: {exc}")
            video_rows.append({
                "video": video_name,
                "error": str(exc),
            })

    frame_csv = OUTPUT_ROOT / "frame_hand_readiness.csv"
    video_csv = OUTPUT_ROOT / "video_hand_readiness.csv"

    if frame_rows:
        with frame_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(frame_rows[0].keys()))
            writer.writeheader()
            writer.writerows(frame_rows)

    if video_rows:
        fields = list(dict.fromkeys(k for row in video_rows for k in row.keys()))
        with video_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(video_rows)

    summary = {
        "input_root": str(INPUT_ROOT),
        "output_root": str(OUTPUT_ROOT),
        "videos_found": len(npz_files),
        "frames_analyzed": total_frames,
        "frame_decisions": overall_counts,
        "raw_hand_detections": total_raw_detections,
        "thresholds": {
            "min_landmarks_for_usable_hand": MIN_LANDMARKS_FOR_USABLE_HAND,
            "min_in_frame_ratio_for_retain": MIN_IN_FRAME_RATIO_FOR_RETAIN,
            "min_in_frame_ratio_for_review": MIN_IN_FRAME_RATIO_FOR_REVIEW,
            "min_wrist_palm_points": MIN_WRIST_PALM_POINTS,
        },
        "important_note": (
            "Audit only. No landmark values were modified. "
            "exclude_candidate is a manual-review candidate, not automatic deletion. "
            "Out-of-frame coordinates are not clipped."
        ),
        "outputs": [
            str(frame_csv),
            str(video_csv),
            str(OUTPUT_ROOT / "hand_preprocessing_summary.json"),
        ],
    }

    summary_path = OUTPUT_ROOT / "hand_preprocessing_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nHAND PREPROCESSING AUDIT COMPLETE")
    print(f"Videos: {len(npz_files)}")
    print(f"Frames analyzed: {total_frames}")
    print(f"Retain: {overall_counts['retain']}")
    print(f"Review: {overall_counts['review']}")
    print(f"Exclude candidates (manual verification required): {overall_counts['exclude_candidate']}")
    print(f"Reports: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
