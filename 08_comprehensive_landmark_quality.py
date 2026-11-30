#!/usr/bin/env python3
"""
08_comprehensive_landmark_quality.py

First-pass quality assessment for Smart Samvada multimodal landmarks.

Input:
    landmark_data/A/<video_name>/landmarks.npz

Output:
    quality_reports/A/frame_quality.csv
    quality_reports/A/video_quality_summary.csv
    quality_reports/A/quality_summary.json
    quality_reports/A/flagged_frames.csv

This script is READ-ONLY with respect to the original landmark files.
It evaluates structural completeness, finite coordinates, detector confidence,
pose visibility/presence, and normalized x/y values outside image bounds.

Run from the project root:
    python 08_comprehensive_landmark_quality.py

Optional:
    python 08_comprehensive_landmark_quality.py --input landmark_data/A \
        --output quality_reports/A --confidence-threshold 0.50
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from config import LETTER_A_LANDMARK_DIR, PROJECT_ROOT, QUALITY_REPORTS_DIR


def safe_float(value: Any) -> float | None:
    """Convert a value to a JSON/CSV-friendly float."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def finite_landmark_rows(array: np.ndarray) -> np.ndarray:
    """
    Return a boolean mask indicating whether each landmark has all
    coordinate values finite. The final axis is assumed to contain features.
    """
    if array.ndim < 2:
        raise ValueError(f"Expected landmark array with >=2 dimensions, got {array.shape}")
    return np.isfinite(array).all(axis=-1)


def mean_finite(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(finite.mean())


def count_out_of_bounds_xy(
    landmarks: np.ndarray,
    width: float | None,
    height: float | None,
) -> int:
    """
    Count finite x/y landmark pairs outside [0,1].
    MediaPipe image landmark x/y are normalized coordinates.
    z is deliberately excluded.
    """
    if landmarks.ndim != 2 or landmarks.shape[-1] < 2:
        return 0

    xy = landmarks[:, :2]
    valid = np.isfinite(xy).all(axis=1)
    if not valid.any():
        return 0

    # Coordinates are normalized; width/height are included in the report
    # for traceability but are not needed to test normalized bounds.
    x = xy[valid, 0]
    y = xy[valid, 1]
    return int(((x < 0) | (x > 1) | (y < 0) | (y > 1)).sum())


def get_optional_array(data: Any, key: str, expected_frames: int) -> np.ndarray | None:
    if key not in data.files:
        return None
    array = data[key]
    if array.shape[0] != expected_frames:
        raise ValueError(
            f"{key} has {array.shape[0]} frames, expected {expected_frames}"
        )
    return array


def analyze_video(npz_path: Path, confidence_threshold: float) -> tuple[list[dict], dict]:
    """Analyze one video NPZ and return frame rows plus video summary."""
    with np.load(npz_path, allow_pickle=False) as data:
        required = [
            "hand_landmarks",
            "hand_landmarks_raw",
            "hand_identity_status",
            "face_landmarks",
            "pose_landmarks",
            "pose_world_landmarks",
        ]
        missing = [key for key in required if key not in data.files]
        if missing:
            raise KeyError(f"Missing required arrays: {', '.join(missing)}")

        hands = data["hand_landmarks"]
        raw_hands = data["hand_landmarks_raw"]
        statuses = data["hand_identity_status"].astype(str)
        faces = data["face_landmarks"]
        poses = data["pose_landmarks"]
        world_poses = data["pose_world_landmarks"]

        n = len(statuses)
        if n == 0:
            raise ValueError("This NPZ contains zero frames.")

        arrays = {
            "hand_landmarks": hands,
            "hand_landmarks_raw": raw_hands,
            "face_landmarks": faces,
            "pose_landmarks": poses,
            "pose_world_landmarks": world_poses,
        }
        for name, array in arrays.items():
            if array.shape[0] != n:
                raise ValueError(
                    f"{name} has {array.shape[0]} frames but status has {n}"
                )

        hand_scores = get_optional_array(data, "hand_category_scores", n)
        raw_hand_scores = get_optional_array(data, "hand_category_scores_raw", n)
        face_blendshape_scores = get_optional_array(data, "face_blendshape_scores", n)
        frame_indices = get_optional_array(data, "frame_indices", n)
        timestamps = get_optional_array(data, "timestamps_seconds", n)
        widths = get_optional_array(data, "image_widths", n)
        heights = get_optional_array(data, "image_heights", n)

        # Copy arrays out of the NPZ context.
        hands = np.asarray(hands)
        raw_hands = np.asarray(raw_hands)
        faces = np.asarray(faces)
        poses = np.asarray(poses)
        world_poses = np.asarray(world_poses)
        statuses = np.asarray(statuses)
        if hand_scores is not None:
            hand_scores = np.asarray(hand_scores)
        if raw_hand_scores is not None:
            raw_hand_scores = np.asarray(raw_hand_scores)
        if face_blendshape_scores is not None:
            face_blendshape_scores = np.asarray(face_blendshape_scores)
        if frame_indices is not None:
            frame_indices = np.asarray(frame_indices)
        if timestamps is not None:
            timestamps = np.asarray(timestamps)
        if widths is not None:
            widths = np.asarray(widths)
        if heights is not None:
            heights = np.asarray(heights)

    rows: list[dict] = []
    status_counts = Counter(statuses.tolist())

    for i in range(n):
        flags: list[str] = []

        # Hand metrics. A hand is present when all 21 x/y/z landmark points
        # are finite; raw hand detection is also counted independently.
        mapped_hand_valid = finite_landmark_rows(hands[i]).all(axis=1)
        raw_hand_valid = finite_landmark_rows(raw_hands[i]).all(axis=1)
        mapped_hand_count = int(mapped_hand_valid.sum())
        raw_hand_count = int(raw_hand_valid.sum())

        mapped_hand_finite_ratio = float(np.isfinite(hands[i]).mean())
        raw_hand_finite_ratio = float(np.isfinite(raw_hands[i]).mean())

        hand_conf_values = (
            hand_scores[i][np.isfinite(hand_scores[i])]
            if hand_scores is not None
            else np.asarray([], dtype=float)
        )
        raw_hand_conf_values = (
            raw_hand_scores[i][np.isfinite(raw_hand_scores[i])]
            if raw_hand_scores is not None
            else np.asarray([], dtype=float)
        )
        mean_hand_conf = mean_finite(hand_conf_values)
        mean_raw_hand_conf = mean_finite(raw_hand_conf_values)
        low_hand_conf_count = (
            int((hand_conf_values < confidence_threshold).sum())
            if hand_conf_values.size else 0
        )

        # Face metrics.
        face_valid_mask = finite_landmark_rows(faces[i])
        face_valid_count = int(face_valid_mask.sum())
        face_finite_ratio = float(np.isfinite(faces[i]).mean())
        face_detected = face_valid_count > 0

        blendshape_mean = (
            mean_finite(face_blendshape_scores[i])
            if face_blendshape_scores is not None
            else None
        )

        # Pose metrics: x,y,z,visibility,presence.
        pose = poses[i]
        pose_valid_mask = np.isfinite(pose[:, :3]).all(axis=1)
        pose_valid_count = int(pose_valid_mask.sum())
        pose_finite_ratio = float(np.isfinite(pose[:, :3]).mean())
        visibility_mean = mean_finite(pose[:, 3]) if pose.shape[1] > 3 else None
        presence_mean = mean_finite(pose[:, 4]) if pose.shape[1] > 4 else None

        if pose.shape[1] > 3:
            visible_count = int(
                (np.isfinite(pose[:, 3]) & (pose[:, 3] >= confidence_threshold)).sum()
            )
        else:
            visible_count = 0
        if pose.shape[1] > 4:
            present_count = int(
                (np.isfinite(pose[:, 4]) & (pose[:, 4] >= confidence_threshold)).sum()
            )
        else:
            present_count = 0

        # Count normalized x/y values outside [0,1]. z is not tested.
        width = safe_float(widths[i]) if widths is not None else None
        height = safe_float(heights[i]) if heights is not None else None
        hand_oob = sum(
            count_out_of_bounds_xy(hands[i, slot], width, height)
            for slot in range(hands.shape[1])
        )
        raw_hand_oob = sum(
            count_out_of_bounds_xy(raw_hands[i, slot], width, height)
            for slot in range(raw_hands.shape[1])
        )
        face_oob = count_out_of_bounds_xy(faces[i], width, height)
        pose_oob = count_out_of_bounds_xy(poses[i], width, height)

        # Flags are review prompts, not automatic declarations of bad data.
        if raw_hand_count == 0:
            flags.append("no_hand_detected")
        if statuses[i] == "ambiguous":
            flags.append("ambiguous_hand_identity")
        if statuses[i] == "mapped" and mapped_hand_count == 0:
            flags.append("mapped_status_but_no_mapped_coordinates")
        if low_hand_conf_count > 0:
            flags.append("low_hand_confidence")
        if not face_detected:
            flags.append("face_not_detected")
        if pose_valid_count == 0:
            flags.append("pose_not_detected")
        elif visible_count < max(1, int(math.ceil(pose.shape[0] * 0.5))):
            flags.append("low_pose_visibility")
        if hand_oob or raw_hand_oob or face_oob or pose_oob:
            flags.append("xy_coordinates_outside_normalized_bounds")

        frame_index = (
            int(frame_indices[i]) if frame_indices is not None else i
        )
        timestamp = (
            safe_float(timestamps[i]) if timestamps is not None else None
        )

        rows.append({
            "video": npz_path.parent.name,
            "frame_row": i,
            "original_frame_index": frame_index,
            "timestamp_seconds": timestamp,
            "image_width": width,
            "image_height": height,
            "hand_identity_status": str(statuses[i]),
            "raw_hands_detected": raw_hand_count,
            "mapped_hands_with_all_landmarks": mapped_hand_count,
            "mapped_hand_finite_ratio": mapped_hand_finite_ratio,
            "raw_hand_finite_ratio": raw_hand_finite_ratio,
            "mean_mapped_hand_confidence": mean_hand_conf,
            "mean_raw_hand_confidence": mean_raw_hand_conf,
            "mapped_hands_below_confidence_threshold": low_hand_conf_count,
            "face_detected": int(face_detected),
            "face_valid_landmarks": face_valid_count,
            "face_finite_ratio": face_finite_ratio,
            "mean_face_blendshape_score": blendshape_mean,
            "pose_valid_landmarks": pose_valid_count,
            "pose_finite_ratio": pose_finite_ratio,
            "pose_mean_visibility": visibility_mean,
            "pose_mean_presence": presence_mean,
            "pose_landmarks_visibility_above_threshold": visible_count,
            "pose_landmarks_presence_above_threshold": present_count,
            "mapped_hand_xy_out_of_bounds": hand_oob,
            "raw_hand_xy_out_of_bounds": raw_hand_oob,
            "face_xy_out_of_bounds": face_oob,
            "pose_xy_out_of_bounds": pose_oob,
            "quality_flags": ";".join(flags) if flags else "none",
        })

    def average(key: str) -> float | None:
        vals = [r[key] for r in rows if isinstance(r[key], (int, float)) and r[key] is not None]
        return float(np.mean(vals)) if vals else None

    summary = {
        "video": npz_path.parent.name,
        "total_frames": n,
        "hand_status_counts": dict(status_counts),
        "frames_with_raw_hands": sum(r["raw_hands_detected"] > 0 for r in rows),
        "frames_with_mapped_hands": sum(r["mapped_hands_with_all_landmarks"] > 0 for r in rows),
        "frames_with_ambiguous_identity": int(status_counts.get("ambiguous", 0)),
        "frames_without_hands": int(status_counts.get("no_hands", 0)),
        "frames_with_face": sum(r["face_detected"] for r in rows),
        "frames_with_pose": sum(r["pose_valid_landmarks"] > 0 for r in rows),
        "mean_mapped_hand_finite_ratio": average("mapped_hand_finite_ratio"),
        "mean_raw_hand_finite_ratio": average("raw_hand_finite_ratio"),
        "mean_hand_confidence": average("mean_mapped_hand_confidence"),
        "mean_face_finite_ratio": average("face_finite_ratio"),
        "mean_pose_finite_ratio": average("pose_finite_ratio"),
        "mean_pose_visibility": average("pose_mean_visibility"),
        "mean_pose_presence": average("pose_mean_presence"),
        "frames_flagged_for_review": sum(r["quality_flags"] != "none" for r in rows),
        "confidence_threshold": confidence_threshold,
    }

    return rows, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit Smart Samvada multimodal landmark quality."
    )
    parser.add_argument(
        "--input",
        default=str(LETTER_A_LANDMARK_DIR),
        help="Input folder containing one subfolder per video (default: landmark_data/A)",
    )
    parser.add_argument(
        "--output",
        default=str(QUALITY_REPORTS_DIR / "A"),
        help="Output report folder (default: quality_reports/A)",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.50,
        help="Confidence/visibility threshold used for review flags (default: 0.50)",
    )
    args = parser.parse_args()

    input_arg = Path(args.input).expanduser()
    output_arg = Path(args.output).expanduser()
    input_root = (input_arg if input_arg.is_absolute() else PROJECT_ROOT / input_arg).resolve()
    output_root = (output_arg if output_arg.is_absolute() else PROJECT_ROOT / output_arg).resolve()

    if not 0.0 <= args.confidence_threshold <= 1.0:
        print("ERROR: --confidence-threshold must be between 0 and 1.")
        return 2

    print("=" * 72)
    print("SMART SAMVADA - COMPREHENSIVE LANDMARK QUALITY ASSESSMENT")
    print("=" * 72)
    print(f"Input:  {input_root}")
    print(f"Output: {output_root}")
    print(f"Confidence threshold: {args.confidence_threshold:.2f}")

    if not input_root.is_dir():
        print(f"\nERROR: Input folder does not exist: {input_root}")
        return 1

    npz_files = sorted(input_root.glob("*/landmarks.npz"))
    if not npz_files:
        print(f"\nERROR: No landmarks.npz files found under {input_root}")
        return 1

    output_root.mkdir(parents=True, exist_ok=True)

    all_frame_rows: list[dict] = []
    video_summaries: list[dict] = []
    errors: list[dict] = []

    for npz_path in npz_files:
        print(f"\nAnalyzing: {npz_path.parent.name}")
        try:
            frame_rows, summary = analyze_video(
                npz_path, args.confidence_threshold
            )
            all_frame_rows.extend(frame_rows)
            video_summaries.append(summary)
            print(
                f"  frames={summary['total_frames']}, "
                f"hands={summary['frames_with_raw_hands']}, "
                f"face={summary['frames_with_face']}, "
                f"pose={summary['frames_with_pose']}, "
                f"flagged={summary['frames_flagged_for_review']}"
            )
        except Exception as exc:
            errors.append({"video": npz_path.parent.name, "error": str(exc)})
            print(f"  ERROR: {exc}")

    flagged_rows = [
        row for row in all_frame_rows if row["quality_flags"] != "none"
    ]

    write_csv(output_root / "frame_quality.csv", all_frame_rows)
    write_csv(output_root / "video_quality_summary.csv", video_summaries)
    write_csv(output_root / "flagged_frames.csv", flagged_rows)

    total_frames = sum(s["total_frames"] for s in video_summaries)
    totals = {
        "videos_found": len(npz_files),
        "videos_analyzed": len(video_summaries),
        "videos_with_errors": len(errors),
        "total_frames_analyzed": total_frames,
        "frames_with_raw_hands": sum(s["frames_with_raw_hands"] for s in video_summaries),
        "frames_with_mapped_hands": sum(s["frames_with_mapped_hands"] for s in video_summaries),
        "frames_with_ambiguous_identity": sum(s["frames_with_ambiguous_identity"] for s in video_summaries),
        "frames_without_hands": sum(s["frames_without_hands"] for s in video_summaries),
        "frames_with_face": sum(s["frames_with_face"] for s in video_summaries),
        "frames_with_pose": sum(s["frames_with_pose"] for s in video_summaries),
        "frames_flagged_for_review": len(flagged_rows),
        "confidence_threshold": args.confidence_threshold,
    }

    report = {
        "project": "Smart Samvada",
        "assessment_type": "first_pass_structural_and_confidence_quality_audit",
        "input_folder": str(input_root),
        "output_folder": str(output_root),
        "threshold_notes": (
            "The 0.50 threshold is a configurable review heuristic, not a "
            "validated ISL quality standard. Out-of-bounds x/y values are "
            "flagged for inspection and are not automatically treated as errors. "
            "Pose z coordinates are not tested against [0,1]."
        ),
        "overall": totals,
        "per_video": video_summaries,
        "errors": errors,
    }

    (output_root / "quality_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("OVERALL QUALITY SUMMARY")
    print("=" * 72)
    print(json.dumps(totals, indent=2))
    print("\nReports created:")
    print(f"  {output_root / 'frame_quality.csv'}")
    print(f"  {output_root / 'video_quality_summary.csv'}")
    print(f"  {output_root / 'flagged_frames.csv'}")
    print(f"  {output_root / 'quality_summary.json'}")

    if errors:
        print("\nSome videos could not be analyzed. Check quality_summary.json.")
        return 1

    print("\nASSESSMENT COMPLETE.")
    print("Review flagged_frames.csv before deciding whether to filter data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
