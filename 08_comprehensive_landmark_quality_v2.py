#!/usr/bin/env python3
"""
08_comprehensive_landmark_quality_v2.py

Refined, read-only quality assessment for Smart Samvada pilot landmarks.

Reads:
    landmark_data/A/<video_name>/landmarks.npz

Writes:
    quality_reports/A_v2/frame_quality.csv
    quality_reports/A_v2/video_quality_summary.csv
    quality_reports/A_v2/flagged_frames.csv
    quality_reports/A_v2/quality_summary.json

Key improvements over v1:
- Counts out-of-bounds X/Y landmarks separately for raw hands, face and pose.
- Separates slight boundary excursions from substantial excursions.
- Reports counts and percentages, rather than flagging a frame for any tiny
  coordinate excursion.
- Does not treat face blendshape activation values as detection confidence.
- Does not clip, delete, overwrite or modify original landmark data.
- Keeps missing face detection as an informational field, not an automatic
  quality rejection.
- Uses review flags only for missing hands, ambiguous hand identity,
  severe coordinate excursions, and low pose visibility.

Run from the project root:
    python 08_comprehensive_landmark_quality_v2.py

Optional:
    python 08_comprehensive_landmark_quality_v2.py \
        --input landmark_data/A \
        --output quality_reports/A_v2 \
        --pose-visibility-threshold 0.50 \
        --slight-tolerance 0.02 \
        --severe-tolerance 0.05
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

from config import LETTER_A_LANDMARK_DIR, PROJECT_ROOT, QUALITY_REPORTS_A_V2_DIR


def safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def mean_finite(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else None


def load_optional(data: Any, key: str, n: int) -> np.ndarray | None:
    if key not in data.files:
        return None
    value = data[key]
    if value.ndim == 0 or value.shape[0] != n:
        raise ValueError(f"{key} does not have the expected {n} frames")
    return np.asarray(value)


def coordinate_audit(
    landmarks: np.ndarray,
    slight_tolerance: float,
    severe_tolerance: float,
) -> dict[str, int | float]:
    """
    Audit normalized image X/Y coordinates only.

    A landmark is:
      in_bounds: both x and y in [0, 1]
      slight: outside [0,1], but within the configured slight tolerance
      moderate: beyond slight tolerance, but within severe tolerance
      severe: x or y beyond the severe tolerance

    z is deliberately excluded. The function counts landmarks, not frames.
    """
    arr = np.asarray(landmarks)
    if arr.size == 0 or arr.shape[-1] < 2:
        return {
            "valid_xy_landmarks": 0,
            "in_bounds_landmarks": 0,
            "slight_oob_landmarks": 0,
            "moderate_oob_landmarks": 0,
            "severe_oob_landmarks": 0,
            "oob_landmarks_total": 0,
            "oob_landmark_percent": 0.0,
        }

    xy = arr[..., :2].reshape(-1, 2)
    valid = np.isfinite(xy).all(axis=1)
    xy = xy[valid]

    if not len(xy):
        return {
            "valid_xy_landmarks": 0,
            "in_bounds_landmarks": 0,
            "slight_oob_landmarks": 0,
            "moderate_oob_landmarks": 0,
            "severe_oob_landmarks": 0,
            "oob_landmarks_total": 0,
            "oob_landmark_percent": 0.0,
        }

    x = xy[:, 0]
    y = xy[:, 1]
    outside = (x < 0.0) | (x > 1.0) | (y < 0.0) | (y > 1.0)
    max_excess = np.maximum.reduce([
        np.maximum(-x, 0.0),
        np.maximum(x - 1.0, 0.0),
        np.maximum(-y, 0.0),
        np.maximum(y - 1.0, 0.0),
    ])

    slight = outside & (max_excess <= slight_tolerance)
    moderate = outside & (max_excess > slight_tolerance) & (
        max_excess <= severe_tolerance
    )
    severe = outside & (max_excess > severe_tolerance)
    total_oob = int(outside.sum())

    return {
        "valid_xy_landmarks": int(len(xy)),
        "in_bounds_landmarks": int((~outside).sum()),
        "slight_oob_landmarks": int(slight.sum()),
        "moderate_oob_landmarks": int(moderate.sum()),
        "severe_oob_landmarks": int(severe.sum()),
        "oob_landmarks_total": total_oob,
        "oob_landmark_percent": round(100.0 * total_oob / len(xy), 3),
    }


def pose_quality(
    pose: np.ndarray,
    visibility_threshold: float,
) -> dict[str, int | float | None]:
    """Summarize pose coordinates, visibility and presence."""
    if pose.ndim != 2 or pose.shape[1] < 3:
        raise ValueError(f"Unexpected pose array shape: {pose.shape}")

    coord_valid = np.isfinite(pose[:, :3]).all(axis=1)
    coord_count = int(coord_valid.sum())

    visibility = pose[:, 3] if pose.shape[1] > 3 else np.full(len(pose), np.nan)
    presence = pose[:, 4] if pose.shape[1] > 4 else np.full(len(pose), np.nan)

    visibility_valid = np.isfinite(visibility)
    presence_valid = np.isfinite(presence)

    visible_count = int(
        (visibility_valid & (visibility >= visibility_threshold)).sum()
    )
    present_count = int(
        (presence_valid & (presence >= visibility_threshold)).sum()
    )

    return {
        "pose_coordinate_landmarks": coord_count,
        "pose_mean_visibility": mean_finite(visibility),
        "pose_mean_presence": mean_finite(presence),
        "pose_landmarks_above_visibility_threshold": visible_count,
        "pose_landmarks_above_presence_threshold": present_count,
        "pose_visibility_valid_count": int(visibility_valid.sum()),
        "pose_presence_valid_count": int(presence_valid.sum()),
    }


def analyze_video(
    npz_path: Path,
    pose_visibility_threshold: float,
    slight_tolerance: float,
    severe_tolerance: float,
) -> tuple[list[dict], dict]:
    with np.load(npz_path, allow_pickle=False) as data:
        required = [
            "hand_landmarks",
            "hand_landmarks_raw",
            "hand_identity_status",
            "face_landmarks",
            "pose_landmarks",
        ]
        missing = [key for key in required if key not in data.files]
        if missing:
            raise KeyError(f"Missing arrays: {', '.join(missing)}")

        hands = np.asarray(data["hand_landmarks"])
        raw_hands = np.asarray(data["hand_landmarks_raw"])
        statuses = np.asarray(data["hand_identity_status"]).astype(str)
        faces = np.asarray(data["face_landmarks"])
        poses = np.asarray(data["pose_landmarks"])

        n = len(statuses)
        if n == 0:
            raise ValueError("No frames in this NPZ.")

        for name, arr in (
            ("hand_landmarks", hands),
            ("hand_landmarks_raw", raw_hands),
            ("face_landmarks", faces),
            ("pose_landmarks", poses),
        ):
            if arr.shape[0] != n:
                raise ValueError(
                    f"{name} has {arr.shape[0]} frames; expected {n}"
                )

        raw_scores = load_optional(data, "hand_category_scores_raw", n)
        frame_indices = load_optional(data, "frame_indices", n)
        timestamps = load_optional(data, "timestamps_seconds", n)
        widths = load_optional(data, "image_widths", n)
        heights = load_optional(data, "image_heights", n)

    rows: list[dict] = []

    for i in range(n):
        flags: list[str] = []

        # Count a raw hand if its 21 x/y/z coordinates are all finite.
        raw_hand_complete = np.isfinite(raw_hands[i]).all(axis=-1).all(axis=-1)
        mapped_hand_complete = np.isfinite(hands[i]).all(axis=-1).all(axis=-1)
        raw_hand_count = int(raw_hand_complete.sum())
        mapped_hand_count = int(mapped_hand_complete.sum())

        raw_hand_conf = (
            raw_scores[i][np.isfinite(raw_scores[i])]
            if raw_scores is not None else np.asarray([], dtype=float)
        )
        hand_conf_mean = mean_finite(raw_hand_conf)

        face_valid = np.isfinite(faces[i]).all(axis=-1)
        face_landmark_count = int(face_valid.sum())
        face_detected = face_landmark_count > 0

        pose_stats = pose_quality(poses[i], pose_visibility_threshold)
        pose_landmark_count = int(pose_stats["pose_coordinate_landmarks"])

        # Per-modality coordinate audit. For hands use raw detections so
        # ambiguous identities are still included in the coordinate audit.
        hand_coord = coordinate_audit(
            raw_hands[i], slight_tolerance, severe_tolerance
        )
        face_coord = coordinate_audit(
            faces[i], slight_tolerance, severe_tolerance
        )
        pose_coord = coordinate_audit(
            poses[i], slight_tolerance, severe_tolerance
        )

        # Missing-face is reported, but deliberately not a review flag alone.
        if raw_hand_count == 0:
            flags.append("no_hand_detected")
        if statuses[i] == "ambiguous":
            flags.append("ambiguous_hand_identity")
        if statuses[i] == "mapped" and mapped_hand_count == 0:
            flags.append("mapped_status_without_complete_hand_coordinates")
        if not face_detected:
            informational = "face_not_detected"
        else:
            informational = "none"

        if pose_landmark_count == 0:
            flags.append("pose_not_detected")
        else:
            valid_vis = pose_stats["pose_visibility_valid_count"]
            visible = pose_stats["pose_landmarks_above_visibility_threshold"]
            if valid_vis and visible / valid_vis < 0.5:
                flags.append("low_pose_visibility")

        severe_total = (
            hand_coord["severe_oob_landmarks"]
            + face_coord["severe_oob_landmarks"]
            + pose_coord["severe_oob_landmarks"]
        )
        if severe_total:
            flags.append("severe_coordinate_excursion")

        slight_total = (
            hand_coord["slight_oob_landmarks"]
            + face_coord["slight_oob_landmarks"]
            + pose_coord["slight_oob_landmarks"]
        )
        moderate_total = (
            hand_coord["moderate_oob_landmarks"]
            + face_coord["moderate_oob_landmarks"]
            + pose_coord["moderate_oob_landmarks"]
        )

        frame_index = int(frame_indices[i]) if frame_indices is not None else i
        timestamp = safe_float(timestamps[i]) if timestamps is not None else None
        width = safe_float(widths[i]) if widths is not None else None
        height = safe_float(heights[i]) if heights is not None else None

        row = {
            "video": npz_path.parent.name,
            "frame_row": i,
            "original_frame_index": frame_index,
            "timestamp_seconds": timestamp,
            "image_width": width,
            "image_height": height,
            "hand_identity_status": str(statuses[i]),
            "raw_hands_with_complete_landmarks": raw_hand_count,
            "mapped_hands_with_complete_landmarks": mapped_hand_count,
            "mean_raw_hand_confidence": hand_conf_mean,
            "face_detected": int(face_detected),
            "face_not_detected_info": informational,
            "face_valid_landmarks": face_landmark_count,
            "pose_valid_landmarks": pose_landmark_count,
            **{f"hand_{k}": v for k, v in hand_coord.items()},
            **{f"face_{k}": v for k, v in face_coord.items()},
            **{f"pose_{k}": v for k, v in pose_coord.items()},
            **pose_stats,
            "slight_oob_landmarks_all_modalities": slight_total,
            "moderate_oob_landmarks_all_modalities": moderate_total,
            "severe_oob_landmarks_all_modalities": severe_total,
            "quality_flags": ";".join(flags) if flags else "none",
        }
        rows.append(row)

    def sum_key(key: str) -> int:
        return int(sum(int(row[key]) for row in rows))

    def average_key(key: str) -> float | None:
        vals = [
            float(row[key]) for row in rows
            if isinstance(row.get(key), (int, float))
            and row.get(key) is not None
            and math.isfinite(float(row[key]))
        ]
        return float(np.mean(vals)) if vals else None

    status_counts = Counter(statuses.tolist())
    summary = {
        "video": npz_path.parent.name,
        "total_frames": n,
        "hand_status_counts": dict(status_counts),
        "frames_with_raw_hands": sum(r["raw_hands_with_complete_landmarks"] > 0 for r in rows),
        "frames_with_mapped_hands": sum(r["mapped_hands_with_complete_landmarks"] > 0 for r in rows),
        "frames_with_face": sum(r["face_detected"] for r in rows),
        "frames_without_face_informational": sum(r["face_detected"] == 0 for r in rows),
        "frames_with_pose": sum(r["pose_valid_landmarks"] > 0 for r in rows),
        "frames_flagged_for_review": sum(r["quality_flags"] != "none" for r in rows),
        "mean_pose_visibility": average_key("pose_mean_visibility"),
        "mean_pose_presence": average_key("pose_mean_presence"),
        "coordinate_landmark_totals": {
            "hands": {
                key: sum_key(f"hand_{key}")
                for key in (
                    "valid_xy_landmarks", "in_bounds_landmarks",
                    "slight_oob_landmarks", "moderate_oob_landmarks",
                    "severe_oob_landmarks", "oob_landmarks_total",
                )
            },
            "face": {
                key: sum_key(f"face_{key}")
                for key in (
                    "valid_xy_landmarks", "in_bounds_landmarks",
                    "slight_oob_landmarks", "moderate_oob_landmarks",
                    "severe_oob_landmarks", "oob_landmarks_total",
                )
            },
            "pose": {
                key: sum_key(f"pose_{key}")
                for key in (
                    "valid_xy_landmarks", "in_bounds_landmarks",
                    "slight_oob_landmarks", "moderate_oob_landmarks",
                    "severe_oob_landmarks", "oob_landmarks_total",
                )
            },
        },
        "confidence_and_tolerance_settings": {
            "pose_visibility_threshold": pose_visibility_threshold,
            "slight_tolerance": slight_tolerance,
            "severe_tolerance": severe_tolerance,
        },
    }
    return rows, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Refined Smart Samvada landmark quality assessment."
    )
    parser.add_argument("--input", default=str(LETTER_A_LANDMARK_DIR))
    parser.add_argument("--output", default=str(QUALITY_REPORTS_A_V2_DIR))
    parser.add_argument("--pose-visibility-threshold", type=float, default=0.50)
    parser.add_argument("--slight-tolerance", type=float, default=0.02)
    parser.add_argument("--severe-tolerance", type=float, default=0.05)
    args = parser.parse_args()

    if not 0 <= args.pose_visibility_threshold <= 1:
        parser.error("--pose-visibility-threshold must be between 0 and 1")
    if args.slight_tolerance < 0 or args.severe_tolerance <= args.slight_tolerance:
        parser.error("Require 0 <= slight-tolerance < severe-tolerance")

    input_arg = Path(args.input).expanduser()
    output_arg = Path(args.output).expanduser()
    input_root = (input_arg if input_arg.is_absolute() else PROJECT_ROOT / input_arg).resolve()
    output_root = (output_arg if output_arg.is_absolute() else PROJECT_ROOT / output_arg).resolve()

    print("=" * 72)
    print("SMART SAMVADA - COMPREHENSIVE LANDMARK QUALITY ASSESSMENT V2")
    print("=" * 72)
    print(f"Input:  {input_root}")
    print(f"Output: {output_root}")
    print(f"Pose visibility threshold: {args.pose_visibility_threshold:.2f}")
    print(f"Slight coordinate tolerance: {args.slight_tolerance:.3f}")
    print(f"Severe coordinate tolerance: {args.severe_tolerance:.3f}")

    if not input_root.is_dir():
        print(f"ERROR: Input folder not found: {input_root}")
        return 1

    npz_files = sorted(input_root.glob("*/landmarks.npz"))
    if not npz_files:
        print(f"ERROR: No landmarks.npz files found under {input_root}")
        return 1

    output_root.mkdir(parents=True, exist_ok=True)
    all_frames: list[dict] = []
    summaries: list[dict] = []
    errors: list[dict] = []

    for npz_path in npz_files:
        print(f"\nAnalyzing: {npz_path.parent.name}")
        try:
            frame_rows, summary = analyze_video(
                npz_path,
                args.pose_visibility_threshold,
                args.slight_tolerance,
                args.severe_tolerance,
            )
            all_frames.extend(frame_rows)
            summaries.append(summary)
            print(
                f"  frames={summary['total_frames']}, "
                f"hands={summary['frames_with_raw_hands']}, "
                f"face={summary['frames_with_face']}, "
                f"pose={summary['frames_with_pose']}, "
                f"review_flags={summary['frames_flagged_for_review']}"
            )
        except Exception as exc:
            errors.append({"video": npz_path.parent.name, "error": str(exc)})
            print(f"  ERROR: {exc}")

    flagged = [r for r in all_frames if r["quality_flags"] != "none"]
    write_csv(output_root / "frame_quality.csv", all_frames)
    write_csv(output_root / "video_quality_summary.csv", summaries)
    write_csv(output_root / "flagged_frames.csv", flagged)

    overall = {
        "videos_found": len(npz_files),
        "videos_analyzed": len(summaries),
        "videos_with_errors": len(errors),
        "total_frames_analyzed": sum(s["total_frames"] for s in summaries),
        "frames_with_raw_hands": sum(s["frames_with_raw_hands"] for s in summaries),
        "frames_with_mapped_hands": sum(s["frames_with_mapped_hands"] for s in summaries),
        "frames_with_face": sum(s["frames_with_face"] for s in summaries),
        "frames_without_face_informational": sum(s["frames_without_face_informational"] for s in summaries),
        "frames_with_pose": sum(s["frames_with_pose"] for s in summaries),
        "frames_flagged_for_review": len(flagged),
        "coordinate_landmark_totals": {
            modality: {
                key: sum(
                    s["coordinate_landmark_totals"][modality][key]
                    for s in summaries
                )
                for key in (
                    "valid_xy_landmarks", "in_bounds_landmarks",
                    "slight_oob_landmarks", "moderate_oob_landmarks",
                    "severe_oob_landmarks", "oob_landmarks_total",
                )
            }
            for modality in ("hands", "face", "pose")
        },
        "settings": {
            "pose_visibility_threshold": args.pose_visibility_threshold,
            "slight_tolerance": args.slight_tolerance,
            "severe_tolerance": args.severe_tolerance,
        },
    }

    report = {
        "project": "Smart Samvada",
        "assessment": "refined_first_pass_landmark_quality_audit",
        "important_notes": [
            "Coordinate statistics count landmarks, not frames.",
            "Small out-of-bounds excursions are reported but are not review flags by themselves.",
            "Face-not-detected is informational and does not automatically flag a frame.",
            "Pose z coordinates are not tested against the normalized [0,1] range.",
            "Thresholds are configurable review heuristics, not validated ISL acceptance standards.",
            "Original NPZ files are read-only and are never modified.",
        ],
        "overall": overall,
        "per_video": summaries,
        "errors": errors,
    }

    (output_root / "quality_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("OVERALL SUMMARY")
    print("=" * 72)
    print(json.dumps(overall, indent=2))
    print("\nReports created:")
    for filename in (
        "frame_quality.csv",
        "video_quality_summary.csv",
        "flagged_frames.csv",
        "quality_summary.json",
    ):
        print(f"  {output_root / filename}")

    if errors:
        print("\nCompleted with video errors. Inspect quality_summary.json.")
        return 1

    print("\nASSESSMENT COMPLETE.")
    print("Review the reports; do not automatically discard flagged frames.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
