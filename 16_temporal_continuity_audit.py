#!/usr/bin/env python3
"""
Stage 7.1: Temporal continuity and selected-frame coverage audit.

Reads the selected-frame landmark NPZ files produced by the Smart Samvada
pilot pipeline. Optionally reads dynamic_frame_analysis.csv to report its
schema and use original analyzed-frame timestamps when recognizable.

This script is READ-ONLY. It does not modify landmarks, videos, or CSV files.

Input:
  landmark_data/A/<video>/landmarks.npz
  metadata/A/dynamic_frame_analysis.csv (optional)

Output:
  quality_reports/A_v2/temporal_continuity/
    frame_coverage_details.csv
    video_coverage_summary.csv
    hand_detection_intervals.csv
    temporal_coverage_flags.csv
    temporal_continuity_summary.json

Run from project root:
  python 16_temporal_continuity_audit.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from config import (
    LETTER_A_LANDMARK_DIR,
    LETTER_A_METADATA_DIR,
    QUALITY_REPORTS_A_V2_DIR,
)

LANDMARK_ROOT = LETTER_A_LANDMARK_DIR
ANALYSIS_CSV = LETTER_A_METADATA_DIR / "dynamic_frame_analysis.csv"
OUTPUT_ROOT = QUALITY_REPORTS_A_V2_DIR / "temporal_continuity"

# Diagnostic thresholds only; they do not automatically reject frames/videos.
GAP_REVIEW_SECONDS = 1.0
GAP_HIGH_SECONDS = 2.0


def read_csv_header(path: Path) -> list[str]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        return next(reader, [])


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def hand_presence(frame: np.ndarray) -> tuple[bool, bool]:
    """Return mapped left/right presence using finite XY coordinates."""
    result = []
    for slot in range(2):
        xy = frame[slot, :, :2]
        valid = np.isfinite(xy).all(axis=1)
        result.append(int(valid.sum()) >= 15)
    return bool(result[0]), bool(result[1])


def main() -> None:
    if not LANDMARK_ROOT.exists():
        raise FileNotFoundError(f"Missing input directory: {LANDMARK_ROOT}")
    npz_files = sorted(LANDMARK_ROOT.glob("*/landmarks.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No landmarks.npz files found under {LANDMARK_ROOT}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    analysis_columns = read_csv_header(ANALYSIS_CSV)

    frame_rows: list[dict[str, Any]] = []
    video_rows: list[dict[str, Any]] = []
    interval_rows: list[dict[str, Any]] = []
    flag_rows: list[dict[str, Any]] = []

    total_frames = 0
    total_gaps = 0
    gaps_over_1s = 0
    gaps_over_2s = 0
    missing_hand_frames = 0
    ambiguous_frames = 0
    timestamp_sources: dict[str, int] = {}

    for npz_path in npz_files:
        video = npz_path.parent.name
        try:
            with np.load(npz_path, allow_pickle=False) as data:
                required = {"frame_indices", "hand_landmarks", "hand_identity_status"}
                missing = required.difference(data.files)
                if missing:
                    raise KeyError(f"Missing NPZ keys: {sorted(missing)}")

                frame_indices = np.asarray(data["frame_indices"]).reshape(-1).astype(int)
                hands = np.asarray(data["hand_landmarks"], dtype=float)
                statuses_raw = np.asarray(data["hand_identity_status"]).reshape(-1)
                statuses = [
                    x.decode("utf-8", errors="replace") if isinstance(x, bytes) else str(x)
                    for x in statuses_raw
                ]

                if "timestamps_seconds" in data.files:
                    timestamps = np.asarray(data["timestamps_seconds"], dtype=float).reshape(-1)
                    timestamp_source = "timestamps_seconds"
                else:
                    timestamps = np.full(len(frame_indices), np.nan)
                    timestamp_source = "missing_timestamp"

            n = len(frame_indices)
            if hands.shape != (n, 2, 21, 3):
                raise ValueError(f"Unexpected hand_landmarks shape {hands.shape}")
            if len(statuses) != n or len(timestamps) != n:
                raise ValueError("Frame metadata arrays have inconsistent lengths")

            timestamp_sources[timestamp_source] = timestamp_sources.get(timestamp_source, 0) + 1
            total_frames += n

            left_present = []
            right_present = []
            for i in range(n):
                left, right = hand_presence(hands[i])
                left_present.append(left)
                right_present.append(right)

                if statuses[i].lower().startswith("ambiguous"):
                    ambiguous_frames += 1
                if not left and not right:
                    missing_hand_frames += 1

                frame_rows.append({
                    "video": video,
                    "selected_position": i,
                    "original_frame_index": int(frame_indices[i]),
                    "timestamp_seconds": round(float(timestamps[i]), 5)
                    if np.isfinite(timestamps[i]) else None,
                    "hand_identity_status": statuses[i],
                    "left_hand_present": left,
                    "right_hand_present": right,
                    "both_hands_present": left and right,
                    "any_hand_present": left or right,
                })

            video_gaps = []
            for i in range(1, n):
                dt = (
                    float(timestamps[i] - timestamps[i - 1])
                    if np.isfinite(timestamps[i]) and np.isfinite(timestamps[i - 1])
                    else None
                )
                frame_gap = int(frame_indices[i] - frame_indices[i - 1])
                if dt is not None:
                    if dt <= 0:
                        gap_class = "invalid_timestamp_order"
                    elif dt > GAP_HIGH_SECONDS:
                        gap_class = "high_gap"
                    elif dt > GAP_REVIEW_SECONDS:
                        gap_class = "review_gap"
                    else:
                        gap_class = "within_threshold"
                    video_gaps.append(dt)
                    total_gaps += 1
                    gaps_over_1s += int(dt > GAP_REVIEW_SECONDS)
                    gaps_over_2s += int(dt > GAP_HIGH_SECONDS)
                else:
                    gap_class = "timestamp_unavailable"

                left_pair = left_present[i - 1] and left_present[i]
                right_pair = right_present[i - 1] and right_present[i]
                any_pair = (left_present[i - 1] or right_present[i - 1]) and (
                    left_present[i] or right_present[i]
                )

                interval_rows.append({
                    "video": video,
                    "from_selected_position": i - 1,
                    "to_selected_position": i,
                    "from_original_frame_index": int(frame_indices[i - 1]),
                    "to_original_frame_index": int(frame_indices[i]),
                    "original_frame_index_gap": frame_gap,
                    "from_timestamp_seconds": round(float(timestamps[i - 1]), 5)
                    if np.isfinite(timestamps[i - 1]) else None,
                    "to_timestamp_seconds": round(float(timestamps[i]), 5)
                    if np.isfinite(timestamps[i]) else None,
                    "elapsed_seconds": round(dt, 5) if dt is not None else None,
                    "left_detected_at_both_ends": left_pair,
                    "right_detected_at_both_ends": right_pair,
                    "any_hand_detected_at_both_ends": any_pair,
                    "gap_class": gap_class,
                })

                if gap_class in {"review_gap", "high_gap", "invalid_timestamp_order"}:
                    flag_rows.append({
                        "video": video,
                        "from_frame_index": int(frame_indices[i - 1]),
                        "to_frame_index": int(frame_indices[i]),
                        "elapsed_seconds": round(dt, 5) if dt is not None else None,
                        "gap_class": gap_class,
                        "left_detected_at_both_ends": left_pair,
                        "right_detected_at_both_ends": right_pair,
                        "interpretation": (
                            "Selected-frame observation gap; not proof of missed signing "
                            "or detector failure. Inspect source video before changing sampling."
                        ),
                    })

            valid_times = np.isfinite(timestamps)
            strictly_increasing = bool(
                valid_times.all() and (n < 2 or np.all(np.diff(timestamps) > 0))
            )
            mean_gap = float(np.mean(video_gaps)) if video_gaps else None
            max_gap = float(np.max(video_gaps)) if video_gaps else None
            left_count = int(sum(left_present))
            right_count = int(sum(right_present))
            both_count = int(sum(l and r for l, r in zip(left_present, right_present)))
            any_count = int(sum(l or r for l, r in zip(left_present, right_present)))

            video_rows.append({
                "video": video,
                "selected_frames": n,
                "first_original_frame_index": int(frame_indices[0]) if n else None,
                "last_original_frame_index": int(frame_indices[-1]) if n else None,
                "first_timestamp_seconds": round(float(timestamps[0]), 5)
                if n and np.isfinite(timestamps[0]) else None,
                "last_timestamp_seconds": round(float(timestamps[-1]), 5)
                if n and np.isfinite(timestamps[-1]) else None,
                "timestamp_source": timestamp_source,
                "timestamps_strictly_increasing": strictly_increasing,
                "left_hand_present_frames": left_count,
                "right_hand_present_frames": right_count,
                "both_hands_present_frames": both_count,
                "any_hand_present_frames": any_count,
                "no_mapped_hand_frames": n - any_count,
                "mean_selected_interval_seconds": round(mean_gap, 5) if mean_gap is not None else None,
                "maximum_selected_interval_seconds": round(max_gap, 5) if max_gap is not None else None,
                "intervals_over_1_second": int(sum(x > GAP_REVIEW_SECONDS for x in video_gaps)),
                "intervals_over_2_seconds": int(sum(x > GAP_HIGH_SECONDS for x in video_gaps)),
            })

            print(
                f"{video}: {n} selected frames | "
                f"max interval={max_gap if max_gap is not None else 'N/A'} sec | "
                f"hand-present={any_count}/{n}"
            )

        except Exception as exc:
            print(f"ERROR {video}: {exc}")
            video_rows.append({"video": video, "error": str(exc)})

    frame_path = OUTPUT_ROOT / "frame_coverage_details.csv"
    video_path = OUTPUT_ROOT / "video_coverage_summary.csv"
    interval_path = OUTPUT_ROOT / "hand_detection_intervals.csv"
    flags_path = OUTPUT_ROOT / "temporal_coverage_flags.csv"
    summary_path = OUTPUT_ROOT / "temporal_continuity_summary.json"

    write_csv(frame_path, frame_rows)
    write_csv(video_path, video_rows)
    write_csv(interval_path, interval_rows)
    write_csv(flags_path, flag_rows)

    summary = {
        "videos_found": len(npz_files),
        "frames_analyzed": total_frames,
        "selected_frame_intervals_analyzed": total_gaps,
        "intervals_over_1_second": gaps_over_1s,
        "intervals_over_2_seconds": gaps_over_2s,
        "frames_without_mapped_hand": missing_hand_frames,
        "ambiguous_identity_frames": ambiguous_frames,
        "timestamp_sources": timestamp_sources,
        "optional_dynamic_frame_analysis_csv": {
            "path": str(ANALYSIS_CSV),
            "exists": ANALYSIS_CSV.exists(),
            "columns_detected": analysis_columns,
            "note": (
                "This version audits selected-frame timestamps and original frame indices "
                "stored in landmark NPZ files. It does not infer unsampled motion from "
                "the original video. The optional CSV header is recorded for follow-up."
            ),
        },
        "thresholds": {
            "review_gap_seconds": GAP_REVIEW_SECONDS,
            "high_gap_seconds": GAP_HIGH_SECONDS,
        },
        "interpretation": [
            "A long selected-frame interval is not automatically a missed sign.",
            "Frame index gaps show how many original frame positions separate observations.",
            "Hand-present flags use mapped hand landmarks and a minimum of 15 finite XY points.",
            "No frames are deleted, interpolated, or modified.",
            "To verify whether a sign transition was missed, compare flagged intervals with the original video or full frame-analysis metadata.",
        ],
        "outputs": [str(frame_path), str(video_path), str(interval_path), str(flags_path), str(summary_path)],
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nTEMPORAL CONTINUITY AUDIT COMPLETE")
    print(f"Videos: {len(npz_files)} | Selected frames: {total_frames}")
    print(f"Intervals analyzed: {total_gaps}")
    print(f"Intervals >1 sec: {gaps_over_1s} | >2 sec: {gaps_over_2s}")
    print(f"Frames without mapped hand: {missing_hand_frames}")
    print(f"Reports: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
