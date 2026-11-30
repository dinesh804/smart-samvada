#!/usr/bin/env python3
"""
Stage 7: Temporal hand-sequence quality audit.

Reads landmark_data/A/<video>/landmarks.npz and analyzes consecutive selected
frames for each fixed hand slot (0=Left, 1=Right).

Read-only: does not alter landmarks or exclude frames.
Outputs:
  quality_reports/A_v2/temporal_hand_audit/
    temporal_transition_details.csv
    temporal_video_summary.csv
    temporal_hand_audit_summary.json

Run from project root:
  python 15_temporal_hand_sequence_audit_v2.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from config import LETTER_A_LANDMARK_DIR, QUALITY_REPORTS_A_V2_DIR

INPUT_ROOT = LETTER_A_LANDMARK_DIR
OUTPUT_ROOT = QUALITY_REPORTS_A_V2_DIR / "temporal_hand_audit"

# Provisional diagnostic thresholds only; not automatic rejection criteria.
MAX_NORMALIZED_SPEED_REVIEW = 2.0   # normalized image widths/heights per second
MAX_GAP_REVIEW_SECONDS = 1.0
MIN_VALID_LANDMARKS = 15

# Stable anatomical anchors: wrist, MCP/palm bases, and fingertips.
ANCHOR_INDICES = [0, 1, 5, 9, 13, 17, 4, 8, 12, 16, 20]


def load_timestamps(data: Any, n: int) -> tuple[np.ndarray, str]:
    """Find a usable per-frame timestamp array; otherwise use frame order."""
    candidates = ("timestamps_seconds", "timestamps", "timestamp", "frame_timestamps", "selected_timestamps")
    for key in candidates:
        if key in data.files:
            values = np.asarray(data[key]).reshape(-1)
            if len(values) == n and np.issubdtype(values.dtype, np.number):
                values = values.astype(float)
                if np.isfinite(values).all():
                    # Convert likely milliseconds to seconds when scale indicates it.
                    diffs = np.diff(values)
                    positive = diffs[diffs > 0]
                    if len(positive) and np.median(positive) > 10:
                        values = values / 1000.0
                    return values, key
    # Explicit fallback: sequence order only. Do not invent seconds.
    return np.arange(n, dtype=float), "frame_order_fallback"


def hand_descriptor(hand: np.ndarray) -> dict[str, Any] | None:
    """Compute robust center and anchor availability for one (21,3) hand."""
    xy = hand[:, :2]
    valid = np.isfinite(xy).all(axis=1)
    count = int(valid.sum())
    if count < MIN_VALID_LANDMARKS:
        return None

    anchors = hand[ANCHOR_INDICES, :2]
    anchor_valid = np.isfinite(anchors).all(axis=1)
    if int(anchor_valid.sum()) < 4:
        return None

    # Median over all available landmarks is less sensitive to a single bad point.
    center = np.median(xy[valid], axis=0)
    anchor_center = np.median(anchors[anchor_valid], axis=0)
    return {
        "center": center,
        "anchor_center": anchor_center,
        "valid_count": count,
        "anchor_count": int(anchor_valid.sum()),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if not INPUT_ROOT.exists():
        raise FileNotFoundError(f"Input folder not found: {INPUT_ROOT}")
    files = sorted(INPUT_ROOT.glob("*/landmarks.npz"))
    if not files:
        raise FileNotFoundError(f"No landmarks.npz files found under {INPUT_ROOT}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    transitions: list[dict[str, Any]] = []
    video_summaries: list[dict[str, Any]] = []
    total_frames = 0
    total_transitions = 0
    timestamp_sources: dict[str, int] = {}

    for path in files:
        video = path.parent.name
        try:
            with np.load(path, allow_pickle=False) as data:
                if "hand_landmarks" not in data.files:
                    raise KeyError("Missing hand_landmarks")
                hands = np.asarray(data["hand_landmarks"], dtype=float)
                if hands.ndim != 4 or hands.shape[1:] != (2, 21, 3):
                    raise ValueError(f"Unexpected hand_landmarks shape: {hands.shape}")
                n = hands.shape[0]
                times, time_source = load_timestamps(data, n)

            timestamp_sources[time_source] = timestamp_sources.get(time_source, 0) + 1
            total_frames += n
            per_video = []
            hand_stats = {
                "Left": {"valid_frames": 0, "transitions": 0, "speed_values": [], "gaps": []},
                "Right": {"valid_frames": 0, "transitions": 0, "speed_values": [], "gaps": []},
            }

            for slot, label in enumerate(("Left", "Right")):
                descriptors = [hand_descriptor(hands[i, slot]) for i in range(n)]
                valid_indices = [i for i, d in enumerate(descriptors) if d is not None]
                hand_stats[label]["valid_frames"] = len(valid_indices)

                for a, b in zip(valid_indices[:-1], valid_indices[1:]):
                    da, db = descriptors[a], descriptors[b]
                    assert da is not None and db is not None
                    dt = float(times[b] - times[a])
                    # If timestamps are only frame-order fallback, report displacement
                    # per selected-frame step, not a fabricated per-second speed.
                    center_dist = float(np.linalg.norm(db["center"] - da["center"]))
                    anchor_dist = float(np.linalg.norm(db["anchor_center"] - da["anchor_center"]))
                    if dt <= 0:
                        speed = None
                        gap_flag = "non_increasing_timestamp"
                    elif time_source == "frame_order_fallback":
                        speed = None
                        gap_flag = "frame_order_only"
                    else:
                        speed = center_dist / dt
                        gap_flag = "large_gap" if dt > MAX_GAP_REVIEW_SECONDS else "normal_gap"
                        hand_stats[label]["speed_values"].append(speed)
                        hand_stats[label]["gaps"].append(dt)

                    speed_flag = (
                        "review_fast_motion"
                        if speed is not None and speed > MAX_NORMALIZED_SPEED_REVIEW
                        else "not_flagged"
                    )
                    row = {
                        "video": video,
                        "hand": label,
                        "from_frame_index": a,
                        "to_frame_index": b,
                        "elapsed_seconds": round(dt, 4) if time_source != "frame_order_fallback" else None,
                        "timestamp_source": time_source,
                        "center_displacement_normalized": round(center_dist, 5),
                        "anchor_center_displacement_normalized": round(anchor_dist, 5),
                        "center_speed_normalized_per_second": round(speed, 5) if speed is not None else None,
                        "from_valid_landmarks": da["valid_count"],
                        "to_valid_landmarks": db["valid_count"],
                        "from_anchor_count": da["anchor_count"],
                        "to_anchor_count": db["anchor_count"],
                        "gap_status": gap_flag,
                        "motion_status": speed_flag,
                    }
                    transitions.append(row)
                    per_video.append(row)
                    hand_stats[label]["transitions"] += 1
                    total_transitions += 1

            summary = {"video": video, "frames": n, "timestamp_source": time_source}
            for label in ("Left", "Right"):
                st = hand_stats[label]
                speeds = np.asarray(st["speed_values"], dtype=float)
                gaps = np.asarray(st["gaps"], dtype=float)
                summary[f"{label.lower()}_valid_frames"] = st["valid_frames"]
                summary[f"{label.lower()}_transitions"] = st["transitions"]
                summary[f"{label.lower()}_median_center_speed"] = (
                    round(float(np.median(speeds)), 5) if len(speeds) else None
                )
                summary[f"{label.lower()}_p95_center_speed"] = (
                    round(float(np.percentile(speeds, 95)), 5) if len(speeds) else None
                )
                summary[f"{label.lower()}_large_gaps"] = (
                    int((gaps > MAX_GAP_REVIEW_SECONDS).sum()) if len(gaps) else 0
                )
                summary[f"{label.lower()}_max_gap_seconds"] = (
                    round(float(gaps.max()), 4) if len(gaps) else None
                )
            video_summaries.append(summary)
            print(
                f"{video}: {n} frames | transitions={len(per_video)} "
                f"| timestamps={time_source}"
            )
        except Exception as exc:
            print(f"ERROR {video}: {exc}")
            video_summaries.append({"video": video, "error": str(exc)})

    transitions_path = OUTPUT_ROOT / "temporal_transition_details.csv"
    video_path = OUTPUT_ROOT / "temporal_video_summary.csv"
    summary_path = OUTPUT_ROOT / "temporal_hand_audit_summary.json"
    write_csv(transitions_path, transitions)
    write_csv(video_path, video_summaries)

    speed_values = [
        r["center_speed_normalized_per_second"]
        for r in transitions
        if r["center_speed_normalized_per_second"] is not None
    ]
    summary = {
        "videos_found": len(files),
        "frames_analyzed": total_frames,
        "consecutive_valid_hand_transitions": total_transitions,
        "timestamp_sources": timestamp_sources,
        "global_speed_statistics": {
            "median": round(float(np.median(speed_values)), 5) if speed_values else None,
            "p95": round(float(np.percentile(speed_values, 95)), 5) if speed_values else None,
            "max": round(float(np.max(speed_values)), 5) if speed_values else None,
        },
        "provisional_thresholds": {
            "max_normalized_speed_review_per_second": MAX_NORMALIZED_SPEED_REVIEW,
            "max_gap_review_seconds": MAX_GAP_REVIEW_SECONDS,
            "minimum_valid_landmarks_per_hand": MIN_VALID_LANDMARKS,
        },
        "interpretation_notes": [
            "This is a diagnostic report, not an automatic frame rejection system.",
            "Large movement can be genuine signing motion; fast-motion flags require visual review.",
            "Timestamp fallback reports frame-order displacement only, not speed in seconds.",
            "Missing-hand intervals are implicit in gaps between consecutive valid detections.",
            "No landmark coordinates are modified or clipped.",
        ],
        "outputs": [str(transitions_path), str(video_path), str(summary_path)],
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nTEMPORAL HAND-SEQUENCE AUDIT COMPLETE")
    print(f"Videos: {len(files)} | Frames: {total_frames}")
    print(f"Consecutive valid-hand transitions: {total_transitions}")
    print(f"Timestamp sources: {timestamp_sources}")
    print(f"Reports: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
