#!/usr/bin/env python3
"""
Smart Samvada — Hand landmark quality diagnostic (read-only).

Audits the extracted hand landmarks for:
- hand detection coverage (left/right slots and raw detections)
- frames with zero, one, or two mapped hands
- out-of-image normalized x/y coordinates
- affected hand landmark indices/names
- per-video hand coverage and boundary-violation rates

Input:
  landmark_data/A/<video>/landmarks.npz

Output:
  quality_reports/A_v2/hand_quality/
    hand_quality_summary.json
    hand_quality_by_video.csv
    hand_quality_by_landmark.csv
    hand_quality_frame_details.csv

Run from the project root:
  python 11_hand_landmark_quality_diagnostic.py

This script does not modify the source NPZ files or clip coordinates.
"""

from pathlib import Path
import csv
import json
import numpy as np

from config import LETTER_A_LANDMARK_DIR, QUALITY_REPORTS_A_V2_DIR

ROOT = LETTER_A_LANDMARK_DIR
OUTPUT = QUALITY_REPORTS_A_V2_DIR / "hand_quality"

HAND_NAMES = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]
SLOT_NAMES = ["left", "right"]

def load_array(data, key):
    return data[key] if key in data.files else None

def hand_present(hand):
    if hand is None or hand.shape[-1] < 2:
        return False
    return bool(np.isfinite(hand[..., :2]).all(axis=-1).any())

def summarize_hand_array(arr):
    """
    Accepts (frames, 2, 21, 3) fixed slots or
    (frames, detections, 21, 3) raw detections.
    """
    if arr is None:
        return None
    arr = np.asarray(arr)
    if arr.ndim != 4 or arr.shape[-2] != 21 or arr.shape[-1] < 2:
        return {"shape": list(arr.shape), "unsupported_shape": True}
    xy = arr[..., :2]
    finite = np.isfinite(xy).all(axis=-1)
    oob = (
        (xy[..., 0] < 0) | (xy[..., 0] > 1) |
        (xy[..., 1] < 0) | (xy[..., 1] > 1)
    ) & finite
    detected = finite.sum(axis=-1) >= 15
    return {
        "array": arr,
        "finite": finite,
        "oob": oob,
        "detected": detected,
        "shape": list(arr.shape),
    }

def main():
    if not ROOT.exists():
        raise SystemExit(f"Input folder not found: {ROOT.resolve()}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    video_rows = []
    landmark_totals = {
        f"{slot}_{name}": {
            "slot": slot,
            "landmark_index": idx,
            "landmark_name": name,
            "finite_xy_count": 0,
            "out_of_bounds_count": 0,
        }
        for slot in SLOT_NAMES
        for idx, name in enumerate(HAND_NAMES)
    }
    frame_rows = []

    totals = {
        "videos_processed": 0,
        "frames": 0,
        "mapped_frames_with_left_hand": 0,
        "mapped_frames_with_right_hand": 0,
        "mapped_frames_with_both_hands": 0,
        "mapped_frames_with_no_hand": 0,
        "mapped_hand_instances": 0,
        "mapped_hand_landmarks_finite_xy": 0,
        "mapped_hand_landmarks_out_of_bounds": 0,
        "raw_hand_detections": 0,
        "raw_hand_landmarks_finite_xy": 0,
        "raw_hand_landmarks_out_of_bounds": 0,
    }
    videos = []

    for folder in sorted(ROOT.iterdir()):
        npz_path = folder / "landmarks.npz"
        if not npz_path.is_file():
            continue

        try:
            with np.load(npz_path, allow_pickle=False) as data:
                mapped = load_array(data, "hand_landmarks")
                raw = load_array(data, "hand_landmarks_raw")
                status = load_array(data, "hand_identity_status")
                handedness = load_array(data, "hand_handedness")
                raw_handedness = load_array(data, "hand_handedness_raw")
        except Exception as exc:
            print(f"ERROR loading {npz_path}: {exc}")
            continue

        mapped_stats = summarize_hand_array(mapped)
        raw_stats = summarize_hand_array(raw)

        if mapped_stats is None or mapped_stats.get("unsupported_shape"):
            print(f"SKIP {folder.name}: unsupported/missing hand_landmarks")
            continue

        n_frames = mapped_stats["array"].shape[0]
        if mapped_stats["array"].shape[1] != 2:
            print(f"SKIP {folder.name}: expected 2 mapped slots")
            continue

        left_detected = mapped_stats["detected"][:, 0]
        right_detected = mapped_stats["detected"][:, 1]
        both = left_detected & right_detected
        neither = ~left_detected & ~right_detected

        mapped_finite = int(mapped_stats["finite"].sum())
        mapped_oob = int(mapped_stats["oob"].sum())
        raw_detected_count = 0
        raw_finite = 0
        raw_oob = 0
        if raw_stats is not None and not raw_stats.get("unsupported_shape"):
            raw_detected_count = int(raw_stats["detected"].sum())
            raw_finite = int(raw_stats["finite"].sum())
            raw_oob = int(raw_stats["oob"].sum())

        totals["videos_processed"] += 1
        totals["frames"] += n_frames
        totals["mapped_frames_with_left_hand"] += int(left_detected.sum())
        totals["mapped_frames_with_right_hand"] += int(right_detected.sum())
        totals["mapped_frames_with_both_hands"] += int(both.sum())
        totals["mapped_frames_with_no_hand"] += int(neither.sum())
        totals["mapped_hand_instances"] += int(left_detected.sum() + right_detected.sum())
        totals["mapped_hand_landmarks_finite_xy"] += mapped_finite
        totals["mapped_hand_landmarks_out_of_bounds"] += mapped_oob
        totals["raw_hand_detections"] += raw_detected_count
        totals["raw_hand_landmarks_finite_xy"] += raw_finite
        totals["raw_hand_landmarks_out_of_bounds"] += raw_oob

        video_oob_rate = 100 * mapped_oob / mapped_finite if mapped_finite else 0.0
        video_rows.append({
            "video": folder.name,
            "frames": n_frames,
            "frames_left_hand": int(left_detected.sum()),
            "frames_right_hand": int(right_detected.sum()),
            "frames_both_hands": int(both.sum()),
            "frames_no_mapped_hand": int(neither.sum()),
            "mapped_hand_instances": int(left_detected.sum() + right_detected.sum()),
            "mapped_finite_xy_landmarks": mapped_finite,
            "mapped_out_of_bounds_xy_landmarks": mapped_oob,
            "mapped_boundary_violation_percent": round(video_oob_rate, 2),
            "raw_hand_detections": raw_detected_count,
            "raw_out_of_bounds_xy_landmarks": raw_oob,
        })

        # Aggregate fixed Left/Right slots by landmark index.
        arr = mapped_stats["array"]
        finite = mapped_stats["finite"]
        oob = mapped_stats["oob"]
        for slot_idx, slot in enumerate(SLOT_NAMES):
            for landmark_idx, name in enumerate(HAND_NAMES):
                key = f"{slot}_{name}"
                landmark_totals[key]["finite_xy_count"] += int(
                    finite[:, slot_idx, landmark_idx].sum()
                )
                landmark_totals[key]["out_of_bounds_count"] += int(
                    oob[:, slot_idx, landmark_idx].sum()
                )

        # Per-frame detail, including handedness slot status.
        for frame_idx in range(n_frames):
            left_oob = int(oob[frame_idx, 0].sum())
            right_oob = int(oob[frame_idx, 1].sum())
            left_finite = int(finite[frame_idx, 0].sum())
            right_finite = int(finite[frame_idx, 1].sum())
            status_value = ""
            if status is not None and frame_idx < len(status):
                status_value = str(status[frame_idx])
            frame_rows.append({
                "video": folder.name,
                "frame_index": frame_idx,
                "left_hand_detected": bool(left_detected[frame_idx]),
                "right_hand_detected": bool(right_detected[frame_idx]),
                "hand_identity_status": status_value,
                "left_finite_xy_landmarks": left_finite,
                "right_finite_xy_landmarks": right_finite,
                "left_out_of_bounds_landmarks": left_oob,
                "right_out_of_bounds_landmarks": right_oob,
            })

    # Save video summary.
    with (OUTPUT / "hand_quality_by_video.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        fields = list(video_rows[0].keys()) if video_rows else ["video"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(video_rows)

    # Save landmark summary.
    landmark_rows = []
    for item in landmark_totals.values():
        finite_count = item["finite_xy_count"]
        oob_count = item["out_of_bounds_count"]
        landmark_rows.append({
            **item,
            "boundary_violation_percent": round(
                100 * oob_count / finite_count, 2
            ) if finite_count else 0.0,
        })
    landmark_rows.sort(
        key=lambda r: (-r["out_of_bounds_count"], r["slot"], r["landmark_index"])
    )
    with (OUTPUT / "hand_quality_by_landmark.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        fields = [
            "slot", "landmark_index", "landmark_name",
            "finite_xy_count", "out_of_bounds_count",
            "boundary_violation_percent",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(landmark_rows)

    with (OUTPUT / "hand_quality_frame_details.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        fields = [
            "video", "frame_index", "left_hand_detected",
            "right_hand_detected", "hand_identity_status",
            "left_finite_xy_landmarks", "right_finite_xy_landmarks",
            "left_out_of_bounds_landmarks", "right_out_of_bounds_landmarks",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(frame_rows)

    totals["mapped_boundary_violation_percent"] = round(
        100 * totals["mapped_hand_landmarks_out_of_bounds"] /
        totals["mapped_hand_landmarks_finite_xy"], 2
    ) if totals["mapped_hand_landmarks_finite_xy"] else 0.0
    totals["raw_boundary_violation_percent"] = round(
        100 * totals["raw_hand_landmarks_out_of_bounds"] /
        totals["raw_hand_landmarks_finite_xy"], 2
    ) if totals["raw_hand_landmarks_finite_xy"] else 0.0

    summary = {
        "description": "Read-only hand landmark quality audit",
        "coordinate_rule": "Normalized x/y outside [0,1] counted as out-of-bounds; not clipped.",
        "hand_detection_rule": "A hand slot is counted as detected when at least 15 of 21 landmarks have finite x/y.",
        "totals": totals,
        "videos": video_rows,
        "most_affected_hand_landmarks": landmark_rows[:12],
        "output_files": [
            "hand_quality_summary.json",
            "hand_quality_by_video.csv",
            "hand_quality_by_landmark.csv",
            "hand_quality_frame_details.csv",
        ],
    }
    (OUTPUT / "hand_quality_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n===== HAND LANDMARK QUALITY DIAGNOSTIC =====")
    print("Videos processed:", totals["videos_processed"])
    print("Frames:", totals["frames"])
    print("Frames with left hand:", totals["mapped_frames_with_left_hand"])
    print("Frames with right hand:", totals["mapped_frames_with_right_hand"])
    print("Frames with both hands:", totals["mapped_frames_with_both_hands"])
    print("Frames with no mapped hand:", totals["mapped_frames_with_no_hand"])
    print("Mapped hand instances:", totals["mapped_hand_instances"])
    print("Mapped finite hand x/y landmarks:", totals["mapped_hand_landmarks_finite_xy"])
    print("Mapped out-of-bounds hand x/y landmarks:", totals["mapped_hand_landmarks_out_of_bounds"])
    print("Mapped boundary violation:", totals["mapped_boundary_violation_percent"], "%")
    print("Raw hand detections:", totals["raw_hand_detections"])
    print("Raw out-of-bounds hand x/y landmarks:", totals["raw_hand_landmarks_out_of_bounds"])
    print("\nMost affected hand landmarks:")
    for item in landmark_rows[:12]:
        if item["out_of_bounds_count"]:
            print(
                f"  {item['slot']} {item['landmark_name']}: "
                f"{item['out_of_bounds_count']} / {item['finite_xy_count']} "
                f"({item['boundary_violation_percent']}%)"
            )
    print("\nOutput folder:", OUTPUT.resolve())
    for name in summary["output_files"]:
        print(" -", name)

if __name__ == "__main__":
    main()
