#!/usr/bin/env python3
"""
Smart Samvada — Hand boundary violations by video, hand and landmark.

Reads the mapped Left/Right hand landmarks from:
  landmark_data/A/<video>/landmarks.npz

Writes:
  quality_reports/A_v2/hand_quality/
    hand_oob_by_video_landmark.csv
    hand_oob_frame_details.csv
    hand_oob_cross_tab_summary.csv

Only reports finite x/y coordinates outside [0, 1].
Does not modify or clip the source landmarks.

Run from project root:
  python 12_hand_oob_video_landmark_analysis.py
"""

from pathlib import Path
import csv
from collections import defaultdict
import numpy as np

from config import LETTER_A_LANDMARK_DIR, QUALITY_REPORTS_A_V2_DIR

ROOT = LETTER_A_LANDMARK_DIR
OUT = QUALITY_REPORTS_A_V2_DIR / "hand_quality"

LANDMARK_NAMES = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]
SLOT_NAMES = ["left", "right"]

def main():
    if not ROOT.is_dir():
        raise SystemExit(f"Input folder not found: {ROOT.resolve()}")

    OUT.mkdir(parents=True, exist_ok=True)
    detail_rows = []
    grouped = defaultdict(lambda: {
        "out_of_bounds_count": 0,
        "x_below_zero": 0,
        "x_above_one": 0,
        "y_below_zero": 0,
        "y_above_one": 0,
    })

    videos_processed = 0
    total_oob = 0

    for video_dir in sorted(ROOT.iterdir()):
        npz_path = video_dir / "landmarks.npz"
        if not npz_path.is_file():
            continue

        try:
            with np.load(npz_path, allow_pickle=False) as data:
                if "hand_landmarks" not in data.files:
                    print(f"SKIP {video_dir.name}: hand_landmarks missing")
                    continue
                hands = data["hand_landmarks"]
        except Exception as exc:
            print(f"ERROR {video_dir.name}: {exc}")
            continue

        if hands.ndim != 4 or hands.shape[1] != 2 or hands.shape[2] != 21 or hands.shape[3] < 2:
            print(f"SKIP {video_dir.name}: unexpected shape {hands.shape}")
            continue

        videos_processed += 1
        xy = hands[..., :2]

        for frame_idx in range(hands.shape[0]):
            for slot_idx, slot_name in enumerate(SLOT_NAMES):
                for landmark_idx, landmark_name in enumerate(LANDMARK_NAMES):
                    x = float(xy[frame_idx, slot_idx, landmark_idx, 0])
                    y = float(xy[frame_idx, slot_idx, landmark_idx, 1])

                    if not (np.isfinite(x) and np.isfinite(y)):
                        continue

                    x_low = x < 0
                    x_high = x > 1
                    y_low = y < 0
                    y_high = y > 1
                    if not (x_low or x_high or y_low or y_high):
                        continue

                    total_oob += 1
                    key = (video_dir.name, slot_name, landmark_idx, landmark_name)
                    item = grouped[key]
                    item["out_of_bounds_count"] += 1
                    item["x_below_zero"] += int(x_low)
                    item["x_above_one"] += int(x_high)
                    item["y_below_zero"] += int(y_low)
                    item["y_above_one"] += int(y_high)

                    directions = []
                    if x_low:
                        directions.append("x<0")
                    if x_high:
                        directions.append("x>1")
                    if y_low:
                        directions.append("y<0")
                    if y_high:
                        directions.append("y>1")

                    detail_rows.append({
                        "video": video_dir.name,
                        "frame_index": frame_idx,
                        "hand_slot": slot_name,
                        "landmark_index": landmark_idx,
                        "landmark_name": landmark_name,
                        "x": round(x, 6),
                        "y": round(y, 6),
                        "boundary_direction": ";".join(directions),
                    })

    detail_fields = [
        "video", "frame_index", "hand_slot", "landmark_index",
        "landmark_name", "x", "y", "boundary_direction"
    ]
    detail_path = OUT / "hand_oob_frame_details.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=detail_fields)
        writer.writeheader()
        writer.writerows(detail_rows)

    summary_rows = []
    for (video, slot, idx, name), values in grouped.items():
        summary_rows.append({
            "video": video,
            "hand_slot": slot,
            "landmark_index": idx,
            "landmark_name": name,
            **values,
        })
    summary_rows.sort(
        key=lambda r: (
            -r["out_of_bounds_count"], r["video"], r["hand_slot"],
            r["landmark_index"]
        )
    )

    summary_fields = [
        "video", "hand_slot", "landmark_index", "landmark_name",
        "out_of_bounds_count", "x_below_zero", "x_above_one",
        "y_below_zero", "y_above_one"
    ]
    summary_path = OUT / "hand_oob_by_video_landmark.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    # Compact per-video and hand-side cross-tab.
    cross = defaultdict(lambda: {"left": 0, "right": 0, "total": 0})
    for row in detail_rows:
        cross[row["video"]][row["hand_slot"]] += 1
        cross[row["video"]]["total"] += 1

    cross_rows = [
        {"video": video, **values}
        for video, values in sorted(cross.items())
    ]
    cross_path = OUT / "hand_oob_cross_tab_summary.csv"
    with cross_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["video", "left", "right", "total"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(cross_rows)

    print("\n===== HAND OOB VIDEO/LANDMARK ANALYSIS =====")
    print("Videos processed:", videos_processed)
    print("Individual out-of-bounds mapped landmarks:", total_oob)
    print("\nViolations by video and hand:")
    for row in cross_rows:
        print(
            f"  {row['video']}: left={row['left']}, "
            f"right={row['right']}, total={row['total']}"
        )
    print("\nMost affected video/landmark combinations:")
    for row in summary_rows[:15]:
        print(
            f"  {row['video']} | {row['hand_slot']} "
            f"{row['landmark_name']}: {row['out_of_bounds_count']} "
            f"(x<0:{row['x_below_zero']}, x>1:{row['x_above_one']}, "
            f"y<0:{row['y_below_zero']}, y>1:{row['y_above_one']})"
        )
    print("\nReports saved in:", OUT.resolve())
    print(" -", summary_path.name)
    print(" -", detail_path.name)
    print(" -", cross_path.name)

if __name__ == "__main__":
    main()
