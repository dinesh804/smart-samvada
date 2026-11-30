#!/usr/bin/env python3
"""
Smart Samvada — Pose Landmark Diagnostic
Audits pose landmarks with visibility >= threshold and identifies
out-of-bounds coordinates by video, landmark index, and visibility band.

Run from the project root:
    python 09_pose_landmark_diagnostic.py
"""

from pathlib import Path
import csv
import json
import numpy as np

from config import LETTER_A_LANDMARK_DIR, QUALITY_REPORTS_A_V2_DIR

ROOT = LETTER_A_LANDMARK_DIR
OUTPUT_DIR = QUALITY_REPORTS_A_V2_DIR
VISIBILITY_THRESHOLD = 0.50

POSE_LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

def main():
    if not ROOT.exists():
        raise SystemExit(f"Input folder not found: {ROOT.resolve()}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    detail_rows = []
    landmark_counts = {}
    video_counts = {}
    visibility_bands = {
        "0.50_to_0.60": 0,
        "0.60_to_0.80": 0,
        "0.80_to_1.00": 0,
    }

    total_visible = 0
    total_visible_oob = 0
    files_processed = 0

    for folder in sorted(ROOT.iterdir()):
        npz_path = folder / "landmarks.npz"
        if not npz_path.is_file():
            continue

        try:
            with np.load(npz_path, allow_pickle=False) as data:
                if "pose_landmarks" not in data:
                    print(f"SKIP {folder.name}: pose_landmarks not found")
                    continue
                pose = data["pose_landmarks"]

            if pose.ndim != 3 or pose.shape[1] != 33 or pose.shape[2] < 4:
                print(f"SKIP {folder.name}: unexpected pose shape {pose.shape}")
                continue

            files_processed += 1
            xy = pose[:, :, :2]
            visibility = pose[:, :, 3]
            valid = np.isfinite(xy).all(axis=2) & np.isfinite(visibility)
            visible = valid & (visibility >= VISIBILITY_THRESHOLD)
            oob = (
                (xy[:, :, 0] < 0) | (xy[:, :, 0] > 1) |
                (xy[:, :, 1] < 0) | (xy[:, :, 1] > 1)
            ) & visible

            video_visible = int(visible.sum())
            video_oob = int(oob.sum())
            total_visible += video_visible
            total_visible_oob += video_oob
            video_counts[folder.name] = {
                "visible_landmarks": video_visible,
                "visible_out_of_bounds": video_oob,
                "violation_percent": round(
                    100 * video_oob / video_visible, 2
                ) if video_visible else 0.0,
            }

            for frame_idx, landmark_idx in zip(*np.where(oob)):
                score = float(visibility[frame_idx, landmark_idx])
                if score < 0.60:
                    band = "0.50_to_0.60"
                elif score < 0.80:
                    band = "0.60_to_0.80"
                else:
                    band = "0.80_to_1.00"
                visibility_bands[band] += 1

                name = POSE_LANDMARK_NAMES[landmark_idx]
                key = f"{landmark_idx:02d}_{name}"
                if key not in landmark_counts:
                    landmark_counts[key] = {
                        "landmark_index": int(landmark_idx),
                        "landmark_name": name,
                        "out_of_bounds_count": 0,
                        "visibility_sum": 0.0,
                        "min_visibility": 1.0,
                        "max_visibility": 0.0,
                    }
                item = landmark_counts[key]
                item["out_of_bounds_count"] += 1
                item["visibility_sum"] += score
                item["min_visibility"] = min(item["min_visibility"], score)
                item["max_visibility"] = max(item["max_visibility"], score)

                detail_rows.append({
                    "video": folder.name,
                    "frame_index": int(frame_idx),
                    "landmark_index": int(landmark_idx),
                    "landmark_name": name,
                    "x": float(xy[frame_idx, landmark_idx, 0]),
                    "y": float(xy[frame_idx, landmark_idx, 1]),
                    "visibility": score,
                    "visibility_band": band,
                })

        except Exception as exc:
            print(f"ERROR {folder.name}: {exc}")

    detail_path = OUTPUT_DIR / "pose_visible_oob_details.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "video", "frame_index", "landmark_index", "landmark_name",
            "x", "y", "visibility", "visibility_band"
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(detail_rows)

    landmark_summary = []
    for item in landmark_counts.values():
        count = item["out_of_bounds_count"]
        # Write only the fields declared in the CSV header.
        # visibility_sum is an internal accumulator, not an output column.
        landmark_summary.append({
            "landmark_index": item["landmark_index"],
            "landmark_name": item["landmark_name"],
            "out_of_bounds_count": count,
            "mean_visibility": round(item["visibility_sum"] / count, 4),
            "min_visibility": round(item["min_visibility"], 4),
            "max_visibility": round(item["max_visibility"], 4),
        })
    landmark_summary.sort(
        key=lambda x: (-x["out_of_bounds_count"], x["landmark_index"])
    )

    landmark_path = OUTPUT_DIR / "pose_visible_oob_by_landmark.csv"
    with landmark_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "landmark_index", "landmark_name", "out_of_bounds_count",
            "mean_visibility", "min_visibility", "max_visibility"
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(landmark_summary)

    video_path = OUTPUT_DIR / "pose_visible_oob_by_video.csv"
    with video_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "video", "visible_landmarks", "visible_out_of_bounds",
            "violation_percent"
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for video, values in video_counts.items():
            writer.writerow({"video": video, **values})

    summary = {
        "videos_processed": files_processed,
        "visibility_threshold": VISIBILITY_THRESHOLD,
        "total_visible_landmarks": total_visible,
        "visible_out_of_bounds": total_visible_oob,
        "visible_boundary_violation_percent": round(
            100 * total_visible_oob / total_visible, 2
        ) if total_visible else 0.0,
        "out_of_bounds_by_visibility_band": visibility_bands,
        "top_landmarks": landmark_summary[:10],
        "videos": video_counts,
        "detail_csv": str(detail_path),
        "landmark_summary_csv": str(landmark_path),
        "video_summary_csv": str(video_path),
    }
    summary_path = OUTPUT_DIR / "pose_landmark_diagnostic_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n===== POSE LANDMARK DIAGNOSTIC =====")
    print("Videos processed:", files_processed)
    print("Visible landmarks:", total_visible)
    print("Visible out-of-bounds:", total_visible_oob)
    print("Visible boundary violation:",
          summary["visible_boundary_violation_percent"], "%")
    print("\nOut-of-bounds by visibility:")
    for band, count in visibility_bands.items():
        print(f"  {band}: {count}")
    print("\nMost frequently affected landmarks:")
    if landmark_summary:
        for item in landmark_summary[:10]:
            print(
                f"  {item['landmark_name']}: "
                f"{item['out_of_bounds_count']} "
                f"(mean visibility {item['mean_visibility']})"
            )
    else:
        print("  None")
    print("\nFiles saved in:", OUTPUT_DIR.resolve())
    print("  - pose_visible_oob_details.csv")
    print("  - pose_visible_oob_by_landmark.csv")
    print("  - pose_visible_oob_by_video.csv")
    print("  - pose_landmark_diagnostic_summary.json")

if __name__ == "__main__":
    main()
