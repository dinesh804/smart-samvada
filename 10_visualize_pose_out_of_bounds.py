#!/usr/bin/env python3
"""
Smart Samvada — Visual inspection of pose landmarks outside image bounds.

Reads:
  quality_reports/A_v2/pose_visible_oob_details.csv
  dynamic_selection/A/selected_frames/<video_name>/*.jpg

Uses the row's frame_index as the zero-based index into the sorted selected JPGs
for that video, matching the order used during landmark extraction.

Outputs:
  quality_reports/A_v2/pose_visual_inspection/<video>/
      frame_<index>_annotated.jpg
  quality_reports/A_v2/pose_visual_inspection/contact_sheets/
      <video>_contact_sheet.jpg
  quality_reports/A_v2/pose_visual_inspection/inspection_index.csv

Run from project root:
  python 10_visualize_pose_out_of_bounds.py
"""

from pathlib import Path
import csv
import math
import re

import cv2
import numpy as np

from config import LETTER_A_LANDMARK_DIR, QUALITY_REPORTS_A_V2_DIR, SELECTED_FRAMES_DIR

DETAILS_CSV = QUALITY_REPORTS_A_V2_DIR / "pose_visible_oob_details.csv"
FRAMES_ROOT = SELECTED_FRAMES_DIR
OUTPUT_ROOT = QUALITY_REPORTS_A_V2_DIR / "pose_visual_inspection"

# MediaPipe Pose landmark connections (33-point pose model).
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]

def natural_key(path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]

def find_video_folder(video_name):
    exact = FRAMES_ROOT / video_name
    if exact.is_dir():
        return exact
    # Fallback: match folder names after simple normalization.
    target = re.sub(r"[^a-z0-9]", "", video_name.lower())
    matches = [
        p for p in FRAMES_ROOT.iterdir() if p.is_dir()
        and re.sub(r"[^a-z0-9]", "", p.name.lower()) == target
    ]
    return matches[0] if len(matches) == 1 else None

def draw_pose(image, pose):
    h, w = image.shape[:2]
    points = []
    for idx in range(33):
        x, y = float(pose[idx, 0]), float(pose[idx, 1])
        vis = float(pose[idx, 3])
        if np.isfinite(x) and np.isfinite(y) and np.isfinite(vis):
            points.append((int(round(x * w)), int(round(y * h)), vis))
        else:
            points.append(None)

    # Draw connections only when both endpoints are inside the image.
    for a, b in POSE_CONNECTIONS:
        pa, pb = points[a], points[b]
        if pa is None or pb is None:
            continue
        if (0 <= pa[0] < w and 0 <= pa[1] < h
                and 0 <= pb[0] < w and 0 <= pb[1] < h):
            cv2.line(image, (pa[0], pa[1]), (pb[0], pb[1]),
                     (60, 220, 60), 2, cv2.LINE_AA)

    # Draw in-frame landmarks.
    for idx, point in enumerate(points):
        if point is None:
            continue
        x, y, vis = point
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(image, (x, y), 3, (255, 180, 0), -1, cv2.LINE_AA)

    return image

def edge_marker(x, y, w, h):
    """Return nearest visible image-edge point for an off-frame landmark."""
    px = min(max(int(round(x * w)), 8), w - 9)
    py = min(max(int(round(y * h)), 8), h - 9)
    if x < 0:
        px = 8
    elif x > 1:
        px = w - 9
    if y < 0:
        py = 8
    elif y > 1:
        py = h - 9
    return px, py

def make_contact_sheet(paths, output_path, cols=2, thumb_width=640):
    if not paths:
        return
    thumbs = []
    for p in paths:
        image = cv2.imread(str(p))
        if image is None:
            continue
        h, w = image.shape[:2]
        scale = thumb_width / w
        image = cv2.resize(image, (thumb_width, int(h * scale)))
        thumbs.append(image)
    if not thumbs:
        return
    cell_h = max(img.shape[0] for img in thumbs)
    rows = math.ceil(len(thumbs) / cols)
    sheet = np.full((rows * cell_h, cols * thumb_width, 3), 245, dtype=np.uint8)
    for i, img in enumerate(thumbs):
        r, c = divmod(i, cols)
        y = r * cell_h
        sheet[y:y + img.shape[0], c * thumb_width:(c + 1) * thumb_width] = img
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet)

def main():
    if not DETAILS_CSV.exists():
        raise SystemExit(f"Missing diagnostic CSV: {DETAILS_CSV}")
    if not FRAMES_ROOT.exists():
        raise SystemExit(f"Missing selected-frame folder: {FRAMES_ROOT}")

    with DETAILS_CSV.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise SystemExit("No out-of-bounds records found in diagnostic CSV.")

    # Group records by video and selected-frame index.
    grouped = {}
    for row in rows:
        video = row["video"]
        frame_idx = int(row["frame_index"])
        grouped.setdefault(video, {}).setdefault(frame_idx, []).append(row)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    index_rows = []
    total_saved = 0

    for video, frame_groups in grouped.items():
        video_folder = find_video_folder(video)
        if video_folder is None:
            print(f"WARNING: selected-frame folder not found for {video}")
            continue

        jpgs = sorted(
            [p for p in video_folder.iterdir()
             if p.suffix.lower() in (".jpg", ".jpeg", ".png")],
            key=natural_key
        )
        if not jpgs:
            print(f"WARNING: no images found in {video_folder}")
            continue

        video_out = OUTPUT_ROOT / video
        video_out.mkdir(parents=True, exist_ok=True)
        annotated_paths = []

        for frame_idx, affected in sorted(frame_groups.items()):
            if frame_idx < 0 or frame_idx >= len(jpgs):
                print(
                    f"WARNING: {video} frame index {frame_idx} "
                    f"outside image list (count={len(jpgs)})"
                )
                continue

            image_path = jpgs[frame_idx]
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"WARNING: cannot read {image_path}")
                continue

            h, w = image.shape[:2]
            # Show the pose skeleton and in-frame landmarks from the saved NPZ.
            npz_path = LETTER_A_LANDMARK_DIR / video / "landmarks.npz"
            if npz_path.exists():
                with np.load(npz_path, allow_pickle=False) as data:
                    pose = data["pose_landmarks"]
                    if frame_idx < len(pose):
                        image = draw_pose(image, pose[frame_idx])

            # Header panel.
            cv2.rectangle(image, (0, 0), (w, 58), (25, 25, 25), -1)
            header = f"{video} | selected frame index {frame_idx}"
            cv2.putText(image, header[:95], (12, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                        (255, 255, 255), 2, cv2.LINE_AA)

            # Mark affected points at the nearest image edge, with labels.
            label_y = 48
            for item in affected:
                x = float(item["x"])
                y = float(item["y"])
                vis = float(item["visibility"])
                name = item["landmark_name"]
                px, py = edge_marker(x, y, w, h)
                cv2.circle(image, (px, py), 9, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.drawMarker(image, (px, py), (0, 0, 255),
                               cv2.MARKER_CROSS, 18, 2)
                label = f"{name}: x={x:.3f}, y={y:.3f}, vis={vis:.2f}"
                # Keep a readable list in the top panel.
                if label_y < 58 + 20 * len(affected):
                    pass
                cv2.putText(image, label[:100], (12, label_y + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                            (0, 0, 255), 2, cv2.LINE_AA)
                label_y += 21

            out_path = video_out / f"frame_{frame_idx:04d}_annotated.jpg"
            cv2.imwrite(str(out_path), image)
            annotated_paths.append(out_path)
            total_saved += 1
            index_rows.append({
                "video": video,
                "frame_index": frame_idx,
                "source_image": str(image_path),
                "annotated_image": str(out_path),
                "affected_landmarks": ";".join(
                    item["landmark_name"] for item in affected
                ),
            })

        if annotated_paths:
            sheet_path = OUTPUT_ROOT / "contact_sheets" / f"{video}_contact_sheet.jpg"
            make_contact_sheet(annotated_paths, sheet_path)
            print(f"{video}: saved {len(annotated_paths)} annotated frames")

    index_path = OUTPUT_ROOT / "inspection_index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "video", "frame_index", "source_image",
            "annotated_image", "affected_landmarks"
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(index_rows)

    print("\n===== VISUAL INSPECTION COMPLETE =====")
    print("Annotated frames saved:", total_saved)
    print("Output folder:", OUTPUT_ROOT.resolve())
    print("Contact sheets:", (OUTPUT_ROOT / "contact_sheets").resolve())
    print("Index CSV:", index_path.resolve())
    print("\nNOTE: Red edge markers show the nearest image boundary,")
    print("not the true off-frame pixel location. Actual x/y values")
    print("and visibility are printed in each annotated image.")

if __name__ == "__main__":
    main()
