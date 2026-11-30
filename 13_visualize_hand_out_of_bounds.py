#!/usr/bin/env python3
"""
Smart Samvada — Visualize hand landmark boundary violations.

Reads:
  landmark_data/A/<video>/landmarks.npz
  dynamic_selection/A/selected_frames/<video>/*.jpg
  quality_reports/A_v2/hand_quality/hand_oob_frame_details.csv

Writes annotated frames and contact sheets to:
  quality_reports/A_v2/hand_visual_inspection/

Red markers are placed at the nearest image edge for out-of-bounds points.
The actual normalized coordinates are shown in labels. The red marker is
not the true off-frame pixel location.

Run from project root:
  python 13_visualize_hand_out_of_bounds.py
"""

from pathlib import Path
import csv
import math
import re

import cv2
import numpy as np

from config import LETTER_A_LANDMARK_DIR, QUALITY_REPORTS_A_V2_DIR, SELECTED_FRAMES_DIR

DETAILS = QUALITY_REPORTS_A_V2_DIR / "hand_quality" / "hand_oob_frame_details.csv"
FRAME_ROOT = SELECTED_FRAMES_DIR
LANDMARK_ROOT = LETTER_A_LANDMARK_DIR
OUTPUT = QUALITY_REPORTS_A_V2_DIR / "hand_visual_inspection"

HAND_NAMES = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]
SLOTS = {"left": 0, "right": 1}

def natural_key(path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]

def edge_point(x, y, width, height):
    px = int(round(x * width))
    py = int(round(y * height))
    px = min(max(px, 8), width - 9)
    py = min(max(py, 8), height - 9)
    if x < 0:
        px = 8
    elif x > 1:
        px = width - 9
    if y < 0:
        py = 8
    elif y > 1:
        py = height - 9
    return px, py

def draw_hand(image, hand, color=(70, 220, 70)):
    h, w = image.shape[:2]
    points = []
    for idx in range(21):
        x, y = float(hand[idx, 0]), float(hand[idx, 1])
        if np.isfinite(x) and np.isfinite(y):
            points.append((int(round(x * w)), int(round(y * h))))
        else:
            points.append(None)

    for a, b in HAND_CONNECTIONS:
        pa, pb = points[a], points[b]
        if pa is None or pb is None:
            continue
        if (0 <= pa[0] < w and 0 <= pa[1] < h and
                0 <= pb[0] < w and 0 <= pb[1] < h):
            cv2.line(image, pa, pb, color, 2, cv2.LINE_AA)

    for point in points:
        if point is not None and 0 <= point[0] < w and 0 <= point[1] < h:
            cv2.circle(image, point, 3, color, -1, cv2.LINE_AA)

def make_contact_sheet(images, out_path, cols=2, thumb_width=640):
    thumbs = []
    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        img = cv2.resize(img, (thumb_width, int(h * thumb_width / w)))
        thumbs.append(img)
    if not thumbs:
        return
    cell_h = max(img.shape[0] for img in thumbs)
    rows = math.ceil(len(thumbs) / cols)
    sheet = np.full((rows * cell_h, cols * thumb_width, 3), 245, np.uint8)
    for i, img in enumerate(thumbs):
        r, c = divmod(i, cols)
        y = r * cell_h
        sheet[y:y + img.shape[0], c * thumb_width:(c + 1) * thumb_width] = img
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)

def main():
    if not DETAILS.exists():
        raise SystemExit(f"Missing input CSV: {DETAILS}")
    if not FRAME_ROOT.exists():
        raise SystemExit(f"Missing selected frame directory: {FRAME_ROOT}")

    with DETAILS.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("No hand out-of-bounds records found.")

    grouped = {}
    for row in rows:
        key = (row["video"], int(row["frame_index"]))
        grouped.setdefault(key, []).append(row)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    index_rows = []
    saved = 0

    for video in sorted({key[0] for key in grouped}):
        frame_dir = FRAME_ROOT / video
        if not frame_dir.is_dir():
            print(f"WARNING: selected-frame folder missing: {frame_dir}")
            continue

        jpgs = sorted(
            [p for p in frame_dir.iterdir()
             if p.suffix.lower() in (".jpg", ".jpeg", ".png")],
            key=natural_key
        )
        npz_path = LANDMARK_ROOT / video / "landmarks.npz"
        if not npz_path.exists():
            print(f"WARNING: landmarks missing: {npz_path}")
            continue

        with np.load(npz_path, allow_pickle=False) as data:
            if "hand_landmarks" not in data.files:
                print(f"WARNING: hand_landmarks missing for {video}")
                continue
            hand_data = data["hand_landmarks"]

        video_out = OUTPUT / video
        video_out.mkdir(parents=True, exist_ok=True)
        annotated = []

        video_keys = sorted(k for k in grouped if k[0] == video)
        for _, frame_idx in video_keys:
            if frame_idx < 0 or frame_idx >= len(jpgs) or frame_idx >= len(hand_data):
                print(f"WARNING: invalid frame index {video} {frame_idx}")
                continue

            image_path = jpgs[frame_idx]
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"WARNING: unable to read {image_path}")
                continue

            h, w = image.shape[:2]
            hands = hand_data[frame_idx]
            draw_hand(image, hands[0], (255, 180, 0))
            draw_hand(image, hands[1], (0, 220, 220))

            affected = grouped[(video, frame_idx)]
            # Add a dark label panel sized to the number of affected points.
            panel_h = 32 + 22 * len(affected)
            cv2.rectangle(image, (0, 0), (w, min(h, panel_h)), (25, 25, 25), -1)
            cv2.putText(
                image, f"{video} | selected frame {frame_idx}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 2, cv2.LINE_AA
            )

            for line_idx, item in enumerate(affected):
                slot = item["hand_slot"]
                slot_idx = SLOTS[slot]
                landmark_idx = int(item["landmark_index"])
                x = float(item["x"])
                y = float(item["y"])
                px, py = edge_point(x, y, w, h)

                cv2.circle(image, (px, py), 9, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.drawMarker(
                    image, (px, py), (0, 0, 255),
                    cv2.MARKER_CROSS, 18, 2
                )
                label = (
                    f"{slot} {HAND_NAMES[landmark_idx]} "
                    f"x={x:.3f} y={y:.3f}"
                )
                text_y = 45 + line_idx * 22
                if text_y < h - 5:
                    cv2.putText(
                        image, label[:100], (10, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (0, 0, 255), 2, cv2.LINE_AA
                    )

            out_path = video_out / f"frame_{frame_idx:04d}_hand_annotated.jpg"
            cv2.imwrite(str(out_path), image)
            annotated.append(out_path)
            saved += 1
            index_rows.append({
                "video": video,
                "frame_index": frame_idx,
                "source_image": str(image_path),
                "annotated_image": str(out_path),
                "affected_landmarks": ";".join(
                    f"{r['hand_slot']}:{r['landmark_name']}" for r in affected
                ),
            })

        if annotated:
            sheet_path = OUTPUT / "contact_sheets" / f"{video}_hand_contact_sheet.jpg"
            make_contact_sheet(annotated, sheet_path)
            print(f"{video}: saved {len(annotated)} annotated frames")

    index_path = OUTPUT / "hand_visual_inspection_index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "video", "frame_index", "source_image",
            "annotated_image", "affected_landmarks"
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(index_rows)

    print("\n===== HAND VISUAL INSPECTION COMPLETE =====")
    print("Annotated frames saved:", saved)
    print("Output folder:", OUTPUT.resolve())
    print("Contact sheets:", (OUTPUT / "contact_sheets").resolve())
    print("Index CSV:", index_path.resolve())
    print("\nRed markers indicate nearest image-edge positions,")
    print("not the true off-frame pixel locations.")

if __name__ == "__main__":
    main()
