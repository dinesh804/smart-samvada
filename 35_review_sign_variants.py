#!/usr/bin/env python3
"""Create a contact sheet to visually compare the four Addicted sign variants.

This script is read-only with respect to source videos. It writes one JPG contact
sheet and one CSV containing the sampled timestamps and video metadata.
"""
from pathlib import Path
import csv
import cv2
import numpy as np
from config import LETTER_A_VIDEO_DIR, LETTER_A_VISUAL_INSPECTION_DIR

VIDEO_DIR = LETTER_A_VIDEO_DIR
OUTPUT_DIR = LETTER_A_VISUAL_INSPECTION_DIR / "annotation_review"
GROUP = "Addicted_Dependent_Hooked"
FILENAMES = [
    f"{GROUP}.mp4",
    f"{GROUP}_(Sign_2).mp4",
    f"{GROUP}_(Sign_3).mp4",
    f"{GROUP}_(Sign_4).mp4",
]
SAMPLE_FRACTIONS = (0.25, 0.50, 0.75)
TILE_W, TILE_H = 480, 300
HEADER_H = 52


def fit_frame(frame):
    h, w = frame.shape[:2]
    scale = min(TILE_W / w, TILE_H / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    tile = np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8)
    x, y = (TILE_W - nw) // 2, (TILE_H - nh) // 2
    tile[y:y + nh, x:x + nw] = resized
    return tile


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    sheet_rows = []

    for filename in FILENAMES:
        path = VIDEO_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"Expected video not found: {path}")
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps and fps > 0 else 0.0
        tiles = []
        for fraction in SAMPLE_FRACTIONS:
            target = min(max(0, int((frame_count - 1) * fraction)), max(0, frame_count - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, frame = cap.read()
            if not ok:
                tile = np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8)
                cv2.putText(tile, "FRAME READ FAILED", (20, TILE_H // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                timestamp = target / fps if fps and fps > 0 else 0.0
            else:
                tile = fit_frame(frame)
                timestamp = target / fps if fps and fps > 0 else 0.0
            tiles.append((tile, timestamp, target))
            rows.append({
                "filename": filename,
                "sample_fraction": fraction,
                "frame_index": target,
                "timestamp_seconds": round(timestamp, 3),
                "fps": round(fps, 3) if fps else "",
                "frame_count": frame_count,
                "duration_seconds": round(duration, 3),
                "read_ok": bool(ok),
            })
        cap.release()
        sheet_rows.append((filename, tiles))

    canvas_w = TILE_W * 3
    canvas_h = len(sheet_rows) * (HEADER_H + TILE_H)
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    for r, (filename, tiles) in enumerate(sheet_rows):
        y0 = r * (HEADER_H + TILE_H)
        cv2.putText(canvas, filename, (12, y0 + 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (20, 20, 20), 2, cv2.LINE_AA)
        for c, (tile, timestamp, frame_idx) in enumerate(tiles):
            x0 = c * TILE_W
            canvas[y0 + HEADER_H:y0 + HEADER_H + TILE_H, x0:x0 + TILE_W] = tile
            label = f"{int(SAMPLE_FRACTIONS[c] * 100)}% | frame {frame_idx} | {timestamp:.2f}s"
            cv2.putText(canvas, label, (x0 + 12, y0 + HEADER_H + TILE_H - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    image_path = OUTPUT_DIR / f"{GROUP}_variant_comparison.jpg"
    csv_path = OUTPUT_DIR / f"{GROUP}_variant_samples.csv"
    if not cv2.imwrite(str(image_path), canvas):
        raise RuntimeError(f"Could not write contact sheet: {image_path}")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Variant review contact sheet created.")
    print(f"Videos compared: {len(FILENAMES)}")
    print(f"Frames sampled: {len(rows)}")
    print(f"Image: {image_path}")
    print(f"Sample metadata: {csv_path}")
    print("This is a visual review aid; it does not verify the sign label or signer identity.")


if __name__ == "__main__":
    main()
