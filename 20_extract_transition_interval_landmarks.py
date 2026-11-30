#!/usr/bin/env python3
"""
Smart Samvada — extract hand landmarks for the two transition-audit intervals.

Reads the original Bird phrase video and frame indices listed in
metadata/A/dynamic_frame_analysis.csv for frames 806–842 and 966–992.
Writes a separate NPZ + CSV report under:
    transition_aware_experiment/landmark_extraction/

Does not modify existing metadata, selected frames, or landmark NPZ files.

Expected model:
    models/hand_landmarker.task

Run from the project root:
    python 20_extract_transition_interval_landmarks.py
"""

from pathlib import Path
import json
import sys

import cv2
import numpy as np
import pandas as pd
from config import PROJECT_ROOT, LETTER_A_VIDEO_DIR, LETTER_A_METADATA_DIR, HAND_LANDMARKER_MODEL, TRANSITION_EXPERIMENT_DIR

try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
except Exception as exc:
    print("ERROR: Could not import MediaPipe Tasks.")
    print("Activate your isl_env environment and check MediaPipe installation.")
    print(f"Details: {exc}")
    sys.exit(1)


VIDEO_NAME = "A_bird_in_the_hand_is_worth_two_in_the_bush.mp4"
VIDEO_PATHS = [
    PROJECT_ROOT / "data" / "A" / VIDEO_NAME,
    LETTER_A_VIDEO_DIR / VIDEO_NAME,
    PROJECT_ROOT / "videos" / "A" / VIDEO_NAME,
    PROJECT_ROOT / "A" / VIDEO_NAME,
]
ANALYSIS_CSV = LETTER_A_METADATA_DIR / "dynamic_frame_analysis.csv"
MODEL_PATH = HAND_LANDMARKER_MODEL
OUTPUT_DIR = TRANSITION_EXPERIMENT_DIR / "landmark_extraction"

INTERVALS = [(806, 842), (966, 992)]
NUM_HANDS = 2
NUM_LANDMARKS = 21


def fail(message):
    print(f"\nERROR: {message}")
    sys.exit(1)


def find_video():
    for path in VIDEO_PATHS:
        if path.exists():
            return path
    fail(
        "Could not find the Bird phrase video in the expected folders.\n"
        "Expected one of:\n" + "\n".join(str(p) for p in VIDEO_PATHS)
        + "\nMove/copy the original MP4 into data/A/ if it is stored elsewhere."
    )


def main():
    print("Smart Samvada — transition interval landmark extraction")
    print("-" * 60)

    if not ANALYSIS_CSV.exists():
        fail(f"Missing analysis CSV: {ANALYSIS_CSV}")
    if not MODEL_PATH.exists():
        fail(
            f"MediaPipe model not found: {MODEL_PATH}\n"
            "Please check that models/hand_landmarker.task exists."
        )

    video_path = find_video()
    analysis = pd.read_csv(ANALYSIS_CSV)

    required = {"video", "frame_index", "timestamp_seconds"}
    missing = required - set(analysis.columns)
    if missing:
        fail(f"Analysis CSV missing columns: {sorted(missing)}")

    rows = []
    for start, end in INTERVALS:
        subset = analysis[
            (analysis["video"] == VIDEO_NAME)
            & (analysis["frame_index"] >= start)
            & (analysis["frame_index"] <= end)
        ].copy()
        rows.append(subset)

    targets = pd.concat(rows, ignore_index=True)
    targets = targets.drop_duplicates(subset=["frame_index"])
    targets = targets.sort_values("frame_index").reset_index(drop=True)

    if len(targets) == 0:
        fail("No matching analysed frames found in the two intervals.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        fail(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        cap.release()
        fail("Video FPS could not be read.")

    if int(targets["frame_index"].max()) >= total_frames:
        cap.release()
        fail(
            f"Requested frame {int(targets['frame_index'].max())}, "
            f"but video has only {total_frames} frames."
        )

    # Fixed output slots: 0=Left, 1=Right. Unmapped/ambiguous detections
    # remain NaN in fixed slots; raw detections are retained separately.
    n = len(targets)
    fixed_hands = np.full((n, 2, 21, 3), np.nan, dtype=np.float32)
    raw_hands = np.full((n, 2, 21, 3), np.nan, dtype=np.float32)
    handedness = np.full((n, 2), "", dtype="<U16")
    identity_status = np.full(n, "no_hands", dtype="<U24")
    raw_counts = np.zeros(n, dtype=np.int8)
    rows_out = []

    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=NUM_HANDS,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            for i, row in targets.iterrows():
                frame_index = int(row["frame_index"])
                timestamp_seconds = float(row["timestamp_seconds"])
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, bgr = cap.read()

                if not ok:
                    rows_out.append({
                        "frame_index": frame_index,
                        "timestamp_seconds": timestamp_seconds,
                        "status": "frame_read_error",
                        "raw_hand_count": 0,
                        "identity_status": "error",
                    })
                    continue

                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )
                timestamp_ms = int(round(timestamp_seconds * 1000))
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                detections = result.hand_landmarks or []
                labels = []
                if result.handedness:
                    for group in result.handedness:
                        if group:
                            labels.append(group[0].category_name or "")
                        else:
                            labels.append("")
                else:
                    labels = [""] * len(detections)

                raw_counts[i] = min(len(detections), 2)
                for j, landmarks in enumerate(detections[:2]):
                    raw_hands[i, j] = np.array(
                        [[lm.x, lm.y, lm.z] for lm in landmarks],
                        dtype=np.float32
                    )
                    label = labels[j] if j < len(labels) else ""
                    handedness[i, j] = label

                # Assign only if all detected hands have unique Left/Right labels.
                valid_labels = labels[:len(detections)]
                if len(detections) == 0:
                    status = "no_hands"
                elif (
                    len(valid_labels) == len(detections)
                    and all(label in ("Left", "Right") for label in valid_labels)
                    and len(set(valid_labels)) == len(valid_labels)
                ):
                    for j, label in enumerate(valid_labels):
                        slot = 0 if label == "Left" else 1
                        fixed_hands[i, slot] = raw_hands[i, j]
                    status = "mapped"
                else:
                    status = "ambiguous_identity"

                identity_status[i] = status
                rows_out.append({
                    "frame_index": frame_index,
                    "timestamp_seconds": timestamp_seconds,
                    "status": "ok",
                    "raw_hand_count": len(detections),
                    "left_detected": bool(np.isfinite(fixed_hands[i, 0]).any()),
                    "right_detected": bool(np.isfinite(fixed_hands[i, 1]).any()),
                    "identity_status": status,
                    "handedness_labels": "|".join(valid_labels),
                })

                print(
                    f"Processed frame {frame_index} "
                    f"({timestamp_seconds:.2f}s): "
                    f"{len(detections)} hand(s), {status}"
                )
    finally:
        cap.release()

    frame_df = pd.DataFrame(rows_out)
    frame_csv = OUTPUT_DIR / "bird_transition_interval_frame_status.csv"
    frame_df.to_csv(frame_csv, index=False)

    npz_path = OUTPUT_DIR / "bird_transition_interval_hand_landmarks.npz"
    np.savez_compressed(
        npz_path,
        frame_indices=targets["frame_index"].to_numpy(dtype=np.int32),
        timestamps_seconds=targets["timestamp_seconds"].to_numpy(dtype=np.float32),
        hand_landmarks=fixed_hands,
        hand_landmarks_raw=raw_hands,
        hand_handedness=handedness,
        hand_identity_status=identity_status,
        raw_hand_counts=raw_counts,
        image_width=np.int32(width),
        image_height=np.int32(height),
        video_fps=np.float32(fps),
    )

    summary = {
        "video": VIDEO_NAME,
        "video_path": str(video_path),
        "video_fps": fps,
        "video_dimensions": [width, height],
        "total_video_frames": total_frames,
        "intervals": [list(x) for x in INTERVALS],
        "target_frame_count": int(n),
        "processed_ok": int((frame_df["status"] == "ok").sum()),
        "mapped_identity_frames": int((identity_status == "mapped").sum()),
        "ambiguous_identity_frames": int((identity_status == "ambiguous_identity").sum()),
        "no_hand_frames": int((identity_status == "no_hands").sum()),
        "frame_read_errors": int((frame_df["status"] == "frame_read_error").sum()),
        "outputs": [str(frame_csv), str(npz_path)],
        "note": (
            "New experimental extraction only. Existing landmark NPZ files "
            "and source metadata were not modified."
        )
    }
    summary_path = OUTPUT_DIR / "extraction_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nExtraction summary")
    print(f"Target frames: {n}")
    print(f"Mapped identity frames: {summary['mapped_identity_frames']}")
    print(f"Ambiguous identity frames: {summary['ambiguous_identity_frames']}")
    print(f"No-hand frames: {summary['no_hand_frames']}")
    print(f"Frame read errors: {summary['frame_read_errors']}")
    print("\nFiles created:")
    print(frame_csv)
    print(npz_path)
    print(summary_path)
    print("\nExisting project data was not modified.")


if __name__ == "__main__":
    main()
