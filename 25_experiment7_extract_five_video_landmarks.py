#!/usr/bin/env python3
"""
Smart Samvada — Experiment 7: extract landmarks for five category-A videos.

Reads frame indices/timestamps from metadata/A/dynamic_frame_analysis.csv,
then runs MediaPipe Hand Landmarker on every analysed frame for five
generalisation-test videos.

Videos are expected in dataset/A/.
Model: models/hand_landmarker.task

Outputs are isolated under:
    transition_aware_experiment/experiment7_landmarks/<video_stem>/

Existing metadata and landmark files are not modified.

Run from project root:
    python 25_experiment7_extract_five_video_landmarks.py
"""

from pathlib import Path
import json
import sys
import cv2
import numpy as np
import pandas as pd
from config import LETTER_A_VIDEO_DIR, LETTER_A_METADATA_DIR, HAND_LANDMARKER_MODEL, EXPERIMENT7_LANDMARKS_DIR

try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
except Exception as exc:
    print("ERROR: MediaPipe Tasks could not be imported.")
    print(f"Details: {exc}")
    sys.exit(1)

DATA_DIR = LETTER_A_VIDEO_DIR
ANALYSIS_CSV = LETTER_A_METADATA_DIR / "dynamic_frame_analysis.csv"
MODEL_PATH = HAND_LANDMARKER_MODEL
OUT_ROOT = EXPERIMENT7_LANDMARKS_DIR

# Five videos selected for varied framing, motion, and hand-visibility conditions.
VIDEO_NAMES = [
    "A-roll.mp4",
    "AC_Adapter.mp4",
    "AC_to_DC_Converter.mp4",
    "A_Line_Dress.mp4",
    "A_Line_Silhouette.mp4",
]

NUM_HANDS = 2


def fail(message):
    print(f"\nERROR: {message}")
    sys.exit(1)


def main():
    print("Smart Samvada — Experiment 7: five-video landmark extraction")
    print("-" * 68)

    if not ANALYSIS_CSV.exists():
        fail(f"Analysis CSV not found: {ANALYSIS_CSV}")
    if not MODEL_PATH.exists():
        fail(f"MediaPipe model not found: {MODEL_PATH}")

    analysis = pd.read_csv(ANALYSIS_CSV)
    required = {"video", "frame_index", "timestamp_seconds"}
    missing = required - set(analysis.columns)
    if missing:
        fail(f"Analysis CSV missing columns: {sorted(missing)}")

    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=NUM_HANDS,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    all_summaries = []

    for video_name in VIDEO_NAMES:
        video_path = DATA_DIR / video_name
        if not video_path.exists():
            print(f"\nSKIP: video not found: {video_path}")
            all_summaries.append({
                "video": video_name,
                "status": "missing_video",
            })
            continue

        subset = analysis[analysis["video"] == video_name].copy()
        subset = subset.drop_duplicates(subset=["frame_index"])
        subset = subset.sort_values(["timestamp_seconds", "frame_index"])
        subset = subset.reset_index(drop=True)

        if subset.empty:
            print(f"\nSKIP: no analysed frames found for {video_name}")
            all_summaries.append({
                "video": video_name,
                "status": "no_analysis_rows",
            })
            continue

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"\nSKIP: could not open {video_path}")
            all_summaries.append({
                "video": video_name,
                "status": "video_open_error",
            })
            continue

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0:
            cap.release()
            print(f"\nSKIP: invalid FPS for {video_name}")
            all_summaries.append({
                "video": video_name,
                "status": "invalid_fps",
            })
            continue

        n = len(subset)
        fixed = np.full((n, 2, 21, 3), np.nan, dtype=np.float32)
        raw = np.full((n, 2, 21, 3), np.nan, dtype=np.float32)
        labels_array = np.full((n, 2), "", dtype="<U16")
        statuses = np.full(n, "no_hands", dtype="<U24")
        raw_counts = np.zeros(n, dtype=np.int8)
        frame_status = []

        print(f"\nProcessing {video_name}: {n} analysed frames")

        try:
            with vision.HandLandmarker.create_from_options(options) as landmarker:
                previous_timestamp_ms = -1

                for i, row in subset.iterrows():
                    frame_index = int(row["frame_index"])
                    timestamp_seconds = float(row["timestamp_seconds"])

                    if frame_index < 0 or frame_index >= total_frames:
                        frame_status.append({
                            "frame_index": frame_index,
                            "timestamp_seconds": timestamp_seconds,
                            "status": "frame_index_out_of_range",
                            "raw_hand_count": 0,
                            "identity_status": "error",
                        })
                        continue

                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    ok, bgr = cap.read()
                    if not ok:
                        frame_status.append({
                            "frame_index": frame_index,
                            "timestamp_seconds": timestamp_seconds,
                            "status": "frame_read_error",
                            "raw_hand_count": 0,
                            "identity_status": "error",
                        })
                        continue

                    timestamp_ms = int(round(timestamp_seconds * 1000))
                    # MediaPipe VIDEO mode requires strictly increasing timestamps.
                    if timestamp_ms <= previous_timestamp_ms:
                        timestamp_ms = previous_timestamp_ms + 1
                    previous_timestamp_ms = timestamp_ms

                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb
                    )
                    result = landmarker.detect_for_video(mp_image, timestamp_ms)

                    detections = result.hand_landmarks or []
                    labels = []
                    for group in (result.handedness or []):
                        labels.append(
                            group[0].category_name if group else ""
                        )
                    while len(labels) < len(detections):
                        labels.append("")

                    raw_counts[i] = min(len(detections), 2)
                    for j, landmarks in enumerate(detections[:2]):
                        raw[i, j] = np.asarray(
                            [[lm.x, lm.y, lm.z] for lm in landmarks],
                            dtype=np.float32
                        )
                        labels_array[i, j] = labels[j]

                    if len(detections) == 0:
                        identity_status = "no_hands"
                    elif (
                        all(x in ("Left", "Right") for x in labels[:len(detections)])
                        and len(set(labels[:len(detections)])) == len(detections)
                    ):
                        for j, label in enumerate(labels[:len(detections)]):
                            slot = 0 if label == "Left" else 1
                            fixed[i, slot] = raw[i, j]
                        identity_status = "mapped"
                    else:
                        identity_status = "ambiguous_identity"

                    statuses[i] = identity_status
                    frame_status.append({
                        "frame_index": frame_index,
                        "timestamp_seconds": timestamp_seconds,
                        "status": "ok",
                        "raw_hand_count": len(detections),
                        "left_detected": bool(np.isfinite(fixed[i, 0]).any()),
                        "right_detected": bool(np.isfinite(fixed[i, 1]).any()),
                        "identity_status": identity_status,
                        "handedness_labels": "|".join(labels[:len(detections)]),
                    })

                    if (i + 1) % 50 == 0 or i + 1 == n:
                        print(f"  Progress: {i + 1}/{n}")

        finally:
            cap.release()

        out_dir = OUT_ROOT / Path(video_name).stem
        out_dir.mkdir(parents=True, exist_ok=True)

        frame_df = pd.DataFrame(frame_status)
        frame_csv = out_dir / "frame_status.csv"
        frame_df.to_csv(frame_csv, index=False)

        npz_path = out_dir / "hand_landmarks.npz"
        np.savez_compressed(
            npz_path,
            frame_indices=subset["frame_index"].to_numpy(dtype=np.int32),
            timestamps_seconds=subset["timestamp_seconds"].to_numpy(dtype=np.float32),
            hand_landmarks=fixed,
            hand_landmarks_raw=raw,
            hand_handedness=labels_array,
            hand_identity_status=statuses,
            raw_hand_counts=raw_counts,
            image_width=np.int32(width),
            image_height=np.int32(height),
            video_fps=np.float32(fps),
        )

        summary = {
            "video": video_name,
            "status": "completed",
            "analysed_frames": int(n),
            "mapped_identity_frames": int(np.sum(statuses == "mapped")),
            "ambiguous_identity_frames": int(np.sum(statuses == "ambiguous_identity")),
            "no_hand_frames": int(np.sum(statuses == "no_hands")),
            "frame_read_errors": int((frame_df["status"] == "frame_read_error").sum()),
            "video_fps": fps,
            "video_dimensions": [width, height],
            "outputs": [str(frame_csv), str(npz_path)],
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        all_summaries.append(summary)

        print(
            f"Completed: {video_name} | mapped={summary['mapped_identity_frames']} "
            f"| ambiguous={summary['ambiguous_identity_frames']} "
            f"| no hands={summary['no_hand_frames']}"
        )

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    overall_path = OUT_ROOT / "experiment7_extraction_summary.json"
    overall_path.write_text(
        json.dumps({
            "experiment": "Experiment 7 — five-video generalisation test",
            "videos": all_summaries,
            "note": (
                "Only analysed frame indices were processed. Outputs are "
                "separate from original metadata and landmark datasets."
            )
        }, indent=2),
        encoding="utf-8"
    )

    print("\nExperiment 7 extraction summary")
    for item in all_summaries:
        print(
            f"{item['video']}: {item['status']}"
            + (
                f", frames={item.get('analysed_frames', 0)}, "
                f"mapped={item.get('mapped_identity_frames', 0)}, "
                f"ambiguous={item.get('ambiguous_identity_frames', 0)}"
                if item.get("status") == "completed" else ""
            )
        )
    print(f"\nOverall report: {overall_path}")
    print("Existing source data was not modified.")


if __name__ == "__main__":
    main()
