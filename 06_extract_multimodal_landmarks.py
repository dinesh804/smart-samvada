#!/usr/bin/env python3
"""
06_extract_multimodal_landmarks.py

Extract MediaPipe Tasks landmarks from the adaptively selected ISL frames.

Expected model files:
  models/hand_landmarker.task
  models/face_landmarker.task
  models/pose_landmarker_lite.task

Run from the project root after activating isl_env:
  python 06_extract_multimodal_landmarks.py

This script processes selected JPEGs in IMAGE mode. That avoids VIDEO-mode
timestamp monotonicity requirements because every image is an independent
inference. Original video timestamps and frame indices are read from the
selected-frame filenames.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path("/home/administrator/ISL_AI_System")

INPUT_DIR = PROJECT_ROOT / "dynamic_selection" / "A" / "selected_frames"
MODEL_DIR = PROJECT_ROOT / "models"

HAND_MODEL = MODEL_DIR / "hand_landmarker.task"
FACE_MODEL = MODEL_DIR / "face_landmarker.task"
POSE_MODEL = MODEL_DIR / "pose_landmarker_lite.task"

OUTPUT_DIR = PROJECT_ROOT / "landmark_data" / "A"
LOG_DIR = PROJECT_ROOT / "logs" / "A"

# Pilot only. Set to None after validating the pilot.
MAX_VIDEOS = 10

# Face model can return 478 landmarks; pose model returns 33.
# Save normalized image coordinates and visibility/presence where provided.
NUM_HANDS = 2

# Set True to save optional annotated preview JPEGs.
SAVE_PREVIEW_IMAGES = False
PREVIEW_DIR = OUTPUT_DIR / "preview"

# MediaPipe confidence thresholds.
HAND_CONFIDENCE = 0.5
FACE_CONFIDENCE = 0.5
POSE_CONFIDENCE = 0.5

for directory in (OUTPUT_DIR, LOG_DIR):
    directory.mkdir(parents=True, exist_ok=True)
if SAVE_PREVIEW_IMAGES:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=LOG_DIR / "multimodal_landmark_extraction.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

mp_tasks = mp.tasks
mp_vision = mp_tasks.vision


# ============================================================
# HELPERS
# ============================================================

FILENAME_PATTERN = re.compile(
    r"^frame_(?P<frame>\d+)_(?P<timestamp>\d+(?:\.\d+)?)s$"
)


def parse_frame_metadata(image_path: Path) -> tuple[int, float]:
    match = FILENAME_PATTERN.match(image_path.stem)
    if not match:
        raise ValueError(
            f"Filename does not match expected frame format: {image_path.name}"
        )
    return int(match.group("frame")), float(match.group("timestamp"))


def check_models() -> None:
    missing = [
        path for path in (HAND_MODEL, FACE_MODEL, POSE_MODEL)
        if not path.is_file()
    ]
    if missing:
        message = (
            "Missing MediaPipe model file(s):\n"
            + "\n".join(f"  - {path}" for path in missing)
            + "\n\nPlace the three .task files in the models directory. "
              "The hand model already used by the frame selector can be reused."
        )
        raise FileNotFoundError(message)


def make_options(model_path: Path, confidence: float, kind: str):
    common = dict(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
    )

    if kind == "hand":
        return mp_vision.HandLandmarkerOptions(
            **common,
            num_hands=NUM_HANDS,
            min_hand_detection_confidence=confidence,
            min_hand_presence_confidence=confidence,
            min_tracking_confidence=confidence,
        )
    if kind == "face":
        return mp_vision.FaceLandmarkerOptions(
            **common,
            num_faces=1,
            min_face_detection_confidence=confidence,
            min_face_presence_confidence=confidence,
            min_tracking_confidence=confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
    if kind == "pose":
        return mp_vision.PoseLandmarkerOptions(
            **common,
            num_poses=1,
            min_pose_detection_confidence=confidence,
            min_pose_presence_confidence=confidence,
            min_tracking_confidence=confidence,
            output_segmentation_masks=False,
        )
    raise ValueError(f"Unknown task kind: {kind}")


def landmarks_to_array(landmarks: Any, include_visibility: bool = False):
    """Convert MediaPipe landmark objects to float32 arrays."""
    if not landmarks:
        return np.empty((0, 5 if include_visibility else 3), dtype=np.float32)

    rows = []
    for lm in landmarks:
        row = [float(lm.x), float(lm.y), float(lm.z)]
        if include_visibility:
            visibility = getattr(lm, "visibility", None)
            presence = getattr(lm, "presence", None)
            row.extend([
                float(visibility) if visibility is not None else np.nan,
                float(presence) if presence is not None else np.nan,
            ])
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)


def extract_hand_result(result):
    hands = np.full((2, 21, 3), np.nan, dtype=np.float32)
    handedness = ["none", "none"]
    hand_scores = np.full(2, np.nan, dtype=np.float32)

    for idx, hand_landmarks in enumerate(result.hand_landmarks or []):
        if idx >= 2:
            break
        hands[idx] = landmarks_to_array(hand_landmarks)

        categories = (
            result.handedness[idx]
            if result.handedness and idx < len(result.handedness)
            else []
        )
        if categories:
            handedness[idx] = categories[0].category_name
            hand_scores[idx] = float(categories[0].score)

    return hands, handedness, hand_scores


def extract_face_result(result):
    if result.face_landmarks:
        face = landmarks_to_array(result.face_landmarks[0])
    else:
        face = np.empty((0, 3), dtype=np.float32)

    blendshape_names = []
    blendshape_scores = []
    if result.face_blendshapes:
        for category in result.face_blendshapes[0]:
            blendshape_names.append(category.category_name)
            blendshape_scores.append(float(category.score))

    if result.facial_transformation_matrixes:
        transform = np.asarray(
            result.facial_transformation_matrixes[0], dtype=np.float32
        )
    else:
        transform = np.empty((0, 0), dtype=np.float32)

    return (
        face,
        blendshape_names,
        np.asarray(blendshape_scores, dtype=np.float32),
        transform,
    )


def extract_pose_result(result):
    if result.pose_landmarks:
        pose = landmarks_to_array(
            result.pose_landmarks[0], include_visibility=True
        )
    else:
        pose = np.empty((0, 5), dtype=np.float32)

    if result.pose_world_landmarks:
        pose_world = landmarks_to_array(
            result.pose_world_landmarks[0], include_visibility=True
        )
    else:
        pose_world = np.empty((0, 5), dtype=np.float32)

    return pose, pose_world


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ============================================================
# PROCESSING
# ============================================================

def process_video_folder(
    video_dir: Path,
    hand_detector,
    face_detector,
    pose_detector,
):
    image_paths = sorted(video_dir.glob("*.jpg"))
    if not image_paths:
        return None

    n = len(image_paths)
    hand_array = np.full((n, 2, 21, 3), np.nan, dtype=np.float32)
    face_array = np.full((n, 478, 3), np.nan, dtype=np.float32)
    pose_array = np.full((n, 33, 5), np.nan, dtype=np.float32)
    pose_world_array = np.full((n, 33, 5), np.nan, dtype=np.float32)
    hand_scores = np.full((n, 2), np.nan, dtype=np.float32)
    face_blendshape_array = np.full((n, 52), np.nan, dtype=np.float32)
    face_transform_array = np.full((n, 4, 4), np.nan, dtype=np.float32)

    frame_indices = np.zeros(n, dtype=np.int64)
    timestamps = np.zeros(n, dtype=np.float32)
    widths = np.zeros(n, dtype=np.int32)
    heights = np.zeros(n, dtype=np.int32)
    hand_labels = []
    blendshape_names_reference = None
    rows = []
    errors = []
    detected_hands = 0
    detected_faces = 0
    detected_poses = 0

    for i, image_path in enumerate(tqdm(
        image_paths, desc=f"Landmarks: {video_dir.name}", leave=False
    )):
        try:
            frame_index, timestamp = parse_frame_metadata(image_path)
            image_bgr = cv2.imread(str(image_path))
            if image_bgr is None:
                raise RuntimeError("OpenCV could not read image")

            height, width = image_bgr.shape[:2]
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=image_rgb,
            )

            hand_result = hand_detector.detect(mp_image)
            face_result = face_detector.detect(mp_image)
            pose_result = pose_detector.detect(mp_image)

            hands, labels, scores = extract_hand_result(hand_result)
            face, bs_names, bs_scores, face_transform = extract_face_result(face_result)
            pose, pose_world = extract_pose_result(pose_result)

            hand_array[i] = hands
            hand_scores[i] = scores
            if face.shape == (478, 3):
                face_array[i] = face
            if pose.shape == (33, 5):
                pose_array[i] = pose
            if pose_world.shape == (33, 5):
                pose_world_array[i] = pose_world
            if bs_scores.shape == (52,):
                face_blendshape_array[i] = bs_scores
            if face_transform.shape == (4, 4):
                face_transform_array[i] = face_transform

            frame_indices[i] = frame_index
            timestamps[i] = timestamp
            widths[i] = width
            heights[i] = height
            hand_labels.append(labels)

            hand_count = int(np.sum(np.isfinite(hands[:, 0, 0])))
            has_face = bool(face.size)
            has_pose = bool(pose.size)

            detected_hands += hand_count
            detected_faces += int(has_face)
            detected_poses += int(has_pose)

            if blendshape_names_reference is None and bs_names:
                blendshape_names_reference = bs_names

            rows.append({
                "video": video_dir.name + ".mp4",
                "image": image_path.name,
                "frame_index": frame_index,
                "timestamp_seconds": timestamp,
                "width": width,
                "height": height,
                "hand_count": hand_count,
                "left_or_first_hand_label": labels[0],
                "right_or_second_hand_label": labels[1],
                "face_detected": int(has_face),
                "pose_detected": int(has_pose),
                "error": "",
            })

        except Exception as exc:
            errors.append({
                "image": image_path.name,
                "error": str(exc),
            })
            logging.exception("Frame failed: %s", image_path)
            hand_labels.append(["none", "none"])
            rows.append({
                "video": video_dir.name + ".mp4",
                "image": image_path.name,
                "frame_index": -1,
                "timestamp_seconds": np.nan,
                "width": 0,
                "height": 0,
                "hand_count": 0,
                "left_or_first_hand_label": "none",
                "right_or_second_hand_label": "none",
                "face_detected": 0,
                "pose_detected": 0,
                "error": str(exc),
            })

    video_output = OUTPUT_DIR / video_dir.name
    video_output.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        video_output / "landmarks.npz",
        frame_indices=frame_indices,
        timestamps_seconds=timestamps,
        image_widths=widths,
        image_heights=heights,
        hand_landmarks=hand_array,
        hand_handedness=np.asarray(hand_labels, dtype="U24"),
        hand_category_scores=hand_scores,
        face_landmarks=face_array,
        face_blendshape_scores=face_blendshape_array,
        face_blendshape_names=np.asarray(
            blendshape_names_reference or [], dtype="U64"
        ),
        face_transformation_matrices=face_transform_array,
        pose_landmarks=pose_array,
        pose_world_landmarks=pose_world_array,
    )

    metadata_fields = [
        "video", "image", "frame_index", "timestamp_seconds",
        "width", "height", "hand_count",
        "left_or_first_hand_label", "right_or_second_hand_label",
        "face_detected", "pose_detected", "error",
    ]
    with open(
        video_output / "frame_metadata.csv",
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=metadata_fields)
        writer.writeheader()
        writer.writerows(rows)

    with open(
        video_output / "errors.csv",
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=["image", "error"])
        writer.writeheader()
        writer.writerows(errors)

    summary = {
        "video": video_dir.name + ".mp4",
        "selected_images": n,
        "failed_images": len(errors),
        "frames_with_hands": sum(r["hand_count"] > 0 for r in rows),
        "frames_with_face": sum(r["face_detected"] == 1 for r in rows),
        "frames_with_pose": sum(r["pose_detected"] == 1 for r in rows),
        "hand_detections_total": detected_hands,
        "face_landmark_count": 478,
        "pose_landmark_count": 33,
        "output_npz": str(video_output / "landmarks.npz"),
    }
    save_json(video_output / "summary.json", summary)
    return summary


def main():
    print("=" * 68)
    print("SMART SAMVADA - MULTIMODAL LANDMARK EXTRACTION")
    print("=" * 68)
    print("MediaPipe version:", mp.__version__)
    print("Input:", INPUT_DIR)
    print("Output:", OUTPUT_DIR)

    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"Selected-frame directory not found: {INPUT_DIR}")

    check_models()

    video_dirs = sorted(path for path in INPUT_DIR.iterdir() if path.is_dir())
    if MAX_VIDEOS is not None:
        video_dirs = video_dirs[:MAX_VIDEOS]
    if not video_dirs:
        raise RuntimeError("No per-video selected-frame folders found.")

    all_summaries = []
    start = time.time()

    hand_options = make_options(HAND_MODEL, HAND_CONFIDENCE, "hand")
    face_options = make_options(FACE_MODEL, FACE_CONFIDENCE, "face")
    pose_options = make_options(POSE_MODEL, POSE_CONFIDENCE, "pose")

    with (
        mp_vision.HandLandmarker.create_from_options(hand_options) as hand_detector,
        mp_vision.FaceLandmarker.create_from_options(face_options) as face_detector,
        mp_vision.PoseLandmarker.create_from_options(pose_options) as pose_detector,
    ):
        for video_dir in video_dirs:
            try:
                summary = process_video_folder(
                    video_dir, hand_detector, face_detector, pose_detector
                )
                if summary:
                    all_summaries.append(summary)
                    print(
                        f"{video_dir.name}: {summary['selected_images']} frames, "
                        f"{summary['failed_images']} errors"
                    )
            except Exception as exc:
                logging.exception("Video folder failed: %s", video_dir)
                all_summaries.append({
                    "video": video_dir.name,
                    "video_error": str(exc),
                })
                print(f"ERROR: {video_dir.name}: {exc}")

    total_images = sum(s.get("selected_images", 0) for s in all_summaries)
    total_errors = sum(s.get("failed_images", 0) for s in all_summaries)
    elapsed = time.time() - start

    overall = {
        "mediapipe_version": mp.__version__,
        "videos_requested": len(video_dirs),
        "videos_with_results": sum("selected_images" in s for s in all_summaries),
        "total_selected_images": total_images,
        "total_failed_images": total_errors,
        "elapsed_seconds": round(elapsed, 2),
        "device": "CPU (MediaPipe Tasks default)",
        "models": {
            "hand": str(HAND_MODEL),
            "face": str(FACE_MODEL),
            "pose": str(POSE_MODEL),
        },
        "per_video": all_summaries,
    }
    save_json(OUTPUT_DIR / "extraction_summary.json", overall)

    print("\nEXTRACTION SUMMARY")
    print(json.dumps(overall, indent=2))
    print("\nOutputs:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
