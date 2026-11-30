import cv2
import csv
import json
import logging
import math
import numpy as np
import mediapipe as mp

from pathlib import Path
from tqdm import tqdm

from config import (
    HAND_LANDMARKER_MODEL,
    LETTER_A_DYNAMIC_SELECTION_DIR,
    LETTER_A_LOG_DIR,
    LETTER_A_METADATA_DIR,
    LETTER_A_VIDEO_DIR,
    SELECTED_FRAMES_DIR,
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

# All project paths are maintained centrally in config.py.
VIDEO_DIR = LETTER_A_VIDEO_DIR
MODEL_PATH = HAND_LANDMARKER_MODEL
OUTPUT_DIR = LETTER_A_DYNAMIC_SELECTION_DIR
FRAME_DIR = SELECTED_FRAMES_DIR
METADATA_DIR = LETTER_A_METADATA_DIR
LOG_DIR = LETTER_A_LOG_DIR

for folder in (OUTPUT_DIR, FRAME_DIR, METADATA_DIR, LOG_DIR):
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. PROCESSING SETTINGS
# ============================================================

# Pilot setting: process only the first 10 videos.
# Set to None after validating the pilot.
MAX_VIDEOS = 10

FRAME_STEP = 2
RESIZE_WIDTH = 640

# Adaptive frame budget. The target is based on clip duration,
# rather than filling MAX_SELECTED_FRAMES for every video.
TARGET_SELECTED_FPS = 2.0
MIN_SELECTED_FRAMES = 5
MAX_SELECTED_FRAMES = 60

# Minimum time between selected frames.
MIN_FRAME_GAP_SECONDS = 0.20

# Reserve a small number of evenly distributed frames to ensure
# temporal coverage. The remaining budget is selected by motion score.
MIN_COVERAGE_ANCHORS = 5

# Score weights. When hand motion is unavailable for a sample,
# optical flow is used as the fallback score.
OPTICAL_FLOW_WEIGHT = 0.40
HAND_CHANGE_WEIGHT = 0.60

# MediaPipe confidence thresholds.
HAND_DETECTION_CONFIDENCE = 0.5
HAND_PRESENCE_CONFIDENCE = 0.5
HAND_TRACKING_CONFIDENCE = 0.5


# ============================================================
# 3. OUTPUT FILES
# ============================================================

ANALYSIS_CSV = METADATA_DIR / "dynamic_frame_analysis.csv"
SELECTION_CSV = METADATA_DIR / "dynamic_frame_selection.csv"
SUMMARY_JSON = METADATA_DIR / "dynamic_selection_summary.json"
ERROR_CSV = METADATA_DIR / "dynamic_selection_errors.csv"


# ============================================================
# 4. LOGGING
# ============================================================

logging.basicConfig(
    filename=LOG_DIR / "dynamic_frame_selection.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# ============================================================
# 5. MODEL VALIDATION
# ============================================================

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"MediaPipe model not found: {MODEL_PATH}")

print(f"MediaPipe model: {MODEL_PATH}")


# ============================================================
# 6. MEDIAPIPE CONFIGURATION
# ============================================================

mp_base = mp.tasks.BaseOptions
mp_vision = mp.tasks.vision


def create_hand_detector():
    """Create a fresh VIDEO-mode detector for one video."""
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_base(model_asset_path=str(MODEL_PATH)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=HAND_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=HAND_TRACKING_CONFIDENCE
    )
    return mp_vision.HandLandmarker.create_from_options(options)


# ============================================================
# 7. IMAGE PREPROCESSING
# ============================================================

def resize_frame(frame):
    height, width = frame.shape[:2]
    if width > RESIZE_WIDTH:
        new_height = int(height * RESIZE_WIDTH / width)
        frame = cv2.resize(
            frame,
            (RESIZE_WIDTH, new_height),
            interpolation=cv2.INTER_AREA
        )
    return frame


# ============================================================
# 8. MOTION FEATURES
# ============================================================

def calculate_optical_flow(previous_gray, current_gray):
    """Return mean Farneback flow magnitude for consecutive samples."""
    if previous_gray is None:
        return 0.0

    flow = cv2.calcOpticalFlowFarneback(
        previous_gray,
        current_gray,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0
    )
    magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return float(np.mean(magnitude))


def extract_hand_features(result):
    """
    Return hand features keyed by handedness.

    Keying by handedness avoids assuming that MediaPipe returns hands
    in the same left/right order in every frame.
    """
    features = {}

    landmarks_per_hand = result.hand_landmarks or []
    handedness_per_hand = result.handedness or []

    for hand_index, hand_landmarks in enumerate(landmarks_per_hand):
        label = f"hand_{hand_index}"

        if hand_index < len(handedness_per_hand):
            categories = handedness_per_hand[hand_index]
            if categories:
                label = categories[0].category_name.lower()

        coordinates = np.asarray(
            [[landmark.x, landmark.y, landmark.z]
             for landmark in hand_landmarks],
            dtype=np.float32
        )

        # If duplicate handedness labels occur, retain a unique key.
        unique_label = label
        suffix = 2
        while unique_label in features:
            unique_label = f"{label}_{suffix}"
            suffix += 1

        features[unique_label] = coordinates

    return features, len(features)


def calculate_hand_change(previous_features, current_features):
    """
    Compare only matching handedness labels.
    Return None when no corresponding hand is detected in both samples.
    """
    if not previous_features or not current_features:
        return None

    common_hands = set(previous_features).intersection(current_features)
    if not common_hands:
        return None

    differences = []
    for label in common_hands:
        previous = previous_features[label]
        current = current_features[label]

        if previous.shape == current.shape:
            differences.append(float(np.mean(np.abs(current - previous))))

    return float(np.mean(differences)) if differences else None


# ============================================================
# 9. ROBUST SCORE NORMALIZATION
# ============================================================

def normalize_scores(values):
    values = np.asarray(values, dtype=np.float32)
    valid = np.isfinite(values)
    normalized = np.zeros(len(values), dtype=np.float32)

    if not np.any(valid):
        return normalized

    low = float(np.percentile(values[valid], 10))
    high = float(np.percentile(values[valid], 90))

    if high > low:
        normalized[valid] = np.clip(
            (values[valid] - low) / (high - low),
            0.0,
            1.0
        )
    elif np.any(valid):
        # Equal-valued nonzero signals should not all be treated as
        # stronger than every other frame; leave them at neutral zero.
        normalized[valid] = 0.0

    return normalized


# ============================================================
# 10. ADAPTIVE FRAME SELECTION
# ============================================================

def calculate_target_count(records, fps):
    """
    Compute a duration-based budget. This produces a variable number
    of frames per clip instead of automatically selecting the maximum.
    """
    if len(records) <= MIN_SELECTED_FRAMES:
        return len(records)

    duration = records[-1]["timestamp_seconds"]
    # Include one sample interval in the duration estimate.
    sample_interval = FRAME_STEP / fps if fps > 0 else 0.0
    estimated_duration = max(duration + sample_interval, sample_interval)

    target = int(math.ceil(estimated_duration * TARGET_SELECTED_FPS))
    return min(
        len(records),
        MAX_SELECTED_FRAMES,
        max(MIN_SELECTED_FRAMES, target)
    )


def select_frames(records, fps):
    """
    Hybrid selection:
      1. Preserve first/last frames.
      2. Reserve a small temporal-coverage set.
      3. Rank remaining samples by combined motion score.
      4. Add high-score samples using temporal non-maximum suppression.
      5. If motion candidates cannot fill the budget, use the best
         remaining temporally separated candidates.

    Unlike the previous version, coverage anchors do not consume the
    entire target budget before score-based selection starts.
    """
    if not records:
        return []

    optical_scores = normalize_scores([
        record["optical_flow"] for record in records
    ])
    hand_scores = normalize_scores([
        record["hand_change"]
        if record["hand_change"] is not None else np.nan
        for record in records
    ])

    for index, record in enumerate(records):
        if record["hand_change"] is not None:
            score = (
                OPTICAL_FLOW_WEIGHT * float(optical_scores[index])
                + HAND_CHANGE_WEIGHT * float(hand_scores[index])
            )
        else:
            score = float(optical_scores[index])

        record["optical_flow_score"] = float(optical_scores[index])
        record["hand_change_score"] = (
            float(hand_scores[index])
            if record["hand_change"] is not None else None
        )
        record["combined_score"] = float(score)

    total_samples = len(records)
    target_count = calculate_target_count(records, fps)

    if target_count >= total_samples:
        return list(range(total_samples))

    selected = {0, total_samples - 1}

    # A few evenly spaced anchors preserve the overall temporal shape.
    anchor_count = min(
        max(2, MIN_COVERAGE_ANCHORS),
        target_count,
        total_samples
    )
    anchors = np.linspace(
        0, total_samples - 1, num=anchor_count, dtype=int
    )
    selected.update(int(index) for index in anchors)

    # Enforce time separation in sampled-record index units.
    min_gap = max(
        1,
        int(math.ceil(
            MIN_FRAME_GAP_SECONDS * fps / FRAME_STEP
        ))
    )

    ranked = sorted(
        range(total_samples),
        key=lambda index: records[index]["combined_score"],
        reverse=True
    )

    # First pass: motion peaks only. This is the genuinely adaptive part.
    for index in ranked:
        if len(selected) >= target_count:
            break

        if all(abs(index - chosen) >= min_gap for chosen in selected):
            selected.add(index)

    # Second pass: if the gap constraint prevented filling the budget,
    # relax it gradually without ever selecting duplicate indices.
    if len(selected) < target_count:
        for relaxed_gap in (max(1, min_gap // 2), 1):
            for index in ranked:
                if len(selected) >= target_count:
                    break
                if index not in selected and all(
                    abs(index - chosen) >= relaxed_gap for chosen in selected
                ):
                    selected.add(index)
            if len(selected) >= target_count:
                break

    return sorted(selected)


# ============================================================
# 11. PROCESS ONE VIDEO
# ============================================================

def process_video(video_path, detector):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    records = []
    previous_gray = None
    previous_hand_features = None
    frame_index = 0
    last_timestamp_ms = -1

    # PASS 1: Analyze every FRAME_STEP-th frame.
    while True:
        success, frame = cap.read()
        if not success:
            break

        if frame_index % FRAME_STEP == 0:
            resized = resize_frame(frame)
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

            optical_flow = calculate_optical_flow(previous_gray, gray)

            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp_ms = int(frame_index / fps * 1000)
            timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms

            result = detector.detect_for_video(mp_image, timestamp_ms)
            hand_features, hand_count = extract_hand_features(result)

            hand_change = calculate_hand_change(
                previous_hand_features,
                hand_features
            )

            records.append({
                "video": video_path.name,
                "frame_index": frame_index,
                "timestamp_seconds": round(frame_index / fps, 4),
                "optical_flow": optical_flow,
                "hand_change": hand_change,
                "hand_count": hand_count,
                "optical_flow_score": 0.0,
                "hand_change_score": None,
                "combined_score": 0.0
            })

            previous_gray = gray
            previous_hand_features = hand_features or None

        frame_index += 1

    cap.release()

    if not records:
        raise RuntimeError("No frames could be analyzed.")

    selected_indices = select_frames(records, fps)

    video_output_dir = FRAME_DIR / video_path.stem
    video_output_dir.mkdir(parents=True, exist_ok=True)

    selected_frame_map = {
        records[index]["frame_index"]: records[index]
        for index in selected_indices
    }

    selected_rows = []

    # PASS 2: Save the selected ORIGINAL-resolution frames.
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Unable to reopen video for frame saving.")

    current_index = 0
    while True:
        success, frame = cap.read()
        if not success:
            break

        if current_index in selected_frame_map:
            record = selected_frame_map[current_index]
            image_name = (
                f"frame_{current_index:06d}_"
                f"{record['timestamp_seconds']:.2f}s.jpg"
            )
            image_path = video_output_dir / image_name

            if not cv2.imwrite(str(image_path), frame):
                raise RuntimeError(f"Could not save frame: {image_path}")

            selected_rows.append({
                "video": video_path.name,
                "frame_index": current_index,
                "timestamp_seconds": record["timestamp_seconds"],
                "optical_flow": record["optical_flow"],
                "hand_change": record["hand_change"],
                "hand_count": record["hand_count"],
                "optical_flow_score": record["optical_flow_score"],
                "hand_change_score": record["hand_change_score"],
                "combined_score": record["combined_score"],
                "image_path": str(image_path)
            })

        current_index += 1

    cap.release()

    if len(selected_rows) != len(selected_indices):
        raise RuntimeError(
            "Some selected frames could not be recovered from the original video."
        )

    return records, selected_rows, total_frames, fps


# ============================================================
# 12. CSV OUTPUT
# ============================================================

def save_csv(file_path, rows, fields):
    with open(file_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 13. MAIN EXECUTION
# ============================================================

def main():
    video_files = sorted(
        list(VIDEO_DIR.rglob("*.mp4"))
        + list(VIDEO_DIR.rglob("*.MP4"))
    )

    if MAX_VIDEOS is not None:
        video_files = video_files[:MAX_VIDEOS]

    print("\nLETTER A - ADAPTIVE HYBRID FRAME SELECTION")
    print("=" * 65)
    print(f"Videos found for this run: {len(video_files)}")
    print(f"Input directory: {VIDEO_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Frame step: {FRAME_STEP}")
    print(f"Target selected frames per second: {TARGET_SELECTED_FPS}")
    print(f"Selected-frame range: {MIN_SELECTED_FRAMES}-{MAX_SELECTED_FRAMES}")
    print(f"Minimum frame gap: {MIN_FRAME_GAP_SECONDS}s")
    print("=" * 65)

    if not video_files:
        print("No MP4 videos found. Check VIDEO_DIR.")
        return

    all_analysis = []
    all_selected = []
    all_errors = []

    processed = 0
    failed = 0
    per_video_summary = []

    for video_path in tqdm(video_files, desc="Processing videos"):
        try:
            # A new detector per video resets VIDEO-mode timestamp state.
            with create_hand_detector() as detector:
                records, selected, total_frames, fps = process_video(
                    video_path, detector
                )

            all_analysis.extend(records)
            all_selected.extend(selected)
            processed += 1

            per_video_summary.append({
                "video": video_path.name,
                "fps": round(float(fps), 3),
                "total_video_frames": int(total_frames),
                "analyzed_frames": len(records),
                "selected_frames": len(selected),
                "selection_ratio": round(len(selected) / len(records), 4)
            })

            logging.info(
                "SUCCESS: %s | total_frames=%d | analyzed=%d | selected=%d | fps=%.3f",
                video_path.name, total_frames, len(records), len(selected), fps
            )

        except Exception as error:
            failed += 1
            logging.exception("FAILED: %s", video_path.name)
            all_errors.append({
                "video": video_path.name,
                "error": str(error)
            })

    analysis_fields = [
        "video", "frame_index", "timestamp_seconds",
        "optical_flow", "hand_change", "hand_count",
        "optical_flow_score", "hand_change_score", "combined_score"
    ]
    selection_fields = [
        "video", "frame_index", "timestamp_seconds",
        "optical_flow", "hand_change", "hand_count",
        "optical_flow_score", "hand_change_score",
        "combined_score", "image_path"
    ]

    save_csv(ANALYSIS_CSV, all_analysis, analysis_fields)
    save_csv(SELECTION_CSV, all_selected, selection_fields)
    save_csv(ERROR_CSV, all_errors, ["video", "error"])

    summary = {
        "total_videos_requested": len(video_files),
        "processed_videos": processed,
        "failed_videos": failed,
        "total_analyzed_frames": len(all_analysis),
        "total_selected_frames": len(all_selected),
        "average_selected_frames_per_video": (
            round(len(all_selected) / processed, 2) if processed else 0
        ),
        "frame_step": FRAME_STEP,
        "resize_width": RESIZE_WIDTH,
        "target_selected_fps": TARGET_SELECTED_FPS,
        "min_selected_frames": MIN_SELECTED_FRAMES,
        "max_selected_frames": MAX_SELECTED_FRAMES,
        "minimum_frame_gap_seconds": MIN_FRAME_GAP_SECONDS,
        "coverage_anchor_count": MIN_COVERAGE_ANCHORS,
        "score_weights": {
            "optical_flow": OPTICAL_FLOW_WEIGHT,
            "hand_change": HAND_CHANGE_WEIGHT
        },
        "model_path": str(MODEL_PATH),
        "detector_strategy": "New VIDEO-mode detector per video",
        "selection_strategy": "Duration-based budget + temporal anchors + motion-score ranking + temporal NMS",
        "per_video": per_video_summary
    }

    with open(SUMMARY_JSON, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nPROCESSING COMPLETED")
    print("=" * 65)
    for key, value in summary.items():
        if key != "per_video":
            print(f"{key}: {value}")

    print("\nOUTPUT FILES")
    print(f"Analysis CSV: {ANALYSIS_CSV}")
    print(f"Selection CSV: {SELECTION_CSV}")
    print(f"Summary JSON: {SUMMARY_JSON}")
    print(f"Error CSV: {ERROR_CSV}")
    print(f"Selected frames: {FRAME_DIR}")
    print("=" * 65)

    if failed == 0:
        print("All pilot videos processed successfully.")
    else:
        print(f"WARNING: {failed} video(s) failed. Inspect {ERROR_CSV}.")


if __name__ == "__main__":
    main()
