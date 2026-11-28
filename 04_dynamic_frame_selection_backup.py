
import cv2
import csv
import json
import logging
import numpy as np
import mediapipe as mp

from pathlib import Path
from tqdm import tqdm


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path("/home/administrator/ISL_AI_System")

VIDEO_DIR = PROJECT_ROOT / "dataset" / "A"

MODEL_PATH = (
    PROJECT_ROOT / "models" / "hand_landmarker.task"
).resolve()

OUTPUT_DIR = PROJECT_ROOT / "dynamic_selection" / "A"
FRAME_DIR = OUTPUT_DIR / "selected_frames"

METADATA_DIR = PROJECT_ROOT / "metadata" / "A"
LOG_DIR = PROJECT_ROOT / "logs" / "A"

for folder in [
    OUTPUT_DIR,
    FRAME_DIR,
    METADATA_DIR,
    LOG_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. PROCESSING SETTINGS
# ============================================================

# Initial pilot: process only 10 videos.
# After successful validation, change to None.
MAX_VIDEOS = 10

# Analyze every second frame.
FRAME_STEP = 2

# Resize frames for CPU processing.
RESIZE_WIDTH = 640

# Frame selection limits.
MIN_SELECTED_FRAMES = 5
MAX_SELECTED_FRAMES = 30

# Minimum separation between selected frames.
MIN_FRAME_GAP_SECONDS = 0.35


# ============================================================
# 3. OUTPUT FILES
# ============================================================

ANALYSIS_CSV = (
    METADATA_DIR / "dynamic_frame_analysis.csv"
)

SELECTION_CSV = (
    METADATA_DIR / "dynamic_frame_selection.csv"
)

SUMMARY_JSON = (
    METADATA_DIR / "dynamic_selection_summary.json"
)

ERROR_CSV = (
    METADATA_DIR / "dynamic_selection_errors.csv"
)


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
    raise FileNotFoundError(
        f"MediaPipe model not found: {MODEL_PATH}"
    )

print(f"MediaPipe model: {MODEL_PATH}")


# ============================================================
# 6. MEDIAPIPE CONFIGURATION
# ============================================================

mp_base = mp.tasks.BaseOptions
mp_vision = mp.tasks.vision


def create_hand_detector():
    """
    Create a fresh MediaPipe detector.

    IMPORTANT:
    A new detector is created for every video.
    This prevents timestamp-state conflicts between videos.
    """

    hand_options = mp_vision.HandLandmarkerOptions(
        base_options=mp_base(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    return mp_vision.HandLandmarker.create_from_options(
        hand_options
    )


# ============================================================
# 7. IMAGE RESIZING
# ============================================================

def resize_frame(frame):

    height, width = frame.shape[:2]

    if width > RESIZE_WIDTH:

        new_height = int(
            height * RESIZE_WIDTH / width
        )

        frame = cv2.resize(
            frame,
            (RESIZE_WIDTH, new_height),
            interpolation=cv2.INTER_AREA
        )

    return frame


# ============================================================
# 8. OPTICAL FLOW
# ============================================================

def calculate_optical_flow(
    previous_gray,
    current_gray
):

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

    magnitude, _ = cv2.cartToPolar(
        flow[..., 0],
        flow[..., 1]
    )

    return float(np.mean(magnitude))


# ============================================================
# 9. HAND LANDMARK FEATURE EXTRACTION
# ============================================================

def extract_hand_features(result):

    features = []

    if result.hand_landmarks:

        for hand in result.hand_landmarks:

            coordinates = []

            for landmark in hand:

                coordinates.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])

            features.append(coordinates)

    return features, len(features)


# ============================================================
# 10. HAND LANDMARK CHANGE
# ============================================================

def calculate_hand_change(
    previous_features,
    current_features
):

    if not previous_features or not current_features:
        return None

    differences = []

    for previous_hand, current_hand in zip(
        previous_features,
        current_features
    ):

        if len(previous_hand) == len(current_hand):

            difference = np.mean(
                np.abs(
                    np.array(previous_hand)
                    - np.array(current_hand)
                )
            )

            differences.append(float(difference))

    if not differences:
        return None

    return float(np.mean(differences))


# ============================================================
# 11. SCORE NORMALIZATION
# ============================================================

def normalize_scores(values):

    values = np.asarray(
        values,
        dtype=np.float32
    )

    valid = np.isfinite(values)

    normalized = np.zeros(
        len(values),
        dtype=np.float32
    )

    if not np.any(valid):
        return normalized

    low = np.percentile(values[valid], 10)
    high = np.percentile(values[valid], 90)

    if high > low:

        normalized[valid] = np.clip(
            (values[valid] - low) / (high - low),
            0,
            1
        )

    return normalized


# ============================================================
# 12. ADAPTIVE FRAME SELECTION
# ============================================================

def select_frames(records, fps):

    if not records:
        return []

    optical_scores = normalize_scores([
        record["optical_flow"]
        for record in records
    ])

    hand_scores = normalize_scores([
        record["hand_change"]
        if record["hand_change"] is not None
        else np.nan
        for record in records
    ])

    # Combine optical flow and hand landmark changes.
    for i, record in enumerate(records):

        if record["hand_change"] is not None:

            combined_score = (
                0.40 * optical_scores[i]
                + 0.60 * hand_scores[i]
            )

        else:

            combined_score = optical_scores[i]

        record["combined_score"] = float(
            combined_score
        )

    total_samples = len(records)

    target_count = min(
        MAX_SELECTED_FRAMES,
        max(
            MIN_SELECTED_FRAMES,
            total_samples
        )
    )

    selected_indices = set()

    # Always preserve first and last samples.
    selected_indices.add(0)
    selected_indices.add(total_samples - 1)

    # Preserve temporal coverage.
    anchors = np.linspace(
        0,
        total_samples - 1,
        num=target_count,
        dtype=int
    )

    selected_indices.update(
        anchors.tolist()
    )

    # Rank frames by combined score.
    ranked_indices = sorted(
        range(total_samples),
        key=lambda i: records[i]["combined_score"],
        reverse=True
    )

    min_gap = max(
        1,
        int(
            MIN_FRAME_GAP_SECONDS
            * fps
            / FRAME_STEP
        )
    )

    # Add high-scoring frames.
    for index in ranked_indices:

        if len(selected_indices) >= MAX_SELECTED_FRAMES:
            break

        sufficiently_separated = all(
            abs(index - existing) >= min_gap
            for existing in selected_indices
        )

        if sufficiently_separated:
            selected_indices.add(index)

    return sorted(selected_indices)


# ============================================================
# 13. PROCESS ONE VIDEO
# ============================================================

def process_video(video_path, detector):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open video: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    records = []

    previous_gray = None
    previous_hand_features = None

    frame_index = 0
    last_timestamp_ms = -1

    # --------------------------------------------------------
    # PASS 1: Analyze video frames
    # --------------------------------------------------------

    while True:

        success, frame = cap.read()

        if not success:
            break

        if frame_index % FRAME_STEP == 0:

            frame = resize_frame(frame)

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            # Optical flow.
            optical_flow = calculate_optical_flow(
                previous_gray,
                gray
            )

            # Prepare MediaPipe image.
            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            # Generate strictly increasing timestamps
            # within this video.
            timestamp_ms = int(
                frame_index / fps * 1000
            )

            timestamp_ms = max(
                timestamp_ms,
                last_timestamp_ms + 1
            )

            last_timestamp_ms = timestamp_ms

            # MediaPipe inference.
            result = detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

            hand_features, hand_count = (
                extract_hand_features(result)
            )

            hand_change = calculate_hand_change(
                previous_hand_features,
                hand_features
            )

            records.append({

                "video": video_path.name,

                "frame_index": frame_index,

                "timestamp_seconds": round(
                    frame_index / fps,
                    4
                ),

                "optical_flow": optical_flow,

                "hand_change": hand_change,

                "hand_count": hand_count,

                "combined_score": 0.0

            })

            previous_gray = gray

            previous_hand_features = (
                hand_features
                if hand_features
                else None
            )

        frame_index += 1

    cap.release()

    if not records:
        raise RuntimeError(
            "No frames could be analyzed."
        )

    # --------------------------------------------------------
    # PASS 2: Select important frames
    # --------------------------------------------------------

    selected_indices = select_frames(
        records,
        fps
    )

    video_output_dir = (
        FRAME_DIR / video_path.stem
    )

    video_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    selected_frame_map = {
        records[i]["frame_index"]: records[i]
        for i in selected_indices
    }

    selected_rows = []

    # --------------------------------------------------------
    # PASS 3: Save selected original frames
    # --------------------------------------------------------

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            "Unable to reopen video for frame saving."
        )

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

            image_path = (
                video_output_dir / image_name
            )

            saved = cv2.imwrite(
                str(image_path),
                frame
            )

            if not saved:
                raise RuntimeError(
                    f"Could not save frame: {image_path}"
                )

            selected_rows.append({

                "video": video_path.name,

                "frame_index": current_index,

                "timestamp_seconds": (
                    record["timestamp_seconds"]
                ),

                "optical_flow": (
                    record["optical_flow"]
                ),

                "hand_change": (
                    record["hand_change"]
                ),

                "hand_count": (
                    record["hand_count"]
                ),

                "combined_score": (
                    record["combined_score"]
                ),

                "image_path": str(image_path)

            })

        current_index += 1

    cap.release()

    if len(selected_rows) != len(selected_indices):
        raise RuntimeError(
            "Some selected frames could not be recovered "
            "from the original video."
        )

    return (
        records,
        selected_rows,
        total_frames,
        fps
    )


# ============================================================
# 14. SAVE CSV FILES
# ============================================================

def save_csv(file_path, rows, fields):

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 15. MAIN EXECUTION
# ============================================================

def main():

    video_files = sorted(
        list(VIDEO_DIR.rglob("*.mp4"))
        + list(VIDEO_DIR.rglob("*.MP4"))
    )

    if MAX_VIDEOS is not None:
        video_files = video_files[:MAX_VIDEOS]

    print("\nLETTER A - HYBRID DYNAMIC FRAME SELECTION")
    print("=" * 60)

    print(f"Videos found: {len(video_files)}")
    print(f"Input directory: {VIDEO_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Model path: {MODEL_PATH}")
    print(f"Frame step: {FRAME_STEP}")
    print(f"Maximum selected frames: {MAX_SELECTED_FRAMES}")

    print("=" * 60)

    if not video_files:

        print("No MP4 videos found. Check VIDEO_DIR.")
        return

    all_analysis = []
    all_selected = []
    all_errors = []

    processed = 0
    failed = 0

    print("\nStarting video processing...")

    # --------------------------------------------------------
    # IMPORTANT FIX:
    # Create a NEW MediaPipe detector for EACH video.
    # This resets the VIDEO-mode timestamp state.
    # --------------------------------------------------------

    for video_path in tqdm(
        video_files,
        desc="Processing videos"
    ):

        try:

            with create_hand_detector() as detector:

                records, selected, total_frames, fps = (
                    process_video(
                        video_path,
                        detector
                    )
                )

            all_analysis.extend(records)
            all_selected.extend(selected)

            processed += 1

            logging.info(
                "SUCCESS: %s | total_frames=%d | "
                "analyzed=%d | selected=%d | fps=%.3f",
                video_path.name,
                total_frames,
                len(records),
                len(selected),
                fps
            )

        except Exception as error:

            failed += 1

            error_message = str(error)

            logging.exception(
                "FAILED: %s",
                video_path.name
            )

            all_errors.append({

                "video": video_path.name,

                "error": error_message

            })

    # ========================================================
    # 16. SAVE FRAME-LEVEL ANALYSIS
    # ========================================================

    analysis_fields = [
        "video",
        "frame_index",
        "timestamp_seconds",
        "optical_flow",
        "hand_change",
        "hand_count",
        "combined_score"
    ]

    save_csv(
        ANALYSIS_CSV,
        all_analysis,
        analysis_fields
    )

    # ========================================================
    # 17. SAVE SELECTED FRAME REPORT
    # ========================================================

    selection_fields = [
        "video",
        "frame_index",
        "timestamp_seconds",
        "optical_flow",
        "hand_change",
        "hand_count",
        "combined_score",
        "image_path"
    ]

    save_csv(
        SELECTION_CSV,
        all_selected,
        selection_fields
    )

    # ========================================================
    # 18. SAVE ERROR REPORT
    # ========================================================

    save_csv(
        ERROR_CSV,
        all_errors,
        ["video", "error"]
    )

    # ========================================================
    # 19. GENERATE SUMMARY
    # ========================================================

    summary = {

        "total_videos_requested": len(video_files),

        "processed_videos": processed,

        "failed_videos": failed,

        "total_analyzed_frames": len(all_analysis),

        "total_selected_frames": len(all_selected),

        "average_selected_frames_per_video": (
            round(
                len(all_selected) / processed,
                2
            )
            if processed > 0
            else 0
        ),

        "frame_step": FRAME_STEP,

        "resize_width": RESIZE_WIDTH,

        "min_selected_frames": MIN_SELECTED_FRAMES,

        "max_selected_frames": MAX_SELECTED_FRAMES,

        "model_path": str(MODEL_PATH),

        "detector_strategy": "New detector per video"

    }

    with open(
        SUMMARY_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # ========================================================
    # 20. FINAL REPORT
    # ========================================================

    print("\nPROCESSING COMPLETED")
    print("=" * 60)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nOUTPUT FILES")

    print(f"Analysis: {ANALYSIS_CSV}")
    print(f"Selection: {SELECTION_CSV}")
    print(f"Summary: {SUMMARY_JSON}")
    print(f"Errors: {ERROR_CSV}")
    print(f"Selected frames: {FRAME_DIR}")

    print("=" * 60)

    if failed == 0:
        print("All pilot videos processed successfully.")
    else:
        print(
            f"WARNING: {failed} videos failed. "
            "Inspect the error CSV."
        )


# ============================================================
# 21. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
