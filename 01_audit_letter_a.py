
"""
ISL AI SYSTEM
LETTER A - VIDEO DATASET AUDIT

Purpose:
1. Discover all MP4 videos recursively.
2. Extract video metadata.
3. Check video readability.
4. Identify corrupted or invalid files.
5. Calculate dataset statistics.
6. Generate CSV audit reports.
7. Decode every frame to detect decoding failures.

Original videos are never modified.
"""

import cv2
import pandas as pd
import logging

from pathlib import Path
from tqdm import tqdm
from datetime import datetime


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path("/home/administrator/ISL_AI_System")

# Updated dataset path
VIDEO_DIR = PROJECT_ROOT / "dataset/A"

OUTPUT_DIR = PROJECT_ROOT / "metadata/A"
LOG_DIR = PROJECT_ROOT / "logs/A"

AUDIT_FILE = OUTPUT_DIR / "video_audit.csv"
SUMMARY_FILE = OUTPUT_DIR / "audit_summary.csv"
ERROR_FILE = OUTPUT_DIR / "audit_errors.csv"

# Decode the complete video
FULL_VIDEO_CHECK = True


# =====================================================
# 2. CREATE OUTPUT DIRECTORIES
# =====================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 3. LOGGING CONFIGURATION
# =====================================================

logging.basicConfig(
    filename=str(LOG_DIR / "audit.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# =====================================================
# 4. DISCOVER VIDEO FILES
# =====================================================

def discover_videos():

    if not VIDEO_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {VIDEO_DIR}"
        )

    videos = sorted(
        path for path in VIDEO_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".mp4"
    )

    return videos


# =====================================================
# 5. VIDEO METADATA AND VALIDATION
# =====================================================

def inspect_video(video_path):

    file_size = video_path.stat().st_size

    metadata = {
        "video_id": video_path.stem,
        "filename": video_path.name,
        "path": str(video_path),
        "extension": video_path.suffix,
        "file_size_bytes": file_size,
        "file_size_mb": round(file_size / (1024 ** 2), 3),
        "fps": 0,
        "total_frames": 0,
        "decoded_frames": 0,
        "duration_seconds": 0,
        "width": 0,
        "height": 0,
        "resolution": "Unknown",
        "aspect_ratio": 0,
        "codec": "Unknown",
        "status": "UNKNOWN",
        "error_message": ""
    }

    cap = None

    try:

        if file_size == 0:
            metadata["status"] = "INVALID"
            metadata["error_message"] = "Empty video file"
            return metadata

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():

            metadata["status"] = "CORRUPTED"
            metadata["error_message"] = "Cannot open video"

            return metadata

        # Extract metadata

        fps = cap.get(cv2.CAP_PROP_FPS)

        frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        codec_value = int(
            cap.get(cv2.CAP_PROP_FOURCC)
        )

        codec = "".join(
            chr((codec_value >> (8 * i)) & 0xFF)
            for i in range(4)
        )

        duration = frames / fps if fps > 0 else 0

        aspect_ratio = (
            width / height if height > 0 else 0
        )

        metadata.update({
            "fps": round(fps, 3),
            "total_frames": frames,
            "duration_seconds": round(duration, 3),
            "width": width,
            "height": height,
            "resolution": f"{width}x{height}",
            "aspect_ratio": round(aspect_ratio, 3),
            "codec": codec
        })

        # Validate metadata

        if (
            fps <= 0
            or frames <= 0
            or width <= 0
            or height <= 0
        ):

            metadata["status"] = "INVALID"

            metadata["error_message"] = (
                "Invalid FPS, frame count or resolution"
            )

            return metadata

        # Decode video frames

        decoded_frames = 0
        decode_error = False

        while True:

            ret, frame = cap.read()

            if not ret:

                break

            if frame is None or frame.size == 0:

                decode_error = True
                break

            decoded_frames += 1

            # Optional early exit for basic checking
            if not FULL_VIDEO_CHECK:
                break

        metadata["decoded_frames"] = decoded_frames

        # Validate decoded frames

        if decoded_frames == 0:

            metadata["status"] = "DECODE_ERROR"

            metadata["error_message"] = (
                "Unable to decode video frames"
            )

        elif decode_error:

            metadata["status"] = "DECODE_ERROR"

            metadata["error_message"] = (
                "Invalid frame encountered during decoding"
            )

        elif FULL_VIDEO_CHECK and decoded_frames != frames:

            metadata["status"] = "DECODE_ERROR"

            metadata["error_message"] = (
                f"Expected {frames} frames but decoded "
                f"{decoded_frames}"
            )

        else:

            metadata["status"] = "OK"

    except Exception as error:

        metadata["status"] = "ERROR"
        metadata["error_message"] = str(error)

        logging.exception(
            f"Error processing {video_path}"
        )

    finally:

        if cap is not None:
            cap.release()

    return metadata


# =====================================================
# 6. RUN DATASET AUDIT
# =====================================================

def run_audit():

    print("\n" + "=" * 65)
    print("ISL AI SYSTEM - LETTER A VIDEO DATASET AUDIT")
    print("=" * 65)

    print("\nDataset directory:", VIDEO_DIR)

    videos = discover_videos()

    print("\nTotal MP4 videos found:", len(videos))

    if not videos:

        print("\nNo MP4 files found!")
        return

    records = []

    for video in tqdm(
        videos,
        desc="Auditing Letter A",
        unit="video"
    ):

        result = inspect_video(video)

        records.append(result)

        logging.info(
            f"{video.name} - {result['status']} - "
            f"{result['decoded_frames']}/{result['total_frames']} frames"
        )

    df = pd.DataFrame(records)

    # =================================================
    # 7. SAVE FULL AUDIT REPORT
    # =================================================

    df.to_csv(
        AUDIT_FILE,
        index=False
    )

    # =================================================
    # 8. DATASET STATISTICS
    # =================================================

    total_videos = len(df)

    status_counts = df["status"].value_counts()

    valid_videos = int(status_counts.get("OK", 0))

    corrupted_videos = int(
        status_counts.get("CORRUPTED", 0)
    )

    invalid_videos = int(
        status_counts.get("INVALID", 0)
    )

    decode_errors = int(
        status_counts.get("DECODE_ERROR", 0)
    )

    error_videos = int(
        status_counts.get("ERROR", 0)
    )

    total_size_gb = (
        df["file_size_bytes"].sum() / (1024 ** 3)
    )

    total_duration_hours = (
        df["duration_seconds"].sum() / 3600
    )

    avg_duration = df["duration_seconds"].mean()

    avg_fps = df["fps"].mean()

    total_frames = int(df["total_frames"].sum())

    total_decoded_frames = int(
        df["decoded_frames"].sum()
    )

    resolution_distribution = (
        df["resolution"].value_counts().to_dict()
    )

    # =================================================
    # 9. GENERATE SUMMARY REPORT
    # =================================================

    summary = pd.DataFrame([{

        "dataset": "A",

        "audit_date": datetime.now().isoformat(),

        "total_videos": total_videos,

        "valid_videos": valid_videos,

        "corrupted_videos": corrupted_videos,

        "invalid_videos": invalid_videos,

        "decode_errors": decode_errors,

        "other_errors": error_videos,

        "total_frames": total_frames,

        "total_decoded_frames": total_decoded_frames,

        "total_storage_gb": round(total_size_gb, 3),

        "total_duration_hours": round(
            total_duration_hours, 3
        ),

        "average_duration_seconds": round(
            avg_duration, 3
        ),

        "average_fps": round(avg_fps, 3),

        "resolution_distribution": str(
            resolution_distribution
        )

    }])

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    # =================================================
    # 10. GENERATE ERROR REPORT
    # =================================================

    error_df = df[
        df["status"] != "OK"
    ]

    error_df.to_csv(
        ERROR_FILE,
        index=False
    )

    # =================================================
    # 11. DISPLAY AUDIT RESULTS
    # =================================================

    print("\n" + "=" * 65)
    print("LETTER A AUDIT RESULTS")
    print("=" * 65)

    print(f"\nTotal videos          : {total_videos}")
    print(f"Valid videos          : {valid_videos}")
    print(f"Corrupted videos      : {corrupted_videos}")
    print(f"Invalid videos        : {invalid_videos}")
    print(f"Decode errors         : {decode_errors}")
    print(f"Other errors          : {error_videos}")

    print("-" * 65)

    print(f"Total storage         : {total_size_gb:.3f} GB")

    print(
        f"Total duration        : "
        f"{total_duration_hours:.3f} hours"
    )

    print(f"Total frames          : {total_frames}")

    print(
        f"Successfully decoded  : {total_decoded_frames}"
    )

    print(
        f"Average duration      : {avg_duration:.3f} seconds"
    )

    print(f"Average FPS            : {avg_fps:.3f}")

    print("-" * 65)

    print("\nResolution distribution:")

    for resolution, count in resolution_distribution.items():

        print(f"{resolution}: {count}")

    print("\nGenerated reports:")

    print("1.", AUDIT_FILE)
    print("2.", SUMMARY_FILE)
    print("3.", ERROR_FILE)

    print("\nAudit completed!")

    print("=" * 65)


# =====================================================
# 12. MAIN EXECUTION
# =====================================================

if __name__ == "__main__":

    try:

        run_audit()

    except Exception as error:

        logging.exception("Audit failed")

        print("\nAUDIT FAILED:", error)
