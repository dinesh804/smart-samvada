
"""
ISL AI SYSTEM
STAGE 2 - LETTER A VISUAL QUALITY ASSESSMENT

Purpose:
1. Discover all MP4 videos.
2. Sample frames from each video.
3. Calculate brightness.
4. Calculate contrast.
5. Calculate blur using Laplacian variance.
6. Estimate overexposure and underexposure.
7. Calculate frame-to-frame visual variation.
8. Identify potential quality issues.
9. Generate CSV reports.

Original videos are never modified.

IMPORTANT:
These metrics are screening indicators, not proof of
sign-language correctness or hand visibility.
"""

import cv2
import numpy as np
import pandas as pd
import logging

from pathlib import Path
from tqdm import tqdm
from datetime import datetime


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path("/home/administrator/ISL_AI_System")

VIDEO_DIR = PROJECT_ROOT / "dataset/A"

OUTPUT_DIR = PROJECT_ROOT / "metadata/A"

LOG_DIR = PROJECT_ROOT / "logs/A"

QUALITY_FILE = OUTPUT_DIR / "visual_quality_report.csv"

SUMMARY_FILE = OUTPUT_DIR / "visual_quality_summary.csv"

ISSUES_FILE = OUTPUT_DIR / "visual_quality_issues.csv"


# =====================================================
# 2. QUALITY ASSESSMENT SETTINGS
# =====================================================

# Number of frames sampled from each video.
SAMPLE_COUNT = 10

# Blur threshold based on Laplacian variance.
BLUR_THRESHOLD = 50.0

# Brightness thresholds: grayscale intensity, 0-255.
DARK_THRESHOLD = 50.0
BRIGHT_THRESHOLD = 205.0

# Contrast threshold: grayscale standard deviation.
LOW_CONTRAST_THRESHOLD = 25.0

# Percentage of pixels considered under/overexposed.
EXPOSURE_PIXEL_THRESHOLD = 10.0

# Resize frames for faster metric calculation.
ANALYSIS_WIDTH = 640


# =====================================================
# 3. CREATE DIRECTORIES
# =====================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 4. LOGGING CONFIGURATION
# =====================================================

logging.basicConfig(
    filename=str(LOG_DIR / "visual_quality.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# =====================================================
# 5. DISCOVER VIDEOS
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
# 6. FRAME QUALITY METRICS
# =====================================================

def calculate_frame_metrics(frame):

    # Convert to grayscale
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # -----------------------------
    # Brightness
    # -----------------------------

    brightness = float(
        np.mean(gray)
    )

    # -----------------------------
    # Contrast
    # -----------------------------

    contrast = float(
        np.std(gray)
    )

    # -----------------------------
    # Blur detection
    # -----------------------------

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    blur_score = float(
        laplacian.var()
    )

    # -----------------------------
    # Underexposed pixels
    # -----------------------------

    dark_pixels = np.mean(
        gray < 30
    ) * 100

    # -----------------------------
    # Overexposed pixels
    # -----------------------------

    bright_pixels = np.mean(
        gray > 225
    ) * 100

    # -----------------------------
    # Color information
    # -----------------------------

    mean_blue = float(
        np.mean(frame[:, :, 0])
    )

    mean_green = float(
        np.mean(frame[:, :, 1])
    )

    mean_red = float(
        np.mean(frame[:, :, 2])
    )

    return {

        "brightness": brightness,

        "contrast": contrast,

        "blur_score": blur_score,

        "dark_pixel_percentage": dark_pixels,

        "bright_pixel_percentage": bright_pixels,

        "mean_blue": mean_blue,

        "mean_green": mean_green,

        "mean_red": mean_red

    }


# =====================================================
# 7. SAMPLE VIDEO FRAMES
# =====================================================

def get_sample_positions(total_frames):

    if total_frames <= 0:
        return []

    if total_frames == 1:
        return [0]

    positions = np.linspace(
        0,
        total_frames - 1,
        min(SAMPLE_COUNT, total_frames),
        dtype=int
    )

    return sorted(set(positions.tolist()))


# =====================================================
# 8. VIDEO QUALITY ASSESSMENT
# =====================================================

def assess_video(video_path):

    metadata = {

        "video_id": video_path.stem,

        "filename": video_path.name,

        "path": str(video_path),

        "status": "UNKNOWN",

        "total_frames": 0,

        "sampled_frames": 0,

        "width": 0,

        "height": 0,

        "resolution": "Unknown",

        "fps": 0,

        "duration_seconds": 0,

        "average_brightness": 0,

        "average_contrast": 0,

        "average_blur_score": 0,

        "average_dark_pixel_percentage": 0,

        "average_bright_pixel_percentage": 0,

        "mean_blue": 0,

        "mean_green": 0,

        "mean_red": 0,

        "brightness_std": 0,

        "contrast_std": 0,

        "blur_std": 0,

        "frame_variation": 0,

        "blur_frames": 0,

        "dark_frames": 0,

        "bright_frames": 0,

        "low_contrast_frames": 0,

        "quality_flags": "",

        "error_message": ""

    }

    cap = None

    try:

        cap = cv2.VideoCapture(
            str(video_path)
        )

        if not cap.isOpened():

            metadata["status"] = "OPEN_ERROR"

            metadata["error_message"] = (
                "Cannot open video"
            )

            return metadata

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        duration = (
            total_frames / fps
            if fps > 0 else 0
        )

        metadata.update({

            "total_frames": total_frames,

            "width": width,

            "height": height,

            "resolution": f"{width}x{height}",

            "fps": round(fps, 3),

            "duration_seconds": round(duration, 3)

        })

        if (
            total_frames <= 0
            or fps <= 0
            or width <= 0
            or height <= 0
        ):

            metadata["status"] = "INVALID_METADATA"

            metadata["error_message"] = (
                "Invalid video metadata"
            )

            return metadata

        # Get frame sample positions

        positions = get_sample_positions(
            total_frames
        )

        frame_metrics = []

        previous_frame = None

        frame_variations = []

        # ---------------------------------
        # Sample frames
        # ---------------------------------

        for position in positions:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                position
            )

            ret, frame = cap.read()

            if not ret or frame is None:

                continue

            if frame.size == 0:

                continue

            # Resize for faster processing

            if frame.shape[1] > ANALYSIS_WIDTH:

                new_height = int(
                    frame.shape[0]
                    * ANALYSIS_WIDTH
                    / frame.shape[1]
                )

                frame = cv2.resize(
                    frame,
                    (ANALYSIS_WIDTH, new_height),
                    interpolation=cv2.INTER_AREA
                )

            metrics = calculate_frame_metrics(
                frame
            )

            frame_metrics.append(metrics)

            # Frame-to-frame visual variation

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            if previous_frame is not None:

                difference = cv2.absdiff(
                    previous_frame,
                    gray
                )

                variation = float(
                    np.mean(difference)
                )

                frame_variations.append(
                    variation
                )

            previous_frame = gray

        # ---------------------------------
        # Validate sampled frames
        # ---------------------------------

        if not frame_metrics:

            metadata["status"] = "SAMPLE_ERROR"

            metadata["error_message"] = (
                "No frames could be sampled"
            )

            return metadata

        frame_df = pd.DataFrame(
            frame_metrics
        )

        # ---------------------------------
        # Average quality metrics
        # ---------------------------------

        metadata.update({

            "sampled_frames": len(frame_metrics),

            "average_brightness": round(
                frame_df["brightness"].mean(), 3
            ),

            "average_contrast": round(
                frame_df["contrast"].mean(), 3
            ),

            "average_blur_score": round(
                frame_df["blur_score"].mean(), 3
            ),

            "average_dark_pixel_percentage": round(
                frame_df["dark_pixel_percentage"].mean(), 3
            ),

            "average_bright_pixel_percentage": round(
                frame_df["bright_pixel_percentage"].mean(), 3
            ),

            "mean_blue": round(
                frame_df["mean_blue"].mean(), 3
            ),

            "mean_green": round(
                frame_df["mean_green"].mean(), 3
            ),

            "mean_red": round(
                frame_df["mean_red"].mean(), 3
            ),

            "brightness_std": round(
                frame_df["brightness"].std(ddof=0), 3
            ),

            "contrast_std": round(
                frame_df["contrast"].std(ddof=0), 3
            ),

            "blur_std": round(
                frame_df["blur_score"].std(ddof=0), 3
            ),

            "frame_variation": round(
                np.mean(frame_variations), 3
            ) if frame_variations else 0

        })

        # ---------------------------------
        # Count potential quality issues
        # ---------------------------------

        blur_frames = int(
            (frame_df["blur_score"] < BLUR_THRESHOLD).sum()
        )

        dark_frames = int(
            (frame_df["brightness"] < DARK_THRESHOLD).sum()
        )

        bright_frames = int(
            (frame_df["brightness"] > BRIGHT_THRESHOLD).sum()
        )

        low_contrast_frames = int(
            (frame_df["contrast"] < LOW_CONTRAST_THRESHOLD).sum()
        )

        metadata.update({

            "blur_frames": blur_frames,

            "dark_frames": dark_frames,

            "bright_frames": bright_frames,

            "low_contrast_frames": low_contrast_frames

        })

        # ---------------------------------
        # Generate quality flags
        # ---------------------------------

        flags = []

        if blur_frames > 0:

            flags.append("POSSIBLE_BLUR")

        if dark_frames > 0:

            flags.append("LOW_BRIGHTNESS")

        if bright_frames > 0:

            flags.append("HIGH_BRIGHTNESS")

        if low_contrast_frames > 0:

            flags.append("LOW_CONTRAST")

        if (
            metadata["average_dark_pixel_percentage"]
            > EXPOSURE_PIXEL_THRESHOLD
        ):

            flags.append("HIGH_DARK_PIXEL_PERCENTAGE")

        if (
            metadata["average_bright_pixel_percentage"]
            > EXPOSURE_PIXEL_THRESHOLD
        ):

            flags.append("HIGH_BRIGHT_PIXEL_PERCENTAGE")

        metadata["quality_flags"] = (
            "; ".join(flags)
            if flags else "NO_THRESHOLD_FLAGS"
        )

        metadata["status"] = "ASSESSED"

    except Exception as error:

        metadata["status"] = "ERROR"

        metadata["error_message"] = str(error)

        logging.exception(
            f"Assessment failed: {video_path}"
        )

    finally:

        if cap is not None:

            cap.release()

    return metadata


# =====================================================
# 9. RUN QUALITY ASSESSMENT
# =====================================================

def run_assessment():

    print("\n" + "=" * 65)

    print("ISL AI SYSTEM - LETTER A VISUAL QUALITY ASSESSMENT")

    print("=" * 65)

    print("\nDataset:", VIDEO_DIR)

    videos = discover_videos()

    print("\nTotal videos found:", len(videos))

    if not videos:

        print("\nNo MP4 files found!")

        return

    records = []

    for video in tqdm(
        videos,
        desc="Assessing Visual Quality",
        unit="video"
    ):

        result = assess_video(video)

        records.append(result)

        logging.info(
            f"{video.name} - {result['status']} - "
            f"{result['quality_flags']}"
        )

    df = pd.DataFrame(records)

    # =================================================
    # 10. SAVE COMPLETE QUALITY REPORT
    # =================================================

    df.to_csv(
        QUALITY_FILE,
        index=False
    )

    # =================================================
    # 11. GENERATE QUALITY SUMMARY
    # =================================================

    assessed_df = df[
        df["status"] == "ASSESSED"
    ]

    summary = {

        "dataset": "A",

        "assessment_date": datetime.now().isoformat(),

        "total_videos": len(df),

        "successfully_assessed": len(assessed_df),

        "assessment_errors": len(df) - len(assessed_df),

        "total_sampled_frames": int(
            df["sampled_frames"].sum()
        ),

        "average_brightness": round(
            assessed_df["average_brightness"].mean(), 3
        ) if not assessed_df.empty else 0,

        "average_contrast": round(
            assessed_df["average_contrast"].mean(), 3
        ) if not assessed_df.empty else 0,

        "average_blur_score": round(
            assessed_df["average_blur_score"].mean(), 3
        ) if not assessed_df.empty else 0,

        "videos_with_blur_flags": int(
            assessed_df["quality_flags"].str.contains(
                "POSSIBLE_BLUR", regex=False
            ).sum()
        ) if not assessed_df.empty else 0,

        "videos_with_darkness_flags": int(
            assessed_df["quality_flags"].str.contains(
                "LOW_BRIGHTNESS", regex=False
            ).sum()
        ) if not assessed_df.empty else 0,

        "videos_with_brightness_flags": int(
            assessed_df["quality_flags"].str.contains(
                "HIGH_BRIGHTNESS", regex=False
            ).sum()
        ) if not assessed_df.empty else 0,

        "videos_with_contrast_flags": int(
            assessed_df["quality_flags"].str.contains(
                "LOW_CONTRAST", regex=False
            ).sum()
        ) if not assessed_df.empty else 0

    }

    summary_df = pd.DataFrame(
        [summary]
    )

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False
    )

    # =================================================
    # 12. GENERATE QUALITY ISSUES REPORT
    # =================================================

    issues_df = df[
        (
            df["quality_flags"] != "NO_THRESHOLD_FLAGS"
        )
        |
        (
            df["status"] != "ASSESSED"
        )
    ]

    issues_df.to_csv(
        ISSUES_FILE,
        index=False
    )

    # =================================================
    # 13. DISPLAY RESULTS
    # =================================================

    print("\n" + "=" * 65)

    print("LETTER A VISUAL QUALITY RESULTS")

    print("=" * 65)

    print(f"\nTotal videos          : {len(df)}")

    print(
        f"Successfully assessed: {len(assessed_df)}"
    )

    print(
        f"Assessment errors    : {len(df) - len(assessed_df)}"
    )

    print(
        f"Total sampled frames  : "
        f"{int(df['sampled_frames'].sum())}"
    )

    print("-" * 65)

    if not assessed_df.empty:

        print(
            f"Average brightness   : "
            f"{assessed_df['average_brightness'].mean():.3f}"
        )

        print(
            f"Average contrast     : "
            f"{assessed_df['average_contrast'].mean():.3f}"
        )

        print(
            f"Average blur score   : "
            f"{assessed_df['average_blur_score'].mean():.3f}"
        )

        print("-" * 65)

        print(
            "Videos with blur flags:",
            summary["videos_with_blur_flags"]
        )

        print(
            "Videos with dark flags:",
            summary["videos_with_darkness_flags"]
        )

        print(
            "Videos with bright flags:",
            summary["videos_with_brightness_flags"]
        )

        print(
            "Videos with contrast flags:",
            summary["videos_with_contrast_flags"]
        )

    print("\nGenerated reports:")

    print("1.", QUALITY_FILE)

    print("2.", SUMMARY_FILE)

    print("3.", ISSUES_FILE)

    print("\nVisual quality assessment completed!")

    print("=" * 65)


# =====================================================
# 14. MAIN EXECUTION
# =====================================================

if __name__ == "__main__":

    try:

        run_assessment()

    except Exception as error:

        logging.exception(
            "Visual quality assessment failed"
        )

        print("\nASSESSMENT FAILED:", error)
