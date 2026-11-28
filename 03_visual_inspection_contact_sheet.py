
"""
ISL AI SYSTEM
STAGE 3 - LETTER A VISUAL INSPECTION CONTACT SHEETS

Purpose:
1. Discover all MP4 videos.
2. Extract representative frames from each video.
3. Generate contact sheets.
4. Display video ID and filename.
5. Organize contact sheets into batches.
6. Save extracted representative frames.
7. Generate a frame extraction report.

Original videos are never modified.
"""

import cv2
import pandas as pd
import logging
import math

from pathlib import Path
from tqdm import tqdm
from datetime import datetime


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path("/home/administrator/ISL_AI_System")

VIDEO_DIR = PROJECT_ROOT / "dataset/A"

OUTPUT_DIR = PROJECT_ROOT / "visual_inspection/A"

FRAME_DIR = OUTPUT_DIR / "frames"

CONTACT_SHEET_DIR = OUTPUT_DIR / "contact_sheets"

LOG_DIR = PROJECT_ROOT / "logs/A"

REPORT_FILE = (
    PROJECT_ROOT
    / "metadata/A/visual_inspection_report.csv"
)


# =====================================================
# 2. EXTRACTION SETTINGS
# =====================================================

# Number of representative frames per video.
FRAMES_PER_VIDEO = 3

# Contact sheet layout.
COLUMNS = 4
ROWS = 3

# Each contact sheet contains 12 videos.
VIDEOS_PER_SHEET = COLUMNS * ROWS

# Frame thumbnail dimensions.
THUMBNAIL_WIDTH = 320
THUMBNAIL_HEIGHT = 180

# Contact sheet spacing.
HEADER_HEIGHT = 45
FOOTER_HEIGHT = 25
PADDING = 12

# JPEG quality.
IMAGE_QUALITY = 90


# =====================================================
# 3. CREATE DIRECTORIES
# =====================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FRAME_DIR.mkdir(parents=True, exist_ok=True)

CONTACT_SHEET_DIR.mkdir(parents=True, exist_ok=True)

LOG_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 4. LOGGING CONFIGURATION
# =====================================================

logging.basicConfig(
    filename=str(LOG_DIR / "visual_inspection.log"),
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
# 6. EXTRACT REPRESENTATIVE FRAME POSITIONS
# =====================================================

def get_frame_positions(total_frames):

    if total_frames <= 0:
        return []

    if FRAMES_PER_VIDEO == 1:

        return [total_frames // 2]

    positions = []

    for index in range(FRAMES_PER_VIDEO):

        position = round(
            index * (total_frames - 1)
            / (FRAMES_PER_VIDEO - 1)
        )

        positions.append(position)

    return sorted(set(positions))


# =====================================================
# 7. EXTRACT FRAMES FROM VIDEO
# =====================================================

def extract_video_frames(video_path, video_index):

    cap = None

    records = []

    try:

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():

            raise RuntimeError("Cannot open video")

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = cap.get(cv2.CAP_PROP_FPS)

        positions = get_frame_positions(
            total_frames
        )

        if not positions:

            raise RuntimeError(
                "Invalid frame count"
            )

        # Unique directory for each video.
        video_frame_dir = (
            FRAME_DIR / f"{video_index:04d}_{video_path.stem}"
        )

        video_frame_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for frame_number in positions:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number
            )

            ret, frame = cap.read()

            if not ret or frame is None:

                continue

            if frame.size == 0:

                continue

            # Resize frame for contact sheet.
            thumbnail = cv2.resize(
                frame,
                (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT),
                interpolation=cv2.INTER_AREA
            )

            frame_time = (
                frame_number / fps
                if fps > 0 else 0
            )

            frame_filename = (
                f"frame_{frame_number:06d}.jpg"
            )

            frame_path = (
                video_frame_dir / frame_filename
            )

            success = cv2.imwrite(
                str(frame_path),
                thumbnail,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    IMAGE_QUALITY
                ]
            )

            if not success:

                continue

            records.append({

                "video_index": video_index,

                "video_id": video_path.stem,

                "filename": video_path.name,

                "video_path": str(video_path),

                "frame_number": frame_number,

                "frame_time_seconds": round(
                    frame_time, 3
                ),

                "frame_path": str(frame_path),

                "status": "EXTRACTED"

            })

        if not records:

            raise RuntimeError(
                "No representative frames extracted"
            )

    except Exception as error:

        logging.exception(
            f"Frame extraction failed: {video_path}"
        )

        records.append({

            "video_index": video_index,

            "video_id": video_path.stem,

            "filename": video_path.name,

            "video_path": str(video_path),

            "frame_number": -1,

            "frame_time_seconds": 0,

            "frame_path": "",

            "status": f"ERROR: {error}"

        })

    finally:

        if cap is not None:

            cap.release()

    return records


# =====================================================
# 8. LOAD THUMBNAIL
# =====================================================

def load_thumbnail(frame_path):

    image = cv2.imread(
        str(frame_path)
    )

    if image is None:

        return None

    return cv2.resize(
        image,
        (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT)
    )


# =====================================================
# 9. CREATE VIDEO CONTACT CARD
# =====================================================

def create_video_card(video_records):

    card_height = (
        HEADER_HEIGHT
        + THUMBNAIL_HEIGHT * len(video_records)
        + FOOTER_HEIGHT
    )

    card_width = THUMBNAIL_WIDTH + 2 * PADDING

    card = (
        245 * 
        (cv2.UMat(
            THUMBNAIL_HEIGHT, 
            THUMBNAIL_WIDTH, 
            cv2.CV_8UC3
        ).get()[:, :, 0:1] * 0 + 1)
    )

    card = cv2.cvtColor(
        card.astype("uint8"),
        cv2.COLOR_GRAY2BGR
    )

    card = cv2.copyMakeBorder(
        card,
        PADDING,
        PADDING,
        PADDING,
        PADDING,
        cv2.BORDER_CONSTANT,
        value=(245, 245, 245)
    )

    # Use the first record for video identification.
    first = video_records[0]

    cv2.putText(
        card,
        f"ID: {first['video_index']:04d}",
        (PADDING, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (20, 20, 20),
        2
    )

    # Filename can be long; shorten for display.
    filename = first["filename"]

    if len(filename) > 32:

        filename = filename[:29] + "..."

    cv2.putText(
        card,
        filename,
        (PADDING, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (40, 40, 40),
        1
    )

    # Build card using actual sampled frames.
    card = cv2.copyMakeBorder(
        card,
        0,
        len(video_records) * THUMBNAIL_HEIGHT,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(245, 245, 245)
    )

    for frame_index, record in enumerate(video_records):

        image = load_thumbnail(
            record["frame_path"]
        )

        if image is None:

            continue

        y_position = (
            65 + frame_index * THUMBNAIL_HEIGHT
        )

        card[
            y_position:y_position + THUMBNAIL_HEIGHT,
            PADDING:PADDING + THUMBNAIL_WIDTH
        ] = image

        cv2.putText(
            card,
            f"{record['frame_time_seconds']:.1f}s",
            (PADDING + 8, y_position + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

    return card


# =====================================================
# 10. CREATE CONTACT SHEET
# =====================================================

def create_contact_sheet(video_groups, sheet_number):

    cards = []

    for video_records in video_groups:

        if not video_records:

            continue

        card = create_video_card(
            video_records
        )

        cards.append(card)

    if not cards:

        return None

    card_height = max(
        card.shape[0] for card in cards
    )

    card_width = max(
        card.shape[1] for card in cards
    )

    rows = math.ceil(
        len(cards) / COLUMNS
    )

    sheet_width = (
        COLUMNS * card_width
        + (COLUMNS + 1) * PADDING
    )

    sheet_height = (
        rows * card_height
        + (rows + 1) * PADDING
        + 50
    )

    sheet = (
        245 * 
        (cv2.UMat(
            sheet_height,
            sheet_width,
            cv2.CV_8UC1
        ).get() * 0 + 1)
    ).astype("uint8")

    sheet = cv2.cvtColor(
        sheet,
        cv2.COLOR_GRAY2BGR
    )

    cv2.putText(
        sheet,
        f"ISL AI SYSTEM - LETTER A - CONTACT SHEET {sheet_number}",
        (PADDING, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (20, 20, 20),
        2
    )

    for index, card in enumerate(cards):

        row = index // COLUMNS

        column = index % COLUMNS

        x = (
            PADDING
            + column * (card_width + PADDING)
        )

        y = (
            50
            + PADDING
            + row * (card_height + PADDING)
        )

        sheet[
            y:y + card.shape[0],
            x:x + card.shape[1]
        ] = card

    output_path = (
        CONTACT_SHEET_DIR
        / f"contact_sheet_{sheet_number:03d}.jpg"
    )

    cv2.imwrite(
        str(output_path),
        sheet,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            IMAGE_QUALITY
        ]
    )

    return output_path


# =====================================================
# 11. RUN VISUAL INSPECTION GENERATOR
# =====================================================

def run_visual_inspection():

    print("\n" + "=" * 65)

    print("ISL AI SYSTEM - LETTER A VISUAL INSPECTION")

    print("=" * 65)

    print("\nDataset:", VIDEO_DIR)

    videos = discover_videos()

    print("\nTotal videos found:", len(videos))

    if not videos:

        print("\nNo MP4 files found!")

        return

    all_records = []

    for index, video in enumerate(
        tqdm(
            videos,
            desc="Extracting Representative Frames",
            unit="video"
        ),
        start=1
    ):

        records = extract_video_frames(
            video,
            index
        )

        all_records.extend(records)

    # Save extraction report.
    report_df = pd.DataFrame(
        all_records
    )

    report_df.to_csv(
        REPORT_FILE,
        index=False
    )

    # Group extracted frames by video.
    grouped = {}

    for record in all_records:

        if record["status"] != "EXTRACTED":

            continue

        grouped.setdefault(
            record["video_index"],
            []
        ).append(record)

    video_groups = list(
        grouped.values()
    )

    # Generate contact sheets.
    contact_sheets = []

    for start in tqdm(
        range(0, len(video_groups), VIDEOS_PER_SHEET),
        desc="Creating Contact Sheets",
        unit="sheet"
    ):

        batch = video_groups[
            start:start + VIDEOS_PER_SHEET
        ]

        sheet_number = (
            len(contact_sheets) + 1
        )

        output_path = create_contact_sheet(
            batch,
            sheet_number
        )

        if output_path:

            contact_sheets.append(
                output_path
            )

    successful_videos = len(grouped)

    failed_videos = (
        len(videos) - successful_videos
    )

    extracted_frames = sum(
        1
        for record in all_records
        if record["status"] == "EXTRACTED"
    )

    # Final results.
    print("\n" + "=" * 65)

    print("VISUAL INSPECTION RESULTS")

    print("=" * 65)

    print(f"\nTotal videos          : {len(videos)}")

    print(
        f"Successfully processed: {successful_videos}"
    )

    print(
        f"Failed videos         : {failed_videos}"
    )

    print(
        f"Extracted frames      : {extracted_frames}"
    )

    print(
        f"Contact sheets        : {len(contact_sheets)}"
    )

    print("\nOutput directories:")

    print("Frames:", FRAME_DIR)

    print("Contact sheets:", CONTACT_SHEET_DIR)

    print("Report:", REPORT_FILE)

    print("\nVisual inspection generation completed!")

    print("=" * 65)


# =====================================================
# 12. MAIN EXECUTION
# =====================================================

if __name__ == "__main__":

    try:

        run_visual_inspection()

    except Exception as error:

        logging.exception(
            "Visual inspection generation failed"
        )

        print("\nPROCESS FAILED:", error)