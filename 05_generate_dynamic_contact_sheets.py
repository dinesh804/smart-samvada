
import cv2
import math
from pathlib import Path

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path("/home/administrator/ISL_AI_System")

INPUT_DIR = PROJECT_ROOT / "dynamic_selection/A/selected_frames"
OUTPUT_DIR = PROJECT_ROOT / "visual_inspection/A/dynamic_contact_sheets"

FRAMES_PER_ROW = 5
THUMB_WIDTH = 320
THUMB_HEIGHT = 220
LABEL_HEIGHT = 35
PADDING = 12

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_contact_sheet(video_dir):

    images = sorted(video_dir.glob("*.jpg"))

    if not images:
        print(f"No frames found: {video_dir.name}")
        return 0

    total = len(images)
    rows = math.ceil(total / FRAMES_PER_ROW)

    cell_width = THUMB_WIDTH
    cell_height = THUMB_HEIGHT + LABEL_HEIGHT

    sheet_width = (
        FRAMES_PER_ROW * cell_width
        + (FRAMES_PER_ROW + 1) * PADDING
    )

    sheet_height = (
        rows * cell_height
        + (rows + 1) * PADDING
    )

    sheet = 255 * __import__("numpy").ones(
        (sheet_height, sheet_width, 3),
        dtype="uint8"
    )

    for index, image_path in enumerate(images):

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path}")
            continue

        image = cv2.resize(
            image,
            (THUMB_WIDTH, THUMB_HEIGHT)
        )

        row = index // FRAMES_PER_ROW
        col = index % FRAMES_PER_ROW

        x = PADDING + col * cell_width
        y = PADDING + row * cell_height

        sheet[y:y + THUMB_HEIGHT, x:x + THUMB_WIDTH] = image

        # Extract timestamp from filename:
        # frame_000018_0.75s.jpg
        timestamp = image_path.stem.split("_")[-1]

        label = f"Frame {index + 1:02d} | {timestamp}"

        cv2.putText(
            sheet,
            label,
            (x + 5, y + THUMB_HEIGHT + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

    output_path = OUTPUT_DIR / f"{video_dir.name}_contact_sheet.jpg"

    cv2.imwrite(
        str(output_path),
        sheet,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

    print(f"Created: {output_path}")
    print(f"Frames: {total}")

    return total


def main():

    print("=" * 60)
    print("DYNAMIC FRAME CONTACT SHEET GENERATION")
    print("=" * 60)

    video_directories = sorted(
        path for path in INPUT_DIR.iterdir()
        if path.is_dir()
    )

    total_videos = 0
    total_frames = 0

    for video_dir in video_directories:

        count = create_contact_sheet(video_dir)

        if count > 0:
            total_videos += 1
            total_frames += count

    print("\nPROCESSING SUMMARY")
    print("=" * 60)
    print(f"Videos: {total_videos}")
    print(f"Frames: {total_frames}")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
