#!/usr/bin/env python3
"""
07_audit_hand_identity.py

Audits the hand-detection and hand-identity outputs created by
06_extract_multimodal_landmarks_v2.py.

Reads:
    landmark_data/A/<video_name>/landmarks.npz

Checks:
    - Frames with at least one raw hand detection
    - Frames classified as mapped / ambiguous / no_hands / frame_error
    - Detected frames whose status does not agree with the raw detections
    - Overall totals across all video folders

This script is read-only. It does not modify landmark files.
Run from the Smart Samvada project root:
    python 07_audit_hand_identity.py
"""

from pathlib import Path
from collections import Counter
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
LANDMARK_ROOT = PROJECT_ROOT / "landmark_data" / "A"


def audit_video(npz_path: Path) -> dict:
    """Read one NPZ file and return hand identity audit statistics."""
    with np.load(npz_path, allow_pickle=False) as data:
        required = {"hand_identity_status", "hand_landmarks_raw"}
        missing = required.difference(data.files)

        if missing:
            raise KeyError(
                f"Missing required arrays: {', '.join(sorted(missing))}. "
                f"Available arrays: {', '.join(data.files)}"
            )

        status = data["hand_identity_status"].astype(str)
        raw_hands = data["hand_landmarks_raw"]

    # Expected raw array shape: (frames, 2, 21, 3).
    if raw_hands.ndim != 4 or raw_hands.shape[1:] != (2, 21, 3):
        raise ValueError(
            "Unexpected hand_landmarks_raw shape "
            f"{raw_hands.shape}; expected (N, 2, 21, 3)."
        )

    if len(status) != raw_hands.shape[0]:
        raise ValueError(
            f"Frame count mismatch: {len(status)} statuses but "
            f"{raw_hands.shape[0]} raw-hand frames."
        )

    # A hand detection is considered present if its first landmark has
    # a finite x coordinate. Each detected hand has 21 landmarks.
    hand_present = np.isfinite(raw_hands[:, :, 0, 0])
    detected_frames = hand_present.any(axis=1)
    detected_hand_count = int(hand_present.sum())

    status_counts = Counter(status.tolist())

    mapped = status == "mapped"
    ambiguous = status == "ambiguous"
    no_hands = status == "no_hands"
    frame_error = status == "frame_error"

    # A detected frame should normally be mapped or ambiguous.
    unclassified_detected = detected_frames & ~(mapped | ambiguous)

    # A frame marked no_hands should not contain a raw hand detection.
    inconsistent_no_hands = no_hands & detected_frames

    # A mapped frame should contain at least one raw hand detection.
    inconsistent_mapped = mapped & ~detected_frames

    return {
        "video": npz_path.parent.name,
        "frames": len(status),
        "detected_frames": int(detected_frames.sum()),
        "detected_hands": detected_hand_count,
        "mapped_frames": int(mapped.sum()),
        "ambiguous_frames": int(ambiguous.sum()),
        "no_hands_frames": int(no_hands.sum()),
        "frame_error_frames": int(frame_error.sum()),
        "unclassified_detected_frames": int(unclassified_detected.sum()),
        "inconsistent_no_hands_frames": int(inconsistent_no_hands.sum()),
        "inconsistent_mapped_frames": int(inconsistent_mapped.sum()),
        "status_counts": status_counts,
    }


def main() -> int:
    print("=" * 72)
    print("SMART SAMVADA - HAND IDENTITY AUDIT")
    print("=" * 72)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Input folder: {LANDMARK_ROOT}")

    if not LANDMARK_ROOT.is_dir():
        print("\nERROR: Landmark folder was not found.")
        print(f"Expected: {LANDMARK_ROOT}")
        print("Run this script from your Smart Samvada project folder,")
        print("and make sure Version 2 extraction has completed.")
        return 1

    npz_files = sorted(LANDMARK_ROOT.glob("*/landmarks.npz"))

    if not npz_files:
        print("\nERROR: No landmarks.npz files found.")
        print(f"Expected files inside: {LANDMARK_ROOT}/<video_name>/")
        return 1

    totals = Counter()
    problem_videos = []

    for npz_path in npz_files:
        try:
            result = audit_video(npz_path)
        except Exception as exc:
            print(f"\nERROR reading {npz_path.parent.name}: {exc}")
            problem_videos.append(npz_path.parent.name)
            continue

        print(f"\nVIDEO: {result['video']}")
        print(f"Total frames:                    {result['frames']}")
        print(f"Frames with raw hand detection:  {result['detected_frames']}")
        print(f"Individual raw hand detections:  {result['detected_hands']}")
        print(f"Mapped frames:                   {result['mapped_frames']}")
        print(f"Ambiguous frames:                {result['ambiguous_frames']}")
        print(f"No-hands frames:                 {result['no_hands_frames']}")
        print(f"Frame-error statuses:            {result['frame_error_frames']}")
        print(
            "Unclassified detected frames:    "
            f"{result['unclassified_detected_frames']}"
        )
        print(
            "Inconsistent no_hands frames:   "
            f"{result['inconsistent_no_hands_frames']}"
        )
        print(
            "Inconsistent mapped frames:     "
            f"{result['inconsistent_mapped_frames']}"
        )
        print(f"All status counts:               {dict(result['status_counts'])}")

        for key in (
            "frames",
            "detected_frames",
            "detected_hands",
            "mapped_frames",
            "ambiguous_frames",
            "no_hands_frames",
            "frame_error_frames",
            "unclassified_detected_frames",
            "inconsistent_no_hands_frames",
            "inconsistent_mapped_frames",
        ):
            totals[key] += result[key]

    print("\n" + "=" * 72)
    print("OVERALL TOTALS")
    print("=" * 72)
    print(f"Videos found:                    {len(npz_files)}")
    print(f"Videos with read errors:         {len(problem_videos)}")
    print(f"Total frames:                    {totals['frames']}")
    print(f"Frames with raw hand detection:  {totals['detected_frames']}")
    print(f"Individual raw hand detections:  {totals['detected_hands']}")
    print(f"Mapped frames:                   {totals['mapped_frames']}")
    print(f"Ambiguous frames:                {totals['ambiguous_frames']}")
    print(f"No-hands frames:                 {totals['no_hands_frames']}")
    print(f"Frame-error statuses:            {totals['frame_error_frames']}")
    print(
        "Unclassified detected frames:    "
        f"{totals['unclassified_detected_frames']}"
    )
    print(
        "Inconsistent no_hands frames:   "
        f"{totals['inconsistent_no_hands_frames']}"
    )
    print(
        "Inconsistent mapped frames:     "
        f"{totals['inconsistent_mapped_frames']}"
    )

    if problem_videos:
        print("\nVideos with read errors:", ", ".join(problem_videos))

    if (
        totals["unclassified_detected_frames"]
        or totals["inconsistent_no_hands_frames"]
        or totals["inconsistent_mapped_frames"]
    ):
        print("\nAUDIT RESULT: Review the inconsistencies listed above.")
    else:
        print("\nAUDIT RESULT: No status/raw-detection inconsistencies found.")

    print("\nNote: This checks structural consistency, not whether MediaPipe's")
    print("left/right handedness prediction is semantically correct.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
