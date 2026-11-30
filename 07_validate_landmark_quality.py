from pathlib import Path
import numpy as np
import json

from config import LETTER_A_LANDMARK_DIR

ROOT = LETTER_A_LANDMARK_DIR

KEYS = [
    "hand_landmarks",
    "face_landmarks",
    "pose_landmarks",
    "pose_world_landmarks",
]

overall = {}

for file in sorted(ROOT.glob("*/landmarks.npz")):
    data = np.load(file)
    print("\nVIDEO:", file.parent.name)

    for key in KEYS:
        arr = data[key]
        finite = np.isfinite(arr)

        # A frame is detected if at least one landmark has
        # finite coordinates.
        coordinate_dims = 3 if key != "pose_landmarks" and key != "pose_world_landmarks" else 3
        valid_frames = np.isfinite(arr[..., :coordinate_dims]).any(
            axis=tuple(range(1, arr.ndim))
        )

        total_values = arr.size
        valid_values = int(finite.sum())
        percentage = 100 * valid_values / total_values if total_values else 0

        finite_coords = arr[np.isfinite(arr)]
        print(
            f"{key:23} shape={str(arr.shape):18} "
            f"valid_frames={valid_frames.sum()}/{len(arr)} "
            f"finite_values={percentage:.2f}%"
        )

        if finite_coords.size:
            print(
                f"  range: {finite_coords.min():.4f} "
                f"to {finite_coords.max():.4f}"
            )

    print("Hand labels:", data["hand_handedness"][:3])

print("\nVALIDATION INSPECTION COMPLETED")
