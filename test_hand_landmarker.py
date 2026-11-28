import mediapipe as mp
from pathlib import Path

model_path = Path("models/hand_landmarker.task")

if not model_path.exists():
    raise FileNotFoundError(model_path)

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=2
)

with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
    print("MediaPipe Hand Landmarker initialized successfully!")

print("Model test completed.")