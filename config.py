#!/usr/bin/env python3
"""Central path configuration for the Smart Samvada research project.

Place this file in the project root (beside the numbered Python scripts).
The project root defaults to the folder containing this file. To use a
separate data/project location, set SMART_SAMVADA_ROOT before running a script.

This module only defines paths. It does not create directories, load models,
or modify any project data when imported.
"""

from __future__ import annotations

import os
from pathlib import Path


def _get_project_root() -> Path:
    """Resolve the project root, honoring an optional environment override."""
    configured_root = os.environ.get("SMART_SAMVADA_ROOT")
    if configured_root:
        root = Path(configured_root).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise NotADirectoryError(
                "SMART_SAMVADA_ROOT must point to an existing project directory: "
                f"{root}"
            )
        return root
    return Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Project root and source data
# ---------------------------------------------------------------------------
PROJECT_ROOT = _get_project_root()
DATASET_DIR = PROJECT_ROOT / "dataset"
LETTER_A_VIDEO_DIR = DATASET_DIR / "A"

# ---------------------------------------------------------------------------
# MediaPipe model assets
# ---------------------------------------------------------------------------
MODELS_DIR = PROJECT_ROOT / "models"
HAND_LANDMARKER_MODEL = MODELS_DIR / "hand_landmarker.task"
FACE_LANDMARKER_MODEL = MODELS_DIR / "face_landmarker.task"
POSE_LANDMARKER_MODEL = MODELS_DIR / "pose_landmarker_lite.task"

# ---------------------------------------------------------------------------
# Metadata and logs
# ---------------------------------------------------------------------------
METADATA_DIR = PROJECT_ROOT / "metadata"
LETTER_A_METADATA_DIR = METADATA_DIR / "A"
LOGS_DIR = PROJECT_ROOT / "logs"
LETTER_A_LOG_DIR = LOGS_DIR / "A"

# ---------------------------------------------------------------------------
# Frame selection and selected images
# ---------------------------------------------------------------------------
DYNAMIC_SELECTION_DIR = PROJECT_ROOT / "dynamic_selection"
LETTER_A_DYNAMIC_SELECTION_DIR = DYNAMIC_SELECTION_DIR / "A"
SELECTED_FRAMES_DIR = LETTER_A_DYNAMIC_SELECTION_DIR / "selected_frames"

# ---------------------------------------------------------------------------
# Extracted landmarks and quality reports
# ---------------------------------------------------------------------------
LANDMARK_DATA_DIR = PROJECT_ROOT / "landmark_data"
LETTER_A_LANDMARK_DIR = LANDMARK_DATA_DIR / "A"
QUALITY_REPORTS_DIR = PROJECT_ROOT / "quality_reports"
QUALITY_REPORTS_A_V2_DIR = QUALITY_REPORTS_DIR / "A_v2"

# ---------------------------------------------------------------------------
# Visual inspection outputs
# ---------------------------------------------------------------------------
VISUAL_INSPECTION_DIR = PROJECT_ROOT / "visual_inspection"
LETTER_A_VISUAL_INSPECTION_DIR = VISUAL_INSPECTION_DIR / "A"

# ---------------------------------------------------------------------------
# Research experiments
# ---------------------------------------------------------------------------
TRANSITION_EXPERIMENT_DIR = PROJECT_ROOT / "transition_aware_experiment"
EXPERIMENT7_LANDMARKS_DIR = TRANSITION_EXPERIMENT_DIR / "experiment7_landmarks"
EXPERIMENT7_V4_RESULTS_DIR = TRANSITION_EXPERIMENT_DIR / "experiment7_v4_results"
EXPERIMENT7_V5_RESULTS_DIR = TRANSITION_EXPERIMENT_DIR / "experiment7_v5_results"
EXPERIMENT7_V5_1_RESULTS_DIR = TRANSITION_EXPERIMENT_DIR / "experiment7_v5_1_results"
EXPERIMENT7_V5_2_RESULTS_DIR = TRANSITION_EXPERIMENT_DIR / "experiment7_v5_2_results"

# ---------------------------------------------------------------------------
# Integrated validation and annotation
# ---------------------------------------------------------------------------
VALIDATION_REPORTS_DIR = PROJECT_ROOT / "validation_reports"
ANNOTATION_MANIFEST_PATH = LETTER_A_METADATA_DIR / "annotation_manifest_draft.csv"


def ensure_dir(path: Path) -> Path:
    """Create an output directory when a script explicitly needs it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


__all__ = [
    "PROJECT_ROOT",
    "DATASET_DIR",
    "LETTER_A_VIDEO_DIR",
    "MODELS_DIR",
    "HAND_LANDMARKER_MODEL",
    "FACE_LANDMARKER_MODEL",
    "POSE_LANDMARKER_MODEL",
    "METADATA_DIR",
    "LETTER_A_METADATA_DIR",
    "LOGS_DIR",
    "LETTER_A_LOG_DIR",
    "DYNAMIC_SELECTION_DIR",
    "LETTER_A_DYNAMIC_SELECTION_DIR",
    "SELECTED_FRAMES_DIR",
    "LANDMARK_DATA_DIR",
    "LETTER_A_LANDMARK_DIR",
    "QUALITY_REPORTS_DIR",
    "QUALITY_REPORTS_A_V2_DIR",
    "VISUAL_INSPECTION_DIR",
    "LETTER_A_VISUAL_INSPECTION_DIR",
    "TRANSITION_EXPERIMENT_DIR",
    "EXPERIMENT7_LANDMARKS_DIR",
    "EXPERIMENT7_V4_RESULTS_DIR",
    "EXPERIMENT7_V5_RESULTS_DIR",
    "EXPERIMENT7_V5_1_RESULTS_DIR",
    "EXPERIMENT7_V5_2_RESULTS_DIR",
    "VALIDATION_REPORTS_DIR",
    "ANNOTATION_MANIFEST_PATH",
    "ensure_dir",
]
