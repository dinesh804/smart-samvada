#!/usr/bin/env python3
"""Smart Samvada — integrated, read-only pilot validation.

Run from the project root (after activating isl_env):
    python3 36_smart_samvada_validation.py

The script audits existing outputs; it does NOT rerun frame selection,
re-extract landmarks, edit source videos, modify NPZ files, or train a model.
It writes reports and review contact sheets into a new validation_reports/
run directory.

Dependencies already used by the project: numpy and opencv-python (cv2).
Only Python's standard library is used for CSV/JSON handling.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from config import PROJECT_ROOT, LETTER_A_VIDEO_DIR, LETTER_A_METADATA_DIR, SELECTED_FRAMES_DIR, LETTER_A_LANDMARK_DIR, TRANSITION_EXPERIMENT_DIR, EXPERIMENT7_LANDMARKS_DIR, ANNOTATION_MANIFEST_PATH, VALIDATION_REPORTS_DIR

try:
    import cv2
    import numpy as np
except ImportError as exc:  # pragma: no cover - runtime environment message
    raise SystemExit(
        "Missing dependency. Activate isl_env and ensure numpy and OpenCV are installed.\n"
        "Example: source isl_env/bin/activate"
    ) from exc


SOURCE_DIR = LETTER_A_VIDEO_DIR
METADATA_DIR = LETTER_A_METADATA_DIR
SELECTED_DIR = SELECTED_FRAMES_DIR
LANDMARK_DIR = LETTER_A_LANDMARK_DIR
EXPERIMENT_DIR = TRANSITION_EXPERIMENT_DIR
EXPERIMENT7_LANDMARK_DIR = EXPERIMENT7_LANDMARKS_DIR
ANNOTATION_MANIFEST = ANNOTATION_MANIFEST_PATH

# MediaPipe hand skeleton connections (21 landmarks).
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
POSE_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32),
]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            return list(csv.DictReader(handle))
    except (OSError, csv.Error, UnicodeError) as exc:
        print(f"WARNING: Could not read CSV {path}: {exc}")
        return []


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def int_or_none(value: Any) -> int | None:
    try:
        if value is None or str(value).strip() == "":
            return None
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None


def float_or_none(value: Any) -> float | None:
    try:
        if value is None or str(value).strip() == "":
            return None
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def normalise_video_name(value: Any) -> str:
    name = Path(str(value or "").strip()).name
    if not name:
        return ""
    if Path(name).suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
        name += ".mp4"
    return name


def load_video_csv_map(path: Path) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(path):
        video = normalise_video_name(row.get("video") or row.get("filename") or row.get("video_name"))
        if video:
            grouped[video].append(row)
    return dict(grouped)


def source_inventory() -> list[Path]:
    if not SOURCE_DIR.is_dir():
        return []
    extensions = {".mp4", ".avi", ".mov", ".mkv"}
    return sorted(p for p in SOURCE_DIR.rglob("*") if p.is_file() and p.suffix.lower() in extensions)


def audit_source_videos(videos: list[Path]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    lookup: dict[str, dict[str, Any]] = {}
    previous_audit_rows = read_csv(METADATA_DIR / "video_audit.csv")
    previous_audit = {
        Path(row.get("filename", "")).name: row
        for row in previous_audit_rows if row.get("filename")
    }
    for path in videos:
        cap = cv2.VideoCapture(str(path))
        opened = bool(cap.isOpened())
        fps = float(cap.get(cv2.CAP_PROP_FPS)) if opened else 0.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0
        first_ok = False
        last_ok = False
        if opened and total > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            first_ok, _ = cap.read()
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 1))
            last_ok, _ = cap.read()
        cap.release()
        duration = (total / fps) if fps > 0 and total > 0 else None
        status = "sampled_ok" if opened and first_ok and last_ok and fps > 0 and total > 0 else "review"
        old = previous_audit.get(path.name, {})
        old_fps = float_or_none(old.get("fps"))
        old_total = int_or_none(old.get("total_frames"))
        old_width = int_or_none(old.get("width"))
        old_height = int_or_none(old.get("height"))
        audit_row_found = bool(old)
        audit_metadata_match = bool(
            audit_row_found
            and old_total == total
            and old_width == width
            and old_height == height
            and (old_fps is None or not math.isfinite(fps) or abs(old_fps - fps) <= 0.02)
        )
        item = {
            "video": path.name,
            "relative_path": str(path.relative_to(PROJECT_ROOT)),
            "file_size_bytes": path.stat().st_size,
            "opened": opened,
            "fps": round(fps, 4) if math.isfinite(fps) else None,
            "frame_count_reported": total,
            "width": width,
            "height": height,
            "duration_seconds_est": round(duration, 4) if duration is not None else None,
            "first_frame_read": bool(first_ok),
            "last_frame_read": bool(last_ok),
            "sampled_integrity_status": status,
            "previous_video_audit_row_found": audit_row_found,
            "previous_video_audit_metadata_match": audit_metadata_match,
            "previous_video_audit_status": old.get("status", "") if old else "",
        }
        rows.append(item)
        lookup[path.name] = item
    return rows, lookup


def finite_xy_stats(array: np.ndarray | None) -> dict[str, Any]:
    if array is None or array.ndim < 2 or array.shape[-1] < 2:
        return {"xy_points": 0, "finite_xy_points": 0, "in_bounds_xy_points": 0,
                "out_of_bounds_xy_points": 0, "finite_xy_pct": None, "in_bounds_pct_of_finite": None}
    xy = np.asarray(array[..., :2], dtype=np.float64)
    valid = np.isfinite(xy).all(axis=-1)
    in_bounds = valid & (xy[..., 0] >= 0) & (xy[..., 0] <= 1) & (xy[..., 1] >= 0) & (xy[..., 1] <= 1)
    total = int(valid.size)
    finite_count = int(valid.sum())
    in_count = int(in_bounds.sum())
    out_count = finite_count - in_count
    return {
        "xy_points": total,
        "finite_xy_points": finite_count,
        "in_bounds_xy_points": in_count,
        "out_of_bounds_xy_points": out_count,
        "finite_xy_pct": round(100 * finite_count / total, 3) if total else None,
        "in_bounds_pct_of_finite": round(100 * in_count / finite_count, 3) if finite_count else None,
    }


def image_exists_and_decodes(path: Path) -> tuple[bool, tuple[int, int] | None]:
    if not path.is_file():
        return False, None
    image = cv2.imread(str(path))
    if image is None:
        return False, None
    height, width = image.shape[:2]
    return True, (width, height)


def draw_points_and_edges(image: np.ndarray, points: np.ndarray, edges: list[tuple[int, int]],
                          colour: tuple[int, int, int], radius: int = 3,
                          visibility_col: int | None = None, visibility_threshold: float = 0.5) -> None:
    if points is None or points.ndim != 2 or points.shape[1] < 2:
        return
    h, w = image.shape[:2]
    coords: list[tuple[int, int] | None] = []
    for point in points:
        x, y = float(point[0]), float(point[1])
        vis_ok = True
        if visibility_col is not None and points.shape[1] > visibility_col:
            vis = float(point[visibility_col])
            vis_ok = math.isfinite(vis) and vis >= visibility_threshold
        if not (math.isfinite(x) and math.isfinite(y) and vis_ok):
            coords.append(None)
            continue
        px, py = int(round(x * w)), int(round(y * h))
        if px < 0 or px >= w or py < 0 or py >= h:
            coords.append(None)
            continue
        coords.append((px, py))
        cv2.circle(image, (px, py), radius, colour, -1, cv2.LINE_AA)
    for a, b in edges:
        if a < len(coords) and b < len(coords) and coords[a] is not None and coords[b] is not None:
            cv2.line(image, coords[a], coords[b], colour, 2, cv2.LINE_AA)


def make_landmark_overlay_sheets(video_path: Path, metadata_rows: list[dict[str, str]],
                                 arrays: dict[str, np.ndarray], out_path: Path) -> str:
    frame_indices = arrays.get("frame_indices")
    if frame_indices is None or len(frame_indices) == 0 or not metadata_rows:
        return "not_created_no_metadata"
    count = len(frame_indices)
    sample_positions = sorted(set([0, count // 2, count - 1]))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return "not_created_source_video_unreadable"
    tiles: list[np.ndarray] = []
    for pos in sample_positions:
        idx = int(frame_indices[pos])
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        if "hand_landmarks" in arrays:
            hands = arrays["hand_landmarks"][pos]
            for hand_slot in range(min(2, len(hands))):
                draw_points_and_edges(frame, hands[hand_slot], HAND_EDGES,
                                      (40, 220, 40) if hand_slot == 0 else (255, 160, 20), 3)
        if "pose_landmarks" in arrays:
            draw_points_and_edges(frame, arrays["pose_landmarks"][pos], POSE_EDGES,
                                  (30, 180, 255), 3, visibility_col=3, visibility_threshold=0.5)
        if "face_landmarks" in arrays:
            face = arrays["face_landmarks"][pos]
            # Sparse face points keep the review image legible.
            if face.ndim == 2 and face.shape[1] >= 2:
                h, w = frame.shape[:2]
                for point in face[::12]:
                    x, y = float(point[0]), float(point[1])
                    if math.isfinite(x) and math.isfinite(y) and 0 <= x <= 1 and 0 <= y <= 1:
                        cv2.circle(frame, (int(x * w), int(y * h)), 1, (220, 80, 220), -1)
        status_arr = arrays.get("hand_identity_status")
        status = str(status_arr[pos]) if status_arr is not None and pos < len(status_arr) else "unknown"
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 58), (0, 0, 0), -1)
        cv2.putText(frame, f"{video_path.name} | frame {idx} | {status}", (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        timestamp = float(arrays.get("timestamps_seconds", np.zeros(count))[pos])
        cv2.putText(frame, f"t={timestamp:.2f}s | hand=green/blue | pose=orange", (12, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tile_w = 520
        tile_h = int(frame.shape[0] * tile_w / frame.shape[1])
        tiles.append(cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA))
    cap.release()
    if not tiles:
        return "not_created_no_source_frames_read"
    cell_h = max(x.shape[0] for x in tiles)
    canvas = np.full((cell_h, len(tiles) * 520, 3), 245, dtype=np.uint8)
    for i, tile in enumerate(tiles):
        canvas[:tile.shape[0], i * 520:(i + 1) * 520] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), canvas):
        return "not_created_write_failed"
    return "created"


def validate_main_landmarks(videos: list[Path], video_lookup: dict[str, dict[str, Any]],
                            selected_rows_by_video: dict[str, list[dict[str, str]]],
                            out_dir: Path, create_overlays: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    report_rows: list[dict[str, Any]] = []
    overlay_status: dict[str, str] = {}
    source_by_name = {p.name: p for p in videos}

    for video_name in sorted(video_by_name for video_by_name in source_by_name):
        stem = Path(video_name).stem
        video_path = source_by_name[video_name]
        folder = LANDMARK_DIR / stem
        npz_path = folder / "landmarks.npz"
        metadata_path = folder / "frame_metadata.csv"
        summary_path = folder / "summary.json"
        metadata_rows = read_csv(metadata_path)
        selected_input_rows = selected_rows_by_video.get(video_name, [])
        selected_input_set = {int_or_none(r.get("frame_index")) for r in selected_input_rows}
        selected_input_set.discard(None)
        status = "missing_npz"
        n_arrays = 0
        array_keys: list[str] = []
        required_shapes_ok = False
        metadata_npz_index_match = False
        metadata_npz_time_match = False
        selected_membership_ok = False
        image_exists_count = 0
        image_decode_count = 0
        image_size_match_count = 0
        source_selected_read_count = 0
        identity_counts: dict[str, int] = {}
        hands_stats = finite_xy_stats(None)
        face_stats = finite_xy_stats(None)
        pose_stats = finite_xy_stats(None)
        npz_frames = 0
        metadata_error_count = 0
        timestamp_strict = False
        duplicate_frame_count = 0
        overlay = "not_requested"
        arrays_for_overlay: dict[str, np.ndarray] = {}

        if npz_path.is_file():
            try:
                with np.load(npz_path, allow_pickle=False) as data:
                    array_keys = sorted(data.files)
                    arrays = {key: data[key] for key in data.files}
                arrays_for_overlay = arrays
                frames = np.asarray(arrays.get("frame_indices", []), dtype=np.int64)
                times = np.asarray(arrays.get("timestamps_seconds", []), dtype=np.float64)
                npz_frames = int(len(frames))
                n_arrays = npz_frames
                duplicate_frame_count = int(len(frames) - len(np.unique(frames)))
                timestamp_strict = bool(len(times) <= 1 or np.all(np.diff(times) > 0))
                meta_frames = np.asarray([int_or_none(r.get("frame_index")) for r in metadata_rows], dtype=object)
                meta_frames = np.asarray([x for x in meta_frames if x is not None], dtype=np.int64)
                metadata_npz_index_match = bool(len(meta_frames) == len(frames) and np.array_equal(meta_frames, frames))
                meta_times = np.asarray([float_or_none(r.get("timestamp_seconds")) for r in metadata_rows], dtype=object)
                meta_times = np.asarray([x for x in meta_times if x is not None], dtype=np.float64)
                metadata_npz_time_match = bool(
                    len(meta_times) == len(times) and
                    (len(times) == 0 or np.allclose(meta_times, times, atol=0.015, rtol=0.0))
                )
                selected_membership_ok = bool(
                    selected_input_set and set(map(int, frames)).issubset(selected_input_set)
                )
                expected = {
                    "hand_landmarks": (2, 21, 3),
                    "face_landmarks": (478, 3),
                    "pose_landmarks": (33, 5),
                    "pose_world_landmarks": (33, 5),
                }
                shape_checks = []
                for key, trailing in expected.items():
                    shape_checks.append(key in arrays and arrays[key].ndim == len(trailing) + 1
                                        and tuple(arrays[key].shape[1:]) == trailing
                                        and arrays[key].shape[0] == len(frames))
                required_shapes_ok = bool(all(shape_checks) and "timestamps_seconds" in arrays
                                          and len(times) == len(frames))
                hands_stats = finite_xy_stats(arrays.get("hand_landmarks"))
                face_stats = finite_xy_stats(arrays.get("face_landmarks"))
                pose_stats = finite_xy_stats(arrays.get("pose_landmarks"))
                if "hand_identity_status" in arrays:
                    identity_counts = dict(Counter(str(x) for x in arrays["hand_identity_status"].astype(str)))
                else:
                    identity_counts = {"missing_status_array": 1}

                # Check selected JPEGs named by frame_metadata.csv, including actual dimensions.
                for row in metadata_rows:
                    image_name = (row.get("image") or "").strip()
                    if not image_name:
                        continue
                    image_path = SELECTED_DIR / stem / image_name
                    exists, size = image_exists_and_decodes(image_path)
                    image_exists_count += int(image_path.is_file())
                    image_decode_count += int(exists)
                    if exists:
                        mw, mh = int_or_none(row.get("width") or 0), int_or_none(row.get("height") or 0)
                        image_size_match_count += int(mw == size[0] and mh == size[1])
                    if (row.get("error") or "").strip():
                        metadata_error_count += 1

                # Decode sampled source frames at the corresponding original frame indices.
                cap = cv2.VideoCapture(str(video_path))
                if cap.isOpened():
                    for idx in sorted(set(int(x) for x in frames[[0, len(frames)//2, -1]])) if len(frames) else []:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                        ok, _ = cap.read()
                        source_selected_read_count += int(ok)
                cap.release()

                # Validate identity-status/metadata agreement when both are present.
                if "hand_identity_status" in arrays and metadata_rows:
                    npz_status = arrays["hand_identity_status"].astype(str)
                    csv_status = [str(r.get("hand_identity_status", "")) for r in metadata_rows]
                    if len(npz_status) == len(csv_status):
                        status_agreement = bool(npz_status.tolist() == csv_status)
                    else:
                        status_agreement = False
                else:
                    status_agreement = False

                required_ok = bool(
                    len(frames) > 0 and required_shapes_ok and metadata_npz_index_match
                    and metadata_npz_time_match and selected_membership_ok
                    and status_agreement and timestamp_strict and duplicate_frame_count == 0
                )
                status = "structural_pass" if required_ok else "needs_review"
                if create_overlays:
                    overlay_path = out_dir / "landmark_overlay_review" / f"{stem}_landmark_overlay.jpg"
                    overlay = make_landmark_overlay_sheets(video_path, metadata_rows, arrays_for_overlay, overlay_path)
                    overlay_status[video_name] = overlay
            except Exception as exc:
                status = f"npz_read_error: {type(exc).__name__}: {exc}"
                status_agreement = False
        else:
            status_agreement = False

        report_rows.append({
            "video": video_name,
            "source_exists": True,
            "main_landmark_folder_exists": folder.is_dir(),
            "npz_exists": npz_path.is_file(),
            "metadata_csv_exists": metadata_path.is_file(),
            "npz_frame_count": npz_frames,
            "metadata_row_count": len(metadata_rows),
            "selected_frames_in_global_csv": len(selected_input_rows),
            "expected_landmark_shapes_pass": required_shapes_ok,
            "metadata_npz_frame_index_match": metadata_npz_index_match,
            "metadata_npz_timestamp_match": metadata_npz_time_match,
            "selected_frame_membership_pass": selected_membership_ok,
            "timestamps_strictly_increasing": timestamp_strict,
            "duplicate_frame_indices": duplicate_frame_count,
            "hand_identity_status_counts": json.dumps(identity_counts, sort_keys=True),
            "metadata_npz_identity_status_agreement": status_agreement,
            "metadata_error_rows": metadata_error_count,
            "selected_jpegs_exist": image_exists_count,
            "selected_jpegs_decode": image_decode_count,
            "selected_jpeg_dimension_match": image_size_match_count,
            "sampled_original_frames_decode": source_selected_read_count,
            "hand_finite_xy_pct": hands_stats["finite_xy_pct"],
            "hand_in_bounds_pct_of_finite": hands_stats["in_bounds_pct_of_finite"],
            "face_finite_xy_pct": face_stats["finite_xy_pct"],
            "face_in_bounds_pct_of_finite": face_stats["in_bounds_pct_of_finite"],
            "pose_finite_xy_pct": pose_stats["finite_xy_pct"],
            "pose_in_bounds_pct_of_finite": pose_stats["in_bounds_pct_of_finite"],
            "npz_array_keys": ";".join(array_keys),
            "landmark_structural_status": status,
            "overlay_contact_sheet": overlay,
        })
    summary = {
        "source_video_count": len(videos),
        "main_npz_count": sum(r["npz_exists"] for r in report_rows),
        "structural_pass_count": sum(r["landmark_structural_status"] == "structural_pass" for r in report_rows),
        "needs_review_count": sum(r["npz_exists"] and r["landmark_structural_status"] != "structural_pass" for r in report_rows),
        "missing_npz_count": sum(not r["npz_exists"] for r in report_rows),
        "visual_overlay_status": overlay_status,
        "limitation": "Structural checks do not prove that MediaPipe landmarks are anatomically or linguistically correct. Inspect overlay contact sheets against the original videos.",
    }
    return report_rows, summary


def build_pipeline_coverage(videos: list[Path], analysis_map: dict[str, list[dict[str, str]]],
                            selection_map: dict[str, list[dict[str, str]]],
                            annotation_map: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    rows = []
    for path in videos:
        video = path.name
        stem = path.stem
        selected_folder = SELECTED_DIR / stem
        main_folder = LANDMARK_DIR / stem
        exp7_folder = EXPERIMENT7_LANDMARK_DIR / stem
        manifest = annotation_map.get(video, {})
        rows.append({
            "video": video,
            "source_video": True,
            "frame_analysis_rows": len(analysis_map.get(video, [])),
            "selected_frame_rows": len(selection_map.get(video, [])),
            "selected_jpeg_count": len(list(selected_folder.glob("*.jpg"))) if selected_folder.is_dir() else 0,
            "main_landmarks_npz": (main_folder / "landmarks.npz").is_file(),
            "main_frame_metadata": (main_folder / "frame_metadata.csv").is_file(),
            "experiment7_landmark_npz": any(exp7_folder.glob("*.npz")) if exp7_folder.is_dir() else False,
            "annotation_manifest_row": bool(manifest),
            "candidate_label": manifest.get("candidate_label", ""),
            "annotation_status": manifest.get("annotation_status", "missing_manifest_row"),
            "verified_label": manifest.get("verified_label", ""),
            "signer_id": manifest.get("signer_id", ""),
        })
    return rows


def make_uniform_selection(candidate_rows: list[dict[str, str]], target_count: int) -> list[dict[str, Any]]:
    ordered = sorted(candidate_rows, key=lambda r: int_or_none(r.get("frame_index")) or 0)
    valid = [r for r in ordered if int_or_none(r.get("frame_index")) is not None]
    if not valid or target_count <= 0:
        return []
    count = min(len(valid), target_count)
    indices = np.linspace(0, len(valid) - 1, num=count, dtype=int)
    # np.linspace with integer output is unique when count <= len(valid).
    return [{
        "video": normalise_video_name(row.get("video")),
        "frame_index": int(int_or_none(row.get("frame_index"))),
        "timestamp_seconds": float_or_none(row.get("timestamp_seconds")),
        "selection_method": "Uniform candidate sampling (matched to V5.1 count)",
    } for row in (valid[int(i)] for i in indices)]


def group_selection_rows(rows: list[dict[str, str]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        video = normalise_video_name(row.get("video") or row.get("filename") or row.get("video_name"))
        frame_idx = int_or_none(row.get("frame_index") or row.get("frame"))
        if not video or frame_idx is None:
            continue
        grouped[video].append({
            "video": video,
            "frame_index": frame_idx,
            "timestamp_seconds": float_or_none(row.get("timestamp_seconds") or row.get("timestamp") or row.get("time")),
        })
    for video in grouped:
        grouped[video].sort(key=lambda r: (r["timestamp_seconds"] if r["timestamp_seconds"] is not None else float(r["frame_index"]), r["frame_index"]))
    return dict(grouped)


def generate_selection_contact_sheet(video_path: Path, selection_rows: list[dict[str, Any]],
                                     out_path: Path, method_name: str, max_tiles: int = 60) -> tuple[int, int]:
    rows = sorted(selection_rows, key=lambda r: r["timestamp_seconds"] if r.get("timestamp_seconds") is not None else r["frame_index"])
    if len(rows) > max_tiles:
        # Keep evenly spaced previews, while the CSV retains every selected frame.
        positions = np.linspace(0, len(rows) - 1, num=max_tiles, dtype=int)
        rows = [rows[int(i)] for i in positions]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, len(rows)
    tiles: list[np.ndarray] = []
    for row in rows:
        idx = int(row["frame_index"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        tile_w, tile_h = 320, 180
        tile = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (tile_w, 42), (0, 0, 0), -1)
        cv2.putText(tile, f"{method_name} | f={idx}", (7, 17), cv2.FONT_HERSHEY_SIMPLEX,
                    0.43, (255, 255, 255), 1, cv2.LINE_AA)
        t = row.get("timestamp_seconds")
        label = f"t={float(t):.2f}s" if t is not None else "timestamp unavailable"
        cv2.putText(tile, label, (7, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    cap.release()
    if not tiles:
        return 0, len(rows)
    cols = 4
    nrows = math.ceil(len(tiles) / cols)
    canvas = np.full((nrows * 180, cols * 320, 3), 245, dtype=np.uint8)
    for i, tile in enumerate(tiles):
        y, x = (i // cols) * 180, (i % cols) * 320
        canvas[y:y + 180, x:x + 320] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return len(tiles), len(rows)


def compare_frame_selectors(videos: list[Path], source_lookup: dict[str, dict[str, Any]],
                             out_dir: Path, make_contact_sheets: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scores_path = EXPERIMENT_DIR / "experiment7_v5_results" / "experiment7_v5_frame_scores.csv"
    v4_path = EXPERIMENT_DIR / "experiment7_v4_results" / "experiment7_v4_selected_frames.csv"
    v51_path = EXPERIMENT_DIR / "experiment7_v5_1_results" / "experiment7_v5_1_selected_frames.csv"
    v52_path = EXPERIMENT_DIR / "experiment7_v5_2_results" / "experiment7_v5_2_selected_frames.csv"

    score_rows = read_csv(scores_path)
    v4_rows, v51_rows, v52_rows = read_csv(v4_path), read_csv(v51_path), read_csv(v52_path)
    candidates = group_selection_rows(score_rows)
    selected_maps = {
        "V4_landmark_aware": group_selection_rows(v4_rows),
        "V5.1_adaptive_temporal": group_selection_rows(v51_rows),
        "V5.2_novelty_visual_boundary": group_selection_rows(v52_rows),
    }
    # The uniform baseline uses the same analysed candidate frames and the same
    # per-video selected count as V5.1. It is an analysed-candidate baseline,
    # not dense sampling from every raw video frame.
    uniform_map: dict[str, list[dict[str, Any]]] = {}
    for video, candidate_group in candidates.items():
        target = len(selected_maps["V5.1_adaptive_temporal"].get(video, []))
        if target == 0:
            target = min(len(candidate_group), max(8, min(60, math.ceil(
                max(0.0, (candidate_group[-1]["timestamp_seconds"] or 0.0) - (candidate_group[0]["timestamp_seconds"] or 0.0)) * 1.5
            ) + 1)))
        uniform_map[video] = make_uniform_selection(
            [{"video": video, **r} for r in candidate_group], target
        )
    selected_maps["Uniform_matched_to_V5.1"] = uniform_map

    method_names = ["Uniform_matched_to_V5.1", "V4_landmark_aware", "V5.1_adaptive_temporal", "V5.2_novelty_visual_boundary"]
    video_paths = {p.name: p for p in videos}
    rows_out: list[dict[str, Any]] = []
    per_method_totals: dict[str, dict[str, Any]] = {}
    for method in method_names:
        method_total = {"videos": 0, "selected": 0, "readable": 0, "candidate_misses": 0}
        for video, selections in sorted(selected_maps[method].items()):
            if not selections or video not in video_paths:
                continue
            path = video_paths[video]
            source = source_lookup.get(video, {})
            total_frames = int(source.get("frame_count_reported") or 0)
            fps = float(source.get("fps") or 0)
            valid_indices = [int(r["frame_index"]) for r in selections]
            unique_indices = sorted(set(valid_indices))
            times = []
            for item in selections:
                t = item.get("timestamp_seconds")
                if t is None and fps > 0:
                    t = item["frame_index"] / fps
                if t is not None:
                    times.append(float(t))
            times.sort()
            gaps = np.diff(np.asarray(times, dtype=float)) if len(times) > 1 else np.asarray([], dtype=float)
            candidate_set = {int(r["frame_index"]) for r in candidates.get(video, [])}
            candidate_misses = sum(idx not in candidate_set for idx in unique_indices) if candidate_set else None
            cap = cv2.VideoCapture(str(path))
            readable = 0
            invalid = 0
            if cap.isOpened():
                for idx in unique_indices:
                    if idx < 0 or (total_frames and idx >= total_frames):
                        invalid += 1
                        continue
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, _ = cap.read()
                    readable += int(ok)
                    invalid += int(not ok)
            else:
                invalid = len(unique_indices)
            cap.release()
            v51_count = len(selected_maps["V5.1_adaptive_temporal"].get(video, []))
            duration = float(source.get("duration_seconds_est") or 0.0)
            coverage_fraction = ((max(times) - min(times)) / duration) if duration > 0 and len(times) > 1 else None
            contact_read, contact_expected = (None, None)
            if make_contact_sheets:
                contact_path = out_dir / "frame_selection_contact_sheets" / method / f"{Path(video).stem}_{method}.jpg"
                contact_read, contact_expected = generate_selection_contact_sheet(path, selections, contact_path, method)

            row = {
                "video": video,
                "method": method,
                "selected_count": len(valid_indices),
                "unique_selected_count": len(unique_indices),
                "duplicate_selected_count": len(valid_indices) - len(unique_indices),
                "valid_source_frame_reads": readable,
                "invalid_or_unreadable_source_frames": invalid,
                "selected_frames_missing_from_v5_candidate_set": candidate_misses,
                "same_count_as_v5_1": len(unique_indices) == v51_count,
                "v5_1_reference_count": v51_count,
                "mean_selected_gap_seconds": round(float(gaps.mean()), 4) if len(gaps) else None,
                "max_selected_gap_seconds": round(float(gaps.max()), 4) if len(gaps) else None,
                "temporal_span_fraction_of_video": round(float(coverage_fraction), 4) if coverage_fraction is not None else None,
                "contact_sheet_frames_read": contact_read,
                "contact_sheet_sampled_frames": contact_expected,
                "human_transition_review_required": True,
            }
            rows_out.append(row)
            method_total["videos"] += 1
            method_total["selected"] += len(unique_indices)
            method_total["readable"] += readable
            method_total["candidate_misses"] += int(candidate_misses or 0)
        per_method_totals[method] = method_total

    report = {
        "candidate_score_csv_exists": scores_path.is_file(),
        "v4_selected_csv_exists": v4_path.is_file(),
        "v5_1_selected_csv_exists": v51_path.is_file(),
        "v5_2_selected_csv_exists": v52_path.is_file(),
        "candidate_video_count": len(candidates),
        "method_totals": per_method_totals,
        "interpretation": (
            "The Uniform method is evenly spaced over the analysed V5 score rows and is matched to the V5.1 selected count. "
            "V4 may use a smaller budget, so selected counts are not a quality comparison. Decode success and temporal gaps "
            "are operational metrics only. To assess whether sign transitions are preserved, manually annotate important "
            "transition intervals and compare them with the selected frames."
        ),
    }
    return rows_out, report


def audit_annotations(videos: list[Path], out_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = read_csv(ANNOTATION_MANIFEST)
    manifest_map: dict[str, dict[str, str]] = {}
    label_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        video = normalise_video_name(row.get("filename") or row.get("relative_video_path"))
        if not video:
            continue
        manifest_map[video] = row
        candidate = (row.get("candidate_label") or "").strip()
        if candidate:
            label_groups[candidate].append(row)
    queue: list[dict[str, Any]] = []
    for video in videos:
        name = video.name
        row = manifest_map.get(name, {})
        candidate = row.get("candidate_label", "")
        verified_label = (row.get("verified_label") or "").strip()
        annotation_status = (row.get("annotation_status") or "missing_manifest_row").strip()
        group = label_groups.get(candidate, []) if candidate else []
        queue.append({
            "video": name,
            "candidate_label_from_filename": candidate,
            "candidate_content_type": row.get("candidate_content_type", ""),
            "sign_variant_number": row.get("sign_variant_number", ""),
            "filename_qualifier": row.get("filename_qualifier", ""),
            "candidate_label_group_size": len(group),
            "possible_variant_group": len(group) > 1,
            "signer_id": row.get("signer_id", ""),
            "verified_label": verified_label,
            "annotation_status": annotation_status,
            "requires_human_annotation_review": not bool(verified_label) or annotation_status.lower() not in {"verified", "approved"},
        })
    write_csv(out_dir / "annotation_review_queue.csv", queue, [
        "video", "candidate_label_from_filename", "candidate_content_type", "sign_variant_number",
        "filename_qualifier", "candidate_label_group_size", "possible_variant_group", "signer_id",
        "verified_label", "annotation_status", "requires_human_annotation_review",
    ])
    verified = sum(bool((r.get("verified_label") or "").strip()) and (r.get("annotation_status") or "").lower() in {"verified", "approved"} for r in rows)
    signer_known = sum(bool((r.get("signer_id") or "").strip()) for r in rows)
    repeated_groups = {label: [x.get("filename", "") for x in group] for label, group in label_groups.items() if len(group) > 1}
    summary = {
        "manifest_exists": ANNOTATION_MANIFEST.is_file(),
        "manifest_rows": len(rows),
        "unique_candidate_labels": len(label_groups),
        "repeated_candidate_label_groups": len(repeated_groups),
        "repeated_groups": repeated_groups,
        "verified_annotation_rows": verified,
        "unverified_annotation_rows": max(0, len(rows) - verified),
        "rows_with_signer_id": signer_known,
        "rows_missing_signer_id": max(0, len(rows) - signer_known),
        "review_queue_path": str(out_dir / "annotation_review_queue.csv"),
        "limitation": "A script cannot confirm ISL meaning, gloss equivalence, non-manual markers, or signer identity from filenames. These require full-video review and qualified ISL annotation.",
    }
    return queue, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run read-only Smart Samvada pilot validation.")
    parser.add_argument("--skip-contact-sheets", action="store_true", help="Skip frame-selection contact sheets.")
    parser.add_argument("--skip-landmark-overlays", action="store_true", help="Skip original-frame landmark overlay sheets.")
    args = parser.parse_args()

    if not SOURCE_DIR.is_dir():
        print(f"ERROR: source dataset folder not found: {SOURCE_DIR}", file=sys.stderr)
        return 2

    run_id = datetime.now().strftime("pilot_%Y%m%d_%H%M%S")
    out_dir = VALIDATION_REPORTS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("SMART SAMVADA — INTEGRATED PILOT VALIDATION")
    print("=" * 72)
    print(f"Project: {PROJECT_ROOT}")
    print("Mode: read-only audit; reports/contact sheets are new outputs")

    videos = source_inventory()
    print(f"\n[1/6] Auditing source videos: {len(videos)}")
    source_rows, source_lookup = audit_source_videos(videos)
    write_csv(out_dir / "source_video_integrity.csv", source_rows, list(source_rows[0].keys()) if source_rows else ["video"])

    analysis_map = load_video_csv_map(METADATA_DIR / "dynamic_frame_analysis.csv")
    selection_map = load_video_csv_map(METADATA_DIR / "dynamic_frame_selection.csv")
    main_selected_rows = read_csv(METADATA_DIR / "dynamic_frame_selection.csv")
    main_selected_grouped = group_selection_rows(main_selected_rows)

    print("[2/6] Checking cross-output consistency and landmark NPZ structure")
    landmark_rows, landmark_summary = validate_main_landmarks(
        videos, source_lookup, main_selected_grouped, out_dir,
        create_overlays=not args.skip_landmark_overlays,
    )
    write_csv(out_dir / "main_landmark_crosscheck.csv", landmark_rows,
              list(landmark_rows[0].keys()) if landmark_rows else ["video"])

    print("[3/6] Building 276-video processing coverage inventory")
    manifest_rows = read_csv(ANNOTATION_MANIFEST)
    manifest_map = {}
    for row in manifest_rows:
        video = normalise_video_name(row.get("filename") or row.get("relative_video_path"))
        if video:
            manifest_map[video] = row
    coverage_rows = build_pipeline_coverage(videos, analysis_map, selection_map, manifest_map)
    write_csv(out_dir / "pipeline_coverage.csv", coverage_rows,
              list(coverage_rows[0].keys()) if coverage_rows else ["video"])
    unprocessed = [r for r in coverage_rows if not r["main_landmarks_npz"]]
    write_csv(out_dir / "videos_without_main_landmarks.csv", unprocessed,
              list(unprocessed[0].keys()) if unprocessed else list(coverage_rows[0].keys()) if coverage_rows else ["video"])

    print("[4/6] Comparing Uniform, V4, V5.1 and V5.2 selections")
    selection_report_rows, selection_summary = compare_frame_selectors(
        videos, source_lookup, out_dir, make_contact_sheets=not args.skip_contact_sheets
    )
    write_csv(out_dir / "frame_selection_comparison.csv", selection_report_rows,
              list(selection_report_rows[0].keys()) if selection_report_rows else ["video", "method"])

    print("[5/6] Auditing annotation readiness")
    annotation_queue, annotation_summary = audit_annotations(videos, out_dir)

    integrity_pass = sum(r["sampled_integrity_status"] == "sampled_ok" for r in source_rows)
    structural_pass = landmark_summary["structural_pass_count"]
    main_npz_count = landmark_summary["main_npz_count"]
    verified_annotations = annotation_summary["verified_annotation_rows"]
    pipeline_summary = {
        "run_id": run_id,
        "project_root": str(PROJECT_ROOT),
        "source_video_count": len(videos),
        "source_video_sampled_integrity_pass": integrity_pass,
        "source_video_sampled_integrity_review": len(videos) - integrity_pass,
        "previous_video_audit_rows_found": sum(bool(r.get("previous_video_audit_row_found")) for r in source_rows),
        "previous_video_audit_metadata_matches": sum(bool(r.get("previous_video_audit_metadata_match")) for r in source_rows),
        "main_landmark_npz_count": main_npz_count,
        "main_landmark_structural_pass_count": structural_pass,
        "main_landmark_missing_npz_count": landmark_summary["missing_npz_count"],
        "selected_frame_image_count": sum(int(r["selected_jpeg_count"]) for r in coverage_rows),
        "experiment7_npz_count": sum(bool(r["experiment7_landmark_npz"]) for r in coverage_rows),
        "annotation_manifest_rows": annotation_summary["manifest_rows"],
        "verified_annotation_rows": verified_annotations,
        "videos_without_main_landmarks": len(unprocessed),
        "frame_selection_comparison_rows": len(selection_report_rows),
        "readiness": {
            "source_video_sample_audit": "pass" if integrity_pass == len(videos) else "review_required",
            "main_landmark_structural_consistency": "pass" if structural_pass == main_npz_count and main_npz_count > 0 else "review_required",
            "landmark_visual_correctness": "human_visual_review_required",
            "frame_selection_semantic_effectiveness": "manual_transition_annotation_required",
            "annotation_correctness": "blocked_pending_qualified_isl_annotation",
            "full_dataset_preparation": "not_ready_pilot_only" if main_npz_count < len(videos) else "coverage_complete_check_quality",
            "recognition_baseline": "blocked_until_verified_labels_and_signer_independent_split",
        },
        "landmark_validation_details": landmark_summary,
        "frame_selection_comparison_details": selection_summary,
        "annotation_validation_details": annotation_summary,
        "important_scope_note": (
            "This is a structural and operational validation report. It does not certify ISL semantics, signer identity, "
            "landmark anatomical correctness, or sign-transition preservation. Those require human review, ideally with "
            "fluent ISL signers/qualified annotators and an explicitly annotated transition reference set."
        ),
    }
    write_json(out_dir / "validation_summary.json", pipeline_summary)

    print("[6/6] Finished")
    print("-" * 72)
    print(f"Source videos:                    {len(videos)}")
    print(f"Source videos passed sampled I/O: {integrity_pass}")
    print(f"Main landmark NPZ files:          {main_npz_count}")
    print(f"Main landmark structural passes:  {structural_pass}")
    print(f"Videos without main landmarks:    {len(unprocessed)}")
    print(f"Verified annotation rows:         {verified_annotations}")
    print(f"Frame-selection report rows:       {len(selection_report_rows)}")
    print(f"\nReports: {out_dir}")
    print(f"Summary: {out_dir / 'validation_summary.json'}")
    if not args.skip_landmark_overlays:
        print(f"Landmark overlays: {out_dir / 'landmark_overlay_review'}")
    if not args.skip_contact_sheets:
        print(f"Selection sheets: {out_dir / 'frame_selection_contact_sheets'}")
    print("\nNo original videos, source CSVs, annotation manifest, or NPZ files were modified.")
    print("Next gate: inspect review sheets, verify sign labels with ISL annotators, then plan full-dataset extraction.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
