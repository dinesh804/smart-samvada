#!/usr/bin/env python3
"""
Smart Samvada — Experiment 7 V4 visual validation
Creates V4 and baseline contact sheets, plus a frame-index/timestamp validation report.
Run from the project root:
    python 27_experiment7_visual_validation.py
"""
from pathlib import Path
import json
import cv2
import pandas as pd
from config import EXPERIMENT7_V4_RESULTS_DIR, LETTER_A_METADATA_DIR, LETTER_A_VIDEO_DIR, TRANSITION_EXPERIMENT_DIR
import numpy as np

V4_DIR = EXPERIMENT7_V4_RESULTS_DIR
BASELINE_CSV = LETTER_A_METADATA_DIR / "dynamic_frame_selection.csv"
VIDEO_DIR = LETTER_A_VIDEO_DIR
OUT_DIR = TRANSITION_EXPERIMENT_DIR / "experiment7_visual_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def find_col(df, candidates, required=True):
    lower = {str(c).lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    for c in df.columns:
        cl = str(c).lower()
        if any(candidate.lower() in cl for candidate in candidates):
            return c
    if required:
        raise ValueError(f"Could not find any of columns {candidates}. Available: {list(df.columns)}")
    return None

def read_video_frame(cap, frame_index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    return frame if ok else None

def make_contact_sheet(video_path, rows, output_path, label):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  WARNING: cannot open video: {video_path}")
        return 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    tiles = []
    for _, row in rows.iterrows():
        idx = int(row["frame_index"])
        timestamp = float(row["timestamp_seconds"]) if pd.notna(row["timestamp_seconds"]) else (idx / fps if fps > 0 else 0)
        frame = read_video_frame(cap, idx)
        if frame is None:
            print(f"  WARNING: failed to read frame {idx} from {video_path.name}")
            continue
        h, w = frame.shape[:2]
        target_w = 320
        target_h = max(1, int(h * target_w / w))
        frame = cv2.resize(frame, (target_w, target_h))
        cv2.rectangle(frame, (0, 0), (target_w, 48), (0, 0, 0), -1)
        cv2.putText(frame, f"{label} | frame {idx}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255,255,255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"t={timestamp:.2f}s", (8, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255,255,255), 1, cv2.LINE_AA)
        tiles.append(frame)
    cap.release()
    if not tiles:
        return 0
    cols = 2
    cell_h = max(t.shape[0] for t in tiles)
    cell_w = 320
    rows_n = (len(tiles) + cols - 1) // cols
    canvas = np.full((rows_n * cell_h, cols * cell_w, 3), 245, dtype=np.uint8)
    for i, tile in enumerate(tiles):
        y, x = (i // cols) * cell_h, (i % cols) * cell_w
        canvas[y:y+tile.shape[0], x:x+tile.shape[1]] = tile
    cv2.imwrite(str(output_path), canvas)
    return len(tiles)

def main():
    selected_path = V4_DIR / "experiment7_v4_selected_frames.csv"
    if not selected_path.exists():
        raise FileNotFoundError(f"Missing V4 selections CSV: {selected_path}")
    if not BASELINE_CSV.exists():
        raise FileNotFoundError(f"Missing baseline CSV: {BASELINE_CSV}")

    v4 = pd.read_csv(selected_path)
    baseline = pd.read_csv(BASELINE_CSV)

    v_video = find_col(v4, ["video", "video_name", "filename"])
    v_frame = find_col(v4, ["frame_index", "frame"])
    v_time = find_col(v4, ["timestamp_seconds", "timestamp", "time"], required=False)
    b_video = find_col(baseline, ["video", "video_name", "filename"])
    b_frame = find_col(baseline, ["frame_index", "frame"])
    b_time = find_col(baseline, ["timestamp_seconds", "timestamp", "time"], required=False)

    def normalise(df, vc, fc, tc):
        out = pd.DataFrame()
        out["video"] = df[vc].astype(str).apply(lambda x: Path(x).name)
        out["frame_index"] = pd.to_numeric(df[fc], errors="coerce")
        out["timestamp_seconds"] = pd.to_numeric(df[tc], errors="coerce") if tc else np.nan
        return out.dropna(subset=["frame_index"]).copy()

    v4n = normalise(v4, v_video, v_frame, v_time)
    bn = normalise(baseline, b_video, b_frame, b_time)
    report = []
    for video_name in sorted(v4n["video"].unique()):
        video_path = VIDEO_DIR / video_name
        if not video_path.exists():
            print(f"WARNING: video not found: {video_path}")
            continue
        vrows = v4n[v4n.video == video_name].sort_values("frame_index")
        brows = bn[bn.video == video_name].sort_values("frame_index")
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()

        v4_valid = vrows[(vrows.frame_index >= 0) & (vrows.frame_index < total_frames)]
        base_valid = brows[(brows.frame_index >= 0) & (brows.frame_index < total_frames)]
        for frame_df in (v4_valid, base_valid):
            missing = frame_df["timestamp_seconds"].isna()
            if missing.any() and fps > 0:
                frame_df.loc[missing, "timestamp_seconds"] = frame_df.loc[missing, "frame_index"] / fps

        safe_stem = Path(video_name).stem.replace(" ", "_")
        v4_count = make_contact_sheet(
            video_path, v4_valid,
            OUT_DIR / f"{safe_stem}_V4_contact_sheet.jpg", "V4"
        )
        baseline_count = make_contact_sheet(
            video_path, base_valid,
            OUT_DIR / f"{safe_stem}_BASELINE_contact_sheet.jpg", "BASELINE"
        )
        report.append({
            "video": video_name,
            "video_total_frames": total_frames,
            "fps": fps,
            "v4_selected_rows": len(vrows),
            "v4_valid_frame_indices": len(v4_valid),
            "v4_out_of_range_indices": len(vrows) - len(v4_valid),
            "v4_contact_sheet_frames_read": v4_count,
            "baseline_selected_rows": len(brows),
            "baseline_valid_frame_indices": len(base_valid),
            "baseline_out_of_range_indices": len(brows) - len(base_valid),
            "baseline_contact_sheet_frames_read": baseline_count,
            "v4_frame_indices": ",".join(str(int(x)) for x in vrows.frame_index.tolist()),
            "v4_timestamps_seconds": ",".join(
                f"{float(x):.3f}" if pd.notna(x) else "" for x in vrows.timestamp_seconds.tolist()
            )
        })
        print(f"\n{video_name}")
        print(f"  Video frames: {total_frames} | FPS: {fps:.3f}")
        print(f"  V4 valid: {len(v4_valid)}/{len(vrows)} | contact sheet frames read: {v4_count}")
        print(f"  Baseline valid: {len(base_valid)}/{len(brows)} | contact sheet frames read: {baseline_count}")

    report_df = pd.DataFrame(report)
    report_df.to_csv(OUT_DIR / "experiment7_visual_validation_report.csv", index=False)
    summary = {
        "videos_processed": len(report_df),
        "v4_selected_rows": int(report_df.v4_selected_rows.sum()) if len(report_df) else 0,
        "v4_valid_frame_indices": int(report_df.v4_valid_frame_indices.sum()) if len(report_df) else 0,
        "v4_out_of_range_indices": int(report_df.v4_out_of_range_indices.sum()) if len(report_df) else 0,
        "baseline_selected_rows": int(report_df.baseline_selected_rows.sum()) if len(report_df) else 0,
        "baseline_valid_frame_indices": int(report_df.baseline_valid_frame_indices.sum()) if len(report_df) else 0,
        "baseline_out_of_range_indices": int(report_df.baseline_out_of_range_indices.sum()) if len(report_df) else 0,
        "note": "Frame-index validity and contact sheets do not establish semantic ISL coverage; visual/expert review is still required."
    }
    with open(OUT_DIR / "experiment7_visual_validation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nVisual validation files saved to:")
    print(OUT_DIR)
    print("\nSummary:")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
