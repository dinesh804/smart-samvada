#!/usr/bin/env python3
"""Smart Samvada — Experiment 7 V5.1 visual validation and baseline comparison."""
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
from config import EXPERIMENT7_V5_1_RESULTS_DIR, LETTER_A_METADATA_DIR, LETTER_A_VIDEO_DIR, TRANSITION_EXPERIMENT_DIR

V51_CSV = EXPERIMENT7_V5_1_RESULTS_DIR / "experiment7_v5_1_selected_frames.csv"
BASELINE_CSV = LETTER_A_METADATA_DIR / "dynamic_frame_selection.csv"
VIDEO_DIR = LETTER_A_VIDEO_DIR
OUT = TRANSITION_EXPERIMENT_DIR / "experiment7_v5_1_visual_validation"
OUT.mkdir(parents=True, exist_ok=True)

def col(df, names):
    lower = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    raise ValueError(f"Missing expected column among {names}; found {list(df.columns)}")

def norm(df):
    video_c = col(df, ["video", "video_name", "filename"])
    frame_c = col(df, ["frame_index", "frame"])
    time_c = col(df, ["timestamp_seconds", "timestamp", "time"])
    out = pd.DataFrame({
        "video": df[video_c].astype(str).map(lambda x: Path(x).name),
        "frame_index": pd.to_numeric(df[frame_c], errors="coerce"),
        "timestamp_seconds": pd.to_numeric(df[time_c], errors="coerce")
    })
    return out.dropna(subset=["frame_index"]).copy()

def make_sheet(video_path, rows, output, label):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    tiles = []
    for _, row in rows.sort_values("timestamp_seconds").iterrows():
        idx = int(row.frame_index)
        if idx < 0 or idx >= total:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        tw = 400
        th = int(h * tw / w)
        frame = cv2.resize(frame, (tw, th))
        t = row.timestamp_seconds
        if pd.isna(t) and fps > 0:
            t = idx / fps
        cv2.rectangle(frame, (0, 0), (tw, 50), (0, 0, 0), -1)
        cv2.putText(frame, f"{label} | frame {idx}", (9, 21), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"t={float(t):.2f}s", (9, 42), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 1, cv2.LINE_AA)
        tiles.append(frame)
    cap.release()
    if not tiles:
        raise RuntimeError(f"No frames could be read for {video_path.name} ({label})")
    cols = 3
    cell_h = max(x.shape[0] for x in tiles)
    rows_n = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows_n * cell_h, cols * 400, 3), 245, dtype=np.uint8)
    for i, tile in enumerate(tiles):
        y, x = (i // cols) * cell_h, (i % cols) * 400
        sheet[y:y+tile.shape[0], x:x+400] = tile
    if not cv2.imwrite(str(output), sheet):
        raise RuntimeError(f"Failed to write {output}")
    return len(tiles), total, fps

def main():
    if not V51_CSV.exists():
        raise FileNotFoundError(V51_CSV)
    if not BASELINE_CSV.exists():
        raise FileNotFoundError(BASELINE_CSV)
    v51 = norm(pd.read_csv(V51_CSV))
    baseline = norm(pd.read_csv(BASELINE_CSV))
    rows = []
    for video in sorted(v51.video.unique()):
        video_path = VIDEO_DIR / video
        if not video_path.exists():
            print("WARNING missing video:", video_path)
            continue
        a = v51[v51.video == video].copy()
        b = baseline[baseline.video == video].copy()
        v51_read, total, fps = make_sheet(video_path, a, OUT / f"{Path(video).stem}_V5_1_contact_sheet.jpg", "V5.1")
        base_read, _, _ = make_sheet(video_path, b, OUT / f"{Path(video).stem}_BASELINE_contact_sheet.jpg", "BASELINE")
        duration = (total - 1) / fps if fps > 0 else np.nan
        gaps = np.diff(np.sort(a.timestamp_seconds.to_numpy(dtype=float)))
        rows.append({
            "video": video,
            "video_total_frames": total,
            "fps": fps,
            "video_duration_seconds": round(float(duration), 3) if np.isfinite(duration) else None,
            "v5_1_selected": len(a),
            "v5_1_frames_read": v51_read,
            "baseline_selected": len(b),
            "baseline_frames_read": base_read,
            "v5_1_max_gap_seconds": round(float(np.max(gaps)), 3) if len(gaps) else 0,
            "v5_1_mean_gap_seconds": round(float(np.mean(gaps)), 3) if len(gaps) else 0,
            "v5_1_frame_indices": ",".join(str(int(x)) for x in a.sort_values("timestamp_seconds").frame_index),
            "v5_1_timestamps_seconds": ",".join(f"{float(x):.3f}" for x in a.sort_values("timestamp_seconds").timestamp_seconds)
        })
        print(f"\n{video}")
        print(f"  V5.1 contact sheet: {v51_read}/{len(a)} frames read")
        print(f"  Baseline contact sheet: {base_read}/{len(b)} frames read")
        print(f"  V5.1 maximum temporal gap: {rows[-1]['v5_1_max_gap_seconds']}s")
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "experiment7_v5_1_visual_validation_report.csv", index=False)
    summary = {
        "videos_processed": len(report),
        "v5_1_selected_frames": int(report.v5_1_selected.sum()) if len(report) else 0,
        "v5_1_frames_read": int(report.v5_1_frames_read.sum()) if len(report) else 0,
        "baseline_selected_frames": int(report.baseline_selected.sum()) if len(report) else 0,
        "baseline_frames_read": int(report.baseline_frames_read.sum()) if len(report) else 0,
        "all_v5_1_frames_read": bool((report.v5_1_selected == report.v5_1_frames_read).all()) if len(report) else False,
        "all_baseline_frames_read": bool((report.baseline_selected == report.baseline_frames_read).all()) if len(report) else False,
        "note": "Successful frame decoding and contact sheets do not establish semantic ISL coverage; human and signer/expert review remain necessary."
    }
    (OUT / "experiment7_v5_1_visual_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSummary")
    print(json.dumps(summary, indent=2))
    print("\nOutputs:", OUT)
    print("No original files were modified.")

if __name__ == "__main__":
    main()
