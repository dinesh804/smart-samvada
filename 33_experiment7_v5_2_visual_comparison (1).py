#!/usr/bin/env python3
"""Smart Samvada — compare V5.2 and V5.1 selections visually and temporally."""
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
from config import EXPERIMENT7_V5_2_RESULTS_DIR, EXPERIMENT7_V5_1_RESULTS_DIR, LETTER_A_VIDEO_DIR, TRANSITION_EXPERIMENT_DIR

V52_CSV = EXPERIMENT7_V5_2_RESULTS_DIR / "experiment7_v5_2_selected_frames.csv"
V51_CSV = EXPERIMENT7_V5_1_RESULTS_DIR / "experiment7_v5_1_selected_frames.csv"
VIDEO_DIR = LETTER_A_VIDEO_DIR
OUT = TRANSITION_EXPERIMENT_DIR / "experiment7_v5_2_visual_validation"

def find_col(df, names):
    lookup = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]
    raise ValueError(f"Missing column among {names}; available: {list(df.columns)}")

def parse_bool(value):
    """Parse CSV boolean values without treating the string 'False' as True."""
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def standardise(path):
    """Normalise common columns while preserving V5.2 diagnostic fields."""
    df = pd.read_csv(path)
    vc = find_col(df, ["video", "video_name", "filename"])
    fc = find_col(df, ["frame_index", "frame"])
    tc = find_col(df, ["timestamp_seconds", "timestamp", "time"])
    out = pd.DataFrame({
        "video": df[vc].astype(str).map(lambda x: Path(x).name),
        "frame_index": pd.to_numeric(df[fc], errors="coerce"),
        "timestamp_seconds": pd.to_numeric(df[tc], errors="coerce")
    }, index=df.index)
    out = out.dropna(subset=["frame_index", "timestamp_seconds"])

    # The original standardisation step discarded these V5.2-only columns,
    # making the boundary count below always unavailable. Preserve them.
    if "visual_segment_boundary" in df.columns:
        out["visual_segment_boundary"] = df.loc[
            out.index, "visual_segment_boundary"
        ].map(parse_bool)
    if "visual_histogram_change" in df.columns:
        out["visual_histogram_change"] = pd.to_numeric(
            df.loc[out.index, "visual_histogram_change"], errors="coerce"
        )
    if "activity_score" in df.columns:
        out["activity_score"] = pd.to_numeric(
            df.loc[out.index, "activity_score"], errors="coerce"
        )
    return out

def contact_sheet(video_path, rows, output_path, label):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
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
        width = 400
        frame = cv2.resize(frame, (width, int(h * width / w)))
        cv2.rectangle(frame, (0, 0), (width, 50), (0, 0, 0), -1)
        cv2.putText(frame, f"{label} | frame {idx}", (9, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"t={float(row.timestamp_seconds):.2f}s", (9, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 1, cv2.LINE_AA)
        tiles.append(frame)
    cap.release()
    if not tiles:
        raise RuntimeError(f"No frames read for {video_path.name} ({label})")
    cols = 3
    cell_h = max(x.shape[0] for x in tiles)
    nrows = (len(tiles) + cols - 1) // cols
    canvas = np.full((nrows * cell_h, cols * 400, 3), 245, np.uint8)
    for i, tile in enumerate(tiles):
        y, x = (i // cols) * cell_h, (i % cols) * 400
        canvas[y:y+tile.shape[0], x:x+400] = tile
    if not cv2.imwrite(str(output_path), canvas):
        raise RuntimeError(f"Could not write {output_path}")
    return len(tiles)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for p in (V52_CSV, V51_CSV):
        if not p.exists():
            raise FileNotFoundError(p)
    v52 = standardise(V52_CSV)
    v51 = standardise(V51_CSV)
    summaries = []
    for video in sorted(set(v52.video) & set(v51.video)):
        path = VIDEO_DIR / video
        if not path.exists():
            print("WARNING: missing video", path)
            continue
        a = v52[v52.video == video].copy()
        b = v51[v51.video == video].copy()
        a = a.sort_values("timestamp_seconds")
        b = b.sort_values("timestamp_seconds")
        a_gaps = np.diff(a.timestamp_seconds.to_numpy(float))
        b_gaps = np.diff(b.timestamp_seconds.to_numpy(float))
        a_read = contact_sheet(path, a, OUT / f"{Path(video).stem}_V5_2_contact_sheet.jpg", "V5.2")
        b_read = contact_sheet(path, b, OUT / f"{Path(video).stem}_V5_1_contact_sheet.jpg", "V5.1")
        row = {
            "video": video,
            "v5_2_selected": len(a),
            "v5_2_frames_read": a_read,
            "v5_2_max_gap_seconds": round(float(a_gaps.max()), 4) if len(a_gaps) else 0.0,
            "v5_2_mean_gap_seconds": round(float(a_gaps.mean()), 4) if len(a_gaps) else 0.0,
            "v5_1_selected": len(b),
            "v5_1_frames_read": b_read,
            "v5_1_max_gap_seconds": round(float(b_gaps.max()), 4) if len(b_gaps) else 0.0,
            "v5_1_mean_gap_seconds": round(float(b_gaps.mean()), 4) if len(b_gaps) else 0.0,
            "v5_2_boundary_selected": int(a["visual_segment_boundary"].astype(bool).sum())
                if "visual_segment_boundary" in a.columns else None,
        }
        summaries.append(row)
        print(f"\n{video}")
        print(f"  V5.2: {a_read}/{len(a)} read; max gap {row['v5_2_max_gap_seconds']}s")
        print(f"  V5.1: {b_read}/{len(b)} read; max gap {row['v5_1_max_gap_seconds']}s")
    report = pd.DataFrame(summaries)
    report.to_csv(OUT / "experiment7_v5_2_vs_v5_1_report.csv", index=False)
    summary = {
        "videos_processed": len(report),
        "v5_2_frames_read": int(report.v5_2_frames_read.sum()) if len(report) else 0,
        "v5_1_frames_read": int(report.v5_1_frames_read.sum()) if len(report) else 0,
        "all_contact_sheet_frames_read": bool(
            (report.v5_2_selected == report.v5_2_frames_read).all()
            and (report.v5_1_selected == report.v5_1_frames_read).all()
        ) if len(report) else False,
        "note": "This checks frame decoding and temporal gaps; contact-sheet visual review and ISL signer/expert assessment remain necessary."
    }
    (OUT / "experiment7_v5_2_vs_v5_1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSummary")
    print(json.dumps(summary, indent=2))
    print("\nOutput folder:", OUT)
    print("No earlier experiment outputs were modified.")

if __name__ == "__main__":
    main()
