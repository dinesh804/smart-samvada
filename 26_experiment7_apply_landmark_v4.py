#!/usr/bin/env python3
"""
Smart Samvada — Experiment 7: apply landmark-aware V4 to five new videos.

For each video's extracted hand-landmark NPZ:
- calculate wrist-relative hand-shape change,
- calculate hand-centre speed,
- estimate palm-normal rotation,
- calculate inter-hand distance change,
- robust-scale valid features within that video,
- create a diagnostic landmark transition score,
- apply V4-style interval coverage + strongest transition + peak selection.

Each video is treated as its own continuous sequence. No transitions are
calculated across videos. Missing/ambiguous hands produce missing feature
values rather than motion-only fallback scores.

Inputs:
  transition_aware_experiment/experiment7_landmarks/<video_stem>/hand_landmarks.npz
  metadata/A/dynamic_frame_selection.csv

Outputs:
  transition_aware_experiment/experiment7_v4_results/

Run from project root:
  python 26_experiment7_apply_landmark_v4.py

This is an experimental geometric heuristic, not semantic ISL recognition.
No original files are modified.
"""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LANDMARK_ROOT = ROOT / "transition_aware_experiment" / "experiment7_landmarks"
BASELINE_CSV = ROOT / "metadata" / "A" / "dynamic_frame_selection.csv"
OUT = ROOT / "transition_aware_experiment" / "experiment7_v4_results"

VIDEO_NAMES = [
    "A-roll.mp4",
    "AC_Adapter.mp4",
    "AC_to_DC_Converter.mp4",
    "A_Line_Dress.mp4",
    "A_Line_Silhouette.mp4",
]

MAX_SELECTED = 8
MIN_ROW_GAP = 2
PEAK_PERCENTILE = 55
NEIGHBOUR_RADIUS = 2

def fail(msg):
    print(f"\nERROR: {msg}")
    sys.exit(1)

def unit(v):
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    return v / norm

def hand_features(hand):
    if hand.shape != (21, 3) or not np.isfinite(hand).all():
        return None
    wrist = hand[0]
    scale = np.linalg.norm(hand[9] - wrist)
    if not np.isfinite(scale) or scale < 1e-5:
        return None
    shape = (hand - wrist) / scale
    centre = np.mean(hand[[0, 5, 9, 13, 17]], axis=0)
    normal = unit(np.cross(hand[5] - wrist, hand[17] - wrist))
    return {"shape": shape, "centre": centre, "normal": normal}

def angle_between(a, b):
    if a is None or b is None:
        return np.nan
    return float(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))

def robust_scale(series):
    values = pd.to_numeric(series, errors="coerce")
    valid = values.dropna()
    if len(valid) < 2:
        return pd.Series(np.nan, index=series.index)
    lo = valid.quantile(0.10)
    hi = valid.quantile(0.90)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return pd.Series(np.nan, index=series.index)
    return ((values - lo) / (hi - lo)).clip(0, 1)

def calculate_video_scores(npz_path, video_name):
    z = np.load(npz_path, allow_pickle=False)
    frame_ids = z["frame_indices"].astype(int)
    times = z["timestamps_seconds"].astype(float)
    hands = z["hand_landmarks"].astype(float)
    identity = z["hand_identity_status"].astype(str)

    order = np.argsort(times, kind="stable")
    frame_ids, times, hands, identity = (
        frame_ids[order], times[order], hands[order], identity[order]
    )

    cached = []
    rows = []
    for i in range(len(frame_ids)):
        left = hand_features(hands[i, 0])
        right = hand_features(hands[i, 1])
        cached.append((left, right))
        rows.append({
            "video": video_name,
            "frame_index": int(frame_ids[i]),
            "timestamp_seconds": float(times[i]),
            "identity_status": identity[i],
            "left_available": left is not None,
            "right_available": right is not None,
            "both_hands_available": left is not None and right is not None,
        })

    df = pd.DataFrame(rows)
    transition_rows = []
    for i in range(len(frame_ids)):
        row = {
            "left_shape_change": np.nan,
            "right_shape_change": np.nan,
            "left_centre_speed": np.nan,
            "right_centre_speed": np.nan,
            "left_palm_rotation_rad": np.nan,
            "right_palm_rotation_rad": np.nan,
            "inter_hand_distance_change_per_sec": np.nan,
            "valid_hand_transition_count": 0,
        }
        if i > 0:
            dt = float(times[i] - times[i - 1])
            prev_l, prev_r = cached[i - 1]
            curr_l, curr_r = cached[i]
            count = 0
            if dt > 0 and prev_l is not None and curr_l is not None:
                row["left_shape_change"] = float(
                    np.linalg.norm(curr_l["shape"] - prev_l["shape"])
                    / np.sqrt(curr_l["shape"].size)
                )
                row["left_centre_speed"] = float(
                    np.linalg.norm(curr_l["centre"] - prev_l["centre"]) / dt
                )
                row["left_palm_rotation_rad"] = angle_between(
                    prev_l["normal"], curr_l["normal"]
                )
                count += 1
            if dt > 0 and prev_r is not None and curr_r is not None:
                row["right_shape_change"] = float(
                    np.linalg.norm(curr_r["shape"] - prev_r["shape"])
                    / np.sqrt(curr_r["shape"].size)
                )
                row["right_centre_speed"] = float(
                    np.linalg.norm(curr_r["centre"] - prev_r["centre"]) / dt
                )
                row["right_palm_rotation_rad"] = angle_between(
                    prev_r["normal"], curr_r["normal"]
                )
                count += 1
            if (
                dt > 0 and prev_l is not None and prev_r is not None
                and curr_l is not None and curr_r is not None
            ):
                d0 = np.linalg.norm(prev_l["centre"] - prev_r["centre"])
                d1 = np.linalg.norm(curr_l["centre"] - curr_r["centre"])
                row["inter_hand_distance_change_per_sec"] = float(abs(d1-d0)/dt)
            row["valid_hand_transition_count"] = count
        transition_rows.append(row)

    trans = pd.DataFrame(transition_rows)
    df = pd.concat([df.reset_index(drop=True), trans], axis=1)

    feature_cols = [
        "left_shape_change", "right_shape_change",
        "left_centre_speed", "right_centre_speed",
        "left_palm_rotation_rad", "right_palm_rotation_rad",
        "inter_hand_distance_change_per_sec"
    ]
    scaled_cols = []
    for col in feature_cols:
        name = col + "_scaled"
        df[name] = robust_scale(df[col])
        scaled_cols.append(name)

    df["landmark_transition_score"] = df[scaled_cols].mean(axis=1, skipna=True)
    df.loc[df[scaled_cols].notna().sum(axis=1) == 0,
           "landmark_transition_score"] = np.nan
    return df

def local_peaks(scores):
    valid = [i for i, x in enumerate(scores) if np.isfinite(x)]
    if not valid:
        return []
    threshold = float(np.nanpercentile(scores, PEAK_PERCENTILE))
    peaks = []
    for pos in valid:
        value = scores[pos]
        if value < threshold:
            continue
        left = [p for p in valid if 0 < pos-p <= NEIGHBOUR_RADIUS]
        right = [p for p in valid if 0 < p-pos <= NEIGHBOUR_RADIUS]
        if value >= max((scores[p] for p in left), default=-np.inf) and \
           value >= max((scores[p] for p in right), default=-np.inf):
            peaks.append(pos)
    return peaks

def select_v4(df):
    df = df.sort_values("timestamp_seconds").reset_index(drop=True).copy()
    n = len(df)
    scores = pd.to_numeric(
        df["landmark_transition_score"], errors="coerce"
    ).to_numpy(float)
    valid = [i for i, x in enumerate(scores) if np.isfinite(x)]
    mandatory = {0, n-1}
    if n >= 5:
        mandatory.add(n//2)
    if not valid:
        chosen = sorted(mandatory)
        return [int(df.loc[i, "frame_index"]) for i in chosen], [], None

    peaks = local_peaks(scores)
    strongest = max(valid, key=lambda i: scores[i])
    chosen = set(mandatory)
    chosen.add(strongest)
    for idx in sorted(peaks, key=lambda i: scores[i], reverse=True):
        if len(chosen) >= MAX_SELECTED:
            break
        if idx not in chosen and all(abs(idx-j) >= MIN_ROW_GAP for j in chosen):
            chosen.add(idx)
    for idx in sorted(valid, key=lambda i: scores[i], reverse=True):
        if len(chosen) >= MAX_SELECTED:
            break
        if idx not in chosen and all(abs(idx-j) >= MIN_ROW_GAP for j in chosen):
            chosen.add(idx)
    selected = sorted(int(df.loc[i, "frame_index"]) for i in chosen)
    peak_frames = sorted(int(df.loc[i, "frame_index"]) for i in peaks)
    strongest_frame = int(df.loc[strongest, "frame_index"])
    return selected, peak_frames, strongest_frame

def main():
    print("Smart Samvada — Experiment 7: apply landmark-aware V4")
    print("-" * 62)
    if not BASELINE_CSV.exists():
        fail(f"Baseline CSV missing: {BASELINE_CSV}")
    baseline = pd.read_csv(BASELINE_CSV)
    if not {"video", "frame_index"}.issubset(baseline.columns):
        fail("Baseline CSV must contain video and frame_index columns.")

    OUT.mkdir(parents=True, exist_ok=True)
    all_details = []
    summaries = []

    for video in VIDEO_NAMES:
        stem = Path(video).stem
        npz_path = LANDMARK_ROOT / stem / "hand_landmarks.npz"
        if not npz_path.exists():
            print(f"\nSKIP {video}: missing extracted NPZ")
            summaries.append({"video": video, "status": "missing_npz"})
            continue

        df = calculate_video_scores(npz_path, video)
        selected, peaks, strongest = select_v4(df)
        selected_set = set(selected)
        df["v4_selected"] = df["frame_index"].astype(int).isin(selected_set)
        df["v4_local_peak"] = df["frame_index"].astype(int).isin(set(peaks))
        df["v4_strongest_transition"] = (
            df["frame_index"].astype(int) == strongest
        )

        baseline_frames = sorted(
            baseline.loc[baseline["video"] == video, "frame_index"]
            .dropna().astype(int).tolist()
        )
        df["baseline_selected"] = df["frame_index"].astype(int).isin(
            set(baseline_frames)
        )
        all_details.append(df)

        mapped = int((df["identity_status"] == "mapped").sum())
        ambiguous = int((df["identity_status"] == "ambiguous_identity").sum())
        no_hands = int((df["identity_status"] == "no_hands").sum())
        valid_scores = int(df["landmark_transition_score"].notna().sum())
        summary = {
            "video": video,
            "status": "completed",
            "analysed_frames": int(len(df)),
            "mapped_identity_frames": mapped,
            "ambiguous_identity_frames": ambiguous,
            "no_hand_frames": no_hands,
            "valid_landmark_score_frames": valid_scores,
            "baseline_selected_count": len(baseline_frames),
            "baseline_selected_frames": baseline_frames,
            "v4_selected_count": len(selected),
            "v4_selected_frames": selected,
            "v4_peak_frames": peaks,
            "strongest_landmark_transition_frame": strongest,
            "note": "Geometric heuristic; not semantic ISL recognition."
        }
        summaries.append(summary)

        print(f"\n{video}")
        print(f"  Analysed frames: {len(df)}")
        print(f"  Valid landmark transition scores: {valid_scores}")
        print(f"  Baseline selected: {len(baseline_frames)}")
        print(f"  V4 selected: {selected}")
        print(f"  Strongest transition frame: {strongest}")

    if all_details:
        details = pd.concat(all_details, ignore_index=True)
        details_path = OUT / "experiment7_v4_frame_scores.csv"
        selected_path = OUT / "experiment7_v4_selected_frames.csv"
        details.to_csv(details_path, index=False)
        details[details["v4_selected"]].to_csv(selected_path, index=False)
    else:
        details_path = None
        selected_path = None

    summary_path = OUT / "experiment7_v4_summary.json"
    summary_path.write_text(json.dumps({
        "experiment": "Experiment 7 — five-video V4 generalisation test",
        "selection_parameters": {
            "max_selected_per_video": MAX_SELECTED,
            "minimum_row_gap": MIN_ROW_GAP,
            "peak_percentile": PEAK_PERCENTILE,
            "neighbour_radius": NEIGHBOUR_RADIUS
        },
        "video_results": summaries,
        "outputs": [str(x) for x in [details_path, selected_path] if x],
        "caution": (
            "Scores are within-video robust-scaled geometric proxies. "
            "Selection counts alone do not establish gesture coverage or "
            "recognition improvement. Review videos and seek ISL-expert labels."
        )
    }, indent=2), encoding="utf-8")

    print("\nExperiment 7 V4 summary")
    for item in summaries:
        if item.get("status") == "completed":
            print(
                f"{item['video']}: valid scores={item['valid_landmark_score_frames']}, "
                f"baseline={item['baseline_selected_count']}, "
                f"V4={item['v4_selected_count']}"
            )
        else:
            print(f"{item['video']}: {item['status']}")
    print(f"\nSummary: {summary_path}")
    print("Original source files and earlier experiment reports were not modified.")

if __name__ == "__main__":
    main()
