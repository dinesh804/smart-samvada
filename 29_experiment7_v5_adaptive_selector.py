#!/usr/bin/env python3
"""
Smart Samvada — Experiment 7 V5
Adaptive temporal coverage + landmark transition + motion-aware frame selection.

Run from project root:
    python 29_experiment7_v5_adaptive_selector.py

Reads existing Experiment 7 landmark NPZ files and original frame-analysis CSV.
Writes only to transition_aware_experiment/experiment7_v5_results/.
Does not modify baseline, V4, dataset, or landmark source files.
"""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from config import TRANSITION_EXPERIMENT_DIR, EXPERIMENT7_LANDMARKS_DIR, LETTER_A_METADATA_DIR, EXPERIMENT7_V5_RESULTS_DIR

EXP = TRANSITION_EXPERIMENT_DIR
LANDMARK_ROOT = EXPERIMENT7_LANDMARKS_DIR
MOTION_CSV = LETTER_A_METADATA_DIR / "dynamic_frame_analysis.csv"
OUT = EXPERIMENT7_V5_RESULTS_DIR

TARGET_FPS = 1.5
MIN_FRAMES = 8
MAX_FRAMES = 60
MIN_GAP_SECONDS = 0.30
BIN_SCORE_WEIGHT = 1.0

def robust_scale(values):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    out = np.full(values.shape, np.nan, dtype=float)
    if not finite.any():
        return out
    x = values[finite]
    lo = np.nanpercentile(x, 5)
    hi = np.nanpercentile(x, 95)
    if not np.isfinite(hi) or hi <= lo + 1e-12:
        out[finite] = 0.0
    else:
        out[finite] = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return out

def unit_vector(v):
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    return v / norm

def hand_features(hand):
    """Return wrist-relative shape, centre, and palm normal for one 21x3 hand."""
    if hand.shape != (21, 3) or not np.isfinite(hand[:, :2]).all():
        return None
    xy = hand[:, :2].astype(float)
    wrist = xy[0]
    centered = xy - wrist
    scale = np.linalg.norm(xy[9] - wrist)
    if not np.isfinite(scale) or scale < 1e-5:
        scale = np.linalg.norm(xy[5] - wrist)
    if not np.isfinite(scale) or scale < 1e-5:
        return None
    shape = centered / scale
    centre = np.mean(xy, axis=0)
    # Palm orientation from wrist -> index MCP and wrist -> pinky MCP.
    a = np.array([hand[5, 0] - hand[0, 0], hand[5, 1] - hand[0, 1], hand[5, 2] - hand[0, 2]], dtype=float)
    b = np.array([hand[17, 0] - hand[0, 0], hand[17, 1] - hand[0, 1], hand[17, 2] - hand[0, 2]], dtype=float)
    normal = unit_vector(np.cross(a, b))
    return shape, centre, normal

def angle_between(a, b):
    if a is None or b is None:
        return np.nan
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return float(np.arccos(dot))

def load_motion():
    if not MOTION_CSV.exists():
        raise FileNotFoundError(f"Missing motion analysis CSV: {MOTION_CSV}")
    df = pd.read_csv(MOTION_CSV)
    required = {"video", "frame_index"}
    if not required.issubset(df.columns):
        raise ValueError(f"Motion CSV missing columns: {required - set(df.columns)}")
    df["video"] = df["video"].astype(str).apply(lambda x: Path(x).name)
    return df

def calculate_scores(video_name, npz_path, motion_df):
    with np.load(npz_path, allow_pickle=True) as z:
        frames = z["frame_indices"].astype(int)
        times = z["timestamps_seconds"].astype(float)
        hands = z["hand_landmarks"].astype(float)
        statuses = z["hand_identity_status"].astype(str)
    n = len(frames)
    if not (len(times) == len(hands) == len(statuses) == n):
        raise ValueError(f"Array length mismatch in {npz_path}")

    raw_shape = np.full(n, np.nan)
    raw_speed = np.full(n, np.nan)
    raw_rotation = np.full(n, np.nan)
    raw_interhand = np.full(n, np.nan)
    valid_transition = np.zeros(n, dtype=bool)
    left_present = np.zeros(n, dtype=bool)
    right_present = np.zeros(n, dtype=bool)
    mapped = statuses == "mapped"

    previous = [None, None]
    previous_time = np.nan
    previous_inter = np.nan

    for i in range(n):
        current = [None, None]
        if mapped[i]:
            for h in range(2):
                current[h] = hand_features(hands[i, h])
                if current[h] is not None:
                    if h == 0: left_present[i] = True
                    else: right_present[i] = True

        dt = times[i] - previous_time if np.isfinite(previous_time) else np.nan
        shape_vals, speed_vals, rot_vals = [], [], []
        if np.isfinite(dt) and dt > 0 and dt <= 2.5:
            for h in range(2):
                if current[h] is not None and previous[h] is not None:
                    shape_vals.append(float(np.mean(np.linalg.norm(current[h][0] - previous[h][0], axis=1))))
                    speed_vals.append(float(np.linalg.norm(current[h][1] - previous[h][1]) / dt))
                    rot = angle_between(current[h][2], previous[h][2])
                    if np.isfinite(rot): rot_vals.append(rot)
            if shape_vals: raw_shape[i] = float(np.mean(shape_vals))
            if speed_vals: raw_speed[i] = float(np.mean(speed_vals))
            if rot_vals: raw_rotation[i] = float(np.mean(rot_vals))
            if current[0] is not None and current[1] is not None:
                inter = float(np.linalg.norm(current[0][1] - current[1][1]))
                if np.isfinite(previous_inter):
                    raw_interhand[i] = abs(inter - previous_inter) / dt
                previous_inter = inter
            else:
                previous_inter = np.nan
            valid_transition[i] = bool(shape_vals or speed_vals or rot_vals or np.isfinite(raw_interhand[i]))

        # Keep the most recent valid per-hand feature observation; do not
        # bridge across identity-ambiguous frames.
        if mapped[i]:
            previous = current
            previous_time = times[i]
        else:
            previous = [None, None]
            previous_time = np.nan
            previous_inter = np.nan

    shape_s = robust_scale(raw_shape)
    speed_s = robust_scale(raw_speed)
    rotation_s = robust_scale(raw_rotation)
    inter_s = robust_scale(raw_interhand)

    # Average only available landmark components; no motion-only fallback
    # is used for the landmark score itself.
    components = np.vstack([shape_s, speed_s, rotation_s, inter_s])
    landmark_score = np.full(n, np.nan)
    for i in range(n):
        vals = components[:, i]
        vals = vals[np.isfinite(vals)]
        if len(vals):
            landmark_score[i] = float(np.mean(vals))

    m = motion_df[motion_df["video"] == video_name].copy()
    m["frame_index"] = pd.to_numeric(m["frame_index"], errors="coerce")
    m = m.dropna(subset=["frame_index"]).drop_duplicates("frame_index").set_index("frame_index")
    optical = np.array([m["optical_flow"].get(int(f), np.nan) if "optical_flow" in m else np.nan for f in frames], dtype=float)
    hand_change = np.array([m["hand_change"].get(int(f), np.nan) if "hand_change" in m else np.nan for f in frames], dtype=float)
    motion_opt_s = robust_scale(optical)
    motion_hand_s = robust_scale(hand_change)
    motion_score = np.full(n, np.nan)
    for i in range(n):
        vals = [v for v in (motion_opt_s[i], motion_hand_s[i]) if np.isfinite(v)]
        if vals: motion_score[i] = float(np.mean(vals))

    # Combined score uses landmark evidence when available and motion as a
    # complementary cue. If landmarks are unavailable, motion may still help
    # temporal coverage, but the record is explicitly marked.
    combined = np.full(n, np.nan)
    for i in range(n):
        ls, ms = landmark_score[i], motion_score[i]
        if np.isfinite(ls) and np.isfinite(ms):
            combined[i] = 0.75 * ls + 0.25 * ms
        elif np.isfinite(ls):
            combined[i] = ls
        elif np.isfinite(ms):
            combined[i] = 0.5 * ms
    return pd.DataFrame({
        "video": video_name,
        "frame_index": frames,
        "timestamp_seconds": times,
        "identity_status": statuses,
        "left_available": left_present,
        "right_available": right_present,
        "valid_landmark_transition": valid_transition,
        "shape_change": raw_shape,
        "centre_speed": raw_speed,
        "palm_rotation_rad": raw_rotation,
        "inter_hand_distance_change_per_sec": raw_interhand,
        "landmark_transition_score": landmark_score,
        "motion_score": motion_score,
        "combined_transition_score": combined,
    })

def select_adaptive(df):
    df = df.sort_values("timestamp_seconds").reset_index(drop=True).copy()
    n = len(df)
    if n == 0:
        return df.iloc[0:0].copy(), 0
    start_t = float(df.timestamp_seconds.min())
    end_t = float(df.timestamp_seconds.max())
    duration = max(0.0, end_t - start_t)
    budget = int(np.clip(math.ceil(duration * TARGET_FPS) + 1, MIN_FRAMES, MAX_FRAMES))
    budget = min(budget, n)

    # Temporal bins enforce coverage. Within each bin, choose the strongest
    # candidate; ties prefer the candidate nearest the bin centre.
    edges = np.linspace(start_t, end_t + 1e-9, budget + 1)
    chosen = set()
    scores = df["combined_transition_score"].to_numpy(dtype=float)
    times = df["timestamp_seconds"].to_numpy(dtype=float)
    for b in range(budget):
        lo, hi = edges[b], edges[b + 1]
        candidates = np.where((times >= lo) & (times < hi))[0]
        if len(candidates) == 0:
            continue
        finite = candidates[np.isfinite(scores[candidates])]
        pool = finite if len(finite) else candidates
        centre = (lo + hi) / 2.0
        best = max(pool, key=lambda j: (
            scores[j] if np.isfinite(scores[j]) else -1.0,
            -abs(times[j] - centre)
        ))
        chosen.add(int(best))

    # Ensure exact endpoints are represented.
    chosen.add(0)
    chosen.add(n - 1)

    # Fill any vacancies with high-scoring frames while respecting spacing.
    order = sorted(range(n), key=lambda j: (
        scores[j] if np.isfinite(scores[j]) else -1.0
    ), reverse=True)
    def spacing_ok(idx):
        return all(abs(times[idx] - times[j]) >= MIN_GAP_SECONDS for j in chosen if j != idx)
    for idx in order:
        if len(chosen) >= budget:
            break
        if idx not in chosen and spacing_ok(idx):
            chosen.add(idx)

    # If spacing prevented filling the budget, fill remaining slots by score;
    # temporal bins already guarantee broad coverage.
    for idx in order:
        if len(chosen) >= budget:
            break
        chosen.add(idx)

    selected = df.iloc[sorted(chosen, key=lambda j: times[j])].copy()
    selected["v5_selected"] = True
    selected["selection_reason"] = "temporal_bin_or_transition"
    selected["adaptive_budget"] = budget
    return selected, budget

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    motion = load_motion()
    all_scores, all_selected, summary = [], [], []
    npz_files = sorted(LANDMARK_ROOT.glob("*/hand_landmarks.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No landmark NPZ files found under {LANDMARK_ROOT}")

    for npz_path in npz_files:
        video_name = npz_path.parent.name + ".mp4"
        print(f"\\n{video_name}")
        scores = calculate_scores(video_name, npz_path, motion)
        selected, budget = select_adaptive(scores)
        scores["v5_selected"] = scores["frame_index"].isin(selected["frame_index"])
        all_scores.append(scores)
        all_selected.append(selected)
        duration = float(scores.timestamp_seconds.max() - scores.timestamp_seconds.min()) if len(scores) else 0.0
        valid_landmark = int(scores.landmark_transition_score.notna().sum())
        print(f"  Analysed frames: {len(scores)}")
        print(f"  Duration: {duration:.2f}s")
        print(f"  Valid landmark scores: {valid_landmark}")
        print(f"  Adaptive budget: {budget}")
        print(f"  V5 selected: {selected.frame_index.astype(int).tolist()}")
        summary.append({
            "video": video_name,
            "analysed_frames": int(len(scores)),
            "duration_seconds": round(duration, 3),
            "valid_landmark_scores": valid_landmark,
            "adaptive_budget": int(budget),
            "v5_selected_frames": int(len(selected)),
            "selected_frame_indices": [int(x) for x in selected.frame_index.tolist()],
            "selected_timestamps_seconds": [round(float(x), 4) for x in selected.timestamp_seconds.tolist()],
        })

    scores_df = pd.concat(all_scores, ignore_index=True)
    selected_df = pd.concat(all_selected, ignore_index=True)
    scores_df.to_csv(OUT / "experiment7_v5_frame_scores.csv", index=False)
    selected_df.to_csv(OUT / "experiment7_v5_selected_frames.csv", index=False)
    result = {
        "experiment": "Experiment 7 — V5 adaptive temporal coverage and landmark transition selection",
        "parameters": {
            "target_selection_fps": TARGET_FPS,
            "minimum_frames": MIN_FRAMES,
            "maximum_frames": MAX_FRAMES,
            "minimum_gap_seconds": MIN_GAP_SECONDS,
            "landmark_weight_when_available": 0.75,
            "motion_weight_when_available": 0.25,
            "note": "Heuristic prototype. It is not an ISL semantic recogniser and requires signer/expert validation."
        },
        "videos": summary,
        "total_analysed_frames": int(len(scores_df)),
        "total_v5_selected_frames": int(len(selected_df)),
        "total_valid_landmark_scores": int(scores_df.landmark_transition_score.notna().sum()),
        "note": "Source dataset, original metadata, landmark NPZ files, baseline and V4 results were not modified."
    }
    with open(OUT / "experiment7_v5_summary.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("\\nV5 summary")
    print("-----------")
    print(f"Videos processed: {len(summary)}")
    print(f"Total analysed frames: {len(scores_df)}")
    print(f"Total selected frames: {len(selected_df)}")
    print(f"Outputs: {OUT}")
    print("No original files were modified.")

if __name__ == "__main__":
    main()
