#!/usr/bin/env python3
"""Smart Samvada — V5.1 exact-budget correction and fair re-selection."""
from pathlib import Path
import json, math
import numpy as np
import pandas as pd
from config import TRANSITION_EXPERIMENT_DIR, EXPERIMENT7_V5_RESULTS_DIR, EXPERIMENT7_V5_1_RESULTS_DIR

EXP = TRANSITION_EXPERIMENT_DIR
SRC = EXPERIMENT7_V5_RESULTS_DIR
OUT = EXPERIMENT7_V5_1_RESULTS_DIR
SCORES = SRC / "experiment7_v5_frame_scores.csv"
TARGET_FPS, MIN_FRAMES, MAX_FRAMES = 1.5, 8, 60

def select_exact(df):
    df = df.sort_values("timestamp_seconds").reset_index(drop=True).copy()
    n = len(df)
    if n == 0:
        return df.copy(), 0
    duration = max(0.0, float(df.timestamp_seconds.iloc[-1] - df.timestamp_seconds.iloc[0]))
    budget = min(n, int(np.clip(math.ceil(duration * TARGET_FPS) + 1, MIN_FRAMES, MAX_FRAMES)))
    scores = pd.to_numeric(df["combined_transition_score"], errors="coerce").to_numpy(float)
    chosen = []
    # Split ordered analysed frames into exactly 'budget' temporal bins.
    bins = np.array_split(np.arange(n), budget)
    for b, candidates in enumerate(bins):
        if len(candidates) == 0:
            continue
        if b == 0:
            best = 0
        elif b == budget - 1:
            best = n - 1
        else:
            finite = [int(i) for i in candidates if np.isfinite(scores[i])]
            pool = finite if finite else [int(i) for i in candidates]
            best = max(pool, key=lambda i: scores[i] if np.isfinite(scores[i]) else -1.0)
        chosen.append(best)
    # Defensive de-duplication and exact count check.
    chosen = sorted(set(chosen))
    if len(chosen) < budget:
        remaining = [i for i in range(n) if i not in chosen]
        remaining.sort(key=lambda i: scores[i] if np.isfinite(scores[i]) else -1.0, reverse=True)
        chosen.extend(remaining[:budget-len(chosen)])
        chosen = sorted(chosen)
    if len(chosen) > budget:
        raise RuntimeError(f"Selector exceeded budget: {len(chosen)} > {budget}")
    selected = df.iloc[chosen].copy()
    selected["v5_1_selected"] = True
    selected["selection_bin"] = range(len(selected))
    selected["adaptive_budget"] = budget
    return selected, budget

def main():
    if not SCORES.exists():
        raise FileNotFoundError(SCORES)
    OUT.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(SCORES)
    required = {"video","frame_index","timestamp_seconds","combined_transition_score"}
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    all_selected, summaries = [], []
    for video, group in scores.groupby("video", sort=True):
        selected, budget = select_exact(group)
        all_selected.append(selected)
        summaries.append({
            "video": video,
            "analysed_frames": int(len(group)),
            "duration_seconds": round(float(group.timestamp_seconds.max()-group.timestamp_seconds.min()),3),
            "intended_budget": int(budget),
            "actual_selected": int(len(selected)),
            "budget_check": bool(len(selected)==budget),
            "frame_indices": [int(x) for x in selected.frame_index.tolist()],
            "timestamps_seconds": [round(float(x),4) for x in selected.timestamp_seconds.tolist()]
        })
        print(f"\n{video}")
        print(f"  Intended budget: {budget}")
        print(f"  Actual selected: {len(selected)}")
        print(f"  Frames: {selected.frame_index.astype(int).tolist()}")
    result_df = pd.concat(all_selected, ignore_index=True)
    result_df.to_csv(OUT/"experiment7_v5_1_selected_frames.csv", index=False)
    summary = {
        "experiment": "Experiment 7 — V5.1 exact-budget correction",
        "videos": summaries,
        "total_selected": int(len(result_df)),
        "all_budget_checks_passed": all(x["budget_check"] for x in summaries),
        "note": "Reuses V5 frame scores; selects one frame per temporal bin, forcing first and last frames into edge bins. Heuristic, not semantic validation."
    }
    (OUT/"experiment7_v5_1_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("\nV5.1 summary")
    print("------------")
    print("Total selected:",len(result_df))
    print("All budget checks passed:",summary["all_budget_checks_passed"])
    print("Outputs:",OUT)
    print("Original baseline, V4 and V5 files were not modified.")

if __name__=="__main__":
    main()
