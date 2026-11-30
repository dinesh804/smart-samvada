#!/usr/bin/env python3
"""
Smart Samvada — Experiment 7 V5.2
Activity-aware, hand-configuration novelty and scene/segment-boundary-aware selection.

Reads V5 score CSV and original videos/landmark NPZ files.
Writes only to transition_aware_experiment/experiment7_v5_2_results/.
"""
from pathlib import Path
import json, math
import cv2
import numpy as np
import pandas as pd
from config import EXPERIMENT7_V5_RESULTS_DIR, EXPERIMENT7_LANDMARKS_DIR, LETTER_A_VIDEO_DIR, EXPERIMENT7_V5_2_RESULTS_DIR

SCORES_CSV = EXPERIMENT7_V5_RESULTS_DIR / "experiment7_v5_frame_scores.csv"
LANDMARK_ROOT = EXPERIMENT7_LANDMARKS_DIR
VIDEO_ROOT = LETTER_A_VIDEO_DIR
OUT = EXPERIMENT7_V5_2_RESULTS_DIR

TARGET_FPS = 1.5
MIN_FRAMES = 8
MAX_FRAMES = 60
MIN_GAP_SECONDS = 0.30
STATIC_ACTIVITY_FLOOR = 0.12
NOVELTY_WEIGHT = 0.30
ACTIVITY_WEIGHT = 0.20
TRANSITION_WEIGHT = 0.50
SCENE_CUT_THRESHOLD = 0.48

def robust_scale(values):
    x = np.asarray(values, dtype=float)
    out = np.full(x.shape, np.nan)
    valid = np.isfinite(x)
    if not valid.any(): return out
    lo, hi = np.nanpercentile(x[valid], [5, 95])
    out[valid] = 0.0 if hi <= lo + 1e-12 else np.clip((x[valid]-lo)/(hi-lo),0,1)
    return out

def descriptor(hand):
    if hand.shape != (21,3) or not np.isfinite(hand[:,:2]).all():
        return None
    xy = hand[:,:2].astype(float)
    wrist = xy[0]
    scale = np.linalg.norm(xy[9]-wrist)
    if not np.isfinite(scale) or scale < 1e-5:
        scale = np.linalg.norm(xy[5]-wrist)
    if not np.isfinite(scale) or scale < 1e-5: return None
    return ((xy-wrist)/scale).reshape(-1)

def frame_descriptors(npz_path):
    with np.load(npz_path, allow_pickle=True) as z:
        frames = z["frame_indices"].astype(int)
        hands = z["hand_landmarks"].astype(float)
        status = z["hand_identity_status"].astype(str)
    result = {}
    for i, frame in enumerate(frames):
        if status[i] != "mapped": 
            result[int(frame)] = None
            continue
        parts=[]
        for h in range(2):
            d=descriptor(hands[i,h])
            if d is not None: parts.append(d)
        result[int(frame)] = np.concatenate(parts) if parts else None
    return result

def visual_segment_scores(video_path, frame_indices):
    cap=cv2.VideoCapture(str(video_path))
    if not cap.isOpened(): raise RuntimeError(f"Cannot open {video_path}")
    scores={}
    previous=None
    for frame_idx in sorted(set(int(x) for x in frame_indices)):
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame_idx)
        ok,frame=cap.read()
        if not ok: continue
        small=cv2.resize(frame,(160,90))
        hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
        hist=cv2.calcHist([hsv],[0,1],None,[24,16],[0,180,0,256])
        cv2.normalize(hist,hist)
        if previous is not None:
            scores[frame_idx]=float(cv2.compareHist(previous,hist,cv2.HISTCMP_BHATTACHARYYA))
        else:
            scores[frame_idx]=0.0
        previous=hist
    cap.release()
    return scores

def select_video(df, descriptors, cuts):
    df=df.sort_values("timestamp_seconds").reset_index(drop=True).copy()
    n=len(df)
    if n==0:return df.copy(),0
    times=df.timestamp_seconds.to_numpy(float)
    duration=max(0.0,float(times[-1]-times[0]))
    budget=min(n,int(np.clip(math.ceil(duration*TARGET_FPS)+1,MIN_FRAMES,MAX_FRAMES)))
    trans=robust_scale(df.combined_transition_score.to_numpy(float))
    motion=robust_scale(df.motion_score.to_numpy(float))
    activity=np.zeros(n)
    for i in range(n):
        vals=[v for v in (trans[i],motion[i]) if np.isfinite(v)]
        activity[i]=float(np.mean(vals)) if vals else 0.0
    # A frame is a candidate if active, at a visual segment boundary, or an endpoint.
    frames=df.frame_index.astype(int).to_numpy()
    cut_score=np.array([cuts.get(int(f),0.0) for f in frames],float)
    boundary=cut_score>=SCENE_CUT_THRESHOLD
    novelty=np.zeros(n)
    valid_desc=[descriptors.get(int(f)) for f in frames]
    selected=[]
    # First and last are always retained. Add detected visual boundaries.
    forced={0,n-1}
    forced.update(int(i) for i in np.where(boundary)[0])
    # Avoid forcing too many boundaries; if excessive, keep strongest cut scores.
    if len(forced)>budget:
        interior=sorted([i for i in forced if i not in (0,n-1)],key=lambda i:cut_score[i],reverse=True)
        forced={0,n-1,*interior[:max(0,budget-2)]}
    selected=sorted(forced)

    def novelty_for(i):
        d=valid_desc[i]
        if d is None:return 0.0
        distances=[]
        for j in selected:
            other=valid_desc[j]
            if other is not None and len(other)==len(d):
                distances.append(float(np.mean(np.abs(d-other))))
        return min(1.0,min(distances)) if distances else 1.0

    while len(selected)<budget:
        candidates=[]
        for i in range(n):
            if i in selected:continue
            if any(abs(times[i]-times[j])<MIN_GAP_SECONDS for j in selected):continue
            nov=novelty_for(i)
            # Suppress prolonged static/rest frames unless needed for coverage.
            act=activity[i]
            if act<STATIC_ACTIVITY_FLOOR and nov<0.20 and not boundary[i]:
                continue
            score=(TRANSITION_WEIGHT*(trans[i] if np.isfinite(trans[i]) else 0.0)
                  +ACTIVITY_WEIGHT*act+NOVELTY_WEIGHT*nov
                  +0.35*min(1.0,cut_score[i]))
            candidates.append((score,i))
        if not candidates:break
        _,best=max(candidates)
        selected.append(best)
        selected.sort()

    # Fill any remaining budget slots with temporally distributed unselected frames.
    if len(selected)<budget:
        remaining=[i for i in range(n) if i not in selected]
        for i in np.linspace(0,len(remaining)-1,budget-len(selected),dtype=int):
            if remaining: selected.append(remaining[int(i)])
        selected=sorted(set(selected))
    if len(selected)!=budget:
        raise RuntimeError(f"Exact budget failed: {len(selected)} != {budget}")

    out=df.iloc[selected].copy()
    out["v5_2_selected"]=True
    out["visual_segment_boundary"]=[bool(boundary[i]) for i in selected]
    out["visual_histogram_change"]=[float(cut_score[i]) for i in selected]
    out["activity_score"]=[float(activity[i]) for i in selected]
    out["hand_shape_descriptor_available"]=[valid_desc[i] is not None for i in selected]
    out["adaptive_budget"]=budget
    return out,budget

def main():
    if not SCORES_CSV.exists():raise FileNotFoundError(SCORES_CSV)
    OUT.mkdir(parents=True,exist_ok=True)
    scores=pd.read_csv(SCORES_CSV)
    all_scores=[];all_selected=[];summaries=[]
    for video,group in scores.groupby("video",sort=True):
        stem=Path(video).stem
        npz=LANDMARK_ROOT/stem/"hand_landmarks.npz"
        vid=VIDEO_ROOT/video
        if not npz.exists() or not vid.exists():
            print(f"SKIP {video}: missing video or NPZ");continue
        desc=frame_descriptors(npz)
        cuts=visual_segment_scores(vid,group.frame_index)
        selected,budget=select_video(group,desc,cuts)
        g=group.copy()
        g["v5_2_selected"]=g.frame_index.astype(int).isin(selected.frame_index.astype(int))
        all_scores.append(g);all_selected.append(selected)
        print(f"\n{video}")
        print(f"  Analysed frames: {len(group)}")
        print(f"  Adaptive budget: {budget}")
        print(f"  Selected: {selected.frame_index.astype(int).tolist()}")
        print(f"  Visual segment boundaries selected: {int(selected.visual_segment_boundary.sum())}")
        summaries.append({
            "video":video,"analysed_frames":int(len(group)),
            "adaptive_budget":int(budget),"selected_frames":int(len(selected)),
            "selected_frame_indices":[int(x) for x in selected.frame_index],
            "selected_timestamps_seconds":[round(float(x),4) for x in selected.timestamp_seconds],
            "selected_visual_boundaries":int(selected.visual_segment_boundary.sum()),
            "budget_check":bool(len(selected)==budget)
        })
    if not all_selected:raise RuntimeError("No videos processed.")
    score_out=pd.concat(all_scores,ignore_index=True)
    selected_out=pd.concat(all_selected,ignore_index=True)
    score_out.to_csv(OUT/"experiment7_v5_2_frame_scores.csv",index=False)
    selected_out.to_csv(OUT/"experiment7_v5_2_selected_frames.csv",index=False)
    summary={
        "experiment":"Experiment 7 — V5.2 activity, novelty and visual-boundary-aware selection",
        "parameters":{"target_fps":TARGET_FPS,"min_frames":MIN_FRAMES,"max_frames":MAX_FRAMES,
          "min_gap_seconds":MIN_GAP_SECONDS,"scene_cut_threshold":SCENE_CUT_THRESHOLD,
          "note":"Heuristic visual histogram change is not identity recognition; hand-shape novelty is based on normalized landmark descriptors."},
        "videos":summaries,"total_selected_frames":int(len(selected_out)),
        "all_budget_checks_passed":all(x["budget_check"] for x in summaries),
        "note":"Experimental candidate only. Requires contact-sheet review and ISL signer/expert validation."
    }
    (OUT/"experiment7_v5_2_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("\nV5.2 summary")
    print("Videos:",len(summaries)," Selected:",len(selected_out))
    print("All budgets passed:",summary["all_budget_checks_passed"])
    print("Output:",OUT)
    print("No original files or earlier experiment outputs were modified.")

if __name__=="__main__":main()
