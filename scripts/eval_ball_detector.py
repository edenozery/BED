#!/usr/bin/env python3
"""Evaluate the ball detector against ground-truth boxes.

Answers "where do we stand" for detection, and is the tool that revealed tiling was
halving F1. Run it before changing any detection default.

    python3 scripts/eval_ball_detector.py

Reports precision/recall/F1 at several confidence thresholds, with and without
tiling, plus mean IoU of matched boxes. A prediction counts as a true positive when
it overlaps an unclaimed ground-truth box at IoU >= 0.5.

Note there is NO equivalent for tracking: the repo has no ground-truth ball
trajectories over video, so tracking quality is currently unmeasured.
"""
import glob, numpy as np, cv2
from pathlib import Path
from bed.common.geometry import iou
from bed.detection.ball import BallDetector

D = Path('datasets/ball/big_NBA_Basketball_dataset.v10i.yolov8/test')
imgs = sorted(glob.glob(str(D/'images'/'*.jpg')))

def gt_boxes(img_path, w, h):
    lp = D/'labels'/(Path(img_path).stem + '.txt')
    out=[]
    if lp.exists():
        for line in lp.read_text().split('\n'):
            p=line.split()
            if len(p)>=5:
                _,cx,cy,bw,bh = p[:5]
                cx,cy,bw,bh = float(cx)*w, float(cy)*h, float(bw)*w, float(bh)*h
                out.append((cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2))
    return out

for tiled in (False, True):
    det = BallDetector(tiled=tiled, conf_threshold=0.10)
    rows={t:[0,0,0] for t in (0.10,0.25,0.50)}   # tp, fp, fn
    ious=[]
    for ip in imgs:
        im = cv2.imread(ip); h,w = im.shape[:2]
        gts = gt_boxes(ip, w, h)
        preds = sorted(det.detect(im), key=lambda d:-d.conf)
        for thr,(acc) in rows.items():
            p=[d for d in preds if d.conf>=thr]
            used=set(); tp=0
            for d in p:
                best,bi=0,-1
                for i,g in enumerate(gts):
                    if i in used: continue
                    v=iou(d.bbox,g)
                    if v>best: best,bi=v,i
                if best>=0.5: tp+=1; used.add(bi); 
                if thr==0.25 and best>0: ious.append(best)
            acc[0]+=tp; acc[1]+=len(p)-tp; acc[2]+=len(gts)-tp
    print(f"--- tiled={tiled} ---")
    for thr,(tp,fp,fn) in rows.items():
        prec = tp/(tp+fp) if tp+fp else 0; rec = tp/(tp+fn) if tp+fn else 0
        f1 = 2*prec*rec/(prec+rec) if prec+rec else 0
        print(f"  conf>={thr:.2f}: P={prec:.3f} R={rec:.3f} F1={f1:.3f}  (tp={tp} fp={fp} fn={fn})")
    if ious: print(f"  mean IoU of matched boxes: {np.mean(ious):.3f}")
