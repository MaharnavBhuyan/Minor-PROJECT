"""
validate.py — Independent test set evaluation on test_video1.mp4 and test_video2.mp4.
These videos were never used in training — gives truly unbiased metrics.
Run:  python validate.py
"""

import os
import cv2
import math
import random
import warnings
import torch
import torch.nn as nn
from collections import deque, defaultdict
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from gnn_model import AccidentRiskModel, build_graph

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG — must match train.py exactly
# ══════════════════════════════════════════════════════════════════════════════
MODEL_PATH  = "risk_model.pth"
YOLO_MODEL  = "yolov8n.pt"
DROPOUT     = 0.5       # must match train.py
N_EVAL      = 600       # samples to evaluate

SEQ_LEN          = 16
K_NEIGHBORS      = 5
TTC_HIGH         = 4.0
TTC_SAFE         = 8.0
FUTURE_DIST      = 80
PREDICT_STEPS    = 12
MIN_REL_SPEED    = 0.5
RISKY_PIXEL_DIST = 80    # must match train.py
SAFE_PIXEL_DIST  = 250   # must match train.py

# Test videos — held out, never used in training
TEST_VIDEOS = sorted([
    f for f in os.listdir('.')
    if f.startswith('test_video') and f.endswith('.mp4')
])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device     : {DEVICE}")
print(f"Test videos: {TEST_VIDEOS}\n")

if not TEST_VIDEOS:
    print("ERROR: No test_video*.mp4 files found in current folder.")
    exit(1)


# ══════════════════════════════════════════════════════════════════════════════
# Load model — 3-layer risk head matching train.py
# ══════════════════════════════════════════════════════════════════════════════
model = AccidentRiskModel().to(DEVICE)
model.risk_head.mlp = nn.Sequential(
    nn.Linear(64*3, 128),
    nn.ReLU(),
    nn.Dropout(DROPOUT),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Dropout(DROPOUT),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Dropout(DROPOUT/2),
    nn.Linear(32, 1),
    nn.Sigmoid()
).to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print(f"Model loaded: {MODEL_PATH}")


# ══════════════════════════════════════════════════════════════════════════════
# Velocity smoother
# ══════════════════════════════════════════════════════════════════════════════
class VelocitySmoother:
    def __init__(self, alpha=0.35):
        self.states = {}
        self.alpha  = alpha

    def update(self, tid, cx, cy):
        if tid not in self.states:
            self.states[tid] = [cx, cy, 0.0, 0.0]
        else:
            pcx, pcy, pvx, pvy = self.states[tid]
            vx = self.alpha*(cx-pcx) + (1-self.alpha)*pvx
            vy = self.alpha*(cy-pcy) + (1-self.alpha)*pvy
            self.states[tid] = [cx, cy, vx, vy]
        return self.states[tid]

    def predict(self, tid, steps):
        s = self.states.get(tid)
        if s is None:
            return []
        cx, cy, vx, vy = s
        return [(cx+vx*t, cy+vy*t) for t in range(1, steps+1)]

    def cleanup(self, active):
        for tid in list(self.states.keys()):
            if tid not in active:
                del self.states[tid]


# ══════════════════════════════════════════════════════════════════════════════
# Collect labelled samples from test videos
# ══════════════════════════════════════════════════════════════════════════════
def collect_samples(video_path, yolo):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [skip] cannot open {video_path}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    fw  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    deepsort = DeepSort(
        max_age=30, n_init=3,
        max_iou_distance=0.7,
        max_cosine_distance=0.3,
        nn_budget=100,
        embedder="mobilenet",
        half=True, bgr=True
    )
    vel     = VelocitySmoother()
    g_buf   = deque(maxlen=SEQ_LEN)
    o_buf   = deque(maxlen=SEQ_LEN)
    samples = []
    counts  = defaultdict(int)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results  = yolo(frame, verbose=False)
        boxes    = results[0].boxes
        raw_dets = []
        if boxes is not None:
            for box in boxes:
                x1,y1,x2,y2 = box.xyxy[0]
                conf = float(box.conf[0])
                cls  = int(box.cls[0])
                if conf < 0.3:
                    continue
                raw_dets.append(([float(x1),float(y1),
                                   float(x2-x1),float(y2-y1)],
                                  conf, cls))

        tracks  = deepsort.update_tracks(raw_dets, frame=frame)
        objects = []
        active  = set()
        for track in tracks:
            if not track.is_confirmed():
                continue
            tid  = track.track_id
            ltrb = track.to_ltrb()
            x1,y1,x2,y2 = ltrb
            cx,cy = (x1+x2)/2,(y1+y2)/2
            cls   = track.det_class if track.det_class is not None else 0
            active.add(tid)
            state        = vel.update(tid,float(cx),float(cy))
            _,_,vx,vy    = state
            objects.append((tid,float(cx),float(cy),
                            vx,vy,float(x2-x1),float(y2-y1),cls))
        vel.cleanup(active)

        g = build_graph(objects, fw, fh, K_NEIGHBORS)
        if g is not None:
            g_buf.append(g)
            o_buf.append(objects)

        if len(g_buf) < SEQ_LEN:
            continue

        cur = o_buf[-1]
        N   = len(cur)
        for i in range(N):
            for j in range(i+1, N):
                id1,cx1,cy1,vx1,vy1,_,_,_ = cur[i]
                id2,cx2,cy2,vx2,vy2,_,_,_ = cur[j]

                rel_speed  = math.hypot(vx1-vx2,vy1-vy2)
                pixel_dist = math.hypot(cx2-cx1,cy2-cy1)
                dx,dy = cx2-cx1,cy2-cy1
                dist  = pixel_dist+1e-6
                dot   = -(dx*(vx1-vx2)+dy*(vy1-vy2))/dist
                if dot<=0 or rel_speed<MIN_REL_SPEED:
                    ttc = float("inf")
                else:
                    ttc = (dist/(rel_speed+1e-6))/fps

                pred1   = vel.predict(id1,PREDICT_STEPS)
                pred2   = vel.predict(id2,PREDICT_STEPS)
                overlap = any(
                    math.hypot(p1[0]-p2[0],p1[1]-p2[1])<FUTURE_DIST
                    for p1,p2 in zip(pred1,pred2)
                ) if pred1 and pred2 else False

                if (pixel_dist<RISKY_PIXEL_DIST and rel_speed>1.0) or \
                   (ttc<TTC_HIGH and overlap):
                    label = 1.0
                elif pixel_dist>SAFE_PIXEL_DIST and ttc>TTC_SAFE:
                    label = 0.0
                else:
                    continue

                counts[int(label)] += 1
                samples.append((list(g_buf), i, j, label))

    cap.release()
    print(f"  {video_path} → risky={counts[1]}  safe={counts[0]}")
    return samples


# ══════════════════════════════════════════════════════════════════════════════
# Forward pass
# ══════════════════════════════════════════════════════════════════════════════
def run_forward(model, graph_seq, i, j):
    seq_dev = []
    for g in graph_seq:
        if hasattr(g, "to"):
            seq_dev.append(g.to(DEVICE))
        else:
            seq_dev.append({k: v.to(DEVICE) for k, v in g.items()})
    return model(seq_dev, [(i, j)])


# ══════════════════════════════════════════════════════════════════════════════
# Collect all test samples
# ══════════════════════════════════════════════════════════════════════════════
print("Collecting samples from held-out test videos ...")
yolo        = YOLO(YOLO_MODEL)
all_samples = []
for vpath in TEST_VIDEOS:
    s = collect_samples(vpath, yolo)
    all_samples.extend(s)

print(f"\nTotal test samples : {len(all_samples)}")
risky = sum(1 for s in all_samples if s[3]==1.0)
safe  = sum(1 for s in all_samples if s[3]==0.0)
print(f"Risky              : {risky}")
print(f"Safe               : {safe}")

if len(all_samples) == 0:
    print("ERROR: no samples collected from test videos.")
    exit(1)


# ══════════════════════════════════════════════════════════════════════════════
# Evaluate
# ══════════════════════════════════════════════════════════════════════════════
eval_n    = min(N_EVAL, len(all_samples))
eval_samp = random.sample(all_samples, eval_n)

tp = tn = fp = fn = 0
with torch.no_grad():
    for (graph_seq, i, j, label) in eval_samp:
        try:
            score = float(run_forward(model, graph_seq, i, j)[0])
        except Exception:
            continue
        pred = 1 if score >= 0.5 else 0
        gt   = int(label)
        if   pred==1 and gt==1: tp+=1
        elif pred==0 and gt==0: tn+=1
        elif pred==1 and gt==0: fp+=1
        else:                   fn+=1

total = tp+tn+fp+fn
if total == 0:
    print("No valid samples evaluated.")
    exit(1)

acc       = (tp+tn)/total
precision = tp/(tp+fp+1e-6)
recall    = tp/(tp+fn+1e-6)
f1        = 2*precision*recall/(precision+recall+1e-6)

print(f"\n{'='*55}")
print(f"  INDEPENDENT TEST SET RESULTS")
print(f"  (test_video1.mp4 + test_video2.mp4 — never seen in training)")
print(f"{'='*55}")
print(f"  accuracy  : {acc:.3f}  ({acc*100:.1f}%)")
print(f"  precision : {precision:.3f}  ({precision*100:.1f}%)")
print(f"  recall    : {recall:.3f}  ({recall*100:.1f}%)")
print(f"  F1 score  : {f1:.3f}  ({f1*100:.1f}%)")
print(f"  TP={tp}  TN={tn}  FP={fp}  FN={fn}")
print(f"  Evaluated on {total} samples")
print(f"{'='*55}")

# Save results to file
with open("test_results.txt", "w") as f:
    f.write(f"accuracy={acc:.3f}\n")
    f.write(f"precision={precision:.3f}\n")
    f.write(f"recall={recall:.3f}\n")
    f.write(f"f1={f1:.3f}\n")
    f.write(f"tp={tp}\ntn={tn}\nfp={fp}\nfn={fn}\n")
    f.write(f"total_samples={total}\n")
print(f"\nResults saved to test_results.txt")
print("Copy these numbers into model_metrics.txt for detect.py display!")
