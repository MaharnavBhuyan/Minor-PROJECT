"""
detect.py — Accident Risk Detection with live accuracy display.
Run:  python detect.py
Press ESC to quit.
"""
import warnings
warnings.filterwarnings("ignore")
import cv2
import math
import torch
import torch.nn as nn
from collections import defaultdict, deque
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from gnn_model import AccidentRiskModel, build_graph
import os

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
VIDEO_PATH  = "D:\\MINOR PROJECT\\test_video1.mp4"
YOLO_MODEL  = "yolov8n.pt"
MODEL_PATH  = "risk_model.pth"
SEQ_LEN     = 16
K_NEIGHBORS = 5
DROPOUT     = 0.5   # must match train.py

# Fallback rule-based thresholds
MIN_REL_SPEED    = 3.0
TTC_HIGH_RULE    = 1.5
TTC_MED_RULE     = 3.0
FUTURE_DIST_RULE = 40
PREDICT_STEPS_R  = 12

# Display
SCORE_SHOW_THRESH = 0.65
HIGH_RISK_THRESH  = 0.78
MAX_PAIRS_DRAWN   = 3

# Model metrics to display on screen (from your last training run)
MODEL_METRICS = {
    "accuracy" : 0.000,   # will be updated after training
    "precision": 0.000,
    "recall"   : 0.000,
    "f1"       : 0.000,
}


# ══════════════════════════════════════════════════════════════════════════════
# Load metrics from last training if saved
# ══════════════════════════════════════════════════════════════════════════════
METRICS_FILE = "model_metrics.txt"
if os.path.exists(METRICS_FILE):
    try:
        with open(METRICS_FILE, "r") as f:
            for line in f:
                k, v = line.strip().split("=")
                if k in MODEL_METRICS:
                    MODEL_METRICS[k] = float(v)
        print(f"[detect] Loaded metrics from {METRICS_FILE}")
    except Exception:
        pass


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
        return [(int(cx+vx*t), int(cy+vy*t)) for t in range(1, steps+1)]

    def cleanup(self, active):
        for tid in list(self.states.keys()):
            if tid not in active:
                del self.states[tid]


# ══════════════════════════════════════════════════════════════════════════════
# Rule-based fallback
# ══════════════════════════════════════════════════════════════════════════════
def rule_based_score(cx1,cy1,vx1,vy1,cx2,cy2,vx2,vy2,pred1,pred2,fps):
    rel_speed = math.hypot(vx1-vx2,vy1-vy2)
    if rel_speed < MIN_REL_SPEED:
        return 0.0
    dx,dy = cx2-cx1,cy2-cy1
    dist  = math.hypot(dx,dy)+1e-6
    dot   = -(dx*(vx1-vx2)+dy*(vy1-vy2))/dist
    if dot <= 0:
        ttc = float("inf")
    else:
        ttc = (dist/(rel_speed+1e-6))/fps
    overlap = any(
        math.hypot(p1[0]-p2[0],p1[1]-p2[1]) < FUTURE_DIST_RULE
        for p1,p2 in zip(pred1,pred2)
    )
    if ttc < TTC_HIGH_RULE:
        ttc_score = 1.0
    elif ttc < TTC_MED_RULE:
        ttc_score = (TTC_MED_RULE-ttc)/(TTC_MED_RULE-TTC_HIGH_RULE)
    else:
        ttc_score = 0.0
    traj_score = 1.0 if overlap else 0.0
    if ttc_score > 0.3 and traj_score > 0:
        return min(1.0, 0.6*ttc_score+0.4*traj_score)
    elif ttc_score > 0.5:
        return ttc_score*0.45
    elif traj_score > 0:
        return 0.35
    return 0.0


# ══════════════════════════════════════════════════════════════════════════════
# Load GNN model
# ══════════════════════════════════════════════════════════════════════════════
device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
risk_model = None

if os.path.exists(MODEL_PATH):
    try:
        risk_model = AccidentRiskModel().to(device)
        risk_model.risk_head.mlp = nn.Sequential(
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
        ).to(device)
        risk_model.load_state_dict(
            torch.load(MODEL_PATH, map_location=device))
        risk_model.eval()
        print(f"[detect] Model loaded  device={device}")
    except Exception as e:
        print(f"[detect] Could not load model: {e}")
        risk_model = None
else:
    print(f"[detect] {MODEL_PATH} not found — rule-based fallback active.")


# ══════════════════════════════════════════════════════════════════════════════
# Draw metrics panel on frame
# ══════════════════════════════════════════════════════════════════════════════
def draw_metrics_panel(frame, metrics, mode_tag):
    h, w = frame.shape[:2]
    panel_x = w - 220
    panel_y = 10

    # Background box
    cv2.rectangle(frame,
                  (panel_x-8, panel_y-5),
                  (w-8, panel_y+110),
                  (0, 0, 0), -1)
    cv2.rectangle(frame,
                  (panel_x-8, panel_y-5),
                  (w-8, panel_y+110),
                  (80, 80, 80), 1)

    # Title
    cv2.putText(frame, "Model Metrics",
                (panel_x, panel_y+16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # Metrics
    items = [
        ("Accuracy" , metrics["accuracy"],  (100, 220, 100)),
        ("Precision", metrics["precision"], (100, 180, 255)),
        ("Recall"   , metrics["recall"],    (255, 180, 100)),
        ("F1 Score" , metrics["f1"],        (200, 100, 255)),
    ]
    for idx, (label, val, color) in enumerate(items):
        y = panel_y + 38 + idx*18
        cv2.putText(frame, f"{label}:",
                    (panel_x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
        cv2.putText(frame, f"{val:.3f} ({val*100:.1f}%)",
                    (panel_x+72, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

    # Mode tag
    cv2.putText(frame, mode_tag,
                (panel_x, panel_y+108),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)


# ══════════════════════════════════════════════════════════════════════════════
# Main loop
# ══════════════════════════════════════════════════════════════════════════════
yolo = YOLO(YOLO_MODEL)
cap  = cv2.VideoCapture(VIDEO_PATH)
fps  = cap.get(cv2.CAP_PROP_FPS) or 25
fw   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
fh   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

deepsort = DeepSort(
    max_age=30, n_init=3,
    max_iou_distance=0.7,
    max_cosine_distance=0.3,
    nn_budget=100,
    embedder="mobilenet",
    half=True, bgr=True
)

vel_smoother = VelocitySmoother()
graph_buffer = deque(maxlen=SEQ_LEN)
risk_history = defaultdict(lambda: deque(maxlen=8))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results  = yolo(frame, verbose=False)
    boxes_r  = results[0].boxes
    raw_dets = []
    if boxes_r is not None:
        for box in boxes_r:
            x1,y1,x2,y2 = box.xyxy[0]
            conf = float(box.conf[0])
            cls  = int(box.cls[0])
            if conf < 0.3:
                continue
            raw_dets.append((
                [float(x1),float(y1),float(x2-x1),float(y2-y1)],
                conf, cls
            ))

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
        state        = vel_smoother.update(tid,float(cx),float(cy))
        _,_,vx,vy    = state
        objects.append((tid,float(cx),float(cy),
                        vx,vy,float(x2-x1),float(y2-y1),cls))
        cv2.circle(frame,(int(cx),int(cy)),4,(0,200,255),-1)
        cv2.putText(frame,str(tid),(int(cx)+6,int(cy)-6),
                    cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,200,255),1)

    vel_smoother.cleanup(active)

    g = build_graph(objects, fw, fh, K_NEIGHBORS)
    if g is not None:
        graph_buffer.append(g)

    N            = len(objects)
    scored_pairs = []
    use_gnn      = (risk_model is not None and len(graph_buffer) >= 4)

    if N >= 2:
        if use_gnn:
            seq = list(graph_buffer)
            while len(seq) < SEQ_LEN:
                seq.insert(0, seq[0])
            pairs = [(i,j) for i in range(N) for j in range(i+1,N)]
            try:
                with torch.no_grad():
                    seq_dev = []
                    for gg in seq:
                        if hasattr(gg,"to"):
                            seq_dev.append(gg.to(device))
                        else:
                            seq_dev.append(
                                {k:v.to(device) for k,v in gg.items()})
                    raw_scores = risk_model(seq_dev, pairs)
                for k,(i,j) in enumerate(pairs):
                    raw = float(raw_scores[k])
                    key = (min(i,j),max(i,j))
                    risk_history[key].append(raw)
                    smoothed = sum(risk_history[key])/len(risk_history[key])
                    scored_pairs.append((smoothed,i,j))
            except Exception as e:
                print(f"[GNN error] {e}")
                use_gnn = False

        if not use_gnn:
            for i in range(N):
                for j in range(i+1,N):
                    _,cx1,cy1,vx1,vy1,_,_,_ = objects[i]
                    _,cx2,cy2,vx2,vy2,_,_,_ = objects[j]
                    pred1 = vel_smoother.predict(objects[i][0],PREDICT_STEPS_R)
                    pred2 = vel_smoother.predict(objects[j][0],PREDICT_STEPS_R)
                    raw   = rule_based_score(cx1,cy1,vx1,vy1,
                                             cx2,cy2,vx2,vy2,
                                             pred1,pred2,fps)
                    key = (min(i,j),max(i,j))
                    risk_history[key].append(raw)
                    smoothed = sum(risk_history[key])/len(risk_history[key])
                    scored_pairs.append((smoothed,i,j))

    scored_pairs.sort(reverse=True)
    top_pairs    = [p for p in scored_pairs
                    if p[0] >= SCORE_SHOW_THRESH][:MAX_PAIRS_DRAWN]
    highest_risk = scored_pairs[0][0] if scored_pairs else 0.0

    for (score,i,j) in top_pairs:
        cx1,cy1 = int(objects[i][1]),int(objects[i][2])
        cx2,cy2 = int(objects[j][1]),int(objects[j][2])
        if score > HIGH_RISK_THRESH:
            color = (0,0,255)
        elif score > 0.60:
            color = (0,140,255)
        else:
            color = (0,255,255)
        cv2.line(frame,(cx1,cy1),(cx2,cy2),color,max(2,int(score*6)))
        mid_x,mid_y = (cx1+cx2)//2,(cy1+cy2)//2
        cv2.putText(frame,f"{score:.2f}",
                    (mid_x,mid_y-8),
                    cv2.FONT_HERSHEY_SIMPLEX,0.48,color,1)
        if score > 0.60:
            for pt in vel_smoother.predict(objects[i][0],10):
                cv2.circle(frame,pt,2,(200,200,0),-1)
            for pt in vel_smoother.predict(objects[j][0],10):
                cv2.circle(frame,pt,2,(200,200,0),-1)

    # HUD — risk alert
    mode_tag = "GNN+DeepSORT" if use_gnn else "RULES+DeepSORT"
    if highest_risk >= HIGH_RISK_THRESH:
        cv2.rectangle(frame,(10,10),(370,55),(0,0,0),-1)
        cv2.putText(frame,
                    f"HIGH RISK  ({highest_risk:.2f}) [{mode_tag}]",
                    (18,40),cv2.FONT_HERSHEY_SIMPLEX,0.85,(0,0,255),2)
    elif highest_risk >= SCORE_SHOW_THRESH:
        cv2.rectangle(frame,(10,10),(350,55),(0,0,0),-1)
        cv2.putText(frame,
                    f"WARNING  ({highest_risk:.2f}) [{mode_tag}]",
                    (18,40),cv2.FONT_HERSHEY_SIMPLEX,0.85,(0,140,255),2)

    # Metrics panel — top right corner
    draw_metrics_panel(frame, MODEL_METRICS, mode_tag)

    cv2.imshow("Accident Risk Detection", frame)
    if cv2.waitKey(25) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
