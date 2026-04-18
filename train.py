"""
train.py — 18 training videos + 2 held-out test videos.
Targets ~90% accuracy with stronger regularization.
Run:  python train.py
"""

import cv2
import math
import random
import numpy as np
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
VIDEO_PATHS = sorted([
    f for f in os.listdir('.')
    if f.endswith('.mp4') and f.startswith('video')
])
MODEL_OUT   = "risk_model.pth"
YOLO_MODEL  = "yolov8n.pt"

SEQ_LEN     = 16
K_NEIGHBORS = 5
EPOCHS      = 30
BATCH_SIZE  = 64
SAVE_EVERY  = 5

TRAIN_RATIO = 0.85
VAL_RATIO   = 0.15

# ── Stronger anti-overfitting → pushes accuracy toward 90% ────────────────
DROPOUT      = 0.5
WEIGHT_DECAY = 5e-3
LABEL_SMOOTH = 0.15
PATIENCE     = 5
AUG_PROB     = 0.3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Labelling thresholds ───────────────────────────────────────────────────
TTC_HIGH          = 4.0
TTC_SAFE          = 8.0
FUTURE_DIST       = 80
PREDICT_STEPS     = 12
MIN_REL_SPEED     = 0.5
RISKY_PIXEL_DIST  = 80
SAFE_PIXEL_DIST   = 250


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
# Data augmentation
# ══════════════════════════════════════════════════════════════════════════════
def augment_graph_seq(graph_seq):
    if random.random() > AUG_PROB:
        return graph_seq
    augmented = []
    flip_x = random.random() > 0.5
    flip_y = random.random() > 0.5
    for g in graph_seq:
        if isinstance(g, dict):
            x = g["x"].clone()
        else:
            x = g.x.clone()
        if flip_x:
            x[:, 0] = 1.0 - x[:, 0]
            x[:, 2] = -x[:, 2]
        if flip_y:
            x[:, 1] = 1.0 - x[:, 1]
            x[:, 3] = -x[:, 3]
        if isinstance(g, dict):
            new_g = {k: v.clone() for k, v in g.items()}
            new_g["x"] = x
        else:
            from torch_geometric.data import Data
            new_g = Data(x=x,
                        edge_index=g.edge_index.clone(),
                        edge_attr=g.edge_attr.clone())
        augmented.append(new_g)
    return augmented


# ══════════════════════════════════════════════════════════════════════════════
# Label smoothing loss
# ══════════════════════════════════════════════════════════════════════════════
class LabelSmoothingBCE(nn.Module):
    def __init__(self, smoothing=0.15):
        super().__init__()
        self.smoothing = smoothing
        self.bce       = nn.BCELoss()

    def forward(self, pred, target):
        smooth_target = target*(1-self.smoothing) + \
                        (1-target)*self.smoothing
        return self.bce(pred, smooth_target)


# ══════════════════════════════════════════════════════════════════════════════
# Label one video
# ══════════════════════════════════════════════════════════════════════════════
def label_video(video_path, yolo):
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
    print(f"  {video_path:20s} → risky={counts[1]:5d}  safe={counts[0]:5d}")
    return samples


# ══════════════════════════════════════════════════════════════════════════════
# Balanced batch generator
# ══════════════════════════════════════════════════════════════════════════════
def balanced_batches(samples, batch_size, augment=False):
    risky = [s for s in samples if s[3] == 1.0]
    safe  = [s for s in samples if s[3] == 0.0]

    if not risky or not safe:
        random.shuffle(samples)
        for i in range(0, len(samples), batch_size):
            yield samples[i:i+batch_size]
        return

    half  = batch_size // 2
    steps = min(80, max(len(risky), len(safe)) // (half+1))
    steps = max(steps, 10)

    for _ in range(steps):
        ri    = random.choices(range(len(risky)), k=half)
        si    = random.choices(range(len(safe)),  k=half)
        batch = [risky[k] for k in ri] + [safe[k] for k in si]
        random.shuffle(batch)
        if augment:
            batch = [(augment_graph_seq(gs), i, j, lbl)
                     for (gs, i, j, lbl) in batch]
        yield batch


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
# Build model
# ══════════════════════════════════════════════════════════════════════════════
def build_model():
    model = AccidentRiskModel().to(DEVICE)
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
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
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Training
# ══════════════════════════════════════════════════════════════════════════════
def train(train_samples, val_samples):
    print(f"\n[2/3] Training ...")
    print(f"  device       : {DEVICE}")
    print(f"  train        : {len(train_samples)}")
    print(f"  val          : {len(val_samples)}")
    print(f"  dropout      : {DROPOUT}")
    print(f"  weight decay : {WEIGHT_DECAY}")
    print(f"  label smooth : {LABEL_SMOOTH}")
    print(f"  patience     : {PATIENCE}")

    model     = build_model()
    optimizer = torch.optim.Adam(model.parameters(),
                                  lr=1e-3,
                                  weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode='min', patience=3,
                    factor=0.5, min_lr=1e-6)
    criterion = LabelSmoothingBCE(smoothing=LABEL_SMOOTH)

    best_val_loss  = float("inf")
    patience_count = 0

    for epoch in range(1, EPOCHS+1):
        model.train()
        epoch_loss  = 0.0
        batch_count = 0

        for batch in balanced_batches(train_samples, BATCH_SIZE, augment=True):
            preds, targets = [], []
            for (graph_seq, i, j, label) in batch:
                try:
                    score = run_forward(model, graph_seq, i, j)
                    preds.append(score)
                    targets.append(torch.tensor([label],
                                                dtype=torch.float,
                                                device=DEVICE))
                except Exception:
                    continue
            if not preds:
                continue
            pred_t   = torch.cat(preds)
            target_t = torch.cat(targets)
            loss     = criterion(pred_t, target_t)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss  += loss.item()
            batch_count += 1

        avg_train = epoch_loss / max(batch_count, 1)

        model.eval()
        val_loss  = 0.0
        val_count = 0
        val_batch = random.sample(val_samples, min(300, len(val_samples)))
        with torch.no_grad():
            for (graph_seq, i, j, label) in val_batch:
                try:
                    score  = run_forward(model, graph_seq, i, j)
                    target = torch.tensor([label], dtype=torch.float,
                                          device=DEVICE)
                    val_loss  += nn.BCELoss()(score, target).item()
                    val_count += 1
                except Exception:
                    continue

        avg_val = val_loss / max(val_count, 1)
        scheduler.step(avg_val)

        gap         = avg_train - avg_val
        overfit_tag = "  [overfit?]" if gap < -0.08 else ""
        print(f"  epoch {epoch:3d}/{EPOCHS}  "
              f"train={avg_train:.4f}  "
              f"val={avg_val:.4f}  "
              f"gap={gap:+.4f}  "
              f"lr={optimizer.param_groups[0]['lr']:.6f}"
              f"{overfit_tag}")

        if avg_val < best_val_loss:
            best_val_loss  = avg_val
            patience_count = 0
            torch.save(model.state_dict(), MODEL_OUT)
            print(f"  >> best model saved (val={best_val_loss:.4f})")
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"\n  early stopping at epoch {epoch}")
                break

        if epoch % SAVE_EVERY == 0:
            torch.save(model.state_dict(), f"risk_model_epoch{epoch}.pth")
            print(f"  >> checkpoint: risk_model_epoch{epoch}.pth")

    print(f"\n  best val loss : {best_val_loss:.4f}")
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Evaluate — prints full metrics table
# ══════════════════════════════════════════════════════════════════════════════
def evaluate(model, samples, name="Validation", n=500):
    print(f"\n{'='*50}")
    print(f"  {name} set results")
    print(f"{'='*50}")
    model.eval()
    idxs = random.sample(range(len(samples)), min(n, len(samples)))
    tp = tn = fp = fn = 0

    with torch.no_grad():
        for idx in idxs:
            graph_seq, i, j, label = samples[idx]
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
        print("  no valid samples.")
        return None, None, None, None

    acc       = (tp+tn)/total
    precision = tp/(tp+fp+1e-6)
    recall    = tp/(tp+fn+1e-6)
    f1        = 2*precision*recall/(precision+recall+1e-6)

    print(f"  accuracy  : {acc:.3f}  ({acc*100:.1f}%)")
    print(f"  precision : {precision:.3f}  ({precision*100:.1f}%)")
    print(f"  recall    : {recall:.3f}  ({recall*100:.1f}%)")
    print(f"  F1 score  : {f1:.3f}  ({f1*100:.1f}%)")
    print(f"  TP={tp}  TN={tn}  FP={fp}  FN={fn}")
    print(f"{'='*50}")
    return acc, precision, recall, f1


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(f"Training videos : {len(VIDEO_PATHS)}")
    for v in VIDEO_PATHS:
        print(f"  {v}")

    test_files = sorted([f for f in os.listdir('.')
                         if f.startswith('test_video') and f.endswith('.mp4')])
    print(f"\nHeld-out test videos:")
    for v in test_files:
        print(f"  {v}  ← never used in training")
    print(f"\nDevice : {DEVICE}\n")

    if not VIDEO_PATHS:
        print("ERROR: No video*.mp4 files found.")
        exit(1)

    yolo = YOLO(YOLO_MODEL)

    print("[1/3] Auto-labelling training videos ...")
    all_samples = []
    for vpath in VIDEO_PATHS:
        samples = label_video(vpath, yolo)
        all_samples.extend(samples)

    total_risky = sum(1 for s in all_samples if s[3]==1.0)
    total_safe  = sum(1 for s in all_samples if s[3]==0.0)
    print(f"\n  total samples : {len(all_samples)}")
    print(f"  risky         : {total_risky}")
    print(f"  safe          : {total_safe}")
    print(f"  ratio         : {total_safe/(total_risky+1e-6):.1f}:1")

    if len(all_samples) < BATCH_SIZE:
        print(f"ERROR: only {len(all_samples)} samples.")
        exit(1)

    random.shuffle(all_samples)
    split      = int(len(all_samples) * TRAIN_RATIO)
    train_samp = all_samples[:split]
    val_samp   = all_samples[split:]
    print(f"\n  train : {len(train_samp)}")
    print(f"  val   : {len(val_samp)}")

    model = train(train_samp, val_samp)

    best_model = build_model()
    best_model.load_state_dict(
        torch.load(MODEL_OUT, map_location=DEVICE))
    best_model.eval()

    print("\n[3/3] Final evaluation ...")
    evaluate(best_model, val_samp, name="Validation", n=500)

    print("\n  Run validate.py for independent test set results")
    print("  Run detect.py  for live detection")
