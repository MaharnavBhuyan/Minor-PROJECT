import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from collections import defaultdict
import math

# ----------------------------
# LOAD MODEL + TRACKER
# ----------------------------
model = YOLO("yolov8n.pt")
tracker = DeepSort(max_age=30)

VEHICLE_CLASSES = [2, 3, 5, 7]

# ----------------------------
# STORAGE
# ----------------------------
prev_positions = defaultdict(lambda: None)
velocities = {}

# ----------------------------
# CONFIG
# ----------------------------
CONF_THRESH = 0.4
TRAJ_SCALE = 5
TTC_HIGH = 2.0
TTC_MED = 4.0
TOP_K = 3

# ----------------------------
# VIDEO
# ----------------------------
cap = cv2.VideoCapture("videos/test_video1.mp4")

while True:
    start = cv2.getTickCount()  # FPS start

    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    detections = []

    # ----------------------------
    # YOLO DETECTION
    # ----------------------------
    for r in results:
        for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):

            cls = int(cls)

            if cls in VEHICLE_CLASSES and conf > CONF_THRESH:
                x1, y1, x2, y2 = map(int, box)
                w = x2 - x1
                h = y2 - y1

                detections.append(([x1, y1, w, h], float(conf), "vehicle"))

    # ----------------------------
    # TRACKING
    # ----------------------------
    tracks = tracker.update_tracks(detections, frame=frame)

    positions = {}
    ids = []

    # ----------------------------
    # PROCESS TRACKS
    # ----------------------------
    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, r, b = map(int, track.to_ltrb())

        w = r - l
        h = b - t

        cx = l + w // 2
        cy = t + h // 2

        positions[track_id] = (cx, cy)
        ids.append(track_id)

        # ----------------------------
        # VELOCITY
        # ----------------------------
        if prev_positions[track_id] is not None:
            px, py = prev_positions[track_id]
            vx = cx - px
            vy = cy - py
            velocities[track_id] = (vx, vy)
        else:
            velocities[track_id] = (0, 0)

        prev_positions[track_id] = (cx, cy)

        # ----------------------------
        # DRAW VEHICLE
        # ----------------------------
        cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

        cv2.putText(frame, f"ID {track_id}", (l, t - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # ----------------------------
        # FUTURE TRAJECTORY
        # ----------------------------
        vx, vy = velocities[track_id]
        future_x = int(cx + vx * TRAJ_SCALE)
        future_y = int(cy + vy * TRAJ_SCALE)

        cv2.line(frame, (cx, cy), (future_x, future_y), (255, 0, 0), 2)

    # ----------------------------
    # TTC CALCULATION (IMPROVED)
    # ----------------------------
    ttc_pairs = []

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):

            id1, id2 = ids[i], ids[j]

            if id1 not in positions or id2 not in positions:
                continue

            x1, y1 = positions[id1]
            x2, y2 = positions[id2]

            vx1, vy1 = velocities[id1]
            vx2, vy2 = velocities[id2]

            # Relative velocity
            vx_rel = vx1 - vx2
            vy_rel = vy1 - vy2

            # Relative position
            rx = x2 - x1
            ry = y2 - y1

            # Dot product → check if approaching
            dot = rx * vx_rel + ry * vy_rel

            if dot <= 0:
                continue  # moving away

            distance = math.sqrt(rx * rx + ry * ry)
            v_rel = math.sqrt(vx_rel * vx_rel + vy_rel * vy_rel)

            if v_rel <= 0:
                continue

            ttc = distance / v_rel

            if ttc < TTC_MED:
                ttc_pairs.append((ttc, id1, id2))

    # ----------------------------
    # SORT + TOP K
    # ----------------------------
    ttc_pairs.sort(key=lambda x: x[0])
    ttc_pairs = ttc_pairs[:TOP_K]

    # ----------------------------
    # DRAW RESULTS
    # ----------------------------
    for ttc, id1, id2 in ttc_pairs:

        x1, y1 = positions[id1]
        x2, y2 = positions[id2]

        if ttc < TTC_HIGH:
            color = (0, 0, 255)
            label = "HIGH RISK"
        else:
            color = (0, 255, 255)
            label = "MEDIUM RISK"

        # connection line
        cv2.line(frame, (x1, y1), (x2, y2), color, 2)

        # text position
        mid_x = (x1 + x2) // 2
        mid_y = (y1 + y2) // 2
        text_y = mid_y - 30

        # background
        cv2.rectangle(frame,
                      (mid_x, text_y - 20),
                      (mid_x + 140, text_y + 5),
                      color,
                      -1)

        cv2.putText(frame,
                    f"ID{id1}-{id2} TTC:{ttc:.2f}s",
                    (mid_x + 5, text_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),
                    2)

        cv2.putText(frame,
                    label,
                    (mid_x + 5, text_y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 0),
                    2)

        # ----------------------------
        # COLLISION PREDICTION
        # ----------------------------
        vx1, vy1 = velocities[id1]
        vx2, vy2 = velocities[id2]

        future_x1 = int(x1 + vx1 * TRAJ_SCALE)
        future_y1 = int(y1 + vy1 * TRAJ_SCALE)

        future_x2 = int(x2 + vx2 * TRAJ_SCALE)
        future_y2 = int(y2 + vy2 * TRAJ_SCALE)

        future_dist = math.sqrt((future_x1 - future_x2)**2 + (future_y1 - future_y2)**2)

        if ttc < 3 and future_dist < 50:
            cx_col = (future_x1 + future_x2) // 2
            cy_col = (future_y1 + future_y2) // 2

            cv2.circle(frame, (cx_col, cy_col), 8, (0, 0, 255), -1)
            cv2.putText(frame, "Collision",
                        (cx_col, cy_col),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255), 2)

    # ----------------------------
    # FPS
    # ----------------------------
    end = cv2.getTickCount()
    time_taken = (end - start) / cv2.getTickFrequency()
    fps = 1 / time_taken

    cv2.putText(frame, f"FPS: {fps:.2f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    # ----------------------------
    # DISPLAY
    # ----------------------------
    cv2.imshow("FINAL TTC SYSTEM", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()