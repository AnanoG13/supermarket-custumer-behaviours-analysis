# Google Colab dependency install:
# !pip install ultralytics opencv-python-headless pandas openpyxl torch

import json
import os
import random
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

# Input and output paths
VIDEO_DIR = Path("data/videos")            # source .mp4 CCTV clips
SHELF_PHOTOS_DIR = Path("data/shelf_photos")  # optional .jpg/.png shelf snapshots
ZONES_CONFIG = Path("configs/zones.json")  # optional aisle and shelf coordinates
OUTPUT_DIR = Path("outputs")
DB_PATH = OUTPUT_DIR / "capstone2.db"
EXCEL_PATH = OUTPUT_DIR / "reports" / "supermarketanaysis.xlsx"

# Model weights and detection parameters
PERSON_MODEL_PATH = "yolov8n.pt"
SHELF_MODEL_PATH = "yolov8n.pt"  # replace with custom shelf weights if available
TARGET_FPS = 15
IMG_SIZE = 640
CONF_THRES = 0.15
NMS_IOU = 0.70

OCCLUSION_IOU = 0.12
EMA_ALPHA = 0.40
OOS_OPEN_PCT = 0.55
OOS_CLOSE_PCT = 0.35
OOS_PERSIST_SEC = 1.2
STAFF_DIST_PX = 80
STAFF_HOLD_SEC = 2.0

TOUCH_MIN_FRAMES = 8
RETURN_WINDOW_FRAMES = 45  # 3.0s return window at 15 fps
HESITATION_SEC = 2.5
SEED = 42


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_folders():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    SHELF_PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
    ZONES_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "reports").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "heatmaps").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "videos").mkdir(parents=True, exist_ok=True)


def load_zones(path):
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    # Default empty layout; add pixel coordinates for the target camera view
    return {
        "aisles": {
            # "Aisle_1": [[100, 120], [540, 120], [540, 580], [100, 580]]
        },
        "shelves": {
            # "Shelf_1": [40, 80, 260, 420]
        },
    }


def init_db(db_path):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS visits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT,
            track_id INTEGER,
            start_frame INTEGER,
            end_frame INTEGER,
            dwell_sec REAL
        );
        CREATE TABLE IF NOT EXISTS section_interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT,
            track_id INTEGER,
            zone TEXT,
            action TEXT,
            frame INTEGER,
            duration_sec REAL
        );
        CREATE TABLE IF NOT EXISTS no_pickup_visits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT,
            track_id INTEGER,
            zone TEXT,
            dwell_sec REAL
        );
        CREATE TABLE IF NOT EXISTS track_points (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT,
            frame INTEGER,
            track_id INTEGER,
            x REAL,
            y REAL,
            aisle TEXT
        );
        CREATE TABLE IF NOT EXISTS aisle_occupancy (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT,
            frame INTEGER,
            aisle TEXT,
            count INTEGER,
            level TEXT
        );
        CREATE TABLE IF NOT EXISTS stock_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT,
            frame INTEGER,
            zone TEXT,
            empty_ratio REAL,
            occluded INTEGER
        );
        CREATE TABLE IF NOT EXISTS stock_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT,
            zone TEXT,
            opened_frame INTEGER,
            closed_frame INTEGER,
            status TEXT
        );
        CREATE TABLE IF NOT EXISTS restock_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT,
            zone TEXT,
            frame INTEGER
        );
        CREATE TABLE IF NOT EXISTS shelf_audits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            product_count INTEGER,
            empty_gaps INTEGER,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS shelf_audit_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            audit_id INTEGER REFERENCES shelf_audits(id),
            label TEXT,
            conf REAL,
            x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER
        );
        """
    )
    conn.commit()
    return conn


face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def blur_faces_in_ram(frame, person_boxes):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = frame.shape[:2]
    for x1, y1, x2, y2 in person_boxes:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        roi_gray = gray[y1:y2, x1:x2]
        faces = face_cascade.detectMultiScale(roi_gray, 1.15, 4, minSize=(16, 16))
        if len(faces) > 0:
            for fx, fy, fw, fh in faces:
                sub = frame[y1 + fy : y1 + fy + fh, x1 + fx : x1 + fx + fw]
                if sub.size > 0:
                    frame[y1 + fy : y1 + fy + fh, x1 + fx : x1 + fx + fw] = cv2.GaussianBlur(
                        sub, (31, 31), 10
                    )
        else:
            # Fallback: redact the upper 35% of the person box on tilted or top-down views
            hy2 = y1 + max(12, int((y2 - y1) * 0.35))
            sub = frame[y1:hy2, x1:x2]
            if sub.size > 0:
                frame[y1:hy2, x1:x2] = cv2.GaussianBlur(sub, (31, 31), 10)
    return frame


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def box_dist(a, b):
    cx1, cy1 = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    cx2, cy2 = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    return float(np.hypot(cx1 - cx2, cy1 - cy2))


def estimate_empty_ratio(frame, shelf_box, shelf_model):
    x1, y1, x2, y2 = shelf_box
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    res = shelf_model.predict(crop, conf=CONF_THRES, iou=NMS_IOU, verbose=False)[0]
    area = max(1, (x2 - x1) * (y2 - y1))
    if res.boxes is not None and len(res.boxes) > 0:
        covered = 0
        for bx1, by1, bx2, by2 in res.boxes.xyxy.cpu().numpy():
            covered += max(0, (bx2 - bx1) * (by2 - by1))
        return float(np.clip(1.0 - covered / area, 0.0, 1.0))

    # Fall back to edge density if the detector returns no boxes on an empty shelf
    edges = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 60, 150)
    edge_density = float(np.mean(edges > 0))
    return 1.0 if edge_density < 0.04 else 0.5


def crowd_level(n):
    if n <= 1:
        return "Quiet"
    if n <= 4:
        return "Moderate"
    return "Busy"


class ShelfTracker:
    def __init__(self, zone_names):
        self.consec = {z: 0 for z in zone_names}
        self.active = {z: False for z in zone_names}
        self.ret_cd = {z: 0 for z in zone_names}
        self.dwell = {z: 0 for z in zone_names}
        self.picked = {z: False for z in zone_names}

    def step(self, hits):
        events = []
        for z in self.consec:
            if z in hits:
                self.consec[z] += 1
                self.dwell[z] += 1
                if self.ret_cd[z] > 0:
                    events.append((z, "put_back"))
                    self.ret_cd[z] = 0
                if self.consec[z] == TOUCH_MIN_FRAMES:
                    events.append((z, "pickup"))
                    self.active[z] = True
                    self.picked[z] = True
            else:
                if self.active[z]:
                    self.ret_cd[z] = RETURN_WINDOW_FRAMES
                    self.active[z] = False
                if self.dwell[z] >= int(HESITATION_SEC * TARGET_FPS) and not self.picked[z]:
                    events.append((z, "hesitation"))
                self.consec[z] = 0
                self.dwell[z] = 0
                self.picked[z] = False
                if self.ret_cd[z] > 0:
                    self.ret_cd[z] -= 1
        return events


class StockMonitor:
    def __init__(self, zone_names):
        self.ema = {z: 0.0 for z in zone_names}
        self.gap_sec = {z: 0.0 for z in zone_names}
        self.alert_open = {z: False for z in zone_names}
        self.staff_sec = {z: 0.0 for z in zone_names}

    def step(self, zone, empty_ratio, occluded, staff_near, dt):
        if occluded:
            return None
        self.ema[zone] = (1.0 - EMA_ALPHA) * self.ema[zone] + EMA_ALPHA * empty_ratio
        if self.ema[zone] > OOS_OPEN_PCT:
            self.gap_sec[zone] += dt
        else:
            self.gap_sec[zone] = 0.0

        if staff_near:
            self.staff_sec[zone] += dt
        else:
            self.staff_sec[zone] = 0.0

        if not self.alert_open[zone] and self.gap_sec[zone] >= OOS_PERSIST_SEC:
            self.alert_open[zone] = True
            return "open_alert"

        if self.alert_open[zone] and self.ema[zone] <= OOS_CLOSE_PCT:
            self.alert_open[zone] = False
            if self.staff_sec[zone] >= STAFF_HOLD_SEC:
                return "restocked"
            return "close_alert"
        return None


def save_heatmap(base_frame, points, out_path):
    h, w = base_frame.shape[:2]
    acc = np.zeros((h, w), dtype=np.float32)
    for x, y in points:
        ix, iy = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
        cv2.circle(acc, (ix, iy), 22, 1.0, -1)
    if acc.max() > 0:
        acc = cv2.GaussianBlur(acc, (51, 51), 0)
        norm = np.uint8(255 * acc / acc.max())
        color_map = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        blended = cv2.addWeighted(base_frame, 0.55, color_map, 0.45, 0)
    else:
        blended = base_frame
    cv2.imwrite(str(out_path), blended)


def process_video(video_path, person_model, shelf_model, zones, conn):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open {video_path}")
        return

    src_fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    step_every = max(1, int(round(src_fps / TARGET_FPS)))
    dt = 1.0 / TARGET_FPS

    aisles = {k: np.array(v, dtype=np.int32) for k, v in zones.get("aisles", {}).items()}
    shelves = zones.get("shelves", {})
    shelf_fsm = {}
    stock_mon = StockMonitor(list(shelves.keys()))
    visit_span = {}
    open_alert_ids = {}
    heat_points = []
    first_blurred = None

    frame_i = 0
    proc_i = 0
    vname = video_path.name

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_i % step_every != 0:
            frame_i += 1
            continue

        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        res = person_model.track(
            frame,
            persist=True,
            classes=[0],  # restrict detections to COCO person class only
            conf=CONF_THRES,
            iou=NMS_IOU,
            imgsz=IMG_SIZE,
            tracker="bytetrack.yaml",
            verbose=False,
        )[0]

        tracks = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            ids = (
                res.boxes.id.cpu().numpy().astype(int)
                if res.boxes.id is not None
                else np.arange(len(xyxy))
            )
            for b, tid in zip(xyxy, ids):
                tracks.append((int(tid), [int(v) for v in b]))

        person_boxes = [b for _, b in tracks]
        frame = blur_faces_in_ram(frame, person_boxes)
        if first_blurred is None:
            first_blurred = frame.copy()

        aisle_counts = {a: 0 for a in aisles}
        for tid, box in tracks:
            fx, fy = (box[0] + box[2]) / 2.0, float(box[3])
            heat_points.append((fx, fy))

            if tid not in visit_span:
                visit_span[tid] = [proc_i, proc_i]
            else:
                visit_span[tid][1] = proc_i

            cur_aisle = "Unassigned"
            for aname, poly in aisles.items():
                if cv2.pointPolygonTest(poly, (fx, fy), False) >= 0:
                    cur_aisle = aname
                    aisle_counts[aname] += 1
                    break

            conn.execute(
                "INSERT INTO track_points (video, frame, track_id, x, y, aisle) VALUES (?, ?, ?, ?, ?, ?)",
                (vname, proc_i, tid, fx, fy, cur_aisle),
            )

            if shelves:
                fsm = shelf_fsm.setdefault(tid, ShelfTracker(list(shelves.keys())))
                hits = {z for z, sbox in shelves.items() if box_iou(box, sbox) > 0.02}
                for z, ev in fsm.step(hits):
                    if ev == "hesitation":
                        conn.execute(
                            "INSERT INTO no_pickup_visits (video, track_id, zone, dwell_sec) VALUES (?, ?, ?, ?)",
                            (vname, tid, z, HESITATION_SEC),
                        )
                    else:
                        conn.execute(
                            "INSERT INTO section_interactions (video, track_id, zone, action, frame, duration_sec) VALUES (?, ?, ?, ?, ?, ?)",
                            (vname, tid, z, ev, proc_i, TOUCH_MIN_FRAMES * dt),
                        )

        for aname, cnt in aisle_counts.items():
            conn.execute(
                "INSERT INTO aisle_occupancy (video, frame, aisle, count, level) VALUES (?, ?, ?, ?, ?)",
                (vname, proc_i, aname, cnt, crowd_level(cnt)),
            )

        for z, sbox in shelves.items():
            occluded = any(box_iou(pbox, sbox) >= OCCLUSION_IOU for pbox in person_boxes)
            staff_near = any(box_dist(pbox, sbox) <= STAFF_DIST_PX for pbox in person_boxes)
            empty_ratio = 0.0 if occluded else estimate_empty_ratio(frame, sbox, shelf_model)
            conn.execute(
                "INSERT INTO stock_snapshots (video, frame, zone, empty_ratio, occluded) VALUES (?, ?, ?, ?, ?)",
                (vname, proc_i, z, empty_ratio, int(occluded)),
            )
            state = stock_mon.step(z, empty_ratio, occluded, staff_near, dt)
            if state == "open_alert":
                cur = conn.execute(
                    "INSERT INTO stock_alerts (video, zone, opened_frame, closed_frame, status) VALUES (?, ?, ?, NULL, 'OPEN')",
                    (vname, z, proc_i),
                )
                open_alert_ids[z] = cur.lastrowid
            elif state in ("close_alert", "restocked"):
                aid = open_alert_ids.pop(z, None)
                if aid:
                    conn.execute(
                        "UPDATE stock_alerts SET closed_frame = ?, status = 'CLOSED' WHERE id = ?",
                        (proc_i, aid),
                    )
                if state == "restocked":
                    conn.execute(
                        "INSERT INTO restock_events (video, zone, frame) VALUES (?, ?, ?)",
                        (vname, z, proc_i),
                    )

        frame_i += 1
        proc_i += 1

    cap.release()

    for tid, (f0, f1) in visit_span.items():
        conn.execute(
            "INSERT INTO visits (video, track_id, start_frame, end_frame, dwell_sec) VALUES (?, ?, ?, ?, ?)",
            (vname, tid, f0, f1, (f1 - f0 + 1) * dt),
        )

    if first_blurred is not None:
        save_heatmap(first_blurred, heat_points, OUTPUT_DIR / "heatmaps" / f"{video_path.stem}_heatmap.jpg")

    conn.commit()
    print(f"Done: {vname} ({proc_i} frames, {len(visit_span)} visits)")


def audit_shelf_photos(photo_dir, shelf_model, conn):
    photos = sorted(
        p for p in photo_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    for p in photos:
        img = cv2.imread(str(p))
        if img is None:
            continue
        res = shelf_model.predict(img, conf=CONF_THRES, iou=NMS_IOU, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else []
        confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else []
        gaps = max(0, 1 if len(boxes) == 0 else int(len(boxes) < 5))
        cur = conn.execute(
            "INSERT INTO shelf_audits (filename, product_count, empty_gaps) VALUES (?, ?, ?)",
            (p.name, len(boxes), gaps),
        )
        aid = cur.lastrowid
        for b, c in zip(boxes, confs):
            x1, y1, x2, y2 = [int(v) for v in b]
            conn.execute(
                "INSERT INTO shelf_audit_items (audit_id, label, conf, x1, y1, x2, y2) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (aid, "product", float(c), x1, y1, x2, y2),
            )
    conn.commit()


def export_powerbi_excel(conn, out_path):
    tabs = {
        "Visits": "SELECT * FROM visits",
        "Interactions": "SELECT * FROM section_interactions",
        "Hesitation": "SELECT * FROM no_pickup_visits",
        "AisleOccupancy": "SELECT * FROM aisle_occupancy",
        "StockAlerts": "SELECT * FROM stock_alerts",
        "Restocks": "SELECT * FROM restock_events",
        "ShelfAudits": "SELECT * FROM shelf_audits",
    }
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for name, query in tabs.items():
            df = pd.read_sql_query(query, conn)
            df.to_excel(writer, sheet_name=name, index=False)
    print(f"Saved Power BI workbook: {out_path}")


def main():
    set_seeds()
    setup_folders()
    conn = init_db(DB_PATH)
    zones = load_zones(ZONES_CONFIG)

    videos = sorted(
        p for p in VIDEO_DIR.glob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov")
    )
    if not videos:
        print(f"No videos found in {VIDEO_DIR}. Put your .mp4 files there and run again.")
        export_powerbi_excel(conn, EXCEL_PATH)
        conn.close()
        return

    person_model = YOLO(PERSON_MODEL_PATH)
    shelf_model = YOLO(SHELF_MODEL_PATH)

    for vid in videos:
        process_video(vid, person_model, shelf_model, zones, conn)

    audit_shelf_photos(SHELF_PHOTOS_DIR, shelf_model, conn)
    export_powerbi_excel(conn, EXCEL_PATH)
    conn.close()


if __name__ == "__main__":
    main()
