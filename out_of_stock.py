# Works locally or in Google Colab:
# !pip install ultralytics opencv-python-headless numpy torch
# python out_of_stock.py

import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Input and output paths
VIDEO_DIR = Path("data/videos")               # source .mp4 clips
SHELF_PHOTOS_DIR = Path("data/shelf_photos")  # still shelf images (.jpg/.png)
ZONES_CONFIG = Path("configs/zones.json")     # shelf rectangles: {"shelves": {"Shelf_1": [x1, y1, x2, y2]}}
OUTPUT_DIR = Path("outputs")
AUDIT_IMG_DIR = OUTPUT_DIR / "oos_audits"
DB_PATH = OUTPUT_DIR / "capstone2.db"

# Model weights and detection parameters
PERSON_MODEL_PATH = "yolov8n.pt"
SHELF_MODEL_PATH = "yolov8n.pt"  # swap in trained shelf weights (such as FODUU YOLOv8) when available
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
VOID_WIDTH_RATIO = 0.70  # treat horizontal spaces wider than 70% of median item width as empty gaps


def setup_dirs():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    SHELF_PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
    ZONES_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_IMG_DIR.mkdir(parents=True, exist_ok=True)


def load_shelves(path):
    if not path.exists():
        return {}
    with open(path, "r") as f:
        data = json.load(f)
    return data.get("shelves", {})


def init_db(db_path):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS stock_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT, frame INTEGER, zone TEXT, empty_ratio REAL, occluded INTEGER
        );
        CREATE TABLE IF NOT EXISTS stock_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT, zone TEXT, opened_frame INTEGER, closed_frame INTEGER, status TEXT
        );
        CREATE TABLE IF NOT EXISTS restock_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT, zone TEXT, frame INTEGER
        );
        CREATE TABLE IF NOT EXISTS shelf_audits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT, product_count INTEGER, empty_gaps INTEGER,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS shelf_audit_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            audit_id INTEGER REFERENCES shelf_audits(id),
            label TEXT, conf REAL, x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER
        );
        """
    )
    conn.commit()
    return conn


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def center_dist(a, b):
    ax, ay = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    bx, by = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    return float(np.hypot(ax - bx, ay - by))


def shelf_empty_ratio(frame, shelf_box, shelf_model):
    x1, y1, x2, y2 = shelf_box
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0

    res = shelf_model.predict(crop, conf=CONF_THRES, iou=NMS_IOU, verbose=False)[0]
    area = max(1, (x2 - x1) * (y2 - y1))
    if res.boxes is not None and len(res.boxes) > 0:
        covered = 0.0
        for bx1, by1, bx2, by2 in res.boxes.xyxy.cpu().numpy():
            covered += max(0.0, (bx2 - bx1) * (by2 - by1))
        return float(np.clip(1.0 - covered / area, 0.0, 1.0))

    # Fall back to edge density if the detector finds no items on an empty shelf
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    density = float(np.mean(edges > 0))
    return 1.0 if density < 0.04 else 0.5


class OutOfStockTracker:
    def __init__(self, zone_names):
        self.ema = {z: 0.0 for z in zone_names}
        self.gap_sec = {z: 0.0 for z in zone_names}
        self.alert_open = {z: False for z in zone_names}
        self.staff_sec = {z: 0.0 for z in zone_names}

    def update(self, zone, empty_ratio, occluded, staff_near, dt):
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


def find_photo_gaps(boxes, img_w, img_h):
    if len(boxes) == 0:
        return [(0, 0, img_w, img_h)]

    widths = [b[2] - b[0] for b in boxes]
    med_w = float(np.median(widths))
    min_gap = max(12.0, med_w * VOID_WIDTH_RATIO)

    # Cluster product boxes into horizontal tiers based on vertical midpoint
    sorted_boxes = sorted(boxes, key=lambda b: (b[1] + b[3]) / 2.0)
    rows = []
    for b in sorted_boxes:
        cy = (b[1] + b[3]) / 2.0
        placed = False
        for row in rows:
            ry = np.mean([(r[1] + r[3]) / 2.0 for r in row])
            rh = np.mean([r[3] - r[1] for r in row])
            if abs(cy - ry) < rh * 0.6:
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])

    gaps = []
    for row in rows:
        row.sort(key=lambda b: b[0])
        y1 = int(min(b[1] for b in row))
        y2 = int(max(b[3] for b in row))
        for left, right in zip(row, row[1:]):
            gap_w = right[0] - left[2]
            if gap_w >= min_gap:
                gaps.append((int(left[2]), y1, int(right[0]), y2))
    return gaps


def run_video_oos(video_path, person_model, shelf_model, shelves, conn):
    if not shelves:
        print(f"Skipping {video_path.name}: add shelf boxes to {ZONES_CONFIG} first.")
        return

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open {video_path}")
        return

    src_fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    step_every = max(1, int(round(src_fps / TARGET_FPS)))
    dt = 1.0 / TARGET_FPS

    tracker = OutOfStockTracker(list(shelves.keys()))
    open_ids = {}
    frame_i = 0
    proc_i = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_i % step_every != 0:
            frame_i += 1
            continue

        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        p_res = person_model.predict(
            frame, classes=[0], conf=CONF_THRES, iou=NMS_IOU, imgsz=IMG_SIZE, verbose=False
        )[0]
        person_boxes = (
            [[int(v) for v in b] for b in p_res.boxes.xyxy.cpu().numpy()]
            if p_res.boxes is not None and len(p_res.boxes) > 0
            else []
        )

        for zone, sbox in shelves.items():
            occluded = any(box_iou(pb, sbox) >= OCCLUSION_IOU for pb in person_boxes)
            staff_near = any(center_dist(pb, sbox) <= STAFF_DIST_PX for pb in person_boxes)
            ratio = 0.0 if occluded else shelf_empty_ratio(frame, sbox, shelf_model)

            conn.execute(
                "INSERT INTO stock_snapshots (video, frame, zone, empty_ratio, occluded) VALUES (?, ?, ?, ?, ?)",
                (video_path.name, proc_i, zone, ratio, int(occluded)),
            )

            event = tracker.update(zone, ratio, occluded, staff_near, dt)
            if event == "open_alert":
                cur = conn.execute(
                    "INSERT INTO stock_alerts (video, zone, opened_frame, closed_frame, status) VALUES (?, ?, ?, NULL, 'OPEN')",
                    (video_path.name, zone, proc_i),
                )
                open_ids[zone] = cur.lastrowid
                print(f"[ALERT] {video_path.name} frame {proc_i}: {zone} empty (EMA={tracker.ema[zone]:.2f})")
            elif event in ("close_alert", "restocked"):
                aid = open_ids.pop(zone, None)
                if aid:
                    conn.execute(
                        "UPDATE stock_alerts SET closed_frame = ?, status = 'CLOSED' WHERE id = ?",
                        (proc_i, aid),
                    )
                if event == "restocked":
                    conn.execute(
                        "INSERT INTO restock_events (video, zone, frame) VALUES (?, ?, ?)",
                        (video_path.name, zone, proc_i),
                    )
                    print(f"[RESTOCK] {video_path.name} frame {proc_i}: {zone} refilled")

        frame_i += 1
        proc_i += 1

    cap.release()
    conn.commit()
    print(f"Finished video OOS check: {video_path.name} ({proc_i} frames)")


def run_photo_oos(photo_dir, shelf_model, conn):
    photos = sorted(
        p for p in photo_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not photos:
        print(f"No shelf photos found in {photo_dir}.")
        return

    for p in photos:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        res = shelf_model.predict(img, conf=CONF_THRES, iou=NMS_IOU, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy().tolist() if res.boxes is not None else []
        confs = res.boxes.conf.cpu().numpy().tolist() if res.boxes is not None else []

        gaps = find_photo_gaps(boxes, w, h)

        annotated = img.copy()
        for b in boxes:
            x1, y1, x2, y2 = [int(v) for v in b]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (34, 197, 94), 2)
        for gx1, gy1, gx2, gy2 in gaps:
            cv2.rectangle(annotated, (gx1, gy1), (gx2, gy2), (0, 0, 230), 2)
            cv2.putText(annotated, "GAP", (gx1 + 4, gy1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 230), 2)

        cv2.imwrite(str(AUDIT_IMG_DIR / f"oos_{p.name}"), annotated)

        cur = conn.execute(
            "INSERT INTO shelf_audits (filename, product_count, empty_gaps) VALUES (?, ?, ?)",
            (p.name, len(boxes), len(gaps)),
        )
        aid = cur.lastrowid
        for b, c in zip(boxes, confs):
            x1, y1, x2, y2 = [int(v) for v in b]
            conn.execute(
                "INSERT INTO shelf_audit_items (audit_id, label, conf, x1, y1, x2, y2) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (aid, "product", float(c), x1, y1, x2, y2),
            )
        print(f"[PHOTO] {p.name}: {len(boxes)} items, {len(gaps)} empty gaps")

    conn.commit()


def main():
    setup_dirs()
    conn = init_db(DB_PATH)
    shelves = load_shelves(ZONES_CONFIG)

    videos = sorted(
        p for p in VIDEO_DIR.glob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov")
    )
    photos = sorted(
        p for p in SHELF_PHOTOS_DIR.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )

    if not videos and not photos:
        print(f"Put videos in {VIDEO_DIR} or shelf photos in {SHELF_PHOTOS_DIR} and run again.")
        conn.close()
        return

    person_model = YOLO(PERSON_MODEL_PATH)
    shelf_model = YOLO(SHELF_MODEL_PATH)

    for vid in videos:
        run_video_oos(vid, person_model, shelf_model, shelves, conn)

    run_photo_oos(SHELF_PHOTOS_DIR, shelf_model, conn)
    conn.close()


if __name__ == "__main__":
    main()
