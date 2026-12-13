# Build foot-traffic heatmaps, track aisle crowd levels, and warn on empty aisles.
# Usage: python heatmap.py

import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Input and output paths
VIDEO_DIR = Path("data/videos")           # source .mp4 clips
ZONES_CONFIG = Path("configs/zones.json") # polygon config: {"aisles": {"Aisle_1": [[x,y], ...]}}
HEATMAP_DIR = Path("outputs/heatmaps")
DB_PATH = Path("outputs/capstone2.db")

MODEL_PATH = "yolov8n.pt"
TARGET_FPS = 15
IMG_SIZE = 640
CONF_THRES = 0.15
NMS_IOU = 0.70

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def load_aisles(path):
    if not path.exists():
        return {}
    with open(path, "r") as f:
        data = json.load(f)
    return {k: np.array(v, dtype=np.int32) for k, v in data.get("aisles", {}).items()}


def init_db(db_path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS track_points (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT, frame INTEGER, track_id INTEGER, x REAL, y REAL, aisle TEXT
        );
        CREATE TABLE IF NOT EXISTS aisle_occupancy (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT, frame INTEGER, aisle TEXT, count INTEGER, level TEXT
        );
        """
    )
    conn.commit()
    return conn


def blur_frame_faces(frame, boxes):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = frame.shape[:2]
    for x1, y1, x2, y2 in boxes:
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        if x2 <= x1 or y2 <= y1:
            continue
        faces = face_cascade.detectMultiScale(gray[y1:y2, x1:x2], 1.15, 4, minSize=(16, 16))
        if len(faces) > 0:
            for fx, fy, fw, fh in faces:
                sub = frame[y1 + fy : y1 + fy + fh, x1 + fx : x1 + fx + fw]
                if sub.size > 0:
                    frame[y1 + fy : y1 + fy + fh, x1 + fx : x1 + fx + fw] = cv2.GaussianBlur(sub, (31, 31), 10)
        else:
            hy2 = y1 + max(12, int((y2 - y1) * 0.35))
            sub = frame[y1:hy2, x1:x2]
            if sub.size > 0:
                frame[y1:hy2, x1:x2] = cv2.GaussianBlur(sub, (31, 31), 10)
    return frame


def crowd_level(n):
    if n <= 1:
        return "Quiet"
    if n <= 4:
        return "Moderate"
    return "Busy"


def build_heatmap(base_frame, points, out_path):
    h, w = base_frame.shape[:2]
    acc = np.zeros((h, w), dtype=np.float32)

    for x, y in points:
        ix = int(np.clip(x, 0, w - 1))
        iy = int(np.clip(y, 0, h - 1))
        cv2.circle(acc, (ix, iy), 22, 1.0, -1)

    if acc.max() > 0:
        acc = cv2.GaussianBlur(acc, (51, 51), 0)
        norm = np.uint8(255 * acc / acc.max())
        # Color scale: red = heavy traffic, yellow = steady, green = sparse, blue = empty
        color_map = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        blended = cv2.addWeighted(base_frame, 0.55, color_map, 0.45, 0)
    else:
        blended = base_frame

    cv2.imwrite(str(out_path), blended)


def process_video(video_path, model, aisles, conn):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open {video_path}")
        return

    src_fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    step_every = max(1, int(round(src_fps / TARGET_FPS)))

    points = []
    aisle_totals = {a: 0 for a in aisles}
    base_frame = None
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
        res = model.track(
            frame,
            persist=True,
            classes=[0],  # track COCO person class only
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

        if base_frame is None:
            base_frame = blur_frame_faces(frame.copy(), [b for _, b in tracks])

        frame_counts = {a: 0 for a in aisles}
        for tid, box in tracks:
            # Use bottom-center of the person box as the floor contact point
            fx, fy = (box[0] + box[2]) / 2.0, float(box[3])
            points.append((fx, fy))

            cur_aisle = "Unassigned"
            for aname, poly in aisles.items():
                if cv2.pointPolygonTest(poly, (fx, fy), False) >= 0:
                    cur_aisle = aname
                    frame_counts[aname] += 1
                    aisle_totals[aname] += 1
                    break

            conn.execute(
                "INSERT INTO track_points (video, frame, track_id, x, y, aisle) VALUES (?, ?, ?, ?, ?, ?)",
                (video_path.name, proc_i, tid, fx, fy, cur_aisle),
            )

        for aname, cnt in frame_counts.items():
            conn.execute(
                "INSERT INTO aisle_occupancy (video, frame, aisle, count, level) VALUES (?, ?, ?, ?, ?)",
                (video_path.name, proc_i, aname, cnt, crowd_level(cnt)),
            )

        frame_i += 1
        proc_i += 1

    cap.release()
    conn.commit()

    if base_frame is not None:
        out_img = HEATMAP_DIR / f"{video_path.stem}_heatmap.jpg"
        build_heatmap(base_frame, points, out_img)
        print(f"Saved heatmap: {out_img} ({len(points)} footpoints)")

    for aname, total in aisle_totals.items():
        if total == 0:
            print(f"[ZERO-VISITOR ALERT] {video_path.name}: {aname} had 0 visitors")


def main():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    HEATMAP_DIR.mkdir(parents=True, exist_ok=True)
    ZONES_CONFIG.parent.mkdir(parents=True, exist_ok=True)

    videos = sorted(
        p for p in VIDEO_DIR.glob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov")
    )
    if not videos:
        print(f"No videos found in {VIDEO_DIR}. Put your .mp4 files there and run again.")
        return

    aisles = load_aisles(ZONES_CONFIG)
    conn = init_db(DB_PATH)
    model = YOLO(MODEL_PATH)

    for vid in videos:
        process_video(vid, model, aisles, conn)

    conn.close()


if __name__ == "__main__":
    main()
