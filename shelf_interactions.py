# Detect shelf pickups, put-backs, and no-pickup hesitation from tracked shoppers.
# Usage: python shelf_interactions.py

import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Input and database paths
VIDEO_DIR = Path("data/videos")           # source .mp4 clips
ZONES_CONFIG = Path("configs/zones.json") # shelf rectangles: {"shelves": {"Shelf_1": [x1, y1, x2, y2]}}
DB_PATH = Path("outputs/capstone2.db")

MODEL_PATH = "yolov8n.pt"
TARGET_FPS = 15
IMG_SIZE = 640
CONF_THRES = 0.15
NMS_IOU = 0.70

TOUCH_MIN_FRAMES = 8       # consecutive overlap frames needed to count as a touch
RETURN_WINDOW_FRAMES = 45  # 3.0s window at 15 fps used to detect item returns
HESITATION_SEC = 2.5       # standing by a shelf without picking up counts as hesitation


def load_shelves(path):
    if not path.exists():
        return {}
    with open(path, "r") as f:
        data = json.load(f)
    return data.get("shelves", {})


def init_db(db_path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS section_interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT, track_id INTEGER, zone TEXT, action TEXT, frame INTEGER, duration_sec REAL
        );
        CREATE TABLE IF NOT EXISTS no_pickup_visits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT, track_id INTEGER, zone TEXT, dwell_sec REAL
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


class ShelfInteractionFSM:
    def __init__(self, zone_names):
        self.consec = {z: 0 for z in zone_names}
        self.active = {z: False for z in zone_names}
        self.return_cd = {z: 0 for z in zone_names}
        self.dwell = {z: 0 for z in zone_names}
        self.picked = {z: False for z in zone_names}

    def step(self, raw_hits):
        events = []
        hesitate_frames = int(HESITATION_SEC * TARGET_FPS)

        for z in self.consec:
            if z in raw_hits:
                self.consec[z] += 1
                self.dwell[z] += 1
                if self.return_cd[z] > 0:
                    events.append((z, "put_back", self.consec[z]))
                    self.return_cd[z] = 0
                if self.consec[z] == TOUCH_MIN_FRAMES:
                    events.append((z, "pickup", self.consec[z]))
                    self.active[z] = True
                    self.picked[z] = True
            else:
                if self.active[z]:
                    self.return_cd[z] = RETURN_WINDOW_FRAMES
                    self.active[z] = False
                if self.dwell[z] >= hesitate_frames and not self.picked[z]:
                    events.append((z, "hesitation", self.dwell[z]))
                self.consec[z] = 0
                self.dwell[z] = 0
                self.picked[z] = False
                if self.return_cd[z] > 0:
                    self.return_cd[z] -= 1

        return events


def process_video(video_path, model, shelves, conn):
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

    trackers = {}
    counts = {"pickup": 0, "put_back": 0, "hesitation": 0}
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

        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            ids = (
                res.boxes.id.cpu().numpy().astype(int)
                if res.boxes.id is not None
                else np.arange(len(xyxy))
            )
            for box, tid in zip(xyxy, ids):
                tid = int(tid)
                b = [int(v) for v in box]
                fsm = trackers.setdefault(tid, ShelfInteractionFSM(list(shelves.keys())))
                hits = {z for z, sbox in shelves.items() if box_iou(b, sbox) > 0.02}
                for z, ev, frames in fsm.step(hits):
                    counts[ev] += 1
                    dur = round(frames * dt, 2)
                    if ev == "hesitation":
                        conn.execute(
                            "INSERT INTO no_pickup_visits (video, track_id, zone, dwell_sec) VALUES (?, ?, ?, ?)",
                            (video_path.name, tid, z, dur),
                        )
                    else:
                        conn.execute(
                            "INSERT INTO section_interactions (video, track_id, zone, action, frame, duration_sec) VALUES (?, ?, ?, ?, ?, ?)",
                            (video_path.name, tid, z, ev, proc_i, dur),
                        )

        frame_i += 1
        proc_i += 1

    cap.release()
    conn.commit()
    print(f"Done: {video_path.name} -> {counts}")


def main():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    ZONES_CONFIG.parent.mkdir(parents=True, exist_ok=True)

    videos = sorted(
        p for p in VIDEO_DIR.glob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov")
    )
    if not videos:
        print(f"No videos found in {VIDEO_DIR}. Put your .mp4 files there and run again.")
        return

    shelves = load_shelves(ZONES_CONFIG)
    conn = init_db(DB_PATH)
    model = YOLO(MODEL_PATH)

    for vid in videos:
        process_video(vid, model, shelves, conn)

    conn.close()


if __name__ == "__main__":
    main()
