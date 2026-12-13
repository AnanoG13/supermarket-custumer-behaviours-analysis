# Blur faces in memory, falling back to the upper 35% of each person box for top-down views.
# Usage: python privacy_blur.py

from pathlib import Path

import cv2
from ultralytics import YOLO

# Input and output folders
VIDEO_DIR = Path("data/videos")       # source .mp4 clips
OUT_DIR = Path("outputs/blurred")     # destination for redacted videos
MODEL_PATH = "yolov8n.pt"
CONF_THRES = 0.15
IMG_SIZE = 640
HEAD_FALLBACK_FRAC = 0.35

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def blur_roi(frame, x1, y1, x2, y2):
    h, w = frame.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    sub = frame[y1:y2, x1:x2]
    if sub.size > 0:
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(sub, (31, 31), 10)


def blur_faces_in_ram(frame, person_boxes):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = frame.shape[:2]

    for x1, y1, x2, y2 in person_boxes:
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        if x2 <= x1 or y2 <= y1:
            continue

        roi_gray = gray[y1:y2, x1:x2]
        faces = face_cascade.detectMultiScale(roi_gray, 1.15, 4, minSize=(16, 16))
        if len(faces) > 0:
            for fx, fy, fw, fh in faces:
                blur_roi(frame, x1 + fx, y1 + fy, x1 + fx + fw, y1 + fy + fh)
        else:
            # If no frontal face is found (common on overhead cameras), redact the upper 35% of the person box
            hy2 = y1 + max(12, int((y2 - y1) * HEAD_FALLBACK_FRAC))
            blur_roi(frame, x1, y1, x2, hy2)

    return frame


def process_video(video_path, model):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    out_path = OUT_DIR / f"{video_path.stem}_blurred.mp4"
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (IMG_SIZE, IMG_SIZE),
    )

    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        res = model.predict(
            frame, classes=[0], conf=CONF_THRES, imgsz=IMG_SIZE, verbose=False
        )[0]
        boxes = (
            res.boxes.xyxy.cpu().numpy().tolist()
            if res.boxes is not None and len(res.boxes) > 0
            else []
        )
        frame = blur_faces_in_ram(frame, boxes)
        writer.write(frame)
        n += 1

    cap.release()
    writer.release()
    print(f"Saved blurred video: {out_path} ({n} frames)")


def main():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    videos = sorted(
        p for p in VIDEO_DIR.glob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov")
    )
    if not videos:
        print(f"No videos found in {VIDEO_DIR}. Put your .mp4 files there and run again.")
        return

    model = YOLO(MODEL_PATH)
    for vid in videos:
        process_video(vid, model)


if __name__ == "__main__":
    main()
