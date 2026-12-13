# Start the local dashboard server on http://localhost:8050
# Usage: python web_dashboard.py

import sqlite3
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template_string, request, send_from_directory
from ultralytics import YOLO
from werkzeug.utils import secure_filename

# Shared paths with supermarket_customer_behavior_analysis.py
DB_PATH = Path("outputs/capstone2.db")
UPLOAD_DIR = Path("outputs/uploads")
HEATMAP_DIR = Path("outputs/heatmaps")
SHELF_MODEL_PATH = "yolov8n.pt"
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
HEATMAP_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)


def get_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def ensure_tables():
    conn = get_db()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS visits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT, track_id INTEGER, start_frame INTEGER, end_frame INTEGER, dwell_sec REAL
        );
        CREATE TABLE IF NOT EXISTS section_interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT, track_id INTEGER, zone TEXT, action TEXT, frame INTEGER, duration_sec REAL
        );
        CREATE TABLE IF NOT EXISTS no_pickup_visits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT, track_id INTEGER, zone TEXT, dwell_sec REAL
        );
        CREATE TABLE IF NOT EXISTS aisle_occupancy (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video TEXT, frame INTEGER, aisle TEXT, count INTEGER, level TEXT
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
    conn.close()


@lru_cache(maxsize=1)
def load_shelf_model():
    return YOLO(SHELF_MODEL_PATH)


def count_shelf_gaps(img, boxes):
    if len(boxes) == 0:
        return 1
    xs = sorted([(int(b[0]), int(b[2])) for b in boxes], key=lambda t: t[0])
    widths = [max(1, x2 - x1) for x1, x2 in xs]
    avg_w = float(np.median(widths))
    gaps = 0
    for i in range(len(xs) - 1):
        if xs[i + 1][0] - xs[i][1] > avg_w * 0.7:
            gaps += 1
    return gaps


PAGE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Supermarket Analytics Dashboard</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #f5f6f8; color: #1a1a1a; }
  header { background: #123a6d; color: #fff; padding: 14px 24px; display: flex; justify-content: space-between; align-items: center; }
  header h1 { margin: 0; font-size: 18px; }
  .tabs button { background: transparent; color: #fff; border: 1px solid rgba(255,255,255,0.4); padding: 6px 14px; margin-left: 8px; cursor: pointer; border-radius: 4px; }
  .tabs button.active { background: #fff; color: #123a6d; font-weight: 600; }
  main { max-width: 1100px; margin: 20px auto; padding: 0 16px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px; }
  .card { background: #fff; border: 1px solid #dde1e7; border-radius: 6px; padding: 16px; }
  .card h3 { margin: 0 0 8px 0; font-size: 14px; color: #555; }
  .num { font-size: 28px; font-weight: 700; color: #123a6d; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 8px; border-bottom: 1px solid #e5e7eb; }
  th { background: #f8f9fb; }
  .btn { background: #123a6d; color: #fff; border: none; padding: 6px 12px; border-radius: 4px; cursor: pointer; }
  .hidden { display: none; }
  img.preview { max-width: 100%; max-height: 320px; margin-top: 10px; border: 1px solid #ddd; }
</style>
</head>
<body>
<header>
  <h1>Supermarket Customer Behavior Analysis</h1>
  <div class="tabs">
    <button id="btn-store" class="active" onclick="showTab('store')">Supermarket Team</button>
    <button id="btn-brand" onclick="showTab('brand')">Brand Portal</button>
  </div>
</header>

<main>
  <div id="tab-store">
    <div class="grid">
      <div class="card"><h3>Total Visits</h3><div class="num" id="k-visits">0</div></div>
      <div class="card"><h3>Open Stock Alerts</h3><div class="num" id="k-alerts">0</div></div>
      <div class="card"><h3>Restock Events</h3><div class="num" id="k-restocks">0</div></div>
      <div class="card"><h3>Shelf Photo Audits</h3><div class="num" id="k-audits">0</div></div>
    </div>

    <div class="card" style="margin-bottom:16px;">
      <h3>Empty-Shelf Alerts</h3>
      <table>
        <thead><tr><th>ID</th><th>Video</th><th>Zone</th><th>Frame</th><th>Status</th><th>Action</th></tr></thead>
        <tbody id="tbl-alerts"><tr><td colspan="6">No alerts yet.</td></tr></tbody>
      </table>
    </div>

    <div class="card">
      <h3>Live Shelf Photo Check</h3>
      <form id="upload-form">
        <input type="file" id="shelf-file" name="file" accept=".jpg,.jpeg,.png" required>
        <button class="btn" type="submit">Check Shelf</button>
      </form>
      <div id="audit-out"></div>
    </div>
  </div>

  <div id="tab-brand" class="hidden">
    <div class="card" style="margin-bottom:16px;">
      <h3>Shelf Interactions by Zone</h3>
      <table>
        <thead><tr><th>Zone</th><th>Pickups</th><th>Put-backs</th><th>Hesitation Visits</th><th>Avg Hesitation (s)</th></tr></thead>
        <tbody id="tbl-brand"><tr><td colspan="5">No data yet. Put videos in data/videos/ and run colab_pipeline.py.</td></tr></tbody>
      </table>
    </div>
  </div>
</main>

<script>
function showTab(name) {
  document.getElementById('tab-store').classList.toggle('hidden', name !== 'store');
  document.getElementById('tab-brand').classList.toggle('hidden', name !== 'brand');
  document.getElementById('btn-store').classList.toggle('active', name === 'store');
  document.getElementById('btn-brand').classList.toggle('active', name === 'brand');
}

async function loadSummary() {
  const r = await fetch('/api/summary');
  const d = await r.json();
  document.getElementById('k-visits').textContent = d.visits;
  document.getElementById('k-alerts').textContent = d.open_alerts;
  document.getElementById('k-restocks').textContent = d.restocks;
  document.getElementById('k-audits').textContent = d.audits;

  const at = document.getElementById('tbl-alerts');
  if (d.alerts.length === 0) {
    at.innerHTML = '<tr><td colspan="6">No alerts yet.</td></tr>';
  } else {
    at.innerHTML = d.alerts.map(a => `
      <tr>
        <td>${a.id}</td><td>${a.video}</td><td>${a.zone}</td><td>${a.opened_frame}</td><td>${a.status}</td>
        <td>${a.status === 'OPEN' ? `<button class="btn" onclick="ackAlert(${a.id})">Acknowledge</button>` : '-'}</td>
      </tr>`).join('');
  }

  const bt = document.getElementById('tbl-brand');
  if (d.brand_zones.length === 0) {
    bt.innerHTML = '<tr><td colspan="5">No data yet. Put videos in data/videos/ and run colab_pipeline.py.</td></tr>';
  } else {
    bt.innerHTML = d.brand_zones.map(z => `
      <tr>
        <td>${z.zone}</td><td>${z.pickups}</td><td>${z.put_backs}</td><td>${z.hesitations}</td><td>${z.avg_dwell}</td>
      </tr>`).join('');
  }
}

async function ackAlert(id) {
  await fetch('/api/acknowledge_alert', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({alert_id: id})
  });
  loadSummary();
}

document.getElementById('upload-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const fd = new FormData();
  fd.append('file', document.getElementById('shelf-file').files[0]);
  const r = await fetch('/api/upload_shelf', {method: 'POST', body: fd});
  const d = await r.json();
  if (d.error) {
    document.getElementById('audit-out').textContent = d.error;
    return;
  }
  document.getElementById('audit-out').innerHTML =
    `<p>Products detected: <b>${d.product_count}</b> | Empty gaps: <b>${d.empty_gaps}</b></p>` +
    `<img class="preview" src="/uploads/${d.annotated}">`;
  loadSummary();
});

loadSummary();
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE_HTML)


@app.route("/api/summary")
def api_summary():
    conn = get_db()
    visits = conn.execute("SELECT COUNT(*) FROM visits").fetchone()[0]
    open_alerts = conn.execute("SELECT COUNT(*) FROM stock_alerts WHERE status = 'OPEN'").fetchone()[0]
    restocks = conn.execute("SELECT COUNT(*) FROM restock_events").fetchone()[0]
    audits = conn.execute("SELECT COUNT(*) FROM shelf_audits").fetchone()[0]

    alerts = [
        dict(r)
        for r in conn.execute(
            "SELECT id, video, zone, opened_frame, status FROM stock_alerts ORDER BY id DESC LIMIT 20"
        ).fetchall()
    ]

    zones = {}
    for r in conn.execute(
        "SELECT zone, action, COUNT(*) AS cnt FROM section_interactions GROUP BY zone, action"
    ).fetchall():
        z = zones.setdefault(r["zone"], {"zone": r["zone"], "pickups": 0, "put_backs": 0, "hesitations": 0, "avg_dwell": 0.0})
        if r["action"] == "pickup":
            z["pickups"] = r["cnt"]
        elif r["action"] == "put_back":
            z["put_backs"] = r["cnt"]

    for r in conn.execute(
        "SELECT zone, COUNT(*) AS cnt, AVG(dwell_sec) AS avg_d FROM no_pickup_visits GROUP BY zone"
    ).fetchall():
        z = zones.setdefault(r["zone"], {"zone": r["zone"], "pickups": 0, "put_backs": 0, "hesitations": 0, "avg_dwell": 0.0})
        z["hesitations"] = r["cnt"]
        z["avg_dwell"] = round(float(r["avg_d"] or 0.0), 2)

    conn.close()
    return jsonify(
        {
            "visits": visits,
            "open_alerts": open_alerts,
            "restocks": restocks,
            "audits": audits,
            "alerts": alerts,
            "brand_zones": list(zones.values()),
        }
    )


@app.route("/api/acknowledge_alert", methods=["POST"])
def api_acknowledge_alert():
    data = request.get_json(silent=True) or {}
    alert_id = data.get("alert_id")
    if alert_id is None:
        return jsonify({"error": "missing alert_id"}), 400
    conn = get_db()
    conn.execute("UPDATE stock_alerts SET status = 'ACKNOWLEDGED' WHERE id = ?", (int(alert_id),))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})


@app.route("/api/upload_shelf", methods=["POST"])
def api_upload_shelf():
    if "file" not in request.files:
        return jsonify({"error": "no file uploaded"}), 400
    f = request.files["file"]
    fname = secure_filename(f.filename or "")
    if not fname or Path(fname).suffix.lower() not in ALLOWED_EXT:
        return jsonify({"error": "use .jpg or .png"}), 400

    raw_path = UPLOAD_DIR / fname
    f.save(raw_path)

    img = cv2.imread(str(raw_path))
    if img is None:
        return jsonify({"error": "could not read image"}), 400

    model = load_shelf_model()
    res = model.predict(img, conf=0.15, iou=0.70, verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else []
    confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else []
    gaps = count_shelf_gaps(img, boxes)

    out_img = img.copy()
    for b in boxes:
        x1, y1, x2, y2 = [int(v) for v in b]
        cv2.rectangle(out_img, (x1, y1), (x2, y2), (35, 180, 45), 2)

    ann_name = f"audit_{fname}"
    cv2.imwrite(str(UPLOAD_DIR / ann_name), out_img)

    conn = get_db()
    cur = conn.execute(
        "INSERT INTO shelf_audits (filename, product_count, empty_gaps) VALUES (?, ?, ?)",
        (fname, len(boxes), gaps),
    )
    aid = cur.lastrowid
    for b, c in zip(boxes, confs):
        x1, y1, x2, y2 = [int(v) for v in b]
        conn.execute(
            "INSERT INTO shelf_audit_items (audit_id, label, conf, x1, y1, x2, y2) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (aid, "product", float(c), x1, y1, x2, y2),
        )
    conn.commit()
    conn.close()

    return jsonify({"product_count": len(boxes), "empty_gaps": gaps, "annotated": ann_name})


@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(UPLOAD_DIR, filename)


if __name__ == "__main__":
    ensure_tables()
    app.run(host="0.0.0.0", port=8050, debug=False)
