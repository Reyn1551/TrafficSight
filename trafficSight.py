import subprocess
import numpy as np
import cv2
import threading
import queue
import time
import os
import sys
import json
import sqlite3
import math
from datetime import datetime
from collections import defaultdict, deque
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                            QHBoxLayout, QPushButton, QLabel, QStatusBar,
                            QFrame, QTableWidget, QTableWidgetItem, QHeaderView, QComboBox, QTabWidget)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QThread
from PyQt6.QtGui import QImage, QPixmap, QFont, QColor
from filterpy.kalman import KalmanFilter
import theme
import geometry

# ============================================================
#  TrafficSight — Sistem Analisis dan Pemantauan Lalu Lintas
#  Lalu Lintas Kota Yogyakarta
#  v3.0 — UI redesign: design tokens, dual theme, Lucide icons
# ============================================================

STREAM_URLS = {
    "Sugeng Jeroni 2":       "http://cctvjss.jogjakota.go.id/atcs/ATCS_Lampu_Merah_SugengJeroni2.stream/playlist.m3u8",
    "Simpang Wirosaban Barat":"https://cctvjss.jogjakota.go.id/atcs/ATCS_Simpang_Wirosaban_View_Barat.stream/playlist.m3u8",
    "Simpang Pingit":            "https://cctvjss.jogjakota.go.id/atcs/ATCS_Lampu_Merah_Pingit2.stream/playlist.m3u8",
}
CURRENT_STREAM_URL = STREAM_URLS["Sugeng Jeroni 2"]

WIDTH          = 1920
HEIGHT         = 1080
LOG_FILE       = "trafficSight_log.txt"
DB_FILE        = "trafficSight_traffic.db"
BUFFER_SECONDS = 60
FALLBACK_FPS   = 25.0
OVERSPEED_KMH  = 60.0
SPEED_CAP_KMH  = 140.0
LINES_FILE     = "counting_lines.json"
IS_EDITING_LINES = False
DRAGGING = None  # (arm, "start"|"end") saat ujung garis sedang ditarik

# ── Virtual counting line (4 Lengan Persimpangan, sudut bebas) ──
# Format: dua titik ujung {x1, y1, x2, y2}. Setiap kendaraan yang
# menyilang garis mana pun dihitung SATU KALI (dedup di VirtualLineCounter).
COUNTING_LINES = {
    "Utara":  {"x1": 350, "y1": 310, "x2": 700, "y2": 310},
    "Selatan":{"x1": 350, "y1": 580, "x2": 750, "y2": 580},
    "Barat":  {"x1": 150, "y1": 310, "x2": 150, "y2": 580},
    "Timur":  {"x1": 970, "y1": 260, "x2": 970, "y2": 520},
}

def _migrate_line(cfg):
    """Konversi format lama {type: H/V, y/x, x1..} → endpoint {x1,y1,x2,y2}."""
    if "type" in cfg:
        if cfg["type"] == "H":
            y = cfg["y"]
            return {"x1": cfg["x1"], "y1": y, "x2": cfg["x2"], "y2": y}
        return {"x1": cfg["x"], "y1": cfg["y1"], "x2": cfg["x"], "y2": cfg["y2"]}
    return cfg

def load_lines_config():
    global COUNTING_LINES
    if os.path.exists(LINES_FILE):
        try:
            with open(LINES_FILE, "r") as f:
                saved = json.load(f)
                if CURRENT_STREAM_URL in saved:
                    COUNTING_LINES.clear()
                    COUNTING_LINES.update({
                        arm: _migrate_line(cfg) for arm, cfg in saved[CURRENT_STREAM_URL].items()
                    })
        except Exception as e:
            write_log(f"Gagal memuat {LINES_FILE}: {e}")

def save_lines_config():
    saved = {}
    if os.path.exists(LINES_FILE):
        with open(LINES_FILE, "r") as f:
            try:
                saved = json.load(f)
            except: pass
    saved[CURRENT_STREAM_URL] = COUNTING_LINES
    with open(LINES_FILE, "w") as f:
        json.dump(saved, f, indent=4)

# ===============================================================
#  LOGGING
# ===============================================================
def write_log(text):
    ts   = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    line = f"[{ts}] {text}"
    print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


# ===============================================================
#  DATABASE (SQLite)
# ===============================================================
def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT    NOT NULL,
            camera      TEXT    NOT NULL,
            track_id    INTEGER NOT NULL,
            class_name  TEXT    NOT NULL,
            speed_kmh   REAL    NOT NULL,
            cx          INTEGER,
            cy          INTEGER,
            direction   TEXT,
            is_overspeed INTEGER DEFAULT 0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS line_crossings (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT    NOT NULL,
            camera      TEXT    NOT NULL,
            track_id    INTEGER NOT NULL,
            class_name  TEXT    NOT NULL,
            speed_kmh   REAL    NOT NULL,
            direction   TEXT
        )
    """)
    conn.commit()
    write_log(f"Database siap: {DB_FILE}")
    return conn

DB_CONN = init_db()
DB_LOCK = threading.Lock()

def db_insert_detection(camera, track_id, class_name, speed_kmh, cx, cy, direction):
    ts = datetime.now().isoformat(sep=" ", timespec="milliseconds")
    with DB_LOCK:
        DB_CONN.execute(
            "INSERT INTO detections (timestamp,camera,track_id,class_name,speed_kmh,cx,cy,direction,is_overspeed) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (ts, camera, track_id, class_name, round(speed_kmh,1), cx, cy, direction,
             1 if speed_kmh > OVERSPEED_KMH else 0)
        )
        DB_CONN.commit()

def db_insert_crossing(camera, track_id, class_name, speed_kmh, direction):
    ts = datetime.now().isoformat(sep=" ", timespec="milliseconds")
    with DB_LOCK:
        DB_CONN.execute(
            "INSERT INTO line_crossings (timestamp,camera,track_id,class_name,speed_kmh,direction) "
            "VALUES (?,?,?,?,?,?)",
            (ts, camera, track_id, class_name, round(speed_kmh,1), direction)
        )
        DB_CONN.commit()


# ===============================================================
#  FPS DETECTION
# ===============================================================
def detect_stream_fps(url, timeout=15):
    write_log("Mendeteksi FPS asli stream...")
    cmd = ['ffprobe','-v','error','-select_streams','v:0',
           '-show_entries','stream=r_frame_rate,avg_frame_rate',
           '-of','csv=p=0', url]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        for part in result.stdout.replace('\n',',').split(','):
            part = part.strip()
            if '/' in part:
                try:
                    n, d = part.split('/')
                    fps = float(n)/float(d)
                    if 1.0 < fps < 120.0:
                        write_log(f"FPS terdeteksi: {fps:.3f}")
                        return fps
                except Exception:
                    pass
            elif part:
                try:
                    fps = float(part)
                    if 1.0 < fps < 120.0:
                        write_log(f"FPS terdeteksi (plain): {fps:.3f}")
                        return fps
                except Exception:
                    pass
    except Exception as e:
        write_log(f"ffprobe error: {e}")
    write_log(f"Pakai fallback FPS: {FALLBACK_FPS}")
    return FALLBACK_FPS


# ===============================================================
#  STABLE STREAMER
# ===============================================================
class StableStreamer:
    def __init__(self, src, width, height, fps):
        self.src, self.width, self.height, self.fps = src, width, height, fps
        self.buffer_size = int(BUFFER_SECONDS * fps)
        self.q       = queue.Queue(maxsize=self.buffer_size)
        self.stopped = False
        self.proc    = None
        self._lock   = threading.Lock()
        self.cmd = [
            'ffmpeg','-nostdin','-reconnect','1','-reconnect_streamed','1',
            '-reconnect_delay_max','10','-i',src,
            '-vsync','passthrough','-f','rawvideo',
            '-pix_fmt','bgr24','-s',f'{width}x{height}',
            '-loglevel','error','pipe:1'
        ]

    def start(self):
        self.proc   = subprocess.Popen(self.cmd, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                       bufsize=10**8)
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        return self

    def _update(self):
        frame_size = self.width * self.height * 3
        while not self.stopped:
            raw = self.proc.stdout.read(frame_size)
            if len(raw) != frame_size:
                write_log("Koneksi putus, mencoba reconnect...")
                with self._lock: self.proc.kill()
                time.sleep(2)
                if self.stopped: return
                with self._lock:
                    self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE,
                                                 stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                                 bufsize=10**8)
                continue
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
            try:
                self.q.put(frame, timeout=5.0)
            except queue.Full:
                pass   # drop frame silently

    def read(self, timeout=10.0):
        return self.q.get(timeout=timeout)

    def queue_size(self):
        return self.q.qsize()

    def stop(self):
        self.stopped = True
        with self._lock:
            if self.proc:
                self.proc.kill()
                self.proc = None


# ===============================================================
#  HELPER: ARAH GERAK
# ===============================================================
def classify_direction(vx: float, vy: float) -> str:
    if abs(vx) < 0.5 and abs(vy) < 0.5:
        return "Diam"
    angle = math.degrees(math.atan2(-vy, vx))
    if -45 <= angle < 45:   return "→ Timur"
    if 45  <= angle < 135:  return "↑ Utara"
    if angle >= 135 or angle < -135: return "← Barat"
    return "↓ Selatan"


# ===============================================================
#  KALMAN TRACKER
# ===============================================================
class KalmanBoxTracker:
    count = 0

    def __init__(self, bbox: tuple, class_name: str, confidence: float):
        self.kf = KalmanFilter(dim_x=8, dim_z=4)
        self.kf.F = np.array([
            [1,0,0,0,1,0,0,0],[0,1,0,0,0,1,0,0],
            [0,0,1,0,0,0,1,0],[0,0,0,1,0,0,0,1],
            [0,0,0,0,1,0,0,0],[0,0,0,0,0,1,0,0],
            [0,0,0,0,0,0,1,0],[0,0,0,0,0,0,0,1],
        ])
        self.kf.H = np.eye(4, 8)
        self.kf.R[2:,2:] *= 10.0
        self.kf.Q[-1,-1] *= 0.01
        self.kf.Q[4:,4:] *= 0.01
        self.kf.Q       *= 0.01
        self.kf.P[4:,4:] *= 1000.0
        self.kf.P        *= 10.0

        x1, y1, x2, y2 = bbox
        cx, cy = (x1+x2)/2, (y1+y2)/2
        w,  h  = x2-x1,      y2-y1
        self.kf.x[:4] = np.array([cx, cy, w, h]).reshape(4,1)

        self.id         = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.class_name = class_name
        self.confidence = confidence

    def predict(self):
        self.kf.predict()
        cx, cy, w, h = self.kf.x[:4].flatten()
        return np.array([cx-w/2, cy-h/2, cx+w/2, cy+h/2])

    def update(self, bbox: tuple):
        x1,y1,x2,y2 = bbox
        cx,cy = (x1+x2)/2, (y1+y2)/2
        w, h  = x2-x1,      y2-y1
        self.kf.update(np.array([cx,cy,w,h]).reshape(4,1))

    def get_velocity(self):
        return float(self.kf.x[4,0]), float(self.kf.x[5,0])


# ===============================================================
#  SPEED ESTIMATOR — BUG cx SUDAH DIPERBAIKI
# ===============================================================
class SpeedEstimator:
    def __init__(self, fps: float = FALLBACK_FPS):
        self.fps = fps
        self.speed_smoothing = defaultdict(lambda: deque(maxlen=10))
        self.calibration_data = None
        self._load_calibration()

    def _load_calibration(self):
        calib_file = "geospatial_calibration.json"
        if os.path.exists(calib_file):
            try:
                with open(calib_file) as f:
                    self.calibration_data = json.load(f)
                if self.calibration_data.get("mode") == "bebas":
                    # Homografi mode bebas langsung menghasilkan meter dunia:
                    # transformasi tidak perlu dibagi ppm.
                    self.calibration_data["ppm_x"] = 1.0
                    self.calibration_data["ppm_y"] = 1.0
                    write_log("Kalibrasi geospasial (mode bebas) dimuat — homografi dalam meter.")
                else:
                    w_res  = self.calibration_data["warped_resolution"]["width"]
                    h_res  = self.calibration_data["warped_resolution"]["height"]
                    w_real = self.calibration_data["real_world_m"]["width"]
                    l_real = self.calibration_data["real_world_m"]["length"]
                    self.calibration_data["ppm_x"] = w_res / w_real
                    self.calibration_data["ppm_y"] = h_res / l_real
                    write_log(f"Kalibrasi geospasial dimuat. ppm_x={self.calibration_data['ppm_x']:.2f} ppm_y={self.calibration_data['ppm_y']:.2f}")
            except Exception as e:
                write_log(f"Gagal memuat kalibrasi: {e}")
        else:
            write_log("⚠ File kalibrasi tidak ditemukan — pakai fallback perspektif.")

    # ─────────────────────────────────────────────────────────
    #  estimate_speed — cx SEKARANG DITERIMA DAN DIPAKAI
    # ─────────────────────────────────────────────────────────
    def estimate_speed(self, track_id: int, velocity: tuple,
                       cx: int, cy: int, max_y: int) -> float:
        vx, vy = velocity

        if self.calibration_data and self.calibration_data.get("calibrated"):
            M     = np.array(self.calibration_data["transform_matrix"], dtype=np.float32)
            ppm_x = self.calibration_data["ppm_x"]
            ppm_y = self.calibration_data["ppm_y"]

            # ✅ Gunakan koordinat KENDARAAN ITU SENDIRI (cx, cy), bukan tengah frame
            p1 = np.array([[[float(cx),      float(cy)     ]]], dtype=np.float32)
            p2 = np.array([[[float(cx + vx), float(cy + vy)]]], dtype=np.float32)

            p1w = cv2.perspectiveTransform(p1, M)
            p2w = cv2.perspectiveTransform(p2, M)

            dx_m = (p2w[0,0,0] - p1w[0,0,0]) / ppm_x
            dy_m = (p2w[0,0,1] - p1w[0,0,1]) / ppm_y

            speed_kmh = math.sqrt(dx_m**2 + dy_m**2) * self.fps * 3.6
        else:
            # Fallback perspektif lama
            horizon_y = 200
            t = max(0.0, min(1.0, (cy - horizon_y) / max(max_y - horizon_y, 1)))
            ppm = 1.0 / (0.4*(1-t) + 0.02*t)
            speed_kmh = math.sqrt(vx**2 + vy**2) * self.fps / ppm * 3.6

        # Exponential weighted smoothing (lebih responsif dari rata-rata sederhana)
        alpha = 0.35
        buf   = self.speed_smoothing[track_id]
        if buf:
            smoothed = alpha * speed_kmh + (1 - alpha) * buf[-1]
        else:
            smoothed = speed_kmh
        buf.append(smoothed)
        return round(smoothed, 1)


# ===============================================================
#  VIRTUAL LINE COUNTER
# ===============================================================
class VirtualLineCounter:
    """Penghitung kendaraan melewati garis virtual.

    Aturan: setiap kendaraan yang menyilang garis mana pun dihitung,
    tetapi SATU kendaraan hanya dihitung SATU KALI. Kendaraan yang
    melewati 2 garis (mis. belok Timur → Selatan) hanya dihitung pada
    garis pertama yang disilangnya.
    """
    def __init__(self):
        self.prev_pos   = {}    # track_id → (cx, cy)
        self.counted    = set() # track_id yang sudah dihitung
        self.counts_arm = defaultdict(int)  # arm → total kendaraan
        self._lock      = threading.Lock()

    def update(self, track_id: int, cx: int, cy: int, class_name: str,
               speed_kmh: float, camera: str) -> bool:
        """True jika track menyilang salah satu garis pada frame ini."""
        with self._lock:
            if track_id in self.counted:
                return False  # sudah dihitung di garis lain → lewati
            prev = self.prev_pos.get(track_id)
            self.prev_pos[track_id] = (cx, cy)
            if prev is None:
                return False

            for arm, cfg in COUNTING_LINES.items():
                if geometry.segment_intersect(
                        prev, (cx, cy),
                        (cfg["x1"], cfg["y1"]), (cfg["x2"], cfg["y2"])):
                    self.counted.add(track_id)
                    self.counts_arm[arm] += 1
                    db_insert_crossing(camera, track_id, class_name, speed_kmh, arm)
                    write_log(f"[LINE] {class_name} #{track_id} lewat {arm} "
                              f"{speed_kmh:.1f} km/h")
                    return True
            return False

    def get_summary(self) -> dict:
        with self._lock:
            return {"unique_total": len(self.counted),
                    "per_arm": dict(self.counts_arm)}

    def remove(self, track_id: int):
        with self._lock:
            self.prev_pos.pop(track_id, None)
            self.counted.discard(track_id)


# ===============================================================
#  DETECTION THREAD
# ===============================================================
class DetectionThread(QThread):
    def __init__(self, model_path: str, camera_name: str = "Unknown"):
        super().__init__()
        self.model_path  = model_path
        self.camera_name = camera_name
        self.running     = True
        self._lock       = threading.Lock()
        self.frame_to_process = None
        self.detections       = []

        self.kf_trackers    = {}
        self.speed_estimator = SpeedEstimator(fps=FALLBACK_FPS)
        self.line_counter    = VirtualLineCounter()

        # Throttle DB insert: jangan tulis setiap frame
        self._last_db_write  = defaultdict(float)
        self._DB_INTERVAL    = 2.0  # detik antar insert per kendaraan

    def run(self):
        try:
            from ultralytics import YOLO
            write_log(f"Loading YOLO model {self.model_path}...")
            self.model = YOLO(self.model_path)
            write_log("YOLO model loaded.")
        except Exception as e:
            write_log(f"Error loading YOLO: {e}")
            return

        while self.running:
            frame = None
            with self._lock:
                if self.frame_to_process is not None:
                    frame = self.frame_to_process
                    self.frame_to_process = None

            if frame is not None:
                try:
                    results = self.model.track(frame, persist=True, verbose=False)
                    dets, current_ids = [], []

                    for r in results:
                        for box in r.boxes:
                            if box.id is None:
                                continue
                            obj_id = int(box.id[0].cpu().numpy())
                            current_ids.append(obj_id)

                            b    = box.xyxy[0].cpu().numpy().astype(int)
                            cls  = int(box.cls[0].cpu().numpy())
                            conf = float(box.conf[0].cpu().numpy())
                            name = self.model.names[cls]
                            x1,y1,x2,y2 = b

                            if obj_id not in self.kf_trackers:
                                self.kf_trackers[obj_id] = KalmanBoxTracker((x1,y1,x2,y2), name, conf)

                            tracker = self.kf_trackers[obj_id]
                            tracker.predict()
                            tracker.update((x1,y1,x2,y2))
                            vx, vy = tracker.get_velocity()

                            cx, cy = int((x1+x2)/2), int((y1+y2)/2)
                            max_y  = frame.shape[0]

                            # ✅ Teruskan cx ke estimate_speed (bug fix)
                            speed_kmh = self.speed_estimator.estimate_speed(
                                obj_id, (vx, vy), cx, cy, max_y)
                            speed_kmh = min(speed_kmh, SPEED_CAP_KMH)

                            direction = classify_direction(vx, vy)

                            # Virtual line crossing
                            self.line_counter.update(obj_id, cx, cy, name, speed_kmh, self.camera_name)

                            # DB insert (throttled)
                            now = time.time()
                            if now - self._last_db_write[obj_id] >= self._DB_INTERVAL:
                                db_insert_detection(self.camera_name, obj_id, name,
                                                    speed_kmh, cx, cy, direction)
                                self._last_db_write[obj_id] = now

                            dets.append((b, name, conf, speed_kmh, obj_id, vx, vy, direction))

                    # Cleanup stale trackers
                    for k in [k for k in self.kf_trackers if k not in current_ids]:
                        del self.kf_trackers[k]
                        self.speed_estimator.speed_smoothing.pop(k, None)
                        self.line_counter.remove(k)
                        self._last_db_write.pop(k, None)

                    with self._lock:
                        self.detections = dets

                except Exception as e:
                    write_log(f"Inference error: {e}")
            else:
                time.sleep(0.01)

    def update_frame(self, frame):
        with self._lock:
            self.frame_to_process = frame

    def get_detections(self):
        with self._lock:
            return list(self.detections)

    def get_line_summary(self):
        return self.line_counter.get_summary()

    def stop(self):
        self.running = False
        self.wait()


# ===============================================================
#  VIDEO THREAD
# ===============================================================
class VideoThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    stats_ready = pyqtSignal(dict)

    def __init__(self, streamer, fps, detection_thread=None):
        super().__init__()
        self.streamer        = streamer
        self.fps             = fps
        self.detection_thread = detection_thread
        self.frame_duration  = 1.0 / fps
        self.running = True
        self.paused  = False
        self.frame_count  = 0
        self.health_timer = time.time()
        self.next_frame_time = time.time()

        self.trajectory_mask  = None
        self.background_frame = None
        self.last_centroids   = {}

    def run(self):
        while self.running:
            if self.paused:
                time.sleep(0.1)
                continue
            try:
                frame = self.streamer.read(timeout=10.0)
            except queue.Empty:
                self.next_frame_time = time.time()
                time.sleep(0.5)
                continue

            if self.detection_thread:
                self.detection_thread.update_frame(frame.copy())
                detections = self.detection_thread.get_detections()
                frame = frame.copy()

                h_frame, w_frame = frame.shape[:2]
                if self.trajectory_mask is None:
                    self.trajectory_mask  = np.zeros((h_frame, w_frame, 3), dtype=np.uint8)
                if self.background_frame is None:
                    self.background_frame = frame.copy()
                if not detections:
                    self.background_frame = frame.copy()

                # ── Gambar virtual counting line (sudut bebas, berarah) ──
                ol = theme.OVERLAY
                for arm, cfg in COUNTING_LINES.items():
                    p1 = (cfg["x1"], cfg["y1"])
                    p2 = (cfg["x2"], cfg["y2"])
                    cv2.line(frame, p1, p2, ol["line"], 2)
                    theme.put_text(frame, arm, (p1[0], p1[1] - 8), ol["line"], 0.5, 1)
                    if IS_EDITING_LINES:
                        for label, pt in (("start", p1), ("end", p2)):
                            active = DRAGGING == (arm, label)
                            color = ol["line"] if active else ol["handle"]
                            cv2.circle(frame, pt, 10, color, -1)
                            cv2.circle(frame, pt, 10, ol["label_text"], 1)

                if detections:
                    current_ids = []
                    for det in detections:
                        b, name, conf, speed, obj_id, vx, vy, direction = det
                        x1,y1,x2,y2 = b
                        cx = int((x1+x2)/2); cy = int((y1+y2)/2)
                        current_ids.append(obj_id)

                        # Trajectory — satu warna palet
                        if obj_id in self.last_centroids:
                            cv2.line(self.trajectory_mask, self.last_centroids[obj_id],
                                     (cx, cy), ol["trajectory"], 2)
                        self.last_centroids[obj_id] = (cx, cy)

                        # Bounding box: amber normal, merah hanya overspeed
                        color = ol["bbox_over"] if speed > OVERSPEED_KMH else ol["bbox"]
                        l = 15
                        for px,py in [(x1,y1),(x2,y1),(x1,y2),(x2,y2)]:
                            dx = l if px==x1 else -l
                            dy = l if py==y1 else -l
                            cv2.line(frame,(px,py),(px+dx,py),color,2)
                            cv2.line(frame,(px,py),(px,py+dy),color,2)

                        # Velocity arrow + centroid
                        cv2.arrowedLine(frame,(cx,cy),(int(cx+vx*5),int(cy+vy*5)),
                                        ol["velocity"],2)
                        cv2.circle(frame,(cx,cy),4,ol["centroid"],-1)

                        # Label
                        text = f"[{obj_id}] {name.upper()} {speed:.1f}km/h {direction}"
                        (tw,_),_ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                        cv2.rectangle(frame,(x1,y1-22),(x1+tw+4,y1),color,-1)
                        theme.put_text(frame,text,(x1+2,y1-6),
                                       ol["label_text"], 0.42, 1)

                    stale = [k for k in self.last_centroids if k not in current_ids]
                    for k in stale: del self.last_centroids[k]
                else:
                    self.last_centroids.clear()

            # Timing
            now  = time.time()
            wait = self.next_frame_time - now
            if wait > 0: time.sleep(wait)
            lag = time.time() - self.next_frame_time
            self.next_frame_time = (time.time() + self.frame_duration
                                    if lag > 1.0 else self.next_frame_time + self.frame_duration)

            self.frame_ready.emit(frame)
            self.frame_count += 1

            now = time.time()
            if now - self.health_timer >= 5.0:
                elapsed    = now - self.health_timer
                fps_actual = self.frame_count / elapsed
                q          = self.streamer.queue_size()
                self.stats_ready.emit({
                    'fps': fps_actual, 'buffer': q,
                    'delay': q/self.fps, 'target_fps': self.fps
                })
                self.frame_count  = 0
                self.health_timer = now

    def pause(self):
        self.paused = not self.paused
        return self.paused

    def stop(self):
        self.running = False
        self._save_trajectory()
        self.wait()

    def _save_trajectory(self):
        if self.trajectory_mask is None or self.background_frame is None:
            return
        result = cv2.add(self.background_frame, self.trajectory_mask)
        cam    = next((n for n,u in STREAM_URLS.items() if u==CURRENT_STREAM_URL), "Unknown")
        ol = theme.OVERLAY
        theme.put_text(result, "TrafficSight - PETA TRAJEKTORI", (30, 50),
                       ol["line"], 1.0, 2)
        theme.put_text(result, f"Lokasi: {cam}", (30, 90), (255, 255, 255), 0.8, 2)
        theme.put_text(result, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                       (30, 120), (210, 210, 210), 0.6, 1)
        fname = f"trajectory_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(fname, result)
        write_log(f"Trajectory saved: {fname}")


# ===============================================================
#  EDIT LINES DRAG & DROP
# ===============================================================
class VideoLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.active_arm = None
        self.active_attr = None
        self.setMouseTracking(True)

    def get_frame_coords(self, x_label, y_label):
        if not self.pixmap() or self.pixmap().isNull(): return 0, 0
        lbl_w, lbl_h = self.width(), self.height()
        frame_w, frame_h = WIDTH, HEIGHT

        scale_w = lbl_w / frame_w
        scale_h = lbl_h / frame_h
        scale = min(scale_w, scale_h)

        pix_w = int(frame_w * scale)
        pix_h = int(frame_h * scale)

        pad_x = (lbl_w - pix_w) / 2
        pad_y = (lbl_h - pix_h) / 2

        x_frame = int((x_label - pad_x) / scale)
        y_frame = int((y_label - pad_y) / scale)
        return x_frame, y_frame

    def _hit_test(self, x_f, y_f):
        """Handle terdekat dalam 60px → (arm, "start"|"end") atau (None, None)."""
        best, best_d = None, 60
        for arm, cfg in COUNTING_LINES.items():
            for label, pt in (("start", (cfg["x1"], cfg["y1"])),
                              ("end", (cfg["x2"], cfg["y2"]))):
                d = math.hypot(x_f - pt[0], y_f - pt[1])
                if d < best_d:
                    best, best_d = (arm, label), d
        return best or (None, None)

    def mousePressEvent(self, ev):
        if not IS_EDITING_LINES:
            super().mousePressEvent(ev)
            return
        x_f, y_f = self.get_frame_coords(ev.pos().x(), ev.pos().y())
        arm, label = self._hit_test(x_f, y_f)
        if ev.button() == Qt.MouseButton.LeftButton and arm:
            self.active_arm = arm
            self.active_attr = label
            global DRAGGING
            DRAGGING = (arm, label)
        else:
            super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if not IS_EDITING_LINES:
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return

        x_f, y_f = self.get_frame_coords(ev.pos().x(), ev.pos().y())
        if not self.active_arm:
            arm, target = self._hit_test(x_f, y_f)
            hover = arm is not None
            self.setCursor(Qt.CursorShape.PointingHandCursor if hover
                           else Qt.CursorShape.CrossCursor)
            return

        x_f = max(0, min(WIDTH, x_f))
        y_f = max(0, min(HEIGHT, y_f))

        cfg = COUNTING_LINES[self.active_arm]
        if self.active_attr == "start":
            cfg["x1"], cfg["y1"] = x_f, y_f
        else:
            cfg["x2"], cfg["y2"] = x_f, y_f

    def mouseReleaseEvent(self, ev):
        if self.active_arm:
            self.active_arm = None
            self.active_attr = None
            global DRAGGING
            DRAGGING = None
            save_lines_config()

# ===============================================================
#  MAIN WINDOW
# ===============================================================
class TrafficSightWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TrafficSight — Pemantauan Lalu Lintas Kota Yogyakarta")
        self.setMinimumSize(1500, 900)
        theme.apply_theme(self)
        self._fs = False

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # ── TOP BAR: brand + kontrol stream ──
        self.top_bar = QFrame(); self.top_bar.setObjectName("TopBar")
        tl = QHBoxLayout(self.top_bar); tl.setContentsMargins(16, 10, 16, 10); tl.setSpacing(10)

        self.brand_icon = QLabel()
        brand = QLabel("TrafficSight"); brand.setObjectName("BrandTitle")
        self.cam_icon = QLabel()

        self.stream_combo = QComboBox()
        self.stream_combo.setObjectName("StreamCombo")
        self.stream_combo.setFixedHeight(32)
        for n in STREAM_URLS: self.stream_combo.addItem(n)
        self.stream_combo.currentTextChanged.connect(self.change_stream)

        self.btn_theme = QPushButton(); self.btn_theme.setObjectName("BtnNeutral")
        self.btn_theme.setFixedSize(36, 32)
        self.btn_theme.setToolTip("Ganti tema terang/gelap")
        self.btn_theme.clicked.connect(self.toggle_theme)

        self.btn_edit_lines = QPushButton("Edit Garis"); self.btn_edit_lines.setObjectName("BtnNeutral")
        self.btn_pause = QPushButton("Pause"); self.btn_pause.setObjectName("BtnWarning")
        self.btn_stop  = QPushButton("Stop");  self.btn_stop.setObjectName("BtnDanger")
        self.btn_fs    = QPushButton();        self.btn_fs.setObjectName("BtnNeutral")
        self.btn_fs.setFixedSize(36, 32)
        self.btn_fs.setToolTip("Mode layar penuh")
        for b in [self.btn_edit_lines, self.btn_pause, self.btn_stop]: b.setFixedHeight(32)

        self.btn_edit_lines.clicked.connect(self.open_edit_lines)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_stop.clicked.connect(self.stop_stream)
        self.btn_fs.clicked.connect(self.toggle_fullscreen)

        tl.addWidget(self.brand_icon); tl.addWidget(brand)
        tl.addSpacing(10)
        tl.addWidget(self.cam_icon); tl.addWidget(self.stream_combo)
        tl.addStretch()
        tl.addWidget(self.btn_theme)
        tl.addWidget(self.btn_edit_lines); tl.addWidget(self.btn_pause)
        tl.addWidget(self.btn_stop);       tl.addWidget(self.btn_fs)
        root.addWidget(self.top_bar)

        # ── BAND METRIK: terlihat penuh, tidak bergantung tab ──
        self.metric_band = QWidget()
        mb = QHBoxLayout(self.metric_band); mb.setContentsMargins(0, 0, 0, 0); mb.setSpacing(12)
        self._metric_icons = []
        self._card_total, self.lbl_total = self._make_metric_card("Terdeteksi", "radar", "info")
        self._card_over,  self.lbl_overspeed = self._make_metric_card("Overspeed", "gauge", "danger")
        self._card_cross, self.lbl_crossings = self._make_metric_card("Lewat Garis", "route", "accent")
        for c in [self._card_total, self._card_over, self._card_cross]:
            mb.addWidget(c, 1)
        root.addWidget(self.metric_band)

        # ── TENGAH: video + panel samping bertab ──
        middle = QHBoxLayout(); middle.setSpacing(12)

        self.video_label = VideoLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(960, 540)
        vf = QFrame(); vf.setObjectName("VideoFrame")
        vl = QVBoxLayout(vf); vl.setContentsMargins(0, 0, 0, 0)
        vl.addWidget(self.video_label)
        middle.addWidget(vf, stretch=3)

        # Panel samping: tab Ringkasan + Deteksi
        self.side_tabs = QTabWidget()
        self.side_tabs.setObjectName("SideTabs")
        self.side_tabs.setFixedWidth(340)

        summary_tab = QWidget()
        sv = QVBoxLayout(summary_tab); sv.setContentsMargins(12, 12, 12, 12); sv.setSpacing(10)

        gs = QFrame(); gs.setObjectName("MetricCard")
        gl = QVBoxLayout(gs); gl.setContentsMargins(14, 12, 14, 12); gl.setSpacing(8)
        ghr = QHBoxLayout(); ghr.setSpacing(8)
        self.gs_icon = QLabel()
        ghr.addWidget(self.gs_icon)
        gt = QLabel("Geospasial"); gt.setObjectName("CardTitle")
        ghr.addWidget(gt); ghr.addStretch()
        self.lbl_calib = QLabel("● Aktif"); self.lbl_calib.setObjectName("CalibStatus")
        ghr.addWidget(self.lbl_calib)
        gl.addLayout(ghr)
        info = QLabel("Homografi + titik pusat per kendaraan\nppm_x & ppm_y dihitung dinamis")
        info.setObjectName("Muted"); info.setWordWrap(True)
        gl.addWidget(info)
        sv.addWidget(gs)

        lc_frame = QFrame(); lc_frame.setObjectName("MetricCard")
        lc_layout = QVBoxLayout(lc_frame); lc_layout.setContentsMargins(14, 12, 14, 12); lc_layout.setSpacing(8)
        lch = QHBoxLayout(); lch.setSpacing(8)
        self.lc_icon = QLabel()
        lch.addWidget(self.lc_icon)
        lc_title = QLabel("Kendaraan Lewat Garis"); lc_title.setObjectName("CardTitle")
        lch.addWidget(lc_title); lch.addStretch()
        lc_layout.addLayout(lch)
        self.lbl_line_detail = QLabel("Belum ada kendaraan melintas")
        self.lbl_line_detail.setObjectName("Muted"); self.lbl_line_detail.setWordWrap(True)
        lc_layout.addWidget(self.lbl_line_detail)
        sv.addWidget(lc_frame)

        si_frame = QFrame(); si_frame.setObjectName("MetricCard")
        si_layout = QVBoxLayout(si_frame); si_layout.setContentsMargins(14, 12, 14, 12); si_layout.setSpacing(8)
        sih = QHBoxLayout(); sih.setSpacing(8)
        self.si_icon = QLabel()
        sih.addWidget(self.si_icon)
        si_title = QLabel("Sumber Kamera"); si_title.setObjectName("CardTitle")
        sih.addWidget(si_title); sih.addStretch()
        si_layout.addLayout(sih)
        self.lbl_camera = QLabel("Menghubungkan…")
        self.lbl_camera.setObjectName("Muted"); self.lbl_camera.setWordWrap(True)
        si_layout.addWidget(self.lbl_camera)
        sv.addWidget(si_frame)
        sv.addStretch()

        det_tab = QWidget()
        dt = QVBoxLayout(det_tab); dt.setContentsMargins(0, 0, 0, 0); dt.setSpacing(0)

        self.log_table = QTableWidget(0, 5)
        self.log_table.setHorizontalHeaderLabels(["ID", "Kelas", "Kecepatan", "Arah", "Status"])
        self.log_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.log_table.verticalHeader().setVisible(False)
        self.log_table.setObjectName("LogTable")
        self.log_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.log_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.log_table.setAlternatingRowColors(True)
        dt.addWidget(self.log_table)

        self.side_tabs.addTab(summary_tab, "Ringkasan")
        self.side_tabs.addTab(det_tab, "Deteksi")
        middle.addWidget(self.side_tabs)
        root.addLayout(middle, stretch=1)

        self._apply_icons()

        # ── STATUS BAR: pesan kiri, info teknis ringkas kanan ──
        self.known_ids     = set()
        self.overspeed_cnt = 0
        self.status_bar    = QStatusBar(); self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("TrafficSight siap.")
        self.status_labels = {}
        status_lbl = QLabel("● Siap"); status_lbl.setObjectName("StatusLabel")
        status_lbl.setProperty("state", "stopped")
        self.status_labels['status'] = status_lbl
        for key in ['fps', 'buffer', 'delay']:
            lbl = QLabel("--"); lbl.setObjectName("StatusInfo")
            self.status_labels[key] = lbl
        self.status_bar.addPermanentWidget(status_lbl)
        self.status_bar.addPermanentWidget(self._status_info("FPS"))
        self.status_bar.addPermanentWidget(self.status_labels['fps'])
        self.status_bar.addPermanentWidget(self._status_info("Buffer"))
        self.status_bar.addPermanentWidget(self.status_labels['buffer'])
        self.status_bar.addPermanentWidget(self._status_info("Tunda"))
        self.status_bar.addPermanentWidget(self.status_labels['delay'])

        # Timer update line counter info setiap 2 detik
        self._line_timer = QTimer()
        self._line_timer.timeout.connect(self._update_line_counter_label)
        self._line_timer.start(2000)

        self.init_stream()

    def _make_metric_card(self, title, icon_name, color_key):
        card = QFrame(); card.setObjectName("MetricCard")
        h = QHBoxLayout(card); h.setContentsMargins(16, 12, 16, 12); h.setSpacing(12)
        ico = QLabel(); ico.setFixedSize(22, 22); ico.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v = QVBoxLayout(); v.setSpacing(0)
        t = QLabel(title); t.setObjectName("MetricTitle")
        lbl = QLabel("0"); lbl.setObjectName("MetricValue")
        v.addWidget(t); v.addWidget(lbl)
        h.addWidget(ico); h.addLayout(v); h.addStretch()
        self._metric_icons.append((ico, icon_name, color_key))
        return card, lbl

    def _status_info(self, label):
        lbl = QLabel(label); lbl.setObjectName("StatusInfo")
        return lbl

    def _apply_icons(self):
        c = theme.t
        self.btn_theme.setIcon(theme.icon("sun" if c("name") == "dark" else "moon",
                                           c("textSecondary"), 14))
        self.btn_edit_lines.setIcon(theme.icon("sliders-horizontal", c("textSecondary"), 14))
        paused = getattr(self, 'video_thread', None) and self.video_thread.paused
        self.btn_pause.setIcon(theme.icon("play" if paused else "pause", c("onWarning"), 14))
        self.btn_stop.setIcon(theme.icon("square", c("onDanger"), 14))
        self.btn_fs.setIcon(theme.icon("minimize" if self._fs else "maximize",
                                       c("textSecondary"), 14))
        self.brand_icon.setPixmap(theme.icon_pixmap("camera", c("textSecondary"), 16))
        self.cam_icon.setPixmap(theme.icon_pixmap("camera", c("textSecondary"), 14))
        for ico, name, color_key in self._metric_icons:
            ico.setPixmap(theme.icon_pixmap(name, c(color_key), 20))
        self.gs_icon.setPixmap(theme.icon_pixmap("map-pin", c("textSecondary"), 14))
        self.lc_icon.setPixmap(theme.icon_pixmap("route", c("textSecondary"), 14))
        self.si_icon.setPixmap(theme.icon_pixmap("video", c("textSecondary"), 14))
        self.side_tabs.setTabIcon(0, theme.icon("layout-grid", c("textSecondary"), 14))
        self.side_tabs.setTabIcon(1, theme.icon("table-2", c("textSecondary"), 14))

    def _set_status(self, text, state):
        lbl = self.status_labels['status']
        lbl.setProperty("state", state)
        lbl.setText(text)
        lbl.style().unpolish(lbl)
        lbl.style().polish(lbl)

    def toggle_theme(self):
        theme.apply_theme(self, "light" if theme.current() == "dark" else "dark")
        self._apply_icons()

    def toggle_fullscreen(self):
        self._fs = not self._fs
        for w in [self.top_bar, self.metric_band, self.side_tabs, self.status_bar]:
            w.setVisible(not self._fs)
        self._apply_icons()

    # ── STREAM INIT ────────────────────────────────────────
    def init_stream(self):
        if os.path.exists(LOG_FILE): os.remove(LOG_FILE)
        write_log("=== TrafficSight v3.0 START ===")
        load_lines_config()
        self.stream_fps = detect_stream_fps(CURRENT_STREAM_URL)

        cam_name = next((n for n,u in STREAM_URLS.items() if u==CURRENT_STREAM_URL), "Unknown")
        self.streamer = StableStreamer(CURRENT_STREAM_URL, WIDTH, HEIGHT, self.stream_fps).start()

        model_file = "exp-2.pt"
        self.detection_thread = DetectionThread(model_file, cam_name)
        self.detection_thread.speed_estimator.fps = self.stream_fps
        self.detection_thread.start()

        self.status_bar.showMessage("Menghubungkan ke stream...")
        self._set_status("● Menghubungkan", "warmup")
        self.warmup_timer = QTimer()
        self.warmup_timer.timeout.connect(self._check_warmup)
        self.warmup_timer.start(200)
        self.target_fill = min(15, self.streamer.buffer_size)
        self.lbl_camera.setText(f"{cam_name}\n{self.stream_fps:.1f} FPS terdeteksi")

    def _check_warmup(self):
        q = self.streamer.queue_size()
        self.status_labels['buffer'].setText(str(q))
        self.status_labels['delay'].setText(f"{q/self.stream_fps:.1f}s")
        if q >= self.target_fill:
            self.warmup_timer.stop()
            self._start_video()

    def _start_video(self):
        self.video_thread = VideoThread(self.streamer, self.stream_fps, self.detection_thread)
        self.video_thread.frame_ready.connect(self.update_frame)
        self.video_thread.stats_ready.connect(self.update_stats)
        self.video_thread.start()
        self._set_status("● Live", "live")
        self.status_bar.showMessage(f"Stream aktif — TrafficSight v3.0 | DB: {DB_FILE}")

    # ── FRAME UPDATE ───────────────────────────────────────
    def update_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch*w, QImage.Format.Format_RGB888)
        pix    = QPixmap.fromImage(qt_img).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        self.video_label.setPixmap(pix)

        if not hasattr(self, 'detection_thread'): return
        dets = self.detection_thread.get_detections()
        visible = sorted(dets, key=lambda x: x[3], reverse=True)[:30]
        self.log_table.setRowCount(len(visible))

        for i, det in enumerate(visible):
            _, name, conf, speed, obj_id, vx, vy, direction = det
            if obj_id not in self.known_ids:
                self.known_ids.add(obj_id)
                self.lbl_total.setText(str(len(self.known_ids)))
                if speed > OVERSPEED_KMH:
                    self.overspeed_cnt += 1
                    self.lbl_overspeed.setText(str(self.overspeed_cnt))

            is_over = speed > OVERSPEED_KMH
            fg      = theme.t("danger") if is_over else theme.t("textSecondary")
            status  = "Overspeed" if is_over else "Normal"
            cols    = [f"#{obj_id}", name.upper(), f"{speed:.1f} km/h", direction, status]
            for j, text in enumerate(cols):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setForeground(QColor(fg))
                self.log_table.setItem(i, j, item)

    def _update_line_counter_label(self):
        if not hasattr(self, 'detection_thread'): return
        summary = self.detection_thread.get_line_summary()
        self.lbl_crossings.setText(str(summary.get('unique_total', 0)))

        detail_lines = []
        for arm in ["Utara", "Selatan", "Barat", "Timur"]:
            total = summary.get('per_arm', {}).get(arm, 0)
            if total > 0:
                detail_lines.append(f"{arm}: {total}")

        detail = "\n".join(detail_lines) if detail_lines else "Belum ada kendaraan melintas"
        self.lbl_line_detail.setText(detail)

    def update_stats(self, stats):
        self.status_labels['fps'].setText(f"{stats['fps']:.1f}")
        self.status_labels['buffer'].setText(str(stats['buffer']))
        self.status_labels['delay'].setText(f"{stats['delay']:.1f}s")

    # ── CONTROLS ───────────────────────────────────────────
    def toggle_pause(self):
        if not hasattr(self, 'video_thread'): return
        paused = self.video_thread.pause()
        self.btn_pause.setText("Resume" if paused else "Pause")
        self._apply_icons()
        self._set_status("● Ditunda" if paused else "● Live",
                         "paused" if paused else "live")

    def open_edit_lines(self):
        global IS_EDITING_LINES
        IS_EDITING_LINES = not IS_EDITING_LINES
        if IS_EDITING_LINES:
            self.btn_edit_lines.setText("Simpan Garis")
            self.btn_edit_lines.setProperty("active", True)
            self.status_bar.showMessage("Mode edit: tarik titik abu-abu di video untuk mengubah garis.")
        else:
            self.btn_edit_lines.setText("Edit Garis")
            self.btn_edit_lines.setProperty("active", False)
            self.status_bar.showMessage("Stream aktif — Mode edit selesai.")
            save_lines_config()
            write_log("Koordinat garis counting berhasil di-update dan disimpan.")
        self.btn_edit_lines.style().unpolish(self.btn_edit_lines)
        self.btn_edit_lines.style().polish(self.btn_edit_lines)

    def stop_stream(self):
        if hasattr(self, 'video_thread'):   self.video_thread.stop()
        if hasattr(self, 'detection_thread'): self.detection_thread.stop()
        self.streamer.stop()
        self._set_status("● Berhenti", "stopped")
        self.btn_pause.setEnabled(False); self.btn_stop.setEnabled(False)
        self.status_bar.showMessage("Stream dihentikan.")

    def change_stream(self, stream_name):
        global CURRENT_STREAM_URL
        url = STREAM_URLS.get(stream_name)
        if not url or url == CURRENT_STREAM_URL: return
        write_log(f"Pindah stream → {stream_name}")
        self.stop_stream()
        self.lbl_total.setText("0"); self.lbl_overspeed.setText("0")
        self.lbl_crossings.setText("0"); self.lbl_line_detail.setText("Belum ada kendaraan melintas")
        self.known_ids.clear(); self.overspeed_cnt = 0
        self.log_table.setRowCount(0)
        if hasattr(self,'video_thread'):     self.video_thread.wait()
        if hasattr(self,'detection_thread'): self.detection_thread.wait()
        # Reset KalmanBoxTracker counter
        KalmanBoxTracker.count = 0
        CURRENT_STREAM_URL = url
        self.btn_pause.setEnabled(True); self.btn_stop.setEnabled(True)
        self.init_stream()

    def closeEvent(self, event):
        self.stop_stream()
        DB_CONN.close()
        event.accept()


# ===============================================================
#  MAIN
# ===============================================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    theme.load_pref()
    win = TrafficSightWindow()
    win.show()
    sys.exit(app.exec())
