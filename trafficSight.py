# -*- coding: utf-8 -*-
# TrafficSight — Sistem Analisis dan Pemantauan Lalu Lintas Kota Yogyakarta
# v3.1 — UI polish, struktur data terpadu, thread-safe flow, integrasi kalibrasi
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import datetime

import cv2
import numpy as np
from filterpy.kalman import KalmanFilter
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import core
import geometry
import theme

# Ekspor ulang konstanta/helper agar kompatibel dengan modul/tes yang mengimpor trafficSight
STREAM_URLS = core.STREAM_URLS
CURRENT_STREAM_URL = core.DEFAULT_STREAM_URL
WIDTH = core.WIDTH
HEIGHT = core.HEIGHT
LOG_FILE = core.LOG_FILE
DB_FILE = core.DB_FILE
BUFFER_SECONDS = core.BUFFER_SECONDS
FALLBACK_FPS = core.FALLBACK_FPS
OVERSPEED_KMH = core.OVERSPEED_KMH
SPEED_CAP_KMH = core.SPEED_CAP_KMH
LINES_FILE = core.LINES_FILE
MODEL_CANDIDATES = core.MODEL_CANDIDATES
resolve_model_path = core.resolve_model_path
write_log = core.write_log

LINE_STORE = core.CountingLineStore(LINES_FILE)
COUNTING_LINES = LINE_STORE.snapshot()
IS_EDITING_LINES = False
DRAGGING = None  # (arm, "start"|"end") saat ujung garis sedang ditarik


def load_lines_config():
    global COUNTING_LINES
    COUNTING_LINES = LINE_STORE.load(CURRENT_STREAM_URL)
    return COUNTING_LINES


def save_lines_config():
    LINE_STORE.save(CURRENT_STREAM_URL)


# ===============================================================
#  FPS DETECTION
# ===============================================================
def detect_stream_fps(url, timeout=15):
    write_log("Mendeteksi FPS asli stream...")
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate,avg_frame_rate",
        "-of", "csv=p=0", url,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        for part in result.stdout.replace("\n", ",").split(","):
            part = part.strip()
            if "/" in part:
                try:
                    n, d = part.split("/")
                    fps = float(n) / float(d)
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


class FpsProbe(QThread):
    """Deteksi FPS stream di thread terpisah agar GUI tidak membeku."""

    done = pyqtSignal(float)

    def __init__(self, url):
        super().__init__()
        self.url = url

    def run(self):
        fps = detect_stream_fps(self.url)
        self.done.emit(fps)


# ===============================================================
#  STABLE STREAMER
# ===============================================================
class StableStreamer:
    def __init__(self, src, width, height, fps):
        self.src, self.width, self.height, self.fps = src, width, height, fps
        self.buffer_size = max(1, int(BUFFER_SECONDS * fps))
        self.q = queue.Queue(maxsize=self.buffer_size)
        self.stopped = False
        self.proc = None
        self.thread = None
        self._lock = threading.Lock()
        self.cmd = [
            "ffmpeg", "-nostdin",
            "-fflags", "nobuffer", "-flags", "low_delay",
            "-probesize", "32768", "-analyzeduration", "0",
            "-rw_timeout", "5000000",
            "-reconnect", "1", "-reconnect_streamed", "1",
            "-reconnect_delay_max", "5",
            "-i", src,
            "-vsync", "passthrough", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
            "-loglevel", "error", "pipe:1",
        ]

    def _flush(self):
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                return

    def start(self):
        self.proc = subprocess.Popen(
            self.cmd, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
            bufsize=10**8,
        )
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        return self

    def _update(self):
        frame_size = self.width * self.height * 3
        while not self.stopped:
            with self._lock:
                proc = self.proc
            if proc is None or proc.stdout is None:
                break
            raw = proc.stdout.read(frame_size)
            if len(raw) != frame_size:
                if self.stopped:
                    return
                write_log("Koneksi putus, mencoba reconnect...")
                with self._lock:
                    if self.proc:
                        self.proc.kill()
                time.sleep(1)
                if self.stopped:
                    return
                with self._lock:
                    self.proc = subprocess.Popen(
                        self.cmd, stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                        bufsize=10**8,
                    )
                self._flush()
                continue

            frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
            try:
                self.q.put_nowait(frame)
            except queue.Full:
                pass

    def read(self, timeout=10.0):
        return self.q.get(timeout=timeout)

    def queue_size(self):
        return self.q.qsize()

    def stop(self):
        self.stopped = True
        with self._lock:
            if self.proc:
                try:
                    self.proc.kill()
                except OSError:
                    pass
                self.proc = None


# ===============================================================
#  KALMAN TRACKER
# ===============================================================
class KalmanBoxTracker:
    count = 0

    def __init__(self, bbox: tuple, class_name: str, confidence: float):
        self.kf = KalmanFilter(dim_x=8, dim_z=4)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0, 0], [0, 1, 0, 0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0, 0, 1, 0], [0, 0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1],
        ])
        self.kf.H = np.eye(4, 8)
        self.kf.R[2:, 2:] *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        self.kf.Q *= 0.01
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0

        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = x2 - x1, y2 - y1
        self.kf.x[:4] = np.array([cx, cy, w, h]).reshape(4, 1)

        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.class_name = class_name
        self.confidence = confidence

    def predict(self):
        self.kf.predict()
        cx, cy, w, h = self.kf.x[:4].flatten()
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def update(self, bbox: tuple):
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = x2 - x1, y2 - y1
        self.kf.update(np.array([cx, cy, w, h]).reshape(4, 1))

    def get_velocity(self):
        return float(self.kf.x[4, 0]), float(self.kf.x[5, 0])


# ===============================================================
#  SPEED ESTIMATOR
# ===============================================================
class SpeedEstimator:
    def __init__(self, fps: float = FALLBACK_FPS, calib_file: str = core.CALIB_FILE):
        self.fps = fps
        self.calib_file = calib_file
        self._lock = threading.RLock()
        self.speed_smoothing = defaultdict(lambda: deque(maxlen=10))
        self.calibration_data = None
        self.reload_calibration()

    def reload_calibration(self) -> bool:
        """Muat ulang konfigurasi kalibrasi geospasial secara thread-safe."""
        new_data = None
        if os.path.exists(self.calib_file):
            try:
                with open(self.calib_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and data.get("calibrated"):
                    if data.get("mode") == "bebas":
                        data["ppm_x"] = 1.0
                        data["ppm_y"] = 1.0
                        write_log("Kalibrasi geospasial (mode bebas) dimuat — homografi dalam meter.")
                    else:
                        w_res = data["warped_resolution"]["width"]
                        h_res = data["warped_resolution"]["height"]
                        w_real = data["real_world_m"]["width"]
                        l_real = data["real_world_m"]["length"]
                        data["ppm_x"] = w_res / w_real
                        data["ppm_y"] = h_res / l_real
                        write_log(
                            f"Kalibrasi geospasial dimuat. "
                            f"ppm_x={data['ppm_x']:.2f} ppm_y={data['ppm_y']:.2f}"
                        )
                    new_data = data
            except Exception as e:
                write_log(f"Gagal memuat kalibrasi: {e}")
        else:
            write_log("File kalibrasi tidak ditemukan — pakai fallback perspektif.")

        with self._lock:
            self.calibration_data = new_data
            return new_data is not None

    def get_calibration_info(self) -> dict:
        """Ringkasan status kalibrasi untuk ditampilkan di UI."""
        with self._lock:
            data = self.calibration_data
            if not data or not data.get("calibrated"):
                return {
                    "calibrated": False,
                    "mode": "fallback",
                    "status_text": "● Fallback Perspektif",
                    "detail_text": "Belum ada kalibrasi homografi aktif.\nGunakan tombol Kalibrasi untuk hasil akurat.",
                }
            mode = data.get("mode", "persegi")
            if mode == "bebas":
                rw = data.get("warped_resolution") or {}
                w_px = rw.get("width", "--")
                h_px = rw.get("height", "--")
                return {
                    "calibrated": True,
                    "mode": "bebas",
                    "status_text": "● Aktif (Titik Bebas)",
                    "detail_text": (
                        f"Homografi 4 landmark WGS84 (meter dunia)\n"
                        f"Area proyeksi BEV: {w_px} × {h_px} px"
                    ),
                }
            ppm_x = data.get("ppm_x", 0.0)
            ppm_y = data.get("ppm_y", 0.0)
            rw = data.get("real_world_m") or {}
            return {
                "calibrated": True,
                "mode": "persegi",
                "status_text": "● Aktif (Persegi)",
                "detail_text": (
                    f"Homografi area {rw.get('width', '?')} × {rw.get('length', '?')} m\n"
                    f"Skala: ppm_x={ppm_x:.1f} · ppm_y={ppm_y:.1f} px/m"
                ),
            }

    def estimate_speed(self, track_id: int, velocity: tuple,
                       cx: int, cy: int, max_y: int) -> float:
        vx, vy = velocity

        with self._lock:
            data = self.calibration_data

        if data and data.get("calibrated"):
            M = np.array(data["transform_matrix"], dtype=np.float32)
            ppm_x = data["ppm_x"]
            ppm_y = data["ppm_y"]

            p1 = np.array([[[float(cx), float(cy)]]], dtype=np.float32)
            p2 = np.array([[[float(cx + vx), float(cy + vy)]]], dtype=np.float32)

            p1w = cv2.perspectiveTransform(p1, M)
            p2w = cv2.perspectiveTransform(p2, M)

            dx_m = (p2w[0, 0, 0] - p1w[0, 0, 0]) / ppm_x
            dy_m = (p2w[0, 0, 1] - p1w[0, 0, 1]) / ppm_y
            speed_kmh = math.sqrt(dx_m**2 + dy_m**2) * self.fps * 3.6
        else:
            horizon_y = 200
            t = max(0.0, min(1.0, (cy - horizon_y) / max(max_y - horizon_y, 1)))
            ppm = 1.0 / (0.4 * (1 - t) + 0.02 * t)
            speed_kmh = math.sqrt(vx**2 + vy**2) * self.fps / ppm * 3.6

        alpha = 0.35
        buf = self.speed_smoothing[track_id]
        smoothed = alpha * speed_kmh + (1 - alpha) * buf[-1] if buf else speed_kmh
        buf.append(smoothed)
        return round(smoothed, 1)


# ===============================================================
#  VIRTUAL LINE COUNTER
# ===============================================================
class VirtualLineCounter:
    """Penghitung kendaraan melewati garis virtual (maksimum 1 hitungan per kendaraan)."""

    def __init__(self, line_store: core.CountingLineStore, db: core.TrafficDatabase):
        self.line_store = line_store
        self.db = db
        self.prev_pos = {}
        self.counted = set()
        self.counts_arm = defaultdict(int)
        self._lock = threading.Lock()

    def update(self, track_id: int, cx: int, cy: int, class_name: str,
               speed_kmh: float, camera: str) -> bool:
        lines = self.line_store.snapshot()
        with self._lock:
            if track_id in self.counted:
                return False
            prev = self.prev_pos.get(track_id)
            self.prev_pos[track_id] = (cx, cy)
            if prev is None:
                return False

            for arm, cfg in lines.items():
                if geometry.segment_intersect(
                    prev, (cx, cy), (cfg["x1"], cfg["y1"]), (cfg["x2"], cfg["y2"])
                ):
                    self.counted.add(track_id)
                    self.counts_arm[arm] += 1
                    self.db.insert_crossing(camera, track_id, class_name, speed_kmh, arm)
                    write_log(f"[LINE] {class_name} #{track_id} lewat {arm} {speed_kmh:.1f} km/h")
                    return True
            return False

    def get_summary(self) -> dict:
        with self._lock:
            return {"unique_total": len(self.counted), "per_arm": dict(self.counts_arm)}

    def remove(self, track_id: int):
        with self._lock:
            self.prev_pos.pop(track_id, None)
            self.counted.discard(track_id)


# ===============================================================
#  DETECTION THREAD
# ===============================================================
class DetectionThread(QThread):
    def __init__(
        self,
        model_path: str,
        camera_name: str,
        line_store: core.CountingLineStore,
        db: core.TrafficDatabase,
    ):
        super().__init__()
        self.model_path = model_path
        self.camera_name = camera_name
        self.line_store = line_store
        self.db = db
        self.running = True
        self._lock = threading.Lock()
        self.frame_to_process = None
        self.detections: list[core.Detection] = []

        self.kf_trackers = {}
        self.speed_estimator = SpeedEstimator(fps=FALLBACK_FPS)
        self.line_counter = VirtualLineCounter(line_store, db)

        self._last_db_write = defaultdict(float)
        self._DB_INTERVAL = 2.0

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
                    dets: list[core.Detection] = []
                    current_ids = []

                    for r in results:
                        for box in r.boxes:
                            if box.id is None:
                                continue
                            obj_id = int(box.id[0].cpu().numpy())
                            current_ids.append(obj_id)

                            b = box.xyxy[0].cpu().numpy().astype(int)
                            cls = int(box.cls[0].cpu().numpy())
                            conf = float(box.conf[0].cpu().numpy())
                            name = self.model.names[cls]
                            x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])

                            if obj_id not in self.kf_trackers:
                                self.kf_trackers[obj_id] = KalmanBoxTracker((x1, y1, x2, y2), name, conf)

                            tracker = self.kf_trackers[obj_id]
                            tracker.predict()
                            tracker.update((x1, y1, x2, y2))
                            vx, vy = tracker.get_velocity()

                            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                            max_y = frame.shape[0]

                            speed_kmh = min(
                                self.speed_estimator.estimate_speed(obj_id, (vx, vy), cx, cy, max_y),
                                SPEED_CAP_KMH,
                            )
                            dir_ui, dir_ascii = core.classify_direction(vx, vy)

                            self.line_counter.update(obj_id, cx, cy, name, speed_kmh, self.camera_name)

                            now = time.time()
                            if now - self._last_db_write[obj_id] >= self._DB_INTERVAL:
                                self.db.insert_detection(
                                    self.camera_name, obj_id, name, speed_kmh, cx, cy, dir_ui
                                )
                                self._last_db_write[obj_id] = now

                            dets.append(
                                core.Detection(
                                    bbox=(x1, y1, x2, y2),
                                    class_name=name,
                                    confidence=conf,
                                    speed_kmh=speed_kmh,
                                    track_id=obj_id,
                                    vx=vx,
                                    vy=vy,
                                    direction=dir_ui,
                                    direction_ascii=dir_ascii,
                                )
                            )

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
            self.frame_to_process = frame.copy()

    def get_detections(self) -> list[core.Detection]:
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

    def __init__(self, streamer, fps, detection_thread, line_store: core.CountingLineStore):
        super().__init__()
        self.streamer = streamer
        self.fps = fps
        self.detection_thread = detection_thread
        self.line_store = line_store
        self.frame_duration = 1.0 / fps
        self.running = True
        self.paused = False
        self.frame_count = 0
        self.health_timer = time.time()
        self.next_frame_time = time.time()

        self.trajectory_mask = None
        self.background_frame = None
        self.last_centroids = {}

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
                self.detection_thread.update_frame(frame)
                detections = self.detection_thread.get_detections()

                h_frame, w_frame = frame.shape[:2]
                if self.trajectory_mask is None:
                    self.trajectory_mask = np.zeros((h_frame, w_frame, 3), dtype=np.uint8)
                if self.background_frame is None:
                    self.background_frame = frame.copy()
                if not detections:
                    self.background_frame = frame.copy()

                ol = theme.OVERLAY
                lines = self.line_store.snapshot()
                for arm, cfg in lines.items():
                    p1 = (cfg["x1"], cfg["y1"])
                    p2 = (cfg["x2"], cfg["y2"])
                    cv2.line(frame, p1, p2, ol["line"], 2, cv2.LINE_AA)
                    theme.put_text(frame, arm, (p1[0], max(24, p1[1] - 8)), (255, 255, 255), 0.6, 2)
                    if IS_EDITING_LINES:
                        for label, pt in (("start", p1), ("end", p2)):
                            active = DRAGGING == (arm, label)
                            color = ol["line"] if active else ol["handle"]
                            cv2.circle(frame, pt, 10, color, -1, cv2.LINE_AA)
                            cv2.circle(frame, pt, 10, ol["label_text"], 1, cv2.LINE_AA)

                if detections:
                    current_ids = []
                    for det in detections:
                        x1, y1, x2, y2 = det.bbox
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                        current_ids.append(det.track_id)

                        if det.track_id in self.last_centroids:
                            cv2.line(
                                self.trajectory_mask,
                                self.last_centroids[det.track_id],
                                (cx, cy),
                                ol["trajectory"],
                                2,
                                cv2.LINE_AA,
                            )
                        self.last_centroids[det.track_id] = (cx, cy)

                        color = ol["bbox_over"] if det.speed_kmh > OVERSPEED_KMH else ol["bbox"]
                        corner_len = 15
                        for px, py in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
                            dx = corner_len if px == x1 else -corner_len
                            dy = corner_len if py == y1 else -corner_len
                            cv2.line(frame, (px, py), (px + dx, py), color, 2)
                            cv2.line(frame, (px, py), (px, py + dy), color, 2)

                        cv2.arrowedLine(
                            frame,
                            (cx, cy),
                            (int(cx + det.vx * 5), int(cy + det.vy * 5)),
                            ol["velocity"],
                            2,
                        )
                        cv2.circle(frame, (cx, cy), 4, ol["centroid"], -1)

                        # Gunakan label arah ASCII karena cv2.putText tidak merender panah Unicode
                        text = f"[{det.track_id}] {det.class_name.upper()} {det.speed_kmh:.1f}km/h {det.direction_ascii}"
                        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                        bh = th + base + 10
                        top_y = max(bh, y1)
                        cv2.rectangle(frame, (x1, top_y - bh), (x1 + tw + 10, top_y), color, -1)
                        cv2.putText(
                            frame,
                            text,
                            (x1 + 5, top_y - base - 5),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )

                    for k in [k for k in self.last_centroids if k not in current_ids]:
                        del self.last_centroids[k]
                else:
                    self.last_centroids.clear()

            now = time.time()
            lag = now - self.next_frame_time
            if lag > 0.25:
                self.next_frame_time = now + self.frame_duration
                continue
            wait = self.next_frame_time - now
            if wait > 0:
                time.sleep(wait)
            self.next_frame_time += self.frame_duration

            self.frame_ready.emit(frame)
            self.frame_count += 1

            now = time.time()
            if now - self.health_timer >= 5.0:
                elapsed = now - self.health_timer
                fps_actual = self.frame_count / elapsed
                q = self.streamer.queue_size()
                self.stats_ready.emit({
                    "fps": fps_actual,
                    "buffer": q,
                    "delay": q / self.fps,
                    "target_fps": self.fps,
                })
                self.frame_count = 0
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
        cam = core.stream_name_for_url(CURRENT_STREAM_URL)
        ol = theme.OVERLAY
        theme.put_text(result, "TrafficSight - PETA TRAJEKTORI", (30, 50), ol["line"], 1.0, 2)
        theme.put_text(result, f"Lokasi: {cam}", (30, 90), (255, 255, 255), 0.8, 2)
        theme.put_text(
            result, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            (30, 120), (210, 210, 210), 0.6, 1,
        )
        fname = f"trajectory_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(fname, result)
        write_log(f"Trajectory saved: {fname}")


# ===============================================================
#  VIDEO DISPLAY & INTERACTIVE LINE EDITOR
# ===============================================================
class VideoLabel(QLabel):
    def __init__(self, line_store: core.CountingLineStore, parent=None):
        super().__init__(parent)
        self.line_store = line_store
        self.active_arm = None
        self.active_attr = None
        self._frame_w = WIDTH
        self._frame_h = HEIGHT
        self.setMouseTracking(True)

    def set_frame_dimensions(self, w: int, h: int) -> None:
        if w > 0 and h > 0:
            self._frame_w = w
            self._frame_h = h

    def get_frame_coords(self, x_label, y_label):
        pix = self.pixmap()
        if not pix or pix.isNull() or pix.width() <= 0 or pix.height() <= 0:
            return 0, 0
        lbl_w, lbl_h = self.width(), self.height()
        pix_w, pix_h = pix.width(), pix.height()

        pad_x = (lbl_w - pix_w) / 2.0
        pad_y = (lbl_h - pix_h) / 2.0

        x_frame = int(((x_label - pad_x) / pix_w) * self._frame_w)
        y_frame = int(((y_label - pad_y) / pix_h) * self._frame_h)
        return x_frame, y_frame

    def _hit_test(self, x_f, y_f):
        best, best_d = None, 60
        for arm, cfg in self.line_store.snapshot().items():
            for label, pt in (("start", (cfg["x1"], cfg["y1"])), ("end", (cfg["x2"], cfg["y2"]))):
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
            arm, _ = self._hit_test(x_f, y_f)
            self.setCursor(
                Qt.CursorShape.PointingHandCursor if arm is not None else Qt.CursorShape.CrossCursor
            )
            return

        x_f = max(0, min(self._frame_w, x_f))
        y_f = max(0, min(self._frame_h, y_f))
        self.line_store.set_endpoint(self.active_arm, self.active_attr, x_f, y_f)

    def mouseReleaseEvent(self, ev):
        if self.active_arm:
            self.active_arm = None
            self.active_attr = None
            global DRAGGING
            DRAGGING = None
            save_lines_config()
            global COUNTING_LINES
            COUNTING_LINES = self.line_store.snapshot()


# ===============================================================
#  MAIN WINDOW
# ===============================================================
class TrafficSightWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TrafficSight — Pemantauan Lalu Lintas Kota Yogyakarta")
        self.setMinimumSize(1100, 680)
        self.resize(1360, 820)
        theme.apply_theme(self)

        self.db = core.TrafficDatabase(DB_FILE)
        self.metrics = core.SessionMetrics(OVERSPEED_KMH)
        self._fs = False
        self._stream_active = False
        self._overspeed_only = False
        self._last_table_update = 0.0
        self._model_path = resolve_model_path()
        self._calib_window = None

        self.streamer = None
        self.detection_thread = None
        self.video_thread = None
        self._probe = None
        self.warmup_timer = None
        self.stream_fps = FALLBACK_FPS

        self._build_ui()
        self._apply_icons()
        self._refresh_calibration_card()

        self._line_timer = QTimer(self)
        self._line_timer.timeout.connect(self._update_line_counter_label)
        self._line_timer.start(1500)

        self.init_stream()

    def _build_ui(self):
        central = QWidget()
        central.setObjectName("CentralRoot")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 10)
        root.setSpacing(10)

        # ── TOP BAR ──
        self.top_bar = QFrame()
        self.top_bar.setObjectName("TopBar")
        tl = QHBoxLayout(self.top_bar)
        tl.setContentsMargins(14, 9, 14, 9)
        tl.setSpacing(8)

        self.brand_icon = QLabel()
        brand = QLabel("TrafficSight")
        brand.setObjectName("BrandTitle")

        sep = QFrame()
        sep.setObjectName("Divider")
        sep.setFixedHeight(20)

        self.cam_icon = QLabel()
        self.stream_combo = QComboBox()
        self.stream_combo.setObjectName("StreamCombo")
        self.stream_combo.setFixedHeight(32)
        for name in STREAM_URLS:
            self.stream_combo.addItem(name)
        self.stream_combo.currentTextChanged.connect(self.change_stream)

        self.btn_calib = QPushButton("Kalibrasi")
        self.btn_calib.setObjectName("BtnNeutral")
        self.btn_calib.setToolTip("Buka kalibrasi geospasial homografi")

        self.btn_edit_lines = QPushButton("Edit Garis")
        self.btn_edit_lines.setObjectName("BtnNeutral")
        self.btn_edit_lines.setToolTip("Ubah posisi garis hitung di video (Shortcut: E)")

        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setObjectName("BtnWarning")
        self.btn_pause.setToolTip("Jeda / lanjutkan pemutaran video (Shortcut: Spasi)")

        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setObjectName("BtnDanger")
        self.btn_stop.setToolTip("Hentikan atau mulai ulang stream kamera")

        self.btn_theme = QPushButton()
        self.btn_theme.setObjectName("BtnNeutral")
        self.btn_theme.setFixedSize(34, 32)
        self.btn_theme.setToolTip("Ganti tema gelap / terang")

        self.btn_fs = QPushButton()
        self.btn_fs.setObjectName("BtnNeutral")
        self.btn_fs.setFixedSize(34, 32)
        self.btn_fs.setToolTip("Mode layar penuh (Shortcut: F11 / Esc)")

        for b in (self.btn_calib, self.btn_edit_lines, self.btn_pause, self.btn_stop):
            b.setFixedHeight(32)

        self.btn_calib.clicked.connect(self.open_calibration)
        self.btn_edit_lines.clicked.connect(self.open_edit_lines)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_stop.clicked.connect(self.toggle_stream_running)
        self.btn_theme.clicked.connect(self.toggle_theme)
        self.btn_fs.clicked.connect(self.toggle_fullscreen)

        tl.addWidget(self.brand_icon)
        tl.addWidget(brand)
        tl.addSpacing(4)
        tl.addWidget(sep)
        tl.addSpacing(4)
        tl.addWidget(self.cam_icon)
        tl.addWidget(self.stream_combo)
        tl.addStretch()
        tl.addWidget(self.btn_calib)
        tl.addWidget(self.btn_edit_lines)
        tl.addWidget(self.btn_pause)
        tl.addWidget(self.btn_stop)
        tl.addWidget(self.btn_theme)
        tl.addWidget(self.btn_fs)
        root.addWidget(self.top_bar)

        # ── BAND METRIK (4 Kartu KPI) ──
        self.metric_band = QWidget()
        self.metric_band.setObjectName("TabPage")
        mb = QHBoxLayout(self.metric_band)
        mb.setContentsMargins(0, 0, 0, 0)
        mb.setSpacing(10)
        self._metric_icons = []

        self._card_total, self.lbl_total = self._make_metric_card("Terdeteksi", "radar", "info", "unik")
        self._card_over, self.lbl_overspeed = self._make_metric_card("Overspeed (>60)", "gauge", "danger", "unik")
        self._card_cross, self.lbl_crossings = self._make_metric_card("Lewat Garis", "route", "accent", "kendaraan")
        self._card_avg, self.lbl_avg_speed = self._make_metric_card("Rata-rata Aktif", "activity", "success", "km/h")

        for c in (self._card_total, self._card_over, self._card_cross, self._card_avg):
            mb.addWidget(c, 1)
        root.addWidget(self.metric_band)

        # ── TENGAH: Video + Panel Samping ──
        middle = QHBoxLayout()
        middle.setSpacing(10)

        vf = QFrame()
        vf.setObjectName("VideoFrame")
        vl = QGridLayout(vf)
        vl.setContentsMargins(0, 0, 0, 0)

        self.video_label = VideoLabel(LINE_STORE)
        self.video_label.setObjectName("VideoPlaceholder")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 360)
        self.video_label.setText("Menghubungkan ke stream kamera…")
        vl.addWidget(self.video_label, 0, 0)

        # Pill keluar fullscreen di pojok kanan-atas video (hanya terlihat saat fullscreen)
        self.fs_pill = QFrame()
        self.fs_pill.setObjectName("FloatingPill")
        fpl = QHBoxLayout(self.fs_pill)
        fpl.setContentsMargins(10, 5, 6, 5)
        fpl.setSpacing(8)
        fs_hint = QLabel("Esc / F11 untuk keluar")
        fs_hint.setObjectName("Muted")
        self.btn_exit_fs = QPushButton("Keluar Layar Penuh")
        self.btn_exit_fs.setObjectName("BtnGhost")
        self.btn_exit_fs.clicked.connect(self.toggle_fullscreen)
        fpl.addWidget(fs_hint)
        fpl.addWidget(self.btn_exit_fs)
        self.fs_pill.hide()
        vl.addWidget(self.fs_pill, 0, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        vl.setContentsMargins(0, 0, 0, 0)

        middle.addWidget(vf, stretch=3)

        # Panel Samping Bertab
        self.side_tabs = QTabWidget()
        self.side_tabs.setObjectName("SideTabs")
        self.side_tabs.setFixedWidth(360)

        # Tab 1: Ringkasan (scrollable)
        summary_scroll = QScrollArea()
        summary_scroll.setWidgetResizable(True)
        summary_scroll.setFrameShape(QFrame.Shape.NoFrame)
        summary_content = QWidget()
        summary_content.setObjectName("ScrollContent")
        sv = QVBoxLayout(summary_content)
        sv.setContentsMargins(12, 12, 12, 12)
        sv.setSpacing(10)

        # Kartu Geospasial
        gs = QFrame()
        gs.setObjectName("MetricCard")
        gl = QVBoxLayout(gs)
        gl.setContentsMargins(14, 12, 14, 12)
        gl.setSpacing(8)
        ghr = QHBoxLayout()
        ghr.setSpacing(8)
        self.gs_icon = QLabel()
        gt = QLabel("Geospasial")
        gt.setObjectName("CardTitle")
        self.lbl_calib = QLabel("● Memeriksa…")
        self.lbl_calib.setObjectName("CalibStatus")
        ghr.addWidget(self.gs_icon)
        ghr.addWidget(gt)
        ghr.addStretch()
        ghr.addWidget(self.lbl_calib)
        gl.addLayout(ghr)

        self.lbl_calib_info = QLabel("Memuat konfigurasi kalibrasi…")
        self.lbl_calib_info.setObjectName("Muted")
        self.lbl_calib_info.setWordWrap(True)
        gl.addWidget(self.lbl_calib_info)

        gs_actions = QHBoxLayout()
        gs_actions.setSpacing(6)
        self.btn_gs_calib = QPushButton("Buka Kalibrasi")
        self.btn_gs_calib.setObjectName("BtnGhost")
        self.btn_gs_calib.clicked.connect(self.open_calibration)
        self.btn_gs_reload = QPushButton("Muat Ulang")
        self.btn_gs_reload.setObjectName("BtnGhost")
        self.btn_gs_reload.clicked.connect(self.reload_calibration_now)
        gs_actions.addWidget(self.btn_gs_calib)
        gs_actions.addWidget(self.btn_gs_reload)
        gs_actions.addStretch()
        gl.addLayout(gs_actions)
        sv.addWidget(gs)

        # Kartu Garis Virtual (Grid 2x2 per Lengan)
        lc_frame = QFrame()
        lc_frame.setObjectName("MetricCard")
        lc_layout = QVBoxLayout(lc_frame)
        lc_layout.setContentsMargins(14, 12, 14, 12)
        lc_layout.setSpacing(8)
        lch = QHBoxLayout()
        lch.setSpacing(8)
        self.lc_icon = QLabel()
        lc_title = QLabel("Kendaraan Lewat Garis")
        lc_title.setObjectName("CardTitle")
        self.btn_reset_lines = QPushButton("Reset Garis")
        self.btn_reset_lines.setObjectName("BtnGhost")
        self.btn_reset_lines.setToolTip("Kembalikan posisi garis ke bawaan")
        self.btn_reset_lines.clicked.connect(self.reset_lines_to_default)
        lch.addWidget(self.lc_icon)
        lch.addWidget(lc_title)
        lch.addStretch()
        lch.addWidget(self.btn_reset_lines)
        lc_layout.addLayout(lch)

        arm_grid = QGridLayout()
        arm_grid.setSpacing(8)
        self.arm_labels = {}
        for idx, arm in enumerate(core.ARMS):
            tile = QFrame()
            tile.setObjectName("ArmTile")
            tv = QVBoxLayout(tile)
            tv.setContentsMargins(10, 7, 10, 7)
            tv.setSpacing(2)
            a_lbl = QLabel(arm)
            a_lbl.setObjectName("ArmLabel")
            a_val = QLabel("0")
            a_val.setObjectName("ArmValue")
            tv.addWidget(a_lbl)
            tv.addWidget(a_val)
            arm_grid.addWidget(tile, idx // 2, idx % 2)
            self.arm_labels[arm] = a_val
        lc_layout.addLayout(arm_grid)
        sv.addWidget(lc_frame)

        # Kartu Sumber Kamera & Model
        si_frame = QFrame()
        si_frame.setObjectName("MetricCard")
        si_layout = QVBoxLayout(si_frame)
        si_layout.setContentsMargins(14, 12, 14, 12)
        si_layout.setSpacing(6)
        sih = QHBoxLayout()
        sih.setSpacing(8)
        self.si_icon = QLabel()
        si_title = QLabel("Sumber Kamera & Model")
        si_title.setObjectName("CardTitle")
        sih.addWidget(self.si_icon)
        sih.addWidget(si_title)
        sih.addStretch()
        si_layout.addLayout(sih)
        self.lbl_camera = QLabel("Menghubungkan…")
        self.lbl_camera.setObjectName("Muted")
        self.lbl_camera.setWordWrap(True)
        si_layout.addWidget(self.lbl_camera)
        sv.addWidget(si_frame)
        sv.addStretch()

        summary_scroll.setWidget(summary_content)

        # Tab 2: Deteksi Langsung + Filter Overspeed
        det_tab = QWidget()
        det_tab.setObjectName("TabPage")
        dt = QVBoxLayout(det_tab)
        dt.setContentsMargins(0, 0, 0, 0)
        dt.setSpacing(0)

        det_header = QWidget()
        det_header.setObjectName("TabPage")
        dhl = QHBoxLayout(det_header)
        dhl.setContentsMargins(12, 8, 12, 8)
        dhl.setSpacing(8)
        self.lbl_active_count = QLabel("0 kendaraan aktif")
        self.lbl_active_count.setObjectName("Muted")
        self.btn_filter_over = QPushButton("Hanya Overspeed")
        self.btn_filter_over.setObjectName("FilterChip")
        self.btn_filter_over.setProperty("active", False)
        self.btn_filter_over.clicked.connect(self.toggle_overspeed_filter)
        dhl.addWidget(self.lbl_active_count)
        dhl.addStretch()
        dhl.addWidget(self.btn_filter_over)
        dt.addWidget(det_header)

        self.log_table = QTableWidget(0, 5)
        self.log_table.setHorizontalHeaderLabels(["ID", "Kelas", "Kecepatan", "Arah", "Status"])
        header = self.log_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.log_table.verticalHeader().setVisible(False)
        self.log_table.verticalHeader().setDefaultSectionSize(28)
        self.log_table.setObjectName("LogTable")
        self.log_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.log_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.log_table.setAlternatingRowColors(True)
        dt.addWidget(self.log_table, stretch=1)

        self.side_tabs.addTab(summary_scroll, "Ringkasan")
        self.side_tabs.addTab(det_tab, "Deteksi")
        middle.addWidget(self.side_tabs)
        root.addLayout(middle, stretch=1)

        # ── STATUS BAR ──
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("TrafficSight siap.")
        self.status_labels = {}

        status_lbl = QLabel("● Siap")
        status_lbl.setObjectName("StatusLabel")
        status_lbl.setProperty("state", "stopped")
        self.status_labels["status"] = status_lbl
        for key in ("fps", "buffer", "delay"):
            lbl = QLabel("--")
            lbl.setObjectName("StatusInfo")
            self.status_labels[key] = lbl

        self.status_bar.addPermanentWidget(status_lbl)
        self.status_bar.addPermanentWidget(self._status_info("FPS"))
        self.status_bar.addPermanentWidget(self.status_labels["fps"])
        self.status_bar.addPermanentWidget(self._status_info("Buffer"))
        self.status_bar.addPermanentWidget(self.status_labels["buffer"])
        self.status_bar.addPermanentWidget(self._status_info("Tunda"))
        self.status_bar.addPermanentWidget(self.status_labels["delay"])

    def _make_metric_card(self, title, icon_name, color_key, unit_text=""):
        card = QFrame()
        card.setObjectName("MetricCard")
        h = QHBoxLayout(card)
        h.setContentsMargins(14, 10, 14, 10)
        h.setSpacing(12)

        badge = QFrame()
        badge.setObjectName("IconBadge")
        badge.setProperty("tone", color_key)
        badge.setFixedSize(36, 36)
        bl = QVBoxLayout(badge)
        bl.setContentsMargins(0, 0, 0, 0)
        ico = QLabel()
        ico.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bl.addWidget(ico)

        v = QVBoxLayout()
        v.setSpacing(1)
        t_lbl = QLabel(title)
        t_lbl.setObjectName("MetricTitle")

        val_row = QHBoxLayout()
        val_row.setSpacing(5)
        val_row.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel("0")
        lbl.setObjectName("MetricValue")
        val_row.addWidget(lbl)
        if unit_text:
            u_lbl = QLabel(unit_text)
            u_lbl.setObjectName("MetricUnit")
            val_row.addWidget(u_lbl, alignment=Qt.AlignmentFlag.AlignBottom)
        val_row.addStretch()

        v.addWidget(t_lbl)
        v.addLayout(val_row)
        h.addWidget(badge)
        h.addLayout(v)
        h.addStretch()
        self._metric_icons.append((ico, icon_name, color_key))
        return card, lbl

    def _status_info(self, label):
        lbl = QLabel(label)
        lbl.setObjectName("StatusInfo")
        return lbl

    def _apply_icons(self):
        c = theme.t
        self.btn_theme.setIcon(
            theme.icon("sun" if c("name") == "dark" else "moon", c("textSecondary"), 14)
        )
        self.btn_calib.setIcon(theme.icon("compass", c("textSecondary"), 14))
        self.btn_edit_lines.setIcon(
            theme.icon(
                "sliders-horizontal",
                c("accentText") if IS_EDITING_LINES else c("textSecondary"),
                14,
            )
        )
        paused = self.video_thread is not None and self.video_thread.paused
        self.btn_pause.setIcon(theme.icon("play" if paused else "pause", c("onWarning"), 14))
        if self._stream_active:
            self.btn_stop.setIcon(theme.icon("square", c("onDanger"), 14))
        else:
            self.btn_stop.setIcon(theme.icon("play", c("onSuccess"), 14))
        self.btn_fs.setIcon(
            theme.icon("minimize" if self._fs else "maximize", c("textSecondary"), 14)
        )
        self.brand_icon.setPixmap(theme.icon_pixmap("camera", c("accent"), 17))
        self.cam_icon.setPixmap(theme.icon_pixmap("video", c("textSecondary"), 14))
        for ico, name, color_key in self._metric_icons:
            ico.setPixmap(theme.icon_pixmap(name, c(color_key), 18))
        self.gs_icon.setPixmap(theme.icon_pixmap("map-pin", c("textSecondary"), 14))
        self.lc_icon.setPixmap(theme.icon_pixmap("route", c("textSecondary"), 14))
        self.si_icon.setPixmap(theme.icon_pixmap("camera", c("textSecondary"), 14))
        self.btn_gs_calib.setIcon(theme.icon("compass", c("textSecondary"), 13))
        self.btn_gs_reload.setIcon(theme.icon("refresh-cw", c("textSecondary"), 13))
        self.btn_reset_lines.setIcon(theme.icon("rotate-ccw", c("textSecondary"), 12))
        self.btn_filter_over.setIcon(
            theme.icon(
                "alert-triangle",
                c("danger") if self._overspeed_only else c("textSecondary"),
                12,
            )
        )
        self.side_tabs.setTabIcon(0, theme.icon("layout-grid", c("textSecondary"), 14))
        self.side_tabs.setTabIcon(1, theme.icon("table-2", c("textSecondary"), 14))

    def _set_status(self, text, state):
        lbl = self.status_labels["status"]
        lbl.setProperty("state", state)
        lbl.setText(text)
        lbl.style().unpolish(lbl)
        lbl.style().polish(lbl)

    def _refresh_calibration_card(self):
        estimator = (
            self.detection_thread.speed_estimator
            if self.detection_thread is not None
            else SpeedEstimator(self.stream_fps)
        )
        info = estimator.get_calibration_info()
        self.lbl_calib.setText(info["status_text"])
        self.lbl_calib.setProperty("state", "ok" if info["calibrated"] else "warn")
        self.lbl_calib.style().unpolish(self.lbl_calib)
        self.lbl_calib.style().polish(self.lbl_calib)
        self.lbl_calib_info.setText(info["detail_text"])

    def reload_calibration_now(self):
        if self.detection_thread is not None:
            ok = self.detection_thread.speed_estimator.reload_calibration()
        else:
            ok = os.path.exists(core.CALIB_FILE)
        self._refresh_calibration_card()
        self.status_bar.showMessage(
            "Kalibrasi geospasial dimuat ulang." if ok else "File kalibrasi tidak ditemukan — menggunakan fallback."
        )

    def open_calibration(self):
        from geospatial_calibration_gui import CalibrationDashboard

        if self._calib_window is None:
            self._calib_window = CalibrationDashboard()
            self._calib_window.calibrationSaved.connect(self.reload_calibration_now)
        self._calib_window.set_stream_url(CURRENT_STREAM_URL)
        theme.apply_theme(self._calib_window)
        if hasattr(self._calib_window, "_apply_icons"):
            self._calib_window._apply_icons()
        self._calib_window.show()
        self._calib_window.raise_()
        self._calib_window.activateWindow()

    def toggle_theme(self):
        next_theme = "light" if theme.current() == "dark" else "dark"
        theme.apply_theme(self, next_theme)
        self._apply_icons()
        if self._calib_window is not None and self._calib_window.isVisible():
            theme.apply_theme(self._calib_window, next_theme)
            if hasattr(self._calib_window, "_apply_icons"):
                self._calib_window._apply_icons()

    def toggle_fullscreen(self):
        self._fs = not self._fs
        for w in (self.top_bar, self.metric_band, self.side_tabs, self.status_bar):
            w.setVisible(not self._fs)
        self.fs_pill.setVisible(self._fs)
        if self._fs:
            self.showFullScreen()
        else:
            self.showNormal()
        self._apply_icons()

    def toggle_overspeed_filter(self):
        self._overspeed_only = not self._overspeed_only
        self.btn_filter_over.setProperty("active", self._overspeed_only)
        self.btn_filter_over.style().unpolish(self.btn_filter_over)
        self.btn_filter_over.style().polish(self.btn_filter_over)
        self._apply_icons()
        self._last_table_update = 0.0  # Segarkan tabel seketika

    def reset_lines_to_default(self):
        global COUNTING_LINES
        COUNTING_LINES = LINE_STORE.reset_defaults(CURRENT_STREAM_URL)
        self.status_bar.showMessage("Posisi 4 garis hitung dikembalikan ke posisi bawaan.")
        write_log("Garis hitung di-reset ke bawaan.")

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Escape and self._fs:
            self.toggle_fullscreen()
        elif key == Qt.Key.Key_F11:
            self.toggle_fullscreen()
        elif key == Qt.Key.Key_Space and self._stream_active:
            self.toggle_pause()
        elif key == Qt.Key.Key_E:
            self.open_edit_lines()
        else:
            super().keyPressEvent(event)

    # ── STREAM LIFECYCLE ───────────────────────────────────
    def init_stream(self):
        if os.path.exists(LOG_FILE):
            try:
                os.remove(LOG_FILE)
            except OSError:
                pass
        write_log("=== TrafficSight v3.1 START ===")
        load_lines_config()
        self.stream_fps = FALLBACK_FPS
        self._stream_active = True

        self.btn_pause.setEnabled(False)
        self.btn_pause.setText("Pause")
        self.btn_stop.setObjectName("BtnDanger")
        self.btn_stop.setText("Stop")
        self.btn_stop.setEnabled(True)
        self.btn_stop.style().unpolish(self.btn_stop)
        self.btn_stop.style().polish(self.btn_stop)
        self._apply_icons()

        cam_name = core.stream_name_for_url(CURRENT_STREAM_URL)
        model_name = os.path.basename(self._model_path)
        self.lbl_camera.setText(f"{cam_name}\nMendeteksi FPS…\nModel: {model_name}")
        self.video_label.setText(f"Menghubungkan ke {cam_name}…")

        self.streamer = StableStreamer(CURRENT_STREAM_URL, WIDTH, HEIGHT, self.stream_fps).start()
        self.target_fill = min(15, self.streamer.buffer_size)

        self.status_bar.showMessage(f"Menghubungkan ke stream {cam_name}…")
        self._set_status("● Menghubungkan", "warmup")

        self._probe = FpsProbe(CURRENT_STREAM_URL)
        self._probe.done.connect(self._on_fps_detected)
        self._probe.start()

    def _on_fps_detected(self, fps):
        if self.sender() is not self._probe or not self._stream_active:
            return
        self.stream_fps = fps
        cam_name = core.stream_name_for_url(CURRENT_STREAM_URL)
        model_name = os.path.basename(self._model_path)
        self.lbl_camera.setText(
            f"{cam_name}\n{fps:.1f} FPS terdeteksi\nModel: {model_name}\nDB: {DB_FILE}"
        )

        self.detection_thread = DetectionThread(
            self._model_path, cam_name, LINE_STORE, self.db
        )
        self.detection_thread.speed_estimator.fps = fps
        self.detection_thread.start()
        self._refresh_calibration_card()

        self.warmup_timer = QTimer(self)
        self.warmup_timer.timeout.connect(self._check_warmup)
        self.warmup_timer.start(200)

    def _check_warmup(self):
        if not self._stream_active or self.streamer is None:
            if self.warmup_timer:
                self.warmup_timer.stop()
            return
        q = self.streamer.queue_size()
        self.status_labels["buffer"].setText(str(q))
        self.status_labels["delay"].setText(f"{q / self.stream_fps:.1f}s")
        if q >= self.target_fill:
            self.warmup_timer.stop()
            self._start_video()

    def _start_video(self):
        if not self._stream_active or self.streamer is None:
            return
        self.video_thread = VideoThread(
            self.streamer, self.stream_fps, self.detection_thread, LINE_STORE
        )
        self.video_thread.frame_ready.connect(self.update_frame)
        self.video_thread.stats_ready.connect(self.update_stats)
        self.video_thread.start()
        self.btn_pause.setEnabled(True)
        self._set_status("● Live", "live")
        self.status_bar.showMessage(f"Stream aktif — TrafficSight | DB: {DB_FILE}")

    # ── FRAME & UI UPDATE ──────────────────────────────────
    def update_frame(self, frame):
        if not self._stream_active:
            return
        h_orig, w_orig = frame.shape[:2]
        self.video_label.set_frame_dimensions(w_orig, h_orig)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        size = self.video_label.size()
        if size.width() > 0 and size.height() > 0:
            scale = min(size.width() / w_orig, size.height() / h_orig)
            if scale < 1.0:
                rgb = cv2.resize(rgb, (max(1, int(w_orig * scale)), max(1, int(h_orig * scale))))
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self.video_label.setPixmap(QPixmap.fromImage(qt_img))

        if self.detection_thread is None:
            return
        dets = self.detection_thread.get_detections()

        summary = self.metrics.update(dets)
        self.lbl_total.setText(str(summary["total_unique"]))
        self.lbl_overspeed.setText(str(summary["overspeed_unique"]))
        self.lbl_avg_speed.setText(f"{summary['avg_speed_kmh']:.1f}")

        now = time.time()
        if now - self._last_table_update < 0.2:
            return
        self._last_table_update = now

        filtered = (
            [d for d in dets if d.speed_kmh > OVERSPEED_KMH]
            if self._overspeed_only
            else dets
        )
        self.lbl_active_count.setText(
            f"{len(filtered)} dari {len(dets)} aktif"
            if self._overspeed_only
            else f"{len(dets)} kendaraan aktif"
        )

        visible = sorted(filtered, key=lambda d: d.speed_kmh, reverse=True)[:30]
        self.log_table.setRowCount(len(visible))

        for i, det in enumerate(visible):
            is_over = det.speed_kmh > OVERSPEED_KMH
            fg = theme.t("danger") if is_over else theme.t("textSecondary")
            status = "Overspeed" if is_over else "Normal"
            cols = [
                f"#{det.track_id}",
                det.class_name.upper(),
                f"{det.speed_kmh:.1f} km/h",
                det.direction,
                status,
            ]
            for j, text in enumerate(cols):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setForeground(QColor(fg))
                self.log_table.setItem(i, j, item)

    def _update_line_counter_label(self):
        if self.detection_thread is None:
            return
        summary = self.detection_thread.get_line_summary()
        self.lbl_crossings.setText(str(summary.get("unique_total", 0)))
        per_arm = summary.get("per_arm", {})
        for arm, lbl in self.arm_labels.items():
            lbl.setText(str(per_arm.get(arm, 0)))

    def update_stats(self, stats):
        self.status_labels["fps"].setText(f"{stats['fps']:.1f}")
        self.status_labels["buffer"].setText(str(stats["buffer"]))
        self.status_labels["delay"].setText(f"{stats['delay']:.1f}s")

    # ── CONTROLS ───────────────────────────────────────────
    def toggle_pause(self):
        if self.video_thread is None:
            return
        paused = self.video_thread.pause()
        self.btn_pause.setText("Resume" if paused else "Pause")
        self._apply_icons()
        self._set_status("● Ditunda" if paused else "● Live", "paused" if paused else "live")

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
            save_lines_config()
            global COUNTING_LINES
            COUNTING_LINES = LINE_STORE.snapshot()
            self.status_bar.showMessage("Stream aktif — Posisi garis disimpan.")
            write_log("Koordinat garis counting berhasil di-update dan disimpan.")
        self.btn_edit_lines.style().unpolish(self.btn_edit_lines)
        self.btn_edit_lines.style().polish(self.btn_edit_lines)
        self._apply_icons()

    def toggle_stream_running(self):
        if self._stream_active:
            self.stop_stream()
        else:
            self.init_stream()

    def stop_stream(self):
        self._stream_active = False
        if self.warmup_timer is not None:
            self.warmup_timer.stop()
            self.warmup_timer = None
        if self._probe is not None:
            self._probe.wait(1000)
            self._probe = None
        if self.video_thread is not None:
            self.video_thread.stop()
            self.video_thread = None
        if self.detection_thread is not None:
            self.detection_thread.stop()
            self.detection_thread = None
        if self.streamer is not None:
            self.streamer.stop()
            self.streamer = None

        self._set_status("● Berhenti", "stopped")
        self.status_labels["fps"].setText("--")
        self.status_labels["buffer"].setText("--")
        self.status_labels["delay"].setText("--")
        self.btn_pause.setEnabled(False)
        self.btn_pause.setText("Pause")
        self.btn_stop.setObjectName("BtnSuccess")
        self.btn_stop.setText("Mulai")
        self.btn_stop.setEnabled(True)
        self.btn_stop.style().unpolish(self.btn_stop)
        self.btn_stop.style().polish(self.btn_stop)
        self.video_label.setPixmap(QPixmap())
        self.video_label.setText("Stream dihentikan.\nKlik \"Mulai\" untuk menyambungkan kembali.")
        self.status_bar.showMessage("Stream dihentikan.")
        self._apply_icons()

    def _reset_session_ui(self):
        self.metrics.reset()
        self.lbl_total.setText("0")
        self.lbl_overspeed.setText("0")
        self.lbl_crossings.setText("0")
        self.lbl_avg_speed.setText("0.0")
        for lbl in self.arm_labels.values():
            lbl.setText("0")
        self.lbl_active_count.setText("0 kendaraan aktif")
        self.log_table.setRowCount(0)
        KalmanBoxTracker.count = 0

    def change_stream(self, stream_name):
        global CURRENT_STREAM_URL
        url = STREAM_URLS.get(stream_name)
        if not url or url == CURRENT_STREAM_URL:
            return
        write_log(f"Pindah stream → {stream_name}")
        self.stop_stream()
        self._reset_session_ui()
        CURRENT_STREAM_URL = url
        self.init_stream()

    def closeEvent(self, event):
        self.stop_stream()
        self.db.close()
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
