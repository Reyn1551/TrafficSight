# -*- coding: utf-8 -*-
# TrafficSight — Struktur data, konfigurasi bersama, database, dan utilitas inti
# Modul murni Python (tanpa dependensi PyQt6/cv2) agar mudah dites dan bebas efek samping saat import.
from __future__ import annotations

import math
import os
import json
import sqlite3
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

STREAM_URLS = {
    "Sugeng Jeroni 2": "http://cctvjss.jogjakota.go.id/atcs/ATCS_Lampu_Merah_SugengJeroni2.stream/playlist.m3u8",
    "Simpang Wirosaban Barat": "https://cctvjss.jogjakota.go.id/atcs/ATCS_Simpang_Wirosaban_View_Barat.stream/playlist.m3u8",
    "Simpang Pingit": "https://cctvjss.jogjakota.go.id/atcs/ATCS_Lampu_Merah_Pingit2.stream/playlist.m3u8",
}
DEFAULT_STREAM_NAME = "Sugeng Jeroni 2"
DEFAULT_STREAM_URL = STREAM_URLS[DEFAULT_STREAM_NAME]

WIDTH = 1920
HEIGHT = 1080
BUFFER_SECONDS = 2
FALLBACK_FPS = 25.0
OVERSPEED_KMH = 60.0
SPEED_CAP_KMH = 140.0

LOG_FILE = "trafficSight_log.txt"
DB_FILE = "trafficSight_traffic.db"
LINES_FILE = "counting_lines.json"
CALIB_FILE = "geospatial_calibration.json"

ARMS = ("Utara", "Selatan", "Barat", "Timur")

DEFAULT_COUNTING_LINES = {
    "Utara": {"x1": 350, "y1": 310, "x2": 700, "y2": 310},
    "Selatan": {"x1": 350, "y1": 580, "x2": 750, "y2": 580},
    "Barat": {"x1": 150, "y1": 310, "x2": 150, "y2": 580},
    "Timur": {"x1": 970, "y1": 260, "x2": 970, "y2": 520},
}

MODEL_CANDIDATES = [
    os.path.join("Model", "exp-4.pt"),
    os.path.join("Model", "exp-2.pt"),
    os.path.join("Model", "exp-4-no-augmentation-before.pt"),
    os.path.join("Model", "exp.pt"),
]

_LOG_LOCK = threading.Lock()


def write_log(text: str, log_file: str = LOG_FILE) -> None:
    """Tulis log ke stdout dan file secara thread-safe."""
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    line = f"[{ts}] {text}"
    print(line)
    with _LOG_LOCK:
        try:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def resolve_model_path(candidates: list[str] | None = None, exists_fn=None) -> str:
    """Kembalikan path model pertama yang ada di disk; fallback kandidat pertama."""
    pool = candidates or MODEL_CANDIDATES
    check = exists_fn or os.path.exists
    for path in pool:
        if check(path):
            return path
    return pool[0]


def stream_name_for_url(url: str) -> str:
    """Cari nama kamera untuk URL stream, atau 'Unknown'."""
    return next((name for name, u in STREAM_URLS.items() if u == url), "Unknown")


@dataclass(slots=True)
class Detection:
    """Representasi terstruktur satu objek kendaraan terdeteksi pada satu frame."""

    bbox: tuple[int, int, int, int]
    class_name: str
    confidence: float
    speed_kmh: float
    track_id: int
    vx: float
    vy: float
    direction: str
    direction_ascii: str


def classify_direction(vx: float, vy: float) -> tuple[str, str]:
    """Klasifikasikan vektor kecepatan (vx, vy) menjadi (label_ui, label_ascii)."""
    if abs(vx) < 0.5 and abs(vy) < 0.5:
        return ("Diam", "Diam")
    angle = math.degrees(math.atan2(-vy, vx))
    if -45 <= angle < 45:
        return ("→ Timur", "Timur")
    if 45 <= angle < 135:
        return ("↑ Utara", "Utara")
    if angle >= 135 or angle < -135:
        return ("← Barat", "Barat")
    return ("↓ Selatan", "Selatan")


def _atomic_write_json(path: str, data: dict) -> None:
    """Tulis JSON secara atomik melalui temp file + os.replace."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        os.replace(tmp_path, abs_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


class CountingLineStore:
    """Penyimpanan thread-safe untuk garis hitung virtual per kamera."""

    def __init__(self, file_path: str = LINES_FILE):
        self.file_path = file_path
        self._lock = threading.RLock()
        self._lines: dict[str, dict[str, int]] = self._default_copy()

    @staticmethod
    def _default_copy() -> dict[str, dict[str, int]]:
        return {arm: dict(coords) for arm, coords in DEFAULT_COUNTING_LINES.items()}

    @staticmethod
    def migrate_line(cfg: dict) -> dict[str, int]:
        """Konversi format lama {type: H/V, y/x, ...} -> endpoint {x1, y1, x2, y2}."""
        if "type" in cfg:
            if cfg["type"] == "H":
                y = int(cfg["y"])
                return {"x1": int(cfg["x1"]), "y1": y, "x2": int(cfg["x2"]), "y2": y}
            x = int(cfg["x"])
            return {"x1": x, "y1": int(cfg["y1"]), "x2": x, "y2": int(cfg["y2"])}
        return {
            "x1": int(cfg["x1"]),
            "y1": int(cfg["y1"]),
            "x2": int(cfg["x2"]),
            "y2": int(cfg["y2"]),
        }

    def load(self, stream_url: str) -> dict[str, dict[str, int]]:
        """Muat konfigurasi garis untuk stream_url; reset ke default jika belum tersimpan."""
        with self._lock:
            fresh = self._default_copy()
            if os.path.exists(self.file_path):
                try:
                    with open(self.file_path, "r", encoding="utf-8") as f:
                        saved = json.load(f)
                    if isinstance(saved, dict) and stream_url in saved and isinstance(saved[stream_url], dict):
                        loaded = {}
                        for arm, cfg in saved[stream_url].items():
                            try:
                                loaded[arm] = self.migrate_line(cfg)
                            except (KeyError, TypeError, ValueError):
                                continue
                        if loaded:
                            # Pastikan 4 lengan standar tetap tersedia bila sebagian hilang
                            for arm, dflt in fresh.items():
                                loaded.setdefault(arm, dict(dflt))
                            self._lines = loaded
                            return self.snapshot()
                except Exception as e:
                    write_log(f"Gagal memuat {self.file_path}: {e}")
            self._lines = fresh
            return self.snapshot()

    def save(self, stream_url: str) -> None:
        """Simpan konfigurasi garis aktif untuk stream_url ke disk secara atomik."""
        with self._lock:
            saved: dict = {}
            if os.path.exists(self.file_path):
                try:
                    with open(self.file_path, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                    if isinstance(loaded, dict):
                        saved = loaded
                except (OSError, ValueError):
                    saved = {}
            saved[stream_url] = self.snapshot()
            _atomic_write_json(self.file_path, saved)

    def snapshot(self) -> dict[str, dict[str, int]]:
        """Salinan aman koordinat garis untuk iterasi lintas thread."""
        with self._lock:
            return {arm: dict(cfg) for arm, cfg in self._lines.items()}

    def set_endpoint(self, arm: str, attr: str, x: int, y: int) -> None:
        """Perbarui koordinat titik awal ('start') atau akhir ('end') suatu lengan."""
        with self._lock:
            if arm not in self._lines:
                return
            if attr == "start":
                self._lines[arm]["x1"] = int(x)
                self._lines[arm]["y1"] = int(y)
            elif attr == "end":
                self._lines[arm]["x2"] = int(x)
                self._lines[arm]["y2"] = int(y)

    def reset_defaults(self, stream_url: str | None = None) -> dict[str, dict[str, int]]:
        """Kembalikan garis ke posisi bawaan (dan simpan bila stream_url diberikan)."""
        with self._lock:
            self._lines = self._default_copy()
            if stream_url:
                self.save(stream_url)
            return self.snapshot()


class TrafficDatabase:
    """Wrapper SQLite thread-safe dengan WAL mode dan indeks query."""

    def __init__(self, db_path: str = DB_FILE):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS detections (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp    TEXT    NOT NULL,
                    camera       TEXT    NOT NULL,
                    track_id     INTEGER NOT NULL,
                    class_name   TEXT    NOT NULL,
                    speed_kmh    REAL    NOT NULL,
                    cx           INTEGER,
                    cy           INTEGER,
                    direction    TEXT,
                    is_overspeed INTEGER DEFAULT 0
                )
            """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS line_crossings (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp  TEXT    NOT NULL,
                    camera     TEXT    NOT NULL,
                    track_id   INTEGER NOT NULL,
                    class_name TEXT    NOT NULL,
                    speed_kmh  REAL    NOT NULL,
                    direction  TEXT
                )
            """)
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_detections_ts ON detections(timestamp)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_detections_cam ON detections(camera)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_crossings_ts ON line_crossings(timestamp)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_crossings_cam ON line_crossings(camera)"
            )
            self._conn.commit()
        write_log(f"Database siap: {self.db_path}")

    def insert_detection(
        self,
        camera: str,
        track_id: int,
        class_name: str,
        speed_kmh: float,
        cx: int,
        cy: int,
        direction: str,
    ) -> None:
        ts = datetime.now().isoformat(sep=" ", timespec="milliseconds")
        with self._lock:
            self._conn.execute(
                "INSERT INTO detections "
                "(timestamp, camera, track_id, class_name, speed_kmh, cx, cy, direction, is_overspeed) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ts,
                    camera,
                    track_id,
                    class_name,
                    round(float(speed_kmh), 1),
                    int(cx),
                    int(cy),
                    direction,
                    1 if speed_kmh > OVERSPEED_KMH else 0,
                ),
            )
            self._conn.commit()

    def insert_crossing(
        self,
        camera: str,
        track_id: int,
        class_name: str,
        speed_kmh: float,
        direction: str,
    ) -> None:
        ts = datetime.now().isoformat(sep=" ", timespec="milliseconds")
        with self._lock:
            self._conn.execute(
                "INSERT INTO line_crossings "
                "(timestamp, camera, track_id, class_name, speed_kmh, direction) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (ts, camera, track_id, class_name, round(float(speed_kmh), 1), direction),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


class SessionMetrics:
    """Akumulator metrik sesi lalu lintas: unik kendaraan, unik overspeed, rata-rata aktif."""

    def __init__(self, overspeed_threshold: float = OVERSPEED_KMH):
        self.overspeed_threshold = overspeed_threshold
        self.known_ids: set[int] = set()
        self.overspeed_ids: set[int] = set()
        self.active_count: int = 0
        self.avg_speed_kmh: float = 0.0

    def reset(self) -> None:
        self.known_ids.clear()
        self.overspeed_ids.clear()
        self.active_count = 0
        self.avg_speed_kmh = 0.0

    def update(self, detections: Iterable[Detection]) -> dict[str, float | int]:
        det_list = list(detections)
        self.active_count = len(det_list)

        speed_sum = 0.0
        for det in det_list:
            self.known_ids.add(det.track_id)
            if det.speed_kmh > self.overspeed_threshold:
                self.overspeed_ids.add(det.track_id)
            speed_sum += det.speed_kmh

        self.avg_speed_kmh = (speed_sum / self.active_count) if self.active_count > 0 else 0.0
        return {
            "total_unique": len(self.known_ids),
            "overspeed_unique": len(self.overspeed_ids),
            "active_count": self.active_count,
            "avg_speed_kmh": round(self.avg_speed_kmh, 1),
        }
