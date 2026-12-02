# -*- coding: utf-8 -*-
# Tes modul core, theme tokens/QSS, ikon SVG, dan calib_math.free_bev_display_matrix
# Jalankan: python3 tests/test_core.py
import json
import os
import re
import sqlite3
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import calib_math
import core
import theme


def test_classify_direction():
    ui_e, asc_e = core.classify_direction(5.0, 0.0)
    assert ui_e == "→ Timur" and asc_e == "Timur"

    ui_n, asc_n = core.classify_direction(0.0, -5.0)
    assert ui_n == "↑ Utara" and asc_n == "Utara"

    ui_w, asc_w = core.classify_direction(-5.0, 0.0)
    assert ui_w == "← Barat" and asc_w == "Barat"

    ui_s, asc_s = core.classify_direction(0.0, 5.0)
    assert ui_s == "↓ Selatan" and asc_s == "Selatan"

    ui_idle, asc_idle = core.classify_direction(0.1, -0.2)
    assert ui_idle == "Diam" and asc_idle == "Diam"

    for _, asc in (
        core.classify_direction(5, 0),
        core.classify_direction(0, -5),
        core.classify_direction(-5, 0),
        core.classify_direction(0, 5),
        core.classify_direction(0, 0),
    ):
        assert asc.isascii()


def test_counting_line_store_isolation_and_migration():
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "counting_lines.json")
        # Format lama H/V untuk kamera A
        legacy = {
            "cam_A": {
                "Utara": {"type": "H", "y": 200, "x1": 100, "x2": 500},
                "Barat": {"type": "V", "x": 120, "y1": 150, "y2": 600},
            }
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(legacy, f)

        store = core.CountingLineStore(path)
        loaded_a = store.load("cam_A")
        assert loaded_a["Utara"] == {"x1": 100, "y1": 200, "x2": 500, "y2": 200}
        assert loaded_a["Barat"] == {"x1": 120, "y1": 150, "x2": 120, "y2": 600}
        # Lengan yang tidak ada di JSON otomatis dilengkapi default
        assert loaded_a["Selatan"] == core.DEFAULT_COUNTING_LINES["Selatan"]

        # Kamera B yang belum tersimpan harus kembali ke default, tidak mewarisi cam_A
        loaded_b = store.load("cam_B")
        assert loaded_b["Utara"] == core.DEFAULT_COUNTING_LINES["Utara"]

        # Edit dan simpan cam_B lalu muat ulang
        store.set_endpoint("Utara", "start", 410, 320)
        store.save("cam_B")
        store2 = core.CountingLineStore(path)
        reloaded_b = store2.load("cam_B")
        assert reloaded_b["Utara"]["x1"] == 410 and reloaded_b["Utara"]["y1"] == 320

        # Reset defaults
        reset_b = store2.reset_defaults("cam_B")
        assert reset_b == core.DEFAULT_COUNTING_LINES


def test_traffic_database():
    with tempfile.TemporaryDirectory() as td:
        db_path = os.path.join(td, "test_traffic.db")
        db = core.TrafficDatabase(db_path)
        db.insert_detection("Cam 1", 7, "car", 72.4, 500, 400, "→ Timur")
        db.insert_detection("Cam 1", 8, "motorcycle", 35.0, 200, 300, "↑ Utara")
        db.insert_crossing("Cam 1", 7, "car", 72.4, "Timur")
        db.close()

        conn = sqlite3.connect(db_path)
        dets = conn.execute("SELECT track_id, class_name, speed_kmh, is_overspeed FROM detections ORDER BY id").fetchall()
        crossings = conn.execute("SELECT track_id, class_name, direction FROM line_crossings").fetchall()
        indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        conn.close()

        assert dets == [(7, "car", 72.4, 1), (8, "motorcycle", 35.0, 0)]
        assert crossings == [(7, "car", "Timur")]
        assert {"idx_detections_ts", "idx_detections_cam", "idx_crossings_ts", "idx_crossings_cam"}.issubset(indexes)


def test_session_metrics_tracks_later_overspeed():
    metrics = core.SessionMetrics(overspeed_threshold=60.0)

    # Frame 1: kendaraan baru muncul dengan speed 0 (Kalman belum konvergen)
    d1 = core.Detection((0, 0, 10, 10), "car", 0.9, 0.0, 101, 0.0, 0.0, "Diam", "Diam")
    s1 = metrics.update([d1])
    assert s1["total_unique"] == 1
    assert s1["overspeed_unique"] == 0
    assert s1["avg_speed_kmh"] == 0.0

    # Frame 2: track_id yang sama sekarang overspeed -> wajib terhitung
    d1_fast = core.Detection((10, 0, 20, 10), "car", 0.9, 74.0, 101, 5.0, 0.0, "→ Timur", "Timur")
    d2_norm = core.Detection((30, 0, 40, 10), "motorcycle", 0.8, 40.0, 102, 2.0, 0.0, "→ Timur", "Timur")
    s2 = metrics.update([d1_fast, d2_norm])
    assert s2["total_unique"] == 2
    assert s2["overspeed_unique"] == 1
    assert s2["avg_speed_kmh"] == 57.0

    # Frame 3: d1_fast tetap overspeed -> overspeed unik tetap 1 (tidak double count)
    s3 = metrics.update([d1_fast])
    assert s3["total_unique"] == 2
    assert s3["overspeed_unique"] == 1

    metrics.reset()
    assert metrics.known_ids == set()
    assert metrics.overspeed_ids == set()


def test_resolve_model_path():
    chosen = core.resolve_model_path(["missing.pt", "found.pt"], exists_fn=lambda p: p == "found.pt")
    assert chosen == "found.pt"
    fallback = core.resolve_model_path(["first.pt", "second.pt"], exists_fn=lambda _: False)
    assert fallback == "first.pt"


def test_free_bev_display_matrix():
    # Titik dunia dengan nilai negatif terhadap origin (0, 0)
    world = [(0.0, 0.0), (10.0, -2.0), (12.0, -12.0), (-2.0, -10.0)]
    S, dst_w, dst_h = calib_math.free_bev_display_matrix(world, 50)
    assert dst_w == 700  # (12 - (-2)) * 50
    assert dst_h == 600  # (0 - (-12)) * 50

    for x, y in world:
        px = S[0][0] * x + S[0][1] * y + S[0][2]
        py = S[1][0] * x + S[1][1] * y + S[1][2]
        assert -1e-6 <= px <= dst_w + 1e-6
        assert -1e-6 <= py <= dst_h + 1e-6


def test_theme_qss_and_icons():
    for mode in ("dark", "light"):
        theme.set_theme(mode)
        qss = theme.build_qss()
        assert "$" not in qss, f"Masih ada placeholder belum tersubstitusi pada tema {mode}"

    # Pastikan semua ikon yang dirujuk UI benar-benar tersedia di assets/icons
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    referenced = set()
    for fname in ("trafficSight.py", "geospatial_calibration_gui.py"):
        with open(os.path.join(root_dir, fname), "r", encoding="utf-8") as f:
            src = f.read()
        for match in re.findall(r'icon(?:_pixmap)?\(\s*"([a-z0-9-]+)"', src):
            referenced.add(match)
        for pair in re.findall(r'_make_metric_card\([^,]+,\s*"([a-z0-9-]+)"', src):
            referenced.add(pair)
    referenced.update({"sun", "moon", "minimize", "maximize", "play", "pause", "square"})

    for name in sorted(referenced):
        svg_path = theme.ICON_DIR / f"{name}.svg"
        assert svg_path.exists(), f"File ikon SVG hilang: {svg_path}"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except Exception as e:
            print(f"FAIL {fn.__name__}: {e}")
    print(f"{passed}/{len(fns)} passed")
    sys.exit(0 if passed == len(fns) else 1)
