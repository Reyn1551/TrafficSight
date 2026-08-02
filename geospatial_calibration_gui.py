# -*- coding: utf-8 -*-
# TrafficSight — Kalibrasi Geospasial
# Tool terpisah: tema light khusus, palet overlay sama dengan main window.
import sys
import os
import json
import webbrowser

import cv2
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QLineEdit,
                             QMessageBox, QFrame, QGroupBox, QFormLayout,
                             QDialog, QScrollArea, QFileDialog,
                             QGridLayout, QComboBox)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QDoubleValidator

import theme  # hanya untuk ikon Lucide & palet overlay (bukan QSS)
import calib_math
import math

STREAM_URL = "http://cctvjss.jogjakota.go.id/atcs/ATCS_Lampu_Merah_SugengJeroni2.stream/playlist.m3u8"
CALIB_FILE = "geospatial_calibration.json"
PPM_SCALE = 50  # resolusi bird's eye: 50 piksel = 1 meter

# ── Tema light khusus kalibrasi (slate + aksen amber) ──────────
CALIB_QSS = """
QMainWindow, QWidget, QDialog {
    background: #F5F6F8;
    color: #1C2128;
    font-family: "Segoe UI", "Ubuntu", "Cantarell", "Noto Sans", "DejaVu Sans", sans-serif;
    font-size: 13px;
}
QLabel { color: #1C2128; }
QLabel#PageTitle { font-size: 16px; font-weight: 700; }
QLabel#StepTitle { font-size: 13px; font-weight: 600; }
QLabel#Muted { color: #4E5868; font-size: 12px; }
QLabel#Hint { color: #8590A0; font-size: 11px; }
QLabel#ErrorLabel { color: #DC2626; font-size: 11px; }
QLabel#CalibStatus { font-weight: 600; font-size: 12px; }
QLabel#CalibStatus[state="ok"] { color: #059669; }
QLabel#CalibStatus[state="warn"] { color: #D97706; }
QLabel#CalibStatus[state="err"] { color: #DC2626; }
QLabel#EstimateTitle {
    color: #4E5868; font-size: 10px; font-weight: 600;
}
QLabel#EstimateValue {
    color: #1C2128; font-size: 15px; font-weight: 700;
    font-family: "JetBrains Mono", "Cascadia Mono", "Consolas", "DejaVu Sans Mono", monospace;
}
QFrame#VideoFrame { background: #000000; border: 1px solid #DDE2E9; border-radius: 10px; }
QFrame#Panel { background: #FFFFFF; border: 1px solid #DDE2E9; border-radius: 12px; }
QFrame#EstimateBox { background: #EDEFF3; border: 1px solid #DDE2E9; border-radius: 8px; }
QGroupBox {
    background: #FFFFFF;
    border: 1px solid #DDE2E9;
    border-radius: 8px;
    margin-top: 10px;
    font-weight: 600;
    color: #1C2128;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background: #FFFFFF;
    color: #1C2128;
    border: 1px solid #DDE2E9;
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 600;
}
QPushButton:hover { background: #EDEFF3; border-color: #C6CED9; }
QPushButton:pressed { background: #E5E9EF; }
QPushButton:disabled { color: #8590A0; background: #F5F6F8; border-color: #DDE2E9; }
QPushButton#BtnPrimary { background: #B45309; color: #FFFFFF; border: none; }
QPushButton#BtnPrimary:hover { background: #92400E; }
QPushButton#BtnPrimary:pressed { background: #78350F; }
QPushButton#BtnNeutral { background: #EDEFF3; border-color: #DDE2E9; }
QPushButton#BtnNeutral:hover { background: #E5E9EF; }
QLineEdit {
    background: #FFFFFF;
    border: 1px solid #DDE2E9;
    border-radius: 6px;
    padding: 6px 8px;
}
QLineEdit:focus { border: 2px solid #B45309; }
QScrollArea { border: none; }
QScrollArea#PreviewScroll { background: #101418; border-radius: 8px; }
"""


def _to_float(text):
    try:
        return float(text.strip().replace(',', '.'))
    except ValueError:
        return None


class ImageLabel(QLabel):
    """Layar CCTV dengan 4 titik kalibrasi yang bisa ditarik."""
    pointsChanged = pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.points = []
        self.original_image = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMinimumSize(400, 300)
        self.dragging_idx = -1
        self.drag_threshold = 15

    def set_cv_image(self, cv_img):
        self.original_image = cv_img.copy()
        h, w = cv_img.shape[:2]

        if not self.points:
            cx, cy = w // 2, h // 2
            qw, qh = w // 4, h // 4
            self.points = [
                (cx - qw, cy - qh),  # Titik 1 (kiri-atas)
                (cx + qw, cy - qh),  # Titik 2 (kanan-atas)
                (cx + qw, cy + qh),  # Titik 3 (kanan-bawah)
                (cx - qw, cy + qh),  # Titik 4 (kiri-bawah)
            ]
        self.update_view()
        self.pointsChanged.emit(self.points)

    def _get_pixel_mapping(self, click_x, click_y):
        if not self.pixmap() or self.original_image is None:
            return None

        label_w = self.width()
        label_h = self.height()
        pixmap_w = self.pixmap().width()
        pixmap_h = self.pixmap().height()

        x_offset = (label_w - pixmap_w) // 2
        y_offset = (label_h - pixmap_h) // 2

        adj_x = click_x - x_offset
        adj_y = click_y - y_offset

        if 0 <= adj_x <= pixmap_w and 0 <= adj_y <= pixmap_h:
            orig_h, orig_w = self.original_image.shape[:2]
            real_x = int((adj_x / pixmap_w) * orig_w)
            real_y = int((adj_y / pixmap_h) * orig_h)
            return (real_x, real_y)
        return None

    def update_view(self):
        if self.original_image is None:
            return

        display_img = self.original_image.copy()
        ol = theme.OVERLAY

        if len(self.points) == 4:
            pts = np.array(self.points, np.int32).reshape((-1, 1, 2))

            overlay = display_img.copy()
            cv2.fillPoly(overlay, [pts], ol["line"])
            cv2.addWeighted(overlay, 0.30, display_img, 0.70, 0, display_img)
            cv2.polylines(display_img, [pts], True, ol["line"], 2)

        for i, pt in enumerate(self.points):
            active = i == self.dragging_idx
            color = ol["handle"] if not active else ol["line"]
            radius = 9 if active else 6
            cv2.circle(display_img, pt, radius, color, -1)
            cv2.circle(display_img, pt, radius, ol["label_text"], 1)
            theme.put_text(display_img, str(i + 1), (pt[0] + 10, pt[1] - 10),
                           ol["label_text"], 0.7, 2)

        h, w, ch = display_img.shape
        rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(pixmap)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        real_pos = self._get_pixel_mapping(event.pos().x(), event.pos().y())
        if not real_pos:
            return
        rx, ry = real_pos

        min_dist = float('inf')
        closest_idx = -1
        for i, (px, py) in enumerate(self.points):
            dist = np.hypot(rx - px, ry - py)
            if dist < min_dist:
                min_dist = dist
                closest_idx = i

        orig_h = self.original_image.shape[0]
        scaled_threshold = max(self.drag_threshold * (orig_h / max(self.height(), 1)), 150)
        if min_dist < scaled_threshold:
            self.dragging_idx = closest_idx
            self.update_view()

    def mouseMoveEvent(self, event):
        if self.dragging_idx == -1:
            return
        real_pos = self._get_pixel_mapping(event.pos().x(), event.pos().y())
        if not real_pos:
            return
        rx, ry = real_pos
        h, w = self.original_image.shape[:2]
        rx = max(0, min(w - 1, rx))
        ry = max(0, min(h - 1, ry))
        self.points[self.dragging_idx] = (rx, ry)
        self.update_view()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.dragging_idx != -1:
            self.dragging_idx = -1
            self.update_view()
            self.pointsChanged.emit(self.points)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_view()

    def clear(self):
        if self.original_image is not None:
            h, w = self.original_image.shape[:2]
            cx, cy = w // 2, h // 2
            qw, qh = w // 4, h // 4
            self.points = [
                (cx - qw, cy - qh),
                (cx + qw, cy - qh),
                (cx + qw, cy + qh),
                (cx - qw, cy + qh),
            ]
        self.update_view()
        self.pointsChanged.emit(self.points)


class BeVPreviewDialog(QDialog):
    """Pratinjau hasil transformasi bird's-eye view (non-blocking)."""

    def __init__(self, warped, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Pratinjau Bird's-Eye View")
        self.resize(780, 580)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        title = QLabel("Hasil Transformasi Bird's-Eye View")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        info = QLabel(f"Skala {PPM_SCALE} px/m · {warped.shape[1]} × {warped.shape[0]} px")
        info.setObjectName("Muted")
        layout.addWidget(info)

        scroll = QScrollArea()
        scroll.setObjectName("PreviewScroll")
        scroll.setWidgetResizable(True)
        canvas = QLabel()
        canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        scroll.setWidget(canvas)

        h, w, ch = warped.shape
        rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaledToWidth(740,
            Qt.TransformationMode.SmoothTransformation)
        canvas.setPixmap(pixmap)
        layout.addWidget(scroll, stretch=1)

        btn_close = QPushButton("Tutup")
        btn_close.setObjectName("BtnNeutral")
        btn_close.setFixedWidth(110)
        btn_close.clicked.connect(self.accept)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(btn_close)
        layout.addLayout(row)


class CalibrationDashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Kalibrasi Geospasial — TrafficSight")
        self.resize(1150, 720)
        self.setStyleSheet(CALIB_QSS)

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(14, 14, 14, 14)
        main_layout.setSpacing(14)

        # ── KIRI: layar CCTV ──
        left_panel = QVBoxLayout()
        left_panel.setSpacing(10)

        step1 = QLabel("Langkah 1 — Area Kalibrasi")
        step1.setObjectName("StepTitle")
        hint1 = QLabel("Tarik ke-4 titik untuk membentuk area persegi panjang searah ruas jalan. "
                       "Titik 1 ke 2 = lebar, titik 1 ke 4 = panjang.")
        hint1.setObjectName("Hint")
        hint1.setWordWrap(True)
        left_panel.addWidget(step1)
        left_panel.addWidget(hint1)

        vf = QFrame(); vf.setObjectName("VideoFrame")
        vl = QVBoxLayout(vf); vl.setContentsMargins(0, 0, 0, 0)
        self.image_label = ImageLabel()
        vl.addWidget(self.image_label)
        left_panel.addWidget(vf, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_reset = QPushButton("Reset Titik")
        self.btn_reset.setObjectName("BtnNeutral")
        self.btn_reset.setIcon(theme.icon("rotate-ccw", "#4E5868", 14))
        self.btn_reset.clicked.connect(self.reset_points)

        self.btn_local = QPushButton("Muat Gambar Lokal")
        self.btn_local.setObjectName("BtnNeutral")
        self.btn_local.setIcon(theme.icon("image", "#4E5868", 14))
        self.btn_local.clicked.connect(self.load_local_image)

        btn_row.addWidget(self.btn_reset)
        btn_row.addWidget(self.btn_local)
        btn_row.addStretch()
        left_panel.addLayout(btn_row)

        main_layout.addLayout(left_panel, stretch=6)

        # ── KANAN: kontrol kalibrasi ──
        right_panel = QFrame(); right_panel.setObjectName("Panel")
        right_panel.setMinimumWidth(400)
        rl = QVBoxLayout(right_panel)
        rl.setContentsMargins(18, 16, 18, 16)
        rl.setSpacing(12)

        title = QLabel("Kalibrasi Geospasial")
        title.setObjectName("PageTitle")
        rl.addWidget(title)
        rl.addSpacing(4)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode Kalibrasi"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Persegi Panjang (Lebar × Panjang)", "persegi")
        self.mode_combo.addItem("Titik Bebas (Lat/Lon)", "bebas")
        mode_row.addWidget(self.mode_combo, stretch=1)
        rl.addLayout(mode_row)

        guide = QGroupBox("Langkah 2 — Ukur di Google Earth")
        gl = QVBoxLayout(guide)
        gl.setSpacing(8)
        self.guide_text = QLabel(
            "Penting: jangan gunakan tool Luas Area/Polygon. "
            "Gunakan tool penggaris (Measure → Jarak/Line):\n\n"
            "1. Garis searah sumbu X (kiri ke kanan jalan) = Lebar.\n"
            "2. Garis searah sumbu Y (atas ke bawah jalan) = Panjang.")
        self.guide_text.setObjectName("Muted")
        self.guide_text.setWordWrap(True)
        gl.addWidget(self.guide_text)
        btn_earth = QPushButton("Buka Google Earth")
        btn_earth.setObjectName("BtnPrimary")
        btn_earth.setIcon(theme.icon("earth", "#FFFFFF", 14))
        btn_earth.clicked.connect(lambda: webbrowser.open("https://earth.google.com/web/"))
        gl.addWidget(btn_earth)
        rl.addWidget(guide)

        self.form_group = QGroupBox("Langkah 3 — Jarak Asli (meter)")
        form = QFormLayout(self.form_group)
        form.setVerticalSpacing(8)

        self.input_width = QLineEdit()
        self.input_width.setPlaceholderText("Contoh: 6.5")
        self.input_width.setValidator(QDoubleValidator(0.1, 100000.0, 3, self))
        self.err_width = QLabel("")
        self.err_width.setObjectName("ErrorLabel")
        self.err_width.hide()

        self.input_length = QLineEdit()
        self.input_length.setPlaceholderText("Contoh: 15.2")
        self.input_length.setValidator(QDoubleValidator(0.1, 100000.0, 3, self))
        self.err_length = QLabel("")
        self.err_length.setObjectName("ErrorLabel")
        self.err_length.hide()

        form.addRow(QLabel("Lebar Jalan (Titik 1 ke 2)"), self.input_width)
        form.addRow(self.err_width)
        form.addRow(QLabel("Panjang Jalan (Titik 1 ke 4)"), self.input_length)
        form.addRow(self.err_length)
        rl.addWidget(self.form_group)

        self.free_group = QGroupBox("Langkah 3 — Koordinat Dunia (Lat/Lon)")
        fg = QGridLayout(self.free_group)
        fg.setVerticalSpacing(8)
        fg.addWidget(QLabel("Titik"), 0, 0)
        fg.addWidget(QLabel("Latitude"), 0, 1)
        fg.addWidget(QLabel("Longitude"), 0, 2)
        self.lat_edits, self.lon_edits = [], []
        for i in range(4):
            lat_e = QLineEdit()
            lat_e.setPlaceholderText("Contoh: -6.9123")
            lat_e.setValidator(QDoubleValidator(-90.0, 90.0, 7, self))
            lon_e = QLineEdit()
            lon_e.setPlaceholderText("Contoh: 110.4001")
            lon_e.setValidator(QDoubleValidator(-180.0, 180.0, 7, self))
            fg.addWidget(QLabel(f"Titik {i + 1}"), i + 1, 0)
            fg.addWidget(lat_e, i + 1, 1)
            fg.addWidget(lon_e, i + 1, 2)
            self.lat_edits.append(lat_e)
            self.lon_edits.append(lon_e)
        self.err_free = QLabel("")
        self.err_free.setObjectName("ErrorLabel")
        self.err_free.hide()
        fg.addWidget(self.err_free, 5, 0, 1, 3)
        self.free_group.hide()
        rl.addWidget(self.free_group)

        # Estimasi live
        est = QFrame(); est.setObjectName("EstimateBox")
        el = QVBoxLayout(est); el.setContentsMargins(14, 12, 14, 12); el.setSpacing(8)
        est_title = QLabel("Prakiraan Hasil")
        est_title.setObjectName("EstimateTitle")
        el.addWidget(est_title)
        grid = QGridLayout(); grid.setSpacing(12)
        self.est_ppm_x = self._est_cell(grid, 0, 0, "PPM X")
        self.est_ppm_y = self._est_cell(grid, 0, 1, "PPM Y")
        self.est_area  = self._est_cell(grid, 1, 0, "Luas Area")
        self.est_res   = self._est_cell(grid, 1, 1, "Resolusi BEV")
        el.addLayout(grid)
        rl.addWidget(est)

        rl.addStretch()

        self.lbl_status = QLabel("● Menunggu gambar CCTV…")
        self.lbl_status.setObjectName("CalibStatus")
        self.lbl_status.setProperty("state", "warn")
        self.lbl_status.setWordWrap(True)
        rl.addWidget(self.lbl_status)

        self.btn_calc = QPushButton("Hitung Kalibrasi & Simpan")
        self.btn_calc.setObjectName("BtnPrimary")
        self.btn_calc.setIcon(theme.icon("save", "#FFFFFF", 14))
        self.btn_calc.clicked.connect(self.calculate_homography)
        rl.addWidget(self.btn_calc)

        main_layout.addWidget(right_panel, stretch=3)

        self.image_label.pointsChanged.connect(self.on_points_changed)
        self.input_width.textChanged.connect(self._update_estimate)
        self.input_length.textChanged.connect(self._update_estimate)
        for e in self.lat_edits + self.lon_edits:
            e.textChanged.connect(self._update_estimate)
        self.mode_combo.currentIndexChanged.connect(self._switch_mode)

        self.load_frame()
        self.load_existing_calibration()

    def _est_cell(self, grid, row, col, label_text):
        cell = QVBoxLayout(); cell.setSpacing(2)
        t = QLabel(label_text); t.setObjectName("EstimateTitle")
        v = QLabel("--"); v.setObjectName("EstimateValue")
        cell.addWidget(t); cell.addWidget(v)
        grid.addLayout(cell, row, col)
        return v

    def _set_status(self, text, state):
        self.lbl_status.setProperty("state", state)
        self.lbl_status.setText(text)
        self.lbl_status.style().unpolish(self.lbl_status)
        self.lbl_status.style().polish(self.lbl_status)

    def _switch_mode(self):
        is_free = self.mode_combo.currentData() == "bebas"
        self.form_group.setVisible(not is_free)
        self.free_group.setVisible(is_free)
        if is_free:
            self.guide_text.setText(
                "Penting: pilih 4 landmark yang jelas terlihat di CCTV dan di "
                "Google Earth (tiang, pohon, sudut zebra cross, penutup got). "
                "Pastikan tidak ada 3 titik segaris.\n\n"
                "Di Google Earth: klik kanan tiap landmark → salin koordinat. "
                "Isi sesuai urutan titik. Titik 1 menjadi titik acuan (origin).")
        else:
            self.guide_text.setText(
                "Penting: jangan gunakan tool Luas Area/Polygon. "
                "Gunakan tool penggaris (Measure → Jarak/Line):\n\n"
                "1. Garis searah sumbu X (kiri ke kanan jalan) = Lebar.\n"
                "2. Garis searah sumbu Y (atas ke bawah jalan) = Panjang.")
        self._update_estimate()

    def _clear_free_errors(self):
        self.err_free.hide()
        for e in self.lat_edits + self.lon_edits:
            e.setStyleSheet("")

    def _mark_free_error(self, text, edits):
        self.err_free.setText(text)
        self.err_free.show()
        for e in edits:
            e.setStyleSheet("border: 1px solid #DC2626;")

    def load_frame(self):
        self._set_status("● Mengakses server CCTV…", "warn")
        QApplication.processEvents()

        cap = cv2.VideoCapture(STREAM_URL)
        ret, frame = cap.read()
        cap.release()

        if ret:
            self.image_label.set_cv_image(frame)
        else:
            self._set_status("● Gagal terhubung ke CCTV — gunakan gambar lokal.", "err")
            self._show_placeholder()

    def _show_placeholder(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        theme.put_text(frame, "GAGAL TERHUBUNG KE CCTV", (300, 330), (150, 155, 160), 1.4, 2)
        theme.put_text(frame, "Klik \"Muat Gambar Lokal\" untuk kalibrasi dari file", (285, 380),
                       (200, 205, 210), 0.8, 1)
        self.image_label.set_cv_image(frame)

    def load_local_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Pilih Gambar CCTV", "",
            "Gambar (*.png *.jpg *.jpeg *.bmp)")
        if not path:
            return
        frame = cv2.imread(path)
        if frame is None:
            self._set_status("● Gagal membaca file gambar.", "err")
            return
        self.image_label.set_cv_image(frame)

    def reset_points(self):
        self.image_label.clear()

    def load_existing_calibration(self):
        if not os.path.exists(CALIB_FILE):
            return
        try:
            with open(CALIB_FILE) as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict) or not data.get("calibrated"):
            return

        try:
            pts = data.get("points_cctv")
            if (isinstance(pts, list) and len(pts) == 4
                    and self.image_label.original_image is not None):
                self.image_label.points = [(int(x), int(y)) for x, y in pts]
                self.image_label.update_view()
                self.image_label.pointsChanged.emit(self.image_label.points)

            rw = data.get("real_world_m") or {}
            if data.get("mode") == "bebas":
                raw = rw.get("points")
                if isinstance(raw, list) and len(raw) == 4:
                    self.mode_combo.setCurrentIndex(1)  # bebas
                    for i, (lat, lon) in enumerate(raw):
                        self.lat_edits[i].setText(f"{lat:.7f}")
                        self.lon_edits[i].setText(f"{lon:.7f}")
            else:
                if rw.get("width") is not None:
                    self.input_width.setText(str(rw["width"]))
                if rw.get("length") is not None:
                    self.input_length.setText(str(rw["length"]))
            self._update_estimate()
        except Exception:
            return

    def on_points_changed(self, points):
        self._update_estimate()

    def _valid_points(self):
        pts = self.image_label.points
        if len(pts) != 4:
            return False
        return calib_math.quad_area(pts) > 1.0

    def _set_est_dash(self):
        self.est_ppm_x.setText("--")
        self.est_ppm_y.setText("--")
        self.est_area.setText("--")
        self.est_res.setText("--")

    def _read_latlon_inputs(self):
        """Baca 8 input → list (lat, lon) atau None (ada input salah)."""
        latlon = []
        for i in range(4):
            lat = _to_float(self.lat_edits[i].text())
            lon = _to_float(self.lon_edits[i].text())
            if lat is None or lon is None:
                return None
            if not calib_math.validate_latlon(lat, lon):
                self._mark_free_error(
                    f"Titik {i + 1}: lat/lon di luar rentang valid.",
                    (self.lat_edits[i], self.lon_edits[i]))
                return None
            latlon.append((lat, lon))
        return latlon

    def _world_points_free(self):
        """Titik dunia dalam meter, relatif ke titik 1 (origin)."""
        latlon = self._read_latlon_inputs()
        if latlon is None:
            return None
        lat0, lon0 = latlon[0]
        return [calib_math.latlon_to_meters(lat, lon, lat0, lon0)
                for lat, lon in latlon]

    def _update_estimate_free(self):
        pts = self.image_label.points
        self._clear_free_errors()
        world = self._world_points_free()
        if world is None:
            self._set_est_dash()
            self._set_status("● 4 titik terkunci — isi Lat/Lon keempat landmark.", "warn")
            return

        col = calib_math.collinear_index(pts)
        if col is not None:
            self._set_est_dash()
            self._set_status(f"● Titik {col[0] + 1}, {col[1] + 1}, {col[2] + 1} "
                             f"segaris di gambar.", "err")
            return
        col = calib_math.collinear_index(world)
        if col is not None:
            self._set_est_dash()
            self._set_status(f"● Titik {col[0] + 1}, {col[1] + 1}, {col[2] + 1} "
                             f"segaris di dunia.", "err")
            return

        d_img_x = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
        d_wld_x = math.hypot(world[1][0] - world[0][0], world[1][1] - world[0][1])
        d_img_y = math.hypot(pts[3][0] - pts[0][0], pts[3][1] - pts[0][1])
        d_wld_y = math.hypot(world[3][0] - world[0][0], world[3][1] - world[0][1])
        if d_wld_x < 1e-9 or d_wld_y < 1e-9:
            self._set_est_dash()
            self._set_status("● Jarak dunia antar landmark terlalu kecil.", "err")
            return

        ppm_x = d_img_x / d_wld_x
        ppm_y = d_img_y / d_wld_y
        area = calib_math.quad_area(world)
        xs = [p[0] for p in world]
        ys = [p[1] for p in world]
        dst_w = int((max(xs) - min(xs)) * PPM_SCALE)
        dst_h = int((max(ys) - min(ys)) * PPM_SCALE)
        self.est_ppm_x.setText(f"{ppm_x:.2f}")
        self.est_ppm_y.setText(f"{ppm_y:.2f}")
        self.est_area.setText(f"{area:.1f} m²")
        self.est_res.setText(f"{dst_w} × {dst_h} px")
        self._set_status("● Siap dihitung — klik tombol di bawah.", "ok")

    def _update_estimate(self):
        pts = self.image_label.points

        if not self._valid_points():
            self._set_est_dash()
            if not pts:
                self._set_status("● Menunggu gambar CCTV…", "warn")
            else:
                self._set_status(f"● {len(pts)}/4 titik — tarik titik berikutnya.", "warn")
            return

        if self.mode_combo.currentData() == "bebas":
            self._update_estimate_free()
            return

        rw = _to_float(self.input_width.text())
        rh = _to_float(self.input_length.text())

        if rw is None or rh is None:
            self._set_est_dash()
            self._set_status("● 4 titik terkunci — masukkan jarak asli.", "warn")
            return

        dst_w = int(rw * PPM_SCALE)
        dst_h = int(rh * PPM_SCALE)
        self.est_ppm_x.setText(f"{PPM_SCALE:.2f}")
        self.est_ppm_y.setText(f"{PPM_SCALE:.2f}")
        self.est_area.setText(f"{rw * rh:.1f} m²")
        self.est_res.setText(f"{dst_w} × {dst_h} px")
        self._set_status("● Siap dihitung — klik tombol di bawah.", "ok")

    def calculate_homography(self):
        self._clear_free_errors()
        self.err_width.hide()
        self.err_length.hide()

        if not self._valid_points():
            self._set_status("● Titik tidak valid — pastikan 4 titik tidak menyilang.", "err")
            return

        if self.mode_combo.currentData() == "bebas":
            self._save_free_homography()
            return

        rw = _to_float(self.input_width.text())
        rh = _to_float(self.input_length.text())
        ok = True
        if rw is None:
            self.err_width.setText("Isi dengan angka, contoh: 6.5")
            self.err_width.show()
            ok = False
        if rh is None:
            self.err_length.setText("Isi dengan angka, contoh: 15.2")
            self.err_length.show()
            ok = False
        if not ok:
            self._set_status("● Periksa kembali jarak yang diisi.", "err")
            return

        if os.path.exists(CALIB_FILE):
            reply = QMessageBox.question(
                self, "Ganti Kalibrasi",
                "File kalibrasi yang tersimpan akan diganti.\nLanjutkan?")
            if reply != QMessageBox.StandardButton.Yes:
                return

        dst_w = int(rw * PPM_SCALE)
        dst_h = int(rh * PPM_SCALE)

        pts_src = np.array(self.image_label.points, dtype=np.float32)
        pts_dst = np.array([
            [0, 0],
            [dst_w - 1, 0],
            [dst_w - 1, dst_h - 1],
            [0, dst_h - 1],
        ], dtype=np.float32)

        M = cv2.getPerspectiveTransform(pts_src, pts_dst)
        calib_data = {
            "mode": "persegi",
            "calibrated": True,
            "points_cctv": self.image_label.points,
            "real_world_m": {"width": rw, "length": rh},
            "warped_resolution": {"width": dst_w, "height": dst_h},
            "transform_matrix": M.tolist(),
            "ppm_x": dst_w / rw,
            "ppm_y": dst_h / rh,
        }

        with open(CALIB_FILE, "w") as f:
            json.dump(calib_data, f, indent=4)

        warped = cv2.warpPerspective(self.image_label.original_image, M, (dst_w, dst_h))
        self._set_status(f"● Kalibrasi tersimpan: {CALIB_FILE}", "ok")
        BeVPreviewDialog(warped, self).exec()

    def _save_free_homography(self):
        pts = self.image_label.points
        latlon = self._read_latlon_inputs()
        world = self._world_points_free()
        if latlon is None or world is None:
            self._set_status("● Periksa kembali koordinat Lat/Lon yang diisi.", "err")
            return
        col = calib_math.collinear_index(pts) or calib_math.collinear_index(world)
        if col is not None:
            self._set_status("● Ada 3 titik segaris — geser titik atau pilih landmark lain.", "err")
            return

        if os.path.exists(CALIB_FILE):
            reply = QMessageBox.question(
                self, "Ganti Kalibrasi",
                "File kalibrasi yang tersimpan akan diganti.\nLanjutkan?")
            if reply != QMessageBox.StandardButton.Yes:
                return

        try:
            M = cv2.getPerspectiveTransform(
                np.array(pts, dtype=np.float32),
                np.array(world, dtype=np.float32))
        except cv2.error:
            self._set_status("● Homografi degenerate — pilih landmark lain.", "err")
            return

        xs = [p[0] for p in world]
        ys = [p[1] for p in world]
        w_wld = max(xs) - min(xs)
        h_wld = max(ys) - min(ys)
        dst_w = int(w_wld * PPM_SCALE)
        dst_h = int(h_wld * PPM_SCALE)
        if dst_w < 1 or dst_h < 1:
            self._set_status("● Ukuran BEV terlalu kecil — rentang landmark terlalu sempit.", "err")
            return
        calib_data = {
            "mode": "bebas",
            "calibrated": True,
            "points_cctv": pts,
            "real_world_m": {"points": latlon},
            "warped_resolution": {"width": dst_w, "height": dst_h},
            "transform_matrix": M.tolist(),
            "ppm_x": dst_w / w_wld,
            "ppm_y": dst_h / h_wld,
        }

        with open(CALIB_FILE, "w") as f:
            json.dump(calib_data, f, indent=4)

        warped = cv2.warpPerspective(self.image_label.original_image, M, (dst_w, dst_h))
        self._set_status(f"● Kalibrasi tersimpan: {CALIB_FILE}", "ok")
        BeVPreviewDialog(warped, self).exec()


def main():
    app = QApplication(sys.argv)
    window = CalibrationDashboard()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
