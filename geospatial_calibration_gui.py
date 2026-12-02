# -*- coding: utf-8 -*-
# TrafficSight — Kalibrasi Geospasial
# v3.1 — Tema terpadu (dark + light), capture CCTV non-blocking, pemilih kamera, pratinjau BEV akurat
import json
import math
import os
import sys
import webbrowser

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QDoubleValidator, QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

import calib_math
import core
import theme

STREAM_URL = core.DEFAULT_STREAM_URL
CALIB_FILE = core.CALIB_FILE
PPM_SCALE = 50  # resolusi bird's eye: 50 piksel = 1 meter


def _to_float(text):
    try:
        return float(text.strip().replace(",", "."))
    except ValueError:
        return None


class FrameCaptureThread(QThread):
    """Ambil 1 frame dari URL CCTV di thread latar agar UI kalibrasi tidak freeze."""

    finished_frame = pyqtSignal(object, str)  # (ndarray|None, url)

    def __init__(self, url: str):
        super().__init__()
        self.url = url

    def run(self):
        frame = None
        cap = cv2.VideoCapture(self.url)
        try:
            if cap.isOpened():
                ret, img = cap.read()
                if ret and img is not None:
                    frame = img
        finally:
            cap.release()
        self.finished_frame.emit(frame, self.url)


class ImageLabel(QLabel):
    """Layar CCTV dengan 4 titik kalibrasi yang bisa ditarik."""

    pointsChanged = pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.points = []
        self.original_image = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMouseTracking(True)
        self.setMinimumSize(420, 300)
        self.dragging_idx = -1
        self._hover_idx = -1

    def set_cv_image(self, cv_img, preserve_points: bool = False):
        self.original_image = cv_img.copy()
        h, w = cv_img.shape[:2]

        if not preserve_points or len(self.points) != 4:
            cx, cy = w // 2, h // 2
            qw, qh = w // 4, h // 4
            self.points = [
                (cx - qw, cy - qh),  # Titik 1 (kiri-atas)
                (cx + qw, cy - qh),  # Titik 2 (kanan-atas)
                (cx + qw, cy + qh),  # Titik 3 (kanan-bawah)
                (cx - qw, cy + qh),  # Titik 4 (kiri-bawah)
            ]
        else:
            self.points = [
                (max(0, min(w - 1, int(px))), max(0, min(h - 1, int(py))))
                for px, py in self.points
            ]
        self.update_view()
        self.pointsChanged.emit(self.points)

    def _get_pixel_mapping(self, click_x, click_y):
        pix = self.pixmap()
        if not pix or pix.isNull() or self.original_image is None:
            return None

        label_w, label_h = self.width(), self.height()
        pixmap_w, pixmap_h = pix.width(), pix.height()
        if pixmap_w <= 0 or pixmap_h <= 0:
            return None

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

    def _hit_point(self, rx: int, ry: int) -> int:
        if self.original_image is None or not self.points:
            return -1
        orig_h = self.original_image.shape[0]
        threshold = max(24, int(22 * (orig_h / max(self.height(), 1))))
        best_idx = -1
        best_dist = float("inf")
        for i, (px, py) in enumerate(self.points):
            dist = math.hypot(rx - px, ry - py)
            if dist < threshold and dist < best_dist:
                best_dist = dist
                best_idx = i
        return best_idx

    def update_view(self):
        if self.original_image is None:
            return

        display_img = self.original_image.copy()
        ol = theme.OVERLAY

        if len(self.points) == 4:
            pts = np.array(self.points, np.int32).reshape((-1, 1, 2))
            overlay = display_img.copy()
            cv2.fillPoly(overlay, [pts], ol["line"])
            cv2.addWeighted(overlay, 0.28, display_img, 0.72, 0, display_img)
            cv2.polylines(display_img, [pts], True, ol["line"], 2, cv2.LINE_AA)

        for i, pt in enumerate(self.points):
            active = i == self.dragging_idx or i == self._hover_idx
            color = ol["line"] if active else ol["handle"]
            radius = 10 if active else 7
            cv2.circle(display_img, pt, radius, color, -1, cv2.LINE_AA)
            cv2.circle(display_img, pt, radius, ol["label_text"], 1, cv2.LINE_AA)
            theme.put_text(
                display_img,
                str(i + 1),
                (pt[0] + 12, max(24, pt[1] - 10)),
                ol["label_text"],
                0.7,
                2,
            )

        h, w, ch = display_img.shape
        rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(pixmap)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.original_image is None:
            return
        real_pos = self._get_pixel_mapping(event.pos().x(), event.pos().y())
        if not real_pos:
            return
        idx = self._hit_point(*real_pos)
        if idx != -1:
            self.dragging_idx = idx
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.update_view()

    def mouseMoveEvent(self, event):
        if self.original_image is None:
            return
        real_pos = self._get_pixel_mapping(event.pos().x(), event.pos().y())
        if self.dragging_idx == -1:
            idx = self._hit_point(*real_pos) if real_pos else -1
            self.setCursor(
                Qt.CursorShape.OpenHandCursor if idx != -1 else Qt.CursorShape.CrossCursor
            )
            if idx != self._hover_idx:
                self._hover_idx = idx
                self.update_view()
            return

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
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            self.update_view()
            self.pointsChanged.emit(self.points)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_view()

    def clear(self):
        if self.original_image is not None:
            self.set_cv_image(self.original_image, preserve_points=False)


class BeVPreviewDialog(QDialog):
    """Pratinjau hasil transformasi bird's-eye view."""

    def __init__(self, warped, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Pratinjau Bird's-Eye View")
        self.resize(780, 580)
        theme.apply_theme(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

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
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimg)
        if w > 720:
            pixmap = pixmap.scaledToWidth(720, Qt.TransformationMode.SmoothTransformation)
        canvas.setPixmap(pixmap)
        layout.addWidget(scroll, stretch=1)

        btn_close = QPushButton("Tutup")
        btn_close.setObjectName("BtnPrimary")
        btn_close.setFixedWidth(110)
        btn_close.clicked.connect(self.accept)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(btn_close)
        layout.addLayout(row)


class CalibrationDashboard(QMainWindow):
    calibrationSaved = pyqtSignal()

    def __init__(self, stream_url: str | None = None):
        super().__init__()
        self.setWindowTitle("Kalibrasi Geospasial — TrafficSight")
        self.setMinimumSize(980, 640)
        self.resize(1180, 740)
        theme.apply_theme(self)

        self._active_url = stream_url or STREAM_URL
        self._capture_thread = None

        self._build_ui()
        self._apply_icons()
        self._select_combo_url(self._active_url)

        self.load_frame()
        self.load_existing_calibration()

    def _build_ui(self):
        main_widget = QWidget()
        main_widget.setObjectName("CentralRoot")
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(14, 14, 14, 14)
        main_layout.setSpacing(14)

        # ── KIRI: Layar CCTV + Toolbar Kamera ──
        left_panel = QVBoxLayout()
        left_panel.setSpacing(10)

        left_header = QHBoxLayout()
        left_header.setSpacing(8)
        step1 = QLabel("Langkah 1 — Area Kalibrasi")
        step1.setObjectName("StepTitle")

        self.cam_combo = QComboBox()
        for name, url in core.STREAM_URLS.items():
            self.cam_combo.addItem(name, url)
        self.cam_combo.currentIndexChanged.connect(self._on_camera_changed)

        self.btn_refresh_frame = QPushButton("Ambil Frame")
        self.btn_refresh_frame.setObjectName("BtnNeutral")
        self.btn_refresh_frame.clicked.connect(self.load_frame)

        left_header.addWidget(step1)
        left_header.addStretch()
        left_header.addWidget(self.cam_combo)
        left_header.addWidget(self.btn_refresh_frame)
        left_panel.addLayout(left_header)

        self.hint1 = QLabel(
            "Tarik ke-4 titik untuk membentuk area persegi panjang searah ruas jalan. "
            "Titik 1 ke 2 = lebar, titik 1 ke 4 = panjang."
        )
        self.hint1.setObjectName("Hint")
        self.hint1.setWordWrap(True)
        left_panel.addWidget(self.hint1)

        vf = QFrame()
        vf.setObjectName("VideoFrame")
        vl = QVBoxLayout(vf)
        vl.setContentsMargins(0, 0, 0, 0)
        self.image_label = ImageLabel()
        vl.addWidget(self.image_label)
        left_panel.addWidget(vf, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_reset = QPushButton("Reset Titik")
        self.btn_reset.setObjectName("BtnNeutral")
        self.btn_reset.clicked.connect(self.reset_points)

        self.btn_local = QPushButton("Muat Gambar Lokal")
        self.btn_local.setObjectName("BtnNeutral")
        self.btn_local.clicked.connect(self.load_local_image)

        btn_row.addWidget(self.btn_reset)
        btn_row.addWidget(self.btn_local)
        btn_row.addStretch()
        left_panel.addLayout(btn_row)

        main_layout.addLayout(left_panel, stretch=6)

        # ── KANAN: Panel Kontrol (Header + Scrollable Body + Footer) ──
        right_panel = QFrame()
        right_panel.setObjectName("Panel")
        right_panel.setMinimumWidth(390)
        right_panel.setMaximumWidth(450)
        rl = QVBoxLayout(right_panel)
        rl.setContentsMargins(16, 14, 16, 14)
        rl.setSpacing(10)

        header_row = QHBoxLayout()
        title = QLabel("Kalibrasi Geospasial")
        title.setObjectName("PageTitle")
        self.btn_theme = QPushButton()
        self.btn_theme.setObjectName("BtnNeutral")
        self.btn_theme.setFixedSize(32, 30)
        self.btn_theme.setToolTip("Ganti tema gelap / terang")
        self.btn_theme.clicked.connect(self.toggle_theme)
        header_row.addWidget(title)
        header_row.addStretch()
        header_row.addWidget(self.btn_theme)
        rl.addLayout(header_row)

        mode_row = QHBoxLayout()
        mode_lbl = QLabel("Mode Kalibrasi")
        mode_lbl.setObjectName("Muted")
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Persegi Panjang (Lebar × Panjang)", "persegi")
        self.mode_combo.addItem("Titik Bebas (Lat/Lon)", "bebas")
        mode_row.addWidget(mode_lbl)
        mode_row.addWidget(self.mode_combo, stretch=1)
        rl.addLayout(mode_row)

        # Body scrollable agar form tidak terpotong di layar kecil
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        body.setObjectName("ScrollContent")
        bl = QVBoxLayout(body)
        bl.setContentsMargins(0, 2, 4, 2)
        bl.setSpacing(10)

        guide = QGroupBox("Langkah 2 — Ukur di Google Earth")
        gl = QVBoxLayout(guide)
        gl.setSpacing(8)
        self.guide_text = QLabel(
            "Penting: jangan gunakan tool Luas Area/Polygon. "
            "Gunakan tool penggaris (Measure → Jarak/Line):\n\n"
            "1. Garis searah sumbu X (kiri ke kanan jalan) = Lebar.\n"
            "2. Garis searah sumbu Y (atas ke bawah jalan) = Panjang."
        )
        self.guide_text.setObjectName("Muted")
        self.guide_text.setWordWrap(True)
        gl.addWidget(self.guide_text)
        self.btn_earth = QPushButton("Buka Google Earth")
        self.btn_earth.setObjectName("BtnPrimary")
        self.btn_earth.clicked.connect(lambda: webbrowser.open("https://earth.google.com/web/"))
        gl.addWidget(self.btn_earth)
        bl.addWidget(guide)

        self.form_group = QGroupBox("Langkah 3 — Jarak Asli (meter)")
        form = QFormLayout(self.form_group)
        form.setVerticalSpacing(8)

        self.input_width = QLineEdit()
        self.input_width.setPlaceholderText("Contoh: 6.5")
        self.input_width.setValidator(QDoubleValidator(0.01, 100000.0, 3, self))
        self.err_width = QLabel("")
        self.err_width.setObjectName("ErrorLabel")
        self.err_width.hide()

        self.input_length = QLineEdit()
        self.input_length.setPlaceholderText("Contoh: 15.2")
        self.input_length.setValidator(QDoubleValidator(0.01, 100000.0, 3, self))
        self.err_length = QLabel("")
        self.err_length.setObjectName("ErrorLabel")
        self.err_length.hide()

        form.addRow(QLabel("Lebar Jalan (Titik 1 ke 2)"), self.input_width)
        form.addRow(self.err_width)
        form.addRow(QLabel("Panjang Jalan (Titik 1 ke 4)"), self.input_length)
        form.addRow(self.err_length)
        bl.addWidget(self.form_group)

        self.free_group = QGroupBox("Langkah 3 — Koordinat Dunia (Lat/Lon)")
        fg = QGridLayout(self.free_group)
        fg.setVerticalSpacing(7)
        fg.setHorizontalSpacing(6)
        fg.addWidget(QLabel("Titik"), 0, 0)
        fg.addWidget(QLabel("Latitude"), 0, 1)
        fg.addWidget(QLabel("Longitude"), 0, 2)
        self.lat_edits, self.lon_edits = [], []
        for i in range(4):
            lat_e = QLineEdit()
            lat_e.setPlaceholderText("-7.812345")
            lat_e.setValidator(QDoubleValidator(-90.0, 90.0, 7, self))
            lon_e = QLineEdit()
            lon_e.setPlaceholderText("110.365432")
            lon_e.setValidator(QDoubleValidator(-180.0, 180.0, 7, self))
            fg.addWidget(QLabel(f"T{i + 1}"), i + 1, 0)
            fg.addWidget(lat_e, i + 1, 1)
            fg.addWidget(lon_e, i + 1, 2)
            self.lat_edits.append(lat_e)
            self.lon_edits.append(lon_e)
        self.err_free = QLabel("")
        self.err_free.setObjectName("ErrorLabel")
        self.err_free.setWordWrap(True)
        self.err_free.hide()
        fg.addWidget(self.err_free, 5, 0, 1, 3)
        self.free_group.hide()
        bl.addWidget(self.free_group)

        est = QFrame()
        est.setObjectName("EstimateBox")
        el = QVBoxLayout(est)
        el.setContentsMargins(14, 10, 14, 10)
        el.setSpacing(8)
        est_title = QLabel("Prakiraan Hasil")
        est_title.setObjectName("EstimateTitle")
        el.addWidget(est_title)
        grid = QGridLayout()
        grid.setSpacing(10)
        self.est_ppm_x = self._est_cell(grid, 0, 0, "PPM X")
        self.est_ppm_y = self._est_cell(grid, 0, 1, "PPM Y")
        self.est_area = self._est_cell(grid, 1, 0, "Luas Area")
        self.est_res = self._est_cell(grid, 1, 1, "Resolusi BEV")
        el.addLayout(grid)
        bl.addWidget(est)
        bl.addStretch()

        scroll.setWidget(body)
        rl.addWidget(scroll, stretch=1)

        self.lbl_status = QLabel("● Menunggu gambar CCTV…")
        self.lbl_status.setObjectName("CalibStatus")
        self.lbl_status.setProperty("state", "warn")
        self.lbl_status.setWordWrap(True)
        rl.addWidget(self.lbl_status)

        self.btn_calc = QPushButton("Hitung Kalibrasi && Simpan")
        self.btn_calc.setObjectName("BtnPrimary")
        self.btn_calc.setFixedHeight(36)
        self.btn_calc.clicked.connect(self.calculate_homography)
        rl.addWidget(self.btn_calc)

        main_layout.addWidget(right_panel, stretch=4)

        self.image_label.pointsChanged.connect(self.on_points_changed)
        self.input_width.textChanged.connect(self._update_estimate)
        self.input_length.textChanged.connect(self._update_estimate)
        for e in self.lat_edits + self.lon_edits:
            e.textChanged.connect(self._update_estimate)
        self.mode_combo.currentIndexChanged.connect(self._switch_mode)

    def _apply_icons(self):
        c = theme.t
        self.btn_theme.setIcon(
            theme.icon("sun" if c("name") == "dark" else "moon", c("textSecondary"), 14)
        )
        self.btn_refresh_frame.setIcon(theme.icon("refresh-cw", c("textSecondary"), 14))
        self.btn_reset.setIcon(theme.icon("rotate-ccw", c("textSecondary"), 14))
        self.btn_local.setIcon(theme.icon("image", c("textSecondary"), 14))
        self.btn_earth.setIcon(theme.icon("earth", c("accentText"), 14))
        self.btn_calc.setIcon(theme.icon("save", c("accentText"), 14))

    def _select_combo_url(self, url: str):
        self.cam_combo.blockSignals(True)
        for i in range(self.cam_combo.count()):
            if self.cam_combo.itemData(i) == url:
                self.cam_combo.setCurrentIndex(i)
                break
        self.cam_combo.blockSignals(False)

    def set_stream_url(self, url: str):
        if not url or url == self._active_url:
            return
        self._active_url = url
        self._select_combo_url(url)
        self.load_frame()

    def _on_camera_changed(self):
        url = self.cam_combo.currentData()
        if url and url != self._active_url:
            self._active_url = url
            self.load_frame()

    def toggle_theme(self):
        next_theme = "light" if theme.current() == "dark" else "dark"
        theme.apply_theme(self, next_theme)
        self._apply_icons()

    def _est_cell(self, grid, row, col, label_text):
        cell = QVBoxLayout()
        cell.setSpacing(2)
        t = QLabel(label_text)
        t.setObjectName("EstimateTitle")
        v = QLabel("--")
        v.setObjectName("EstimateValue")
        cell.addWidget(t)
        cell.addWidget(v)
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
            self.hint1.setText(
                "Tarik ke-4 titik ke 4 landmark yang mudah dikenali di CCTV dan Google Earth."
            )
            self.guide_text.setText(
                "Penting: pilih 4 landmark yang jelas terlihat di CCTV dan di "
                "Google Earth (tiang, pohon, sudut zebra cross, penutup got). "
                "Pastikan tidak ada 3 titik segaris.\n\n"
                "Di Google Earth: klik kanan tiap landmark → salin koordinat. "
                "Isi sesuai urutan titik. Titik 1 menjadi titik acuan (origin)."
            )
        else:
            self.hint1.setText(
                "Tarik ke-4 titik untuk membentuk area persegi panjang searah ruas jalan. "
                "Titik 1 ke 2 = lebar, titik 1 ke 4 = panjang."
            )
            self.guide_text.setText(
                "Penting: jangan gunakan tool Luas Area/Polygon. "
                "Gunakan tool penggaris (Measure → Jarak/Line):\n\n"
                "1. Garis searah sumbu X (kiri ke kanan jalan) = Lebar.\n"
                "2. Garis searah sumbu Y (atas ke bawah jalan) = Panjang."
            )
        self._update_estimate()

    def _clear_input_errors(self):
        self.err_width.hide()
        self.err_length.hide()
        self.err_free.hide()
        for e in [self.input_width, self.input_length, *self.lat_edits, *self.lon_edits]:
            e.setProperty("error", False)
            e.style().unpolish(e)
            e.style().polish(e)

    def _mark_error_edit(self, edit_widget):
        edit_widget.setProperty("error", True)
        edit_widget.style().unpolish(edit_widget)
        edit_widget.style().polish(edit_widget)

    def _mark_free_error(self, text, edits):
        self.err_free.setText(text)
        self.err_free.show()
        for e in edits:
            self._mark_error_edit(e)

    def load_frame(self):
        if self._capture_thread is not None and self._capture_thread.isRunning():
            return
        self._set_status("● Mengakses server CCTV…", "warn")
        self.btn_refresh_frame.setEnabled(False)
        if self.image_label.original_image is None:
            self._show_placeholder("MENGHUBUNGKAN KE CCTV…", "Sedang mengambil frame dari stream")

        self._capture_thread = FrameCaptureThread(self._active_url)
        self._capture_thread.finished_frame.connect(self._on_frame_captured)
        self._capture_thread.start()

    def _on_frame_captured(self, frame, url):
        self.btn_refresh_frame.setEnabled(True)
        if url != self._active_url:
            return
        if frame is not None:
            preserve = len(self.image_label.points) == 4
            self.image_label.set_cv_image(frame, preserve_points=preserve)
            self._update_estimate()
        else:
            self._set_status("● Gagal terhubung ke CCTV — gunakan gambar lokal.", "err")
            if self.image_label.original_image is None:
                self._show_placeholder(
                    "GAGAL TERHUBUNG KE CCTV",
                    'Klik "Muat Gambar Lokal" atau coba "Ambil Frame" ulang',
                )

    def _show_placeholder(self, heading: str, sub: str):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        theme.put_text(frame, heading, (240, 330), (160, 168, 178), 1.3, 2)
        theme.put_text(frame, sub, (240, 380), (205, 212, 220), 0.75, 1)
        self.image_label.set_cv_image(frame, preserve_points=len(self.image_label.points) == 4)

    def load_local_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Pilih Gambar CCTV", "", "Gambar (*.png *.jpg *.jpeg *.bmp)"
        )
        if not path:
            return
        frame = cv2.imread(path)
        if frame is None:
            self._set_status("● Gagal membaca file gambar.", "err")
            return
        preserve = len(self.image_label.points) == 4
        self.image_label.set_cv_image(frame, preserve_points=preserve)
        self._update_estimate()

    def reset_points(self):
        self.image_label.clear()

    def load_existing_calibration(self):
        if not os.path.exists(CALIB_FILE):
            return
        try:
            with open(CALIB_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict) or not data.get("calibrated"):
            return

        try:
            pts = data.get("points_cctv")
            if isinstance(pts, list) and len(pts) == 4:
                self.image_label.points = [(int(x), int(y)) for x, y in pts]
                if self.image_label.original_image is not None:
                    self.image_label.update_view()
                    self.image_label.pointsChanged.emit(self.image_label.points)

            rw = data.get("real_world_m") or {}
            if data.get("mode") == "bebas":
                raw = rw.get("points")
                if isinstance(raw, list) and len(raw) == 4:
                    self.mode_combo.setCurrentIndex(1)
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

    def on_points_changed(self, _points):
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
        latlon = []
        for i in range(4):
            lat = _to_float(self.lat_edits[i].text())
            lon = _to_float(self.lon_edits[i].text())
            if lat is None or lon is None:
                return None
            if not calib_math.validate_latlon(lat, lon):
                self._mark_free_error(
                    f"Titik {i + 1}: lat/lon di luar rentang valid.",
                    (self.lat_edits[i], self.lon_edits[i]),
                )
                return None
            latlon.append((lat, lon))
        return latlon

    def _world_points_free(self):
        latlon = self._read_latlon_inputs()
        if latlon is None:
            return None
        lat0, lon0 = latlon[0]
        return [calib_math.latlon_to_meters(lat, lon, lat0, lon0) for lat, lon in latlon]

    def _update_estimate_free(self):
        pts = self.image_label.points
        self._clear_input_errors()
        world = self._world_points_free()
        if world is None:
            self._set_est_dash()
            self._set_status("● 4 titik terkunci — isi Lat/Lon keempat landmark.", "warn")
            return

        col = calib_math.collinear_index(pts)
        if col is not None:
            self._set_est_dash()
            self._set_status(
                f"● Titik {col[0] + 1}, {col[1] + 1}, {col[2] + 1} segaris di gambar.", "err"
            )
            return
        col = calib_math.collinear_index(world)
        if col is not None:
            self._set_est_dash()
            self._set_status(
                f"● Titik {col[0] + 1}, {col[1] + 1}, {col[2] + 1} segaris di dunia.", "err"
            )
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
        _, dst_w, dst_h = calib_math.free_bev_display_matrix(world, PPM_SCALE)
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

        self._clear_input_errors()
        rw = _to_float(self.input_width.text())
        rh = _to_float(self.input_length.text())

        if rw is None or rh is None or rw <= 0 or rh <= 0:
            self._set_est_dash()
            self._set_status("● 4 titik terkunci — masukkan jarak asli (> 0 m).", "warn")
            return

        dst_w = max(1, int(rw * PPM_SCALE))
        dst_h = max(1, int(rh * PPM_SCALE))
        self.est_ppm_x.setText(f"{PPM_SCALE:.2f}")
        self.est_ppm_y.setText(f"{PPM_SCALE:.2f}")
        self.est_area.setText(f"{rw * rh:.1f} m²")
        self.est_res.setText(f"{dst_w} × {dst_h} px")
        self._set_status("● Siap dihitung — klik tombol di bawah.", "ok")

    def calculate_homography(self):
        self._clear_input_errors()

        if self.image_label.original_image is None:
            self._set_status("● Gambar CCTV belum tersedia.", "err")
            return
        if not self._valid_points():
            self._set_status("● Titik tidak valid — pastikan 4 titik tidak menyilang.", "err")
            return

        if self.mode_combo.currentData() == "bebas":
            self._save_free_homography()
            return

        rw = _to_float(self.input_width.text())
        rh = _to_float(self.input_length.text())
        ok = True
        if rw is None or rw <= 0:
            self.err_width.setText("Isi angka positif, contoh: 6.5")
            self.err_width.show()
            self._mark_error_edit(self.input_width)
            ok = False
        if rh is None or rh <= 0:
            self.err_length.setText("Isi angka positif, contoh: 15.2")
            self.err_length.show()
            self._mark_error_edit(self.input_length)
            ok = False
        if not ok:
            self._set_status("● Periksa kembali jarak yang diisi.", "err")
            return

        if os.path.exists(CALIB_FILE):
            reply = QMessageBox.question(
                self, "Ganti Kalibrasi",
                "File kalibrasi yang tersimpan akan diganti.\nLanjutkan?",
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        dst_w = max(1, int(rw * PPM_SCALE))
        dst_h = max(1, int(rh * PPM_SCALE))

        pts_src = np.array(self.image_label.points, dtype=np.float32)
        pts_dst = np.array(
            [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
            dtype=np.float32,
        )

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

        core._atomic_write_json(CALIB_FILE, calib_data)
        warped = cv2.warpPerspective(self.image_label.original_image, M, (dst_w, dst_h))
        self._set_status(f"● Kalibrasi tersimpan: {CALIB_FILE}", "ok")
        self.calibrationSaved.emit()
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
                "File kalibrasi yang tersimpan akan diganti.\nLanjutkan?",
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        try:
            M = cv2.getPerspectiveTransform(
                np.array(pts, dtype=np.float32),
                np.array(world, dtype=np.float32),
            )
        except cv2.error:
            self._set_status("● Homografi degenerate — pilih landmark lain.", "err")
            return

        xs = [p[0] for p in world]
        ys = [p[1] for p in world]
        w_wld = max(xs) - min(xs)
        h_wld = max(ys) - min(ys)
        S_list, dst_w, dst_h = calib_math.free_bev_display_matrix(world, PPM_SCALE)
        if dst_w < 10 or dst_h < 10 or w_wld < 1e-6 or h_wld < 1e-6:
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

        core._atomic_write_json(CALIB_FILE, calib_data)

        # Pratinjau BEV memakai M_preview = S @ M agar meter (termasuk negatif) masuk ke [0..dst_w, 0..dst_h]
        M_preview = np.array(S_list, dtype=np.float64) @ np.array(M, dtype=np.float64)
        warped = cv2.warpPerspective(self.image_label.original_image, M_preview, (dst_w, dst_h))
        self._set_status(f"● Kalibrasi tersimpan: {CALIB_FILE}", "ok")
        self.calibrationSaved.emit()
        BeVPreviewDialog(warped, self).exec()


def main():
    app = QApplication(sys.argv)
    theme.load_pref()
    window = CalibrationDashboard()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
