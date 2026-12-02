# -*- coding: utf-8 -*-
# TrafficSight theme — design tokens, QSS builder, icon loader
# Single source of truth untuk semua styling UI (dark + light).
import json
from pathlib import Path
from string import Template

try:
    from PyQt6.QtCore import Qt, QByteArray, QSize
    from PyQt6.QtGui import QIcon, QPixmap, QPainter
    _HAS_PYQT = True
except ImportError:
    _HAS_PYQT = False

try:
    from PyQt6.QtSvg import QSvgRenderer
    _HAS_QTSVG = True
except ImportError:
    _HAS_QTSVG = False

BASE_DIR = Path(__file__).resolve().parent
ICON_DIR = BASE_DIR / "assets" / "icons"
PREF_FILE = BASE_DIR / "theme_pref.json"

FONT_UI = ('"Segoe UI", "Ubuntu", "Cantarell", "Noto Sans", '
           '"DejaVu Sans", sans-serif')
FONT_MONO = ('"JetBrains Mono", "Cascadia Mono", "Consolas", '
             '"DejaVu Sans Mono", "Ubuntu Mono", monospace')

# ── Design tokens ──────────────────────────────────────────────
# Palet: slate netral + satu aksen amber (lampu lalu lintas).
THEMES = {
    "dark": {
        "name": "dark",
        "bg": "#0F1318",
        "surface": "#161B22",
        "surface2": "#1D242E",
        "surfaceElevated": "#222A36",
        "surfaceHover": "#27303D",
        "border": "#2A323D",
        "borderStrong": "#3B4554",
        "text": "#EAEDF1",
        "textSecondary": "#9DA6B4",
        "textFaint": "#6E7887",
        "accent": "#F59E0B",
        "accentHover": "#FBBF24",
        "accentPressed": "#D97706",
        "accentText": "#1C1202",
        "onWarning": "#1C1202",
        "onDanger": "#1A0B0B",
        "onSuccess": "#052217",
        "success": "#34D399",
        "successHover": "#6EE7B7",
        "danger": "#F87171",
        "dangerHover": "#FCA5A5",
        "dangerPressed": "#EF4444",
        "warning": "#FBBF24",
        "warningHover": "#FCD34D",
        "warningPressed": "#F59E0B",
        "info": "#38BDF8",
        "accentRgb": "245, 158, 11",
        "infoRgb": "56, 189, 248",
        "dangerRgb": "248, 113, 113",
        "warningRgb": "251, 191, 36",
        "successRgb": "52, 211, 153",
        "badgeInfoBg": "rgba(56, 189, 248, 0.14)",
        "badgeDangerBg": "rgba(248, 113, 113, 0.14)",
        "badgeAccentBg": "rgba(245, 158, 11, 0.14)",
        "badgeSuccessBg": "rgba(52, 211, 153, 0.14)",
        "font": FONT_UI,
        "mono": FONT_MONO,
    },
    "light": {
        "name": "light",
        "bg": "#F3F5F8",
        "surface": "#FFFFFF",
        "surface2": "#EEF1F5",
        "surfaceElevated": "#F8FAFC",
        "surfaceHover": "#E4E8EF",
        "border": "#DCE2EA",
        "borderStrong": "#C2CBD8",
        "text": "#181E25",
        "textSecondary": "#4B5565",
        "textFaint": "#7D8898",
        "accent": "#B45309",
        "accentHover": "#92400E",
        "accentPressed": "#78350F",
        "accentText": "#FFFFFF",
        "onWarning": "#1C1202",
        "onDanger": "#FFFFFF",
        "onSuccess": "#FFFFFF",
        "success": "#059669",
        "successHover": "#047857",
        "danger": "#DC2626",
        "dangerHover": "#B91C1C",
        "dangerPressed": "#991B1B",
        "warning": "#F59E0B",
        "warningHover": "#D97706",
        "warningPressed": "#B45309",
        "info": "#2563EB",
        "accentRgb": "180, 83, 9",
        "infoRgb": "37, 99, 235",
        "dangerRgb": "220, 38, 38",
        "warningRgb": "245, 158, 11",
        "successRgb": "5, 150, 105",
        "badgeInfoBg": "rgba(37, 99, 235, 0.11)",
        "badgeDangerBg": "rgba(220, 38, 38, 0.11)",
        "badgeAccentBg": "rgba(180, 83, 9, 0.11)",
        "badgeSuccessBg": "rgba(5, 150, 105, 0.11)",
        "font": FONT_UI,
        "mono": FONT_MONO,
    },
}

# ── Overlay video (OpenCV BGR) — satu palet dengan UI ──────────
OVERLAY = {
    "line": (11, 158, 245),        # amber #F59E0B
    "handle": (220, 226, 232),     # slate terang
    "bbox": (11, 158, 245),        # amber normal
    "bbox_over": (68, 68, 239),    # merah #EF4444 hanya overspeed
    "velocity": (11, 158, 245),    # panah arah
    "centroid": (220, 226, 232),   # titik pusat
    "trajectory": (11, 158, 245),  # jejak kendaraan
    "label_text": (255, 255, 255),
    "outline": (12, 12, 12),       # bayangan teks biar terbaca
}

# ── State tema aktif ───────────────────────────────────────────
_current = "dark"


def load_pref():
    global _current
    try:
        with open(PREF_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("theme") in THEMES:
            _current = data["theme"]
    except (OSError, ValueError):
        pass


def save_pref():
    try:
        with open(PREF_FILE, "w", encoding="utf-8") as f:
            json.dump({"theme": _current}, f)
    except OSError:
        pass


def current():
    return _current


def set_theme(name):
    global _current
    if name in THEMES:
        _current = name


def t(key):
    return THEMES[_current][key]


# ── QSS Terpadu (Main Window + Kalibrasi Geospasial) ────────────
_QSS = Template("""
QMainWindow, QDialog {
    background: $bg;
    color: $text;
    font-family: $font;
    font-size: 13px;
}
QWidget {
    color: $text;
    font-family: $font;
    font-size: 13px;
}
QWidget#CentralRoot, QWidget#TabPage, QWidget#ScrollContent {
    background: transparent;
}
QToolTip {
    background: $surfaceElevated;
    color: $text;
    border: 1px solid $borderStrong;
    border-radius: 6px;
    padding: 5px 9px;
}

/* ── Teks & Tipografi ── */
QLabel {
    color: $text;
    background: transparent;
}
QLabel#Muted {
    color: $textSecondary;
    font-size: 12px;
}
QLabel#Hint {
    color: $textFaint;
    font-size: 11px;
}
QLabel#ErrorLabel {
    color: $danger;
    font-size: 11px;
    font-weight: 600;
}
QLabel#BrandTitle {
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.2px;
}
QLabel#PageTitle {
    font-size: 16px;
    font-weight: 700;
}
QLabel#StepTitle {
    font-size: 13px;
    font-weight: 600;
}
QLabel#CardTitle {
    font-size: 12px;
    font-weight: 600;
}
QLabel#MetricTitle {
    color: $textSecondary;
    font-size: 11px;
    font-weight: 600;
}
QLabel#MetricValue {
    color: $text;
    font-size: 24px;
    font-weight: 700;
    font-family: $mono;
}
QLabel#MetricUnit {
    color: $textFaint;
    font-size: 11px;
    font-weight: 600;
}
QLabel#EstimateTitle {
    color: $textSecondary;
    font-size: 10px;
    font-weight: 600;
}
QLabel#EstimateValue {
    color: $text;
    font-size: 14px;
    font-weight: 700;
    font-family: $mono;
}
QLabel#ArmLabel {
    color: $textSecondary;
    font-size: 11px;
    font-weight: 600;
}
QLabel#ArmValue {
    color: $text;
    font-size: 16px;
    font-weight: 700;
    font-family: $mono;
}
QLabel#VideoPlaceholder {
    color: $textSecondary;
    font-size: 13px;
    background: transparent;
}
QLabel#CalibStatus {
    font-weight: 600;
    font-size: 12px;
    color: $textSecondary;
}
QLabel#CalibStatus[state="ok"] { color: $success; }
QLabel#CalibStatus[state="warn"] { color: $warning; }
QLabel#CalibStatus[state="err"] { color: $danger; }
QLabel#StatusInfo {
    color: $textFaint;
    font-size: 11px;
    font-family: $mono;
    padding: 0 6px;
}
QLabel#StatusLabel {
    font-weight: 600;
    font-size: 12px;
    padding: 0 8px;
    color: $textSecondary;
}
QLabel#StatusLabel[state="live"] { color: $success; }
QLabel#StatusLabel[state="warmup"] { color: $warning; }
QLabel#StatusLabel[state="paused"] { color: $warning; }
QLabel#StatusLabel[state="stopped"] { color: $textFaint; }
QLabel#StatusLabel[state="error"] { color: $danger; }

/* ── Frame & Kartu ── */
QFrame#TopBar {
    background: $surface;
    border: 1px solid $border;
    border-radius: 10px;
}
QFrame#Divider {
    background: $border;
    max-width: 1px;
    min-width: 1px;
}
QFrame#VideoFrame {
    background: #080A0D;
    border: 1px solid $border;
    border-radius: 10px;
}
QFrame#Panel {
    background: $surface;
    border: 1px solid $border;
    border-radius: 12px;
}
QFrame#MetricCard {
    background: $surface;
    border: 1px solid $border;
    border-radius: 10px;
}
QFrame#MetricCard:hover {
    border-color: $borderStrong;
}
QFrame#EstimateBox {
    background: $surface2;
    border: 1px solid $border;
    border-radius: 8px;
}
QFrame#ArmTile {
    background: $surface2;
    border: 1px solid $border;
    border-radius: 8px;
}
QFrame#IconBadge {
    border-radius: 8px;
}
QFrame#IconBadge[tone="info"] { background: $badgeInfoBg; }
QFrame#IconBadge[tone="danger"] { background: $badgeDangerBg; }
QFrame#IconBadge[tone="accent"] { background: $badgeAccentBg; }
QFrame#IconBadge[tone="success"] { background: $badgeSuccessBg; }
QFrame#FloatingPill {
    background: rgba(16, 20, 24, 0.82);
    border: 1px solid $borderStrong;
    border-radius: 16px;
}

/* ── GroupBox & Form Input ── */
QGroupBox {
    background: $surface;
    border: 1px solid $border;
    border-radius: 10px;
    margin-top: 12px;
    padding-top: 14px;
    font-weight: 600;
    color: $text;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    color: $textSecondary;
}
QLineEdit {
    background: $surface2;
    color: $text;
    border: 1px solid $border;
    border-radius: 7px;
    padding: 6px 9px;
    selection-background-color: rgba($accentRgb, 0.3);
}
QLineEdit:focus {
    border: 1.5px solid $accent;
    background: $surface;
}
QLineEdit[error="true"] {
    border: 1.5px solid $danger;
}

/* ── Tombol ── */
QPushButton {
    background: $surface2;
    color: $text;
    border: 1px solid $border;
    border-radius: 8px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background: $surfaceHover;
    border-color: $borderStrong;
}
QPushButton:pressed {
    background: $surfaceElevated;
}
QPushButton:disabled {
    color: $textFaint;
    background: $surface;
    border-color: $border;
}
QPushButton#BtnPrimary {
    background: $accent;
    color: $accentText;
    border: 1px solid $accent;
}
QPushButton#BtnPrimary:hover {
    background: $accentHover;
    border-color: $accentHover;
}
QPushButton#BtnPrimary:pressed {
    background: $accentPressed;
    border-color: $accentPressed;
}
QPushButton#BtnNeutral[active="true"] {
    background: $accent;
    color: $accentText;
    border-color: $accent;
}
QPushButton#BtnNeutral[active="true"]:hover {
    background: $accentHover;
    border-color: $accentHover;
}
QPushButton#BtnWarning {
    background: $warning;
    color: $onWarning;
    border-color: $warning;
}
QPushButton#BtnWarning:hover {
    background: $warningHover;
    border-color: $warningHover;
}
QPushButton#BtnWarning:pressed {
    background: $warningPressed;
    border-color: $warningPressed;
}
QPushButton#BtnDanger {
    background: $danger;
    color: $onDanger;
    border-color: $danger;
}
QPushButton#BtnDanger:hover {
    background: $dangerHover;
    border-color: $dangerHover;
}
QPushButton#BtnDanger:pressed {
    background: $dangerPressed;
    border-color: $dangerPressed;
}
QPushButton#BtnSuccess {
    background: $success;
    color: $onSuccess;
    border-color: $success;
}
QPushButton#BtnSuccess:hover {
    background: $successHover;
    border-color: $successHover;
}
QPushButton#BtnGhost {
    background: transparent;
    color: $textSecondary;
    border: 1px solid $border;
    padding: 4px 10px;
    font-size: 11px;
}
QPushButton#BtnGhost:hover {
    background: $surfaceHover;
    color: $text;
    border-color: $borderStrong;
}
QPushButton#FilterChip {
    background: $surface2;
    color: $textSecondary;
    border: 1px solid $border;
    border-radius: 12px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#FilterChip:hover {
    border-color: $borderStrong;
    color: $text;
}
QPushButton#FilterChip[active="true"] {
    background: $badgeDangerBg;
    color: $danger;
    border-color: $danger;
}

/* ── Combo box ── */
QComboBox {
    background: $surface2;
    color: $text;
    border: 1px solid $border;
    border-radius: 8px;
    padding: 5px 26px 5px 10px;
    min-width: 170px;
    font-weight: 600;
}
QComboBox:hover { border-color: $borderStrong; }
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border: none;
}
QComboBox::down-arrow {
    image: url("$chevronIcon");
    width: 14px;
    height: 14px;
    margin-right: 6px;
}
QComboBox QAbstractItemView {
    background: $surface;
    color: $text;
    border: 1px solid $borderStrong;
    outline: 0;
    selection-background-color: rgba($accentRgb, 0.25);
    selection-color: $text;
}

/* ── Tabs ── */
QTabWidget::pane {
    border: 1px solid $border;
    border-radius: 10px;
    top: -1px;
    background: $surface;
}
QTabBar::tab {
    background: transparent;
    color: $textSecondary;
    padding: 9px 16px;
    border: none;
    font-weight: 600;
}
QTabBar::tab:selected {
    color: $accent;
    border-bottom: 2px solid $accent;
}
QTabBar::tab:hover { color: $text; }

/* ── Tabel ── */
QTableWidget {
    background: $surface;
    alternate-background-color: $surface2;
    color: $text;
    border: none;
    gridline-color: $border;
    font-size: 11px;
    outline: 0;
}
QTableWidget::item {
    padding: 4px 6px;
    border: none;
}
QHeaderView::section {
    background: $surface2;
    color: $textSecondary;
    font-size: 11px;
    font-weight: 600;
    border: none;
    border-bottom: 1px solid $borderStrong;
    padding: 7px 6px;
}
QTableCornerButton::section { background: $surface2; border: none; }

/* ── Status bar & ScrollArea ── */
QStatusBar {
    background: $surface;
    color: $textSecondary;
    border-top: 1px solid $border;
}
QStatusBar QLabel { color: $textSecondary; }
QScrollArea {
    border: none;
    background: transparent;
}
QScrollArea#PreviewScroll {
    background: #0B0E12;
    border: 1px solid $border;
    border-radius: 8px;
}

/* ── Scrollbar ── */
QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
QScrollBar::handle:vertical {
    background: $borderStrong;
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover { background: $textFaint; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar:horizontal { background: transparent; height: 8px; margin: 2px; }
QScrollBar::handle:horizontal {
    background: $borderStrong;
    border-radius: 4px;
    min-width: 28px;
}
QScrollBar::handle:horizontal:hover { background: $textFaint; }
""")

_ICON_CACHE = {}


def build_qss():
    tokens = dict(THEMES[_current])
    tokens["chevronIcon"] = (ICON_DIR / "chevron-down.svg").as_posix()
    return _QSS.substitute(tokens)


def apply_theme(widget, name=None):
    if name:
        set_theme(name)
    widget.setStyleSheet(build_qss())
    save_pref()


def icon(name, color=None, size=16):
    if not _HAS_PYQT:
        return None
    color = color or t("textSecondary")
    key = (name, color, size)
    if key in _ICON_CACHE:
        return _ICON_CACHE[key]

    path = ICON_DIR / f"{name}.svg"
    if _HAS_QTSVG and path.exists():
        svg = path.read_text(encoding="utf-8")
        svg = svg.replace('stroke="currentColor"', f'stroke="{color}"')
        svg = svg.replace('fill="currentColor"', f'fill="{color}"')
        svg = svg.replace("stroke='currentColor'", f"stroke='{color}'")
        svg = svg.replace("fill='currentColor'", f"fill='{color}'")
        renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        renderer.render(painter)
        painter.end()
        result = QIcon(pixmap)
    else:
        result = QIcon(str(path)) if path.exists() else QIcon()
    _ICON_CACHE[key] = result
    return result


def icon_pixmap(name, color=None, size=16):
    if not _HAS_PYQT:
        return None
    return icon(name, color, size).pixmap(QSize(size, size))


# ── Overlay helper: teks dengan bayangan agar terbaca di video ──
def put_text(frame, text, org, color, scale=0.5, thick=1):
    import cv2
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX,
                scale, OVERLAY["outline"], thick + 2, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick, cv2.LINE_AA)
