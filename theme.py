# -*- coding: utf-8 -*-
# TrafficSight theme — design tokens, QSS builder, icon loader
# Single source of truth untuk semua styling UI (dark + light).
import json
from pathlib import Path
from string import Template

from PyQt6.QtCore import Qt, QByteArray, QSize
from PyQt6.QtGui import QIcon, QPixmap, QPainter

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
        "bg": "#101418",
        "surface": "#161B22",
        "surface2": "#1D232C",
        "surfaceHover": "#242B35",
        "border": "#2A313B",
        "borderStrong": "#39424E",
        "text": "#E8EAEE",
        "textSecondary": "#9BA3B0",
        "textFaint": "#6E7887",
        "accent": "#F59E0B",
        "accentHover": "#FBBF24",
        "accentPressed": "#D97706",
        "accentText": "#211303",
        "onWarning": "#211303",
        "onDanger": "#1C1917",
        "success": "#34D399",
        "danger": "#F87171",
        "warning": "#FBBF24",
        "info": "#38BDF8",
        "accentRgb": "245, 158, 11",
        "infoRgb": "56, 189, 248",
        "dangerRgb": "248, 113, 113",
        "warningRgb": "251, 191, 36",
        "successRgb": "52, 211, 153",
        "font": FONT_UI,
        "mono": FONT_MONO,
    },
    "light": {
        "name": "light",
        "bg": "#F5F6F8",
        "surface": "#FFFFFF",
        "surface2": "#EDEFF3",
        "surfaceHover": "#E5E9EF",
        "border": "#DDE2E9",
        "borderStrong": "#C6CED9",
        "text": "#1C2128",
        "textSecondary": "#4E5868",
        "textFaint": "#8590A0",
        "accent": "#B45309",
        "accentHover": "#92400E",
        "accentPressed": "#78350F",
        "accentText": "#FFFFFF",
        "onWarning": "#1C1917",
        "onDanger": "#FFFFFF",
        "success": "#059669",
        "danger": "#DC2626",
        "warning": "#D97706",
        "info": "#2563EB",
        "accentRgb": "180, 83, 9",
        "infoRgb": "37, 99, 235",
        "dangerRgb": "220, 38, 38",
        "warningRgb": "217, 119, 6",
        "successRgb": "5, 150, 105",
        "font": FONT_UI,
        "mono": FONT_MONO,
    },
}

# ── Overlay video (OpenCV BGR) — satu palet dengan UI ──────────
OVERLAY = {
    "line": (11, 158, 245),        # amber #F59E0B
    "handle": (215, 220, 225),     # slate terang
    "bbox": (11, 158, 245),        # amber normal
    "bbox_over": (68, 68, 239),    # merah #EF4444 hanya overspeed
    "velocity": (11, 158, 245),    # panah arah
    "centroid": (215, 220, 225),   # titik pusat
    "trajectory": (11, 158, 245),  # jejak kendaraan
    "label_text": (255, 255, 255),
    "outline": (12, 12, 12),       # bayangan teks biar terbaca
}

# ── State tema aktif ───────────────────────────────────────────
_current = "dark"


def load_pref():
    global _current
    try:
        with open(PREF_FILE, "r") as f:
            data = json.load(f)
        if data.get("theme") in THEMES:
            _current = data["theme"]
    except (OSError, ValueError):
        pass


def save_pref():
    try:
        with open(PREF_FILE, "w") as f:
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


# ── QSS ────────────────────────────────────────────────────────
_QSS = Template("""
QMainWindow, QWidget {
    background: $bg;
    color: $text;
    font-family: $font;
    font-size: 13px;
}
QToolTip {
    background: $surface2;
    color: $text;
    border: 1px solid $borderStrong;
    padding: 4px 8px;
}

/* ── Teks ── */
QLabel { color: $text; }
QLabel#Muted { color: $textSecondary; font-size: 11px; }
QLabel#BrandTitle { font-size: 15px; font-weight: 700; }
QLabel#CardTitle { font-size: 12px; font-weight: 600; }
QLabel#MetricTitle { color: $textSecondary; font-size: 10px; font-weight: 600; }
QLabel#MetricValue { color: $text; font-size: 26px; font-weight: 700; font-family: $mono; }
QLabel#CalibStatus { font-weight: 600; color: $success; }
QLabel#StatusInfo { color: $textFaint; font-size: 11px; font-family: $mono; padding: 0 8px; }
QLabel#StatusLabel { font-weight: 600; font-size: 12px; padding: 0 8px; color: $textSecondary; }
QLabel#StatusLabel[state="live"] { color: $success; }
QLabel#StatusLabel[state="warmup"] { color: $warning; }
QLabel#StatusLabel[state="paused"] { color: $warning; }
QLabel#StatusLabel[state="stopped"] { color: $textFaint; }
QLabel#StatusLabel[state="error"] { color: $danger; }

/* ── Frame ── */
QFrame#TopBar {
    background: $surface;
    border: 1px solid $border;
    border-radius: 10px;
}
QFrame#VideoFrame {
    background: #000000;
    border: 1px solid $border;
    border-radius: 10px;
}
QFrame#MetricCard {
    background: $surface;
    border: 1px solid $border;
    border-radius: 10px;
}
QFrame#MetricCard:hover { border-color: $borderStrong; }

/* ── Tombol ── */
QPushButton {
    background: $surface2;
    color: $text;
    border: 1px solid $border;
    border-radius: 8px;
    padding: 6px 14px;
    font-weight: 600;
}
QPushButton:hover { background: $surfaceHover; border-color: $borderStrong; }
QPushButton:pressed { background: $surface2; }
QPushButton:disabled { color: $textFaint; background: $surface; border-color: $border; }
QPushButton#BtnNeutral[active="true"] {
    background: $accent;
    color: $accentText;
    border-color: $accent;
}
QPushButton#BtnNeutral[active="true"]:hover { background: $accentHover; }
QPushButton#BtnWarning {
    background: $warning;
    color: $onWarning;
    border-color: $warning;
}
QPushButton#BtnWarning:hover { background: $accentHover; border-color: $accentHover; }
QPushButton#BtnDanger {
    background: $danger;
    color: $onDanger;
    border-color: $danger;
}
QPushButton#BtnDanger:hover { background: $accentHover; border-color: $accentHover; }

/* ── Combo box ── */
QComboBox {
    background: $surface2;
    color: $text;
    border: 1px solid $border;
    border-radius: 8px;
    padding: 4px 10px;
    min-width: 180px;
    font-weight: 600;
}
QComboBox:hover { border-color: $borderStrong; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView {
    background: $surface;
    color: $text;
    border: 1px solid $border;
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
QTabBar::tab:selected { color: $accent; border-bottom: 2px solid $accent; }
QTabBar::tab:hover { color: $text; }

/* ── Tabel ── */
QTableWidget {
    background: $surface;
    alternate-background-color: $surface2;
    color: $text;
    border: none;
    gridline-color: $border;
    font-size: 11px;
}
QTableWidget::item { padding: 4px; }
QHeaderView::section {
    background: $surface2;
    color: $textSecondary;
    font-weight: 600;
    border: none;
    border-bottom: 1px solid $borderStrong;
    padding: 6px;
}
QTableCornerButton::section { background: $surface2; border: none; }

/* ── Status bar ── */
QStatusBar {
    background: $surface;
    color: $textSecondary;
    border-top: 1px solid $border;
}
QStatusBar QLabel { color: $textSecondary; }

/* ── Scrollbar ── */
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical {
    background: $borderStrong;
    border-radius: 5px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover { background: $textFaint; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle:horizontal {
    background: $borderStrong;
    border-radius: 5px;
    min-width: 30px;
}
QScrollBar::handle:horizontal:hover { background: $textFaint; }
""")

_ICON_CACHE = {}


def build_qss():
    return _QSS.substitute(THEMES[_current])


def apply_theme(widget, name=None):
    if name:
        set_theme(name)
    widget.setStyleSheet(build_qss())
    save_pref()


def icon(name, color=None, size=16):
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
    return icon(name, color, size).pixmap(QSize(size, size))


# ── Overlay helper: teks dengan bayangan agar terbaca di video ──
def put_text(frame, text, org, color, scale=0.5, thick=1):
    import cv2
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX,
                scale, OVERLAY["outline"], thick + 2)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick)
