# Kalibrasi Titik Bebas (Lat/Lon) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Menambah mode "Titik Bebas" ke GUI kalibrasi geospasial — 4 landmark sembarang dengan input lat/lon dari Google Earth, dikonversi otomatis ke meter lokal, homografi dari 4 correspondences — sambil mempertahankan mode persegi yang ada.

**Architecture:** Fungsi murni (konversi lat/lon, kolinearitas, luas) dipisah ke `calib_math.py` agar bisa diuji tanpa Qt/cv2. GUI (`geospatial_calibration_gui.py`) memilih mode via QComboBox; `_update_estimate` dan `calculate_homography` bercabang per mode; JSON menyimpan `mode` + koordinat dunia, kompatibel dengan file lama.

**Tech Stack:** Python 3, PyQt6, OpenCV (sudah dipakai), tanpa dependensi baru.

## Global Constraints

- Nama file modul murni: `calib_math.py`; test di `tests/test_calib_math.py` (gaya `tests/test_geometry.py`: skrip plain python, tanpa pytest, print `PASS/FAIL`, `python3` sistem).
- Verifikasi lokal hanya `python3 -m py_compile` + test murni (mesin dev tidak punya PyQt6). Test GUI akhir di mesin user (venv).
- Bahasa UI: Indonesia; tanpa emoji; QSS tetap `CALIB_QSS`; tidak mengubah `PPM_SCALE = 50`.
- Konstanta konversi: `M_PER_DEG_LAT = 110540.0`, `M_PER_DEG_LON_EQUATOR = 111320.0`.
- Formula: `dx = (lon − lon0) · 111320 · cos(radians(lat0))`, `dy = (lat − lat0) · 110540`.
- JSON lama tanpa key `mode` → dianggap persegi (backward compatible).
- Referensi baris `geospatial_calibration_gui.py`: `_to_float` :94, `ImageLabel.set_cv_image` :115, `_valid_points` :484, `_update_estimate` :495, `calculate_homography` :527, `form_group` :371-393, guide_text :356-362.

---
### Task 1: `calib_math.py` + test murni

**Files:**
- Create: `calib_math.py`
- Test: `tests/test_calib_math.py`

**Interfaces:**
- Produces (dipakai Task 2-5):
  - `calib_math.latlon_to_meters(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]`
  - `calib_math.validate_latlon(lat: float, lon: float) -> bool`
  - `calib_math.collinear(a: tuple, b: tuple, c: tuple, eps: float = 1e-6) -> bool`
  - `calib_math.collinear_index(points: list) -> None | tuple[int, int, int]`
  - `calib_math.quad_area(points: list) -> float`

- [ ] **Step 1: Write the failing test**

Create `tests/test_calib_math.py`:

```python
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import calib_math

def test_latlon_origin_identity():
    assert calib_math.latlon_to_meters(-6.2, 106.8, -6.2, 106.8) == (0.0, 0.0)

def test_latlon_dx_equator():
    dx, dy = calib_math.latlon_to_meters(0.0, 0.001, 0.0, 0.0)
    assert abs(dx - 111.32) < 0.1 and abs(dy) < 0.01

def test_latlon_dy():
    dx, dy = calib_math.latlon_to_meters(0.001, 0.0, 0.0, 0.0)
    assert abs(dy - 110.54) < 0.1 and abs(dx) < 0.01

def test_latlon_jogja_scale():
    lat0, lon0 = -6.2, 110.4
    dx, dy = calib_math.latlon_to_meters(lat0, lon0 + 0.001, lat0, lon0)
    assert abs(dx - 111320.0 * math.cos(math.radians(lat0)) * 0.001) < 0.05
    assert abs(dy) < 0.05

def test_validate_latlon():
    assert calib_math.validate_latlon(-6.2, 110.4)
    assert not calib_math.validate_latlon(91.0, 110.4)
    assert not calib_math.validate_latlon(-6.2, 181.0)

def test_collinear_true():
    assert calib_math.collinear((0, 0), (1, 1), (2, 2))

def test_collinear_false():
    assert not calib_math.collinear((0, 0), (1, 1), (2, 3))

def test_collinear_index_found():
    pts = [(0, 0), (1, 1), (2, 2), (0, 2)]
    assert calib_math.collinear_index(pts) is not None

def test_collinear_index_none():
    pts = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert calib_math.collinear_index(pts) is None

def test_quad_area():
    assert abs(calib_math.quad_area([(0, 0), (2, 0), (2, 2), (0, 2)]) - 4.0) < 1e-9

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn(); passed += 1
            print(f"PASS {fn.__name__}")
        except Exception as e:
            print(f"FAIL {fn.__name__}: {e}")
    print(f"{passed}/{len(fns)} passed")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 tests/test_calib_math.py`
Expected: `FAIL ...` (ImportError: cannot import name 'latlon_to_meters' — module belum ada).

- [ ] **Step 3: Write the implementation**

Create `calib_math.py`:

```python
# -*- coding: utf-8 -*-
# TrafficSight — Fungsi murni kalibrasi geospasial (tanpa Qt/cv2).
import math

# Aproksimasi equirectangular (WGS84) — akurat untuk skala kota.
M_PER_DEG_LAT = 110540.0
M_PER_DEG_LON_EQUATOR = 111320.0


def validate_latlon(lat, lon):
    """Rentang valid WGS84."""
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def latlon_to_meters(lat, lon, lat0, lon0):
    """lat/lon (derajat) → meter lokal relatif titik origin (lat0, lon0)."""
    dx = (lon - lon0) * M_PER_DEG_LON_EQUATOR * math.cos(math.radians(lat0))
    dy = (lat - lat0) * M_PER_DEG_LAT
    return dx, dy


def collinear(a, b, c, eps=1e-6):
    """True jika 3 titik segaris (cross product ≈ 0)."""
    (ax, ay), (bx, by), (cx, cy) = a, b, c
    return abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) < eps


def collinear_index(points):
    """Indeks triple segaris pertama berurutan (i, i+1, i+2) atau None."""
    n = len(points)
    for i in range(n):
        j, k = (i + 1) % n, (i + 2) % n
        if collinear(points[i], points[j], points[k]):
            return (i, j, k)
    return None


def quad_area(points):
    """Luas segiempat (shoelace) nilai absolut."""
    s = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 tests/test_calib_math.py`
Expected: `10/10 passed`.

- [ ] **Step 5: Commit**

```bash
git add calib_math.py tests/test_calib_math.py
git commit -m "feat: modul murni konversi latlon & geometri kalibrasi"
```

---
### Task 2: Mode switching di GUI (combo + form lat/lon)

**Files:**
- Modify: `geospatial_calibration_gui.py` (import :11-17, form area :356-393, `__init__` koneksi signal)

**Interfaces:**
- Consumes: `calib_math` (Task 1).
- Produces (dipakai Task 3-5):
  - `self.mode_combo` — QComboBox, `currentData()` = `"persegi"` | `"bebas"`; sinyal `currentIndexChanged` → `_switch_mode()`
  - `self.form_group` — QGroupBox persegi (rename dari variabel lokal `form_group`)
  - `self.free_group` — QGroupBox bebas, berisi `self.lat_edits` / `self.lon_edits` (list 4 QLineEdit) + `self.err_free` (QLabel ErrorLabel, hidden)
  - `self.guide_text` — QLabel petunjuk (di-rename dari lokal `guide_text`)
  - `def _switch_mode(self) -> None`
  - `def _clear_free_errors(self) -> None`
  - `def _mark_free_error(self, text: str, edits: list) -> None`

- [ ] **Step 1: Import calib_math & math**

Di `geospatial_calibration_gui.py`, ubah import (baris 11-17):

```python
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QDoubleValidator

import theme  # hanya untuk ikon Lucide & palet overlay (bukan QSS)
import calib_math
import math
```

- [ ] **Step 2: Tambah combo mode + rename group/label**

Di blok panel kanan (sebelum pembuatan `guide_text`, ~baris 356), sisipkan combo:

```python
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode Kalibrasi"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Persegi Panjang (Lebar × Panjang)", "persegi")
        self.mode_combo.addItem("Titik Bebas (Lat/Lon)", "bebas")
        mode_row.addWidget(self.mode_combo, stretch=1)
        rl.addLayout(mode_row)
```

Ubah `guide_text = QLabel(` → `self.guide_text = QLabel(` (baris 356) dan semua pemakaiannya (`gl.addWidget(guide_text)` → `gl.addWidget(self.guide_text)`).

Ubah `form_group = QGroupBox("Langkah 3 — Jarak Asli (meter)")` → `self.form_group = QGroupBox(...)` dan `rl.addWidget(form_group)` → `rl.addWidget(self.form_group)`.

- [ ] **Step 3: Buat form lat/lon (hidden)**

Segera setelah `rl.addWidget(self.form_group)` (baris 393), tambahkan:

```python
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
```

- [ ] **Step 4: Koneksi signal + tambah method mode**

Di `__init__` setelah `self.input_length.textChanged.connect(self._update_estimate)` (baris 427), tambahkan:

```python
        self.mode_combo.currentIndexChanged.connect(self._switch_mode)
```

Tambahkan method (setelah `_set_status`, baris ~443):

```python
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
```

- [ ] **Step 5: Verifikasi**

Run: `python3 -m py_compile geospatial_calibration_gui.py`
Expected: sukses tanpa output.

- [ ] **Step 6: Commit**

```bash
git add geospatial_calibration_gui.py
git commit -m "feat: mode kalibrasi ganda (persegi / titik bebas latlon)"
```

---
### Task 3: `_update_estimate` cabang titik bebas

**Files:**
- Modify: `geospatial_calibration_gui.py` (`_valid_points` :484, `_update_estimate` :495)

**Interfaces:**
- Consumes: `calib_math`, `self.mode_combo`, `self.lat_edits/lon_edits`, `self.err_free` (Task 1-2).
- Produces (dipakai Task 4):
  - `def _read_latlon_inputs(self) -> None | list[tuple[float, float]]`
  - `def _world_points_free(self) -> None | list[tuple[float, float]]` — meter relatif titik 1
  - `def _set_est_dash(self) -> None`
  - `def _update_estimate_free(self) -> None`

- [ ] **Step 1: Refactor `_valid_points` ke `calib_math`**

Ganti isi `_valid_points` (baris 484-493):

```python
    def _valid_points(self):
        pts = self.image_label.points
        if len(pts) != 4:
            return False
        return calib_math.quad_area(pts) > 1.0
```

- [ ] **Step 2: Tambah helper + `_set_est_dash`**

Setelah `_valid_points`, tambahkan:

```python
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
```

- [ ] **Step 3: Cabang mode di `_update_estimate`**

Ganti isi `_update_estimate` mulai dari `def _update_estimate(self):` sampai (termasuk) blok `if rw is None or rh is None: ... return` — bagian bawah mulai `dst_w = int(rw * PPM_SCALE)` dst. dibiarkan tidak berubah (masih membaca `rw`/`rh` yang sudah diparsing di atas):

```python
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
```

- [ ] **Step 4: Verifikasi**

Run: `python3 -m py_compile geospatial_calibration_gui.py && python3 tests/test_calib_math.py`
Expected: compile sukses, `10/10 passed`.

- [ ] **Step 5: Commit**

```bash
git add geospatial_calibration_gui.py
git commit -m "feat: estimasi live mode titik bebas (PPM, luas, resolusi BEV)"
```

---
### Task 4: `calculate_homography` cabang titik bebas

**Files:**
- Modify: `geospatial_calibration_gui.py` (`calculate_homography` :527)

**Interfaces:**
- Consumes: `calib_math`, `_world_points_free`, `_read_latlon_inputs`, `self.mode_combo` (Task 1-3).
- Produces (dipakai Task 5):
  - `def _save_free_homography(self) -> None`
  - Format JSON baru: `{"mode": "bebas", "calibrated": true, "points_cctv": [...], "real_world_m": {"points": [[lat,lon]×4]}, "warped_resolution": {"width": int, "height": int}, "transform_matrix": [...], "ppm_x": float, "ppm_y": float}`
  - Format JSON persegi kini menyertakan `"mode": "persegi"` (key lain tidak berubah)

- [ ] **Step 1: Cabang mode + pindahkan validasi persegi**

Di `calculate_homography`, setelah `if not self._valid_points(): ... return`, sisipkan cabang; hapus pembacaan rw/rh dari atas (pindah ke bawah):

```python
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
```

- [ ] **Step 2: Tambah `_save_free_homography`**

Setelah `calculate_homography`, tambahkan (diakhiri sebelum `def main`):

```python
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
```

- [ ] **Step 3: Tambah `"mode": "persegi"` ke branch lama**

Di cabang persegi `calculate_homography`, pada `calib_data = {` tambahkan `"mode": "persegi",` sebagai key pertama:

```python
        calib_data = {
            "mode": "persegi",
            "calibrated": True,
            ...
        }
```

- [ ] **Step 4: Verifikasi**

Run: `python3 -m py_compile geospatial_calibration_gui.py`
Expected: sukses tanpa output.

- [ ] **Step 5: Commit**

```bash
git add geospatial_calibration_gui.py
git commit -m "feat: simpan kalibrasi mode titik bebas (homografi 4 correspondences)"
```

---
### Task 5: Reload kalibrasi tersimpan ke form

**Files:**
- Modify: `geospatial_calibration_gui.py` (`__init__` panggilan, setelah `self.load_frame()` :429)

**Interfaces:**
- Consumes: JSON format Task 4.
- Produces: `def load_existing_calibration(self) -> None`

- [ ] **Step 1: Tambah method**

Setelah `reset_points` (baris 478-479), tambahkan:

```python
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
```

- [ ] **Step 2: Panggil setelah load frame**

Di `__init__`, setelah `self.load_frame()` (baris 429), tambahkan:

```python
        self.load_existing_calibration()
```

- [ ] **Step 3: Verifikasi**

Run: `python3 -m py_compile geospatial_calibration_gui.py && python3 tests/test_calib_math.py`
Expected: compile sukses, `10/10 passed`.

- [ ] **Step 4: Uji manual (di mesin user, venv)**

```bash
python3 geospatial_calibration_gui.py
```

Checklist:
1. Combo mode muncul; pindah ke "Titik Bebas (Lat/Lon)" → form persegi hilang, form lat/lon muncul, petunjuk berganti.
2. Pilih 4 landmark nyata, tempel lat/lon dari Google Earth → PPM X/Y, Luas Area, Resolusi BEV terisi live.
3. Isi lat/lon yang sama di dua titik → peringatan "jarak dunia terlalu kecil".
4. Titik 1, 2, 3 segaris → status error segaris.
5. "Hitung Kalibrasi & Simpan" → preview BEV muncul; `geospatial_calibration.json` berisi `"mode": "bebas"` + `points`.
6. Tutup & buka ulang → mode bebas + titik + lat/lon ter-load otomatis.
7. Mode persegi masih berfungsi seperti sebelumnya; file JSON lama (tanpa `mode`) terbaca sebagai persegi.

- [ ] **Step 5: Commit**

```bash
git add geospatial_calibration_gui.py
git commit -m "feat: reload kalibrasi tersimpan (mode, titik, koordinat dunia)"
```
