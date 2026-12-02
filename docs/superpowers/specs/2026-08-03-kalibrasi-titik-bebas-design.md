# Kalibrasi Geospasial: Mode Titik Bebas — Design Spec

Tanggal: 2026-08-03
Status: Disetujui

## Ringkasan

GUI kalibrasi geospasial saat ini memaksa 4 titik membentuk persegi panjang
(hanya input Lebar & Panjang). Homografi sebenarnya hanya butuh 4 pasang
correspondensi gambar ↔ dunia dengan bentuk bebas — asal tidak ada 3 titik
segaris. Fitur ini menambah **mode titik bebas**: 4 landmark sembarang (tiang,
pohon, marka jalan) yang koordinat dunianya diukur dari Google Earth, diisi
langsung sebagai **lat/lon** dan dikonversi otomatis ke meter lokal.

## Keputusan (hasil brainstorming)

| Aspek | Keputusan |
|-------|-----------|
| Mode | Dua mode: Persegi Panjang (lama) + Titik Bebas (baru), dipilih via combo |
| Input titik bebas | 4 pasang input Lat & Lon (tempel dari Google Earth) |
| Origin | Titik 1 = origin; `dx = (lon−lon₀)·111320·cos(lat₀)`, `dy = (lat−lat₀)·110540` |
| Validasi | 3 titik segaris (gambar maupun dunia) → degenerate, estimasi nonaktif; lat/lon di luar rentang ditolak |
| Homografi | Dihitung langsung dari 4 correspondensi (bentuk bebas) |
| PPM X/Y | Hasil homografi (bukan asumsi persegi) |
| Penyimpanan | JSON menyimpan `mode`, titik gambar, koordinat dunia; file lama tetap terbaca |

## Arsitektur

```
geospatial_calibration_gui.py
  ├─ CalibrationDashboard
  │   ├─ combo mode: "persegi" | "bebas"
  │   ├─ form persegi  : lebar (titik 1→2), panjang (titik 1→4)  [existing]
  │   ├─ form bebas    : 4 × (Lat, Lon) QLineEdit + QDoubleValidator
  │   ├─ _latlon_to_meters(lat, lon, lat0, lon0) → (dx, dy)
  │   ├─ _check_collinear(points) → bool
  │   ├─ _update_estimate (live, per mode)
  │   └─ calculate_homography (per mode)
  └─ BeVPreviewDialog  [existing, dipakai kedua mode]
```

## Logika mode titik bebas

1. Titik 1 = origin (`lat0, lon0`). Untuk titik 2..4:
   `dx = (lon − lon0) · 111320 · cos(radians(lat0))`,
   `dy = (lat − lat0) · 110540`.
2. World points: `(0,0)`, `(dx2,dy2)`, `(dx3,dy3)`, `(dx4,dy4)` — urutan sama
   dengan titik gambar (1..4 searah jarum jam disarankan, seperti mode persegi).
3. Homografi `cv2.findHomography(src=4 titik gambar, dst=4 titik dunia, method=0)`
   — 4 titik cukup, tidak butuh RANSAC; tapi jika degenerate (3 segaris),
   `findHomography` mengembalikan None → error inline, estimasi nonaktif.
4. Cek kolinearitas dulu secara eksplisit (determinan area segitiga ≈ 0) untuk
   pesan error yang jelas, sebelum memanggil homografi.

## Validasi

- |lat| ≤ 90, |lon| ≤ 180 → input ditolak (border merah + label error).
- Kolinear: untuk 3 titik, `|cross(b−a, c−a)| < 1e-6` → "Titik 2, 3, 4 segaris".
  Dicek pada titik gambar dan titik dunia; sumber error dicantumkan.
- Mode bebas: semua 8 input (4×2) wajib terisi sebelum homografi dihitung.

## Estimasi & preview

- PPM X = `1 / Δmeter_px_x`, PPM Y analog — dihitung dari homografi:
  jarak dunia antara titik 1→2 dibagi jarak gambar (di sekitar area tengah).
- Luas Area = luas segiempat dunia (m²) via shoelace.
- Preview BEV: `cv2.warpPerspective(img, H, ukuran dari PPM_SCALE)` — sama
  untuk kedua mode; `PPM_SCALE` tetap konstanta resolusi saja.

## Penyimpanan (geospatial_calibration.json)

```json
{
  "mode": "bebas",
  "points": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]],
  "world": {"lat0": ..., "lon0": ..., "points": [[lat1,lon1], ...]},
  "ppm_scale": 50
}
```

- Mode persegi menyimpan `"mode": "persegi"` + `width`/`length` (format lama
  tetap didukung saat load: tidak ada key `mode` → dianggap persegi).
- Reload: memuat kembali mode + titik + koordinat dunia ke form.

## Error handling

- `geospatial_calibration.json` rusak → fallback default (mode persegi).
- Homografi None / degenerate → preview BEV tidak ditampilkan, label error.

## Testing

- Fungsi konversi lat/lon → meter diuji terpisah (tanpa Qt): titik di
  sekitar (lat0,lon0) menghasilkan dx/dy yang benar (±0.1 m).
- Kolinearitas: kasus 3 titik segaris / tidak segaris.
- Degenerate homografi → `calculate_homography` mengembalikan None.
