# Counting Line Fleksibel (Sudut Bebas) — Design Spec

Tanggal: 2026-08-03
Status: Disetujui (revisi: dedup 1 kendaraan = 1 hitungan)

## Ringkasan

Garis hitung (counting line) hanya bisa horizontal (H) atau vertikal (V) —
terkunci pada sumbu dan di-drag kaku. Fitur ini membuat garis bebas 2 titik
ujung: sudut berapa pun, kedua ujung dapat ditarik bebas di sumbu x dan y.

**Semantik hitung (revisi):** setiap kendaraan yang menyilang garis mana pun
dihitung, tetapi SATU kendaraan hanya dihitung SATU KALI. Kendaraan yang
melewati 2 garis (mis. belok Timur → Selatan) hanya dihitung pada garis
pertama yang disilangnya. Tidak ada konsep arah/masuk-keluar.

## Keputusan (hasil brainstorming)

| Aspek | Keputusan |
|-------|-----------|
| Skope | Sudut bebas, tetap 4 lengan |
| Semantik hitung | Silang garis mana pun → dihitung; dedup global per kendaraan |
| Arah garis | Tidak bermakna — tanpa panah, tanpa masuk/keluar |
| Snap | Tidak ada — ujung mengikuti mouse persis |
| Kompatibilitas | Format JSON lama (type H/V) dimigrasi otomatis saat load |

## Arsitektur

```
geometry.py (fungsi murni, tanpa Qt/cv2)
  ├─ segment_intersect(p, q, a, b) → bool
  └─ crossing_event(prev, cur, p1, p2) → "masuk" | "keluar" | None  (utilitas cadangan)

trafficSight.py
  ├─ COUNTING_LINES[arm] = {x1, y1, x2, y2}
  ├─ load_lines_config / save_lines_config (migrasi H/V lama)
  ├─ VirtualLineCounter.update → geometry.segment_intersect + dedup global
  ├─ VideoThread.run (drawing garis + handle saat edit)
  └─ VideoLabel (drag bebas kedua ujung)
```

## Model data

```json
{
  "Utara":  {"x1": 350, "y1": 310, "x2": 700, "y2": 310},
  "Selatan":{"x1": 350, "y1": 580, "x2": 750, "y2": 580},
  "Barat":  {"x1": 150, "y1": 310, "x2": 150, "y2": 580},
  "Timur":  {"x1": 970, "y1": 260, "x2": 970, "y2": 520}
}
```

Migrasi saat load: `type:"H"` → `y1=y2=y`; `type:"V"` → `x1=x2=x`.
Penyimpanan selalu format endpoint (tanpa key `type`).

## Logika deteksi crossing

- `segment_intersect(prev, cur, p1, p2)`: segmen pergerakan centroid antar frame
  benar-benar beririsan dengan segmen garis hitung → dianggap melintas.
- Dedup: `VirtualLineCounter.counted` (satu set global). Begitu track_id masuk
  set, crossing berikutnya (garis kedua, dst.) diabaikan.
- `VirtualLineCounter.remove(track_id)` dipanggil saat tracker mati — membersihkan
  riwayat agar ID track yang dipakai ulang tetap terhitung benar.
- Garis dengan dua titik identik (panjang 0) tidak bisa diiriskan segmen lain.

## Drawing

- Garis `(x1,y1) → (x2,y2)` warna amber (palet overlay), label lengan di dekat
  titik 1.
- Mode edit: handle slate di kedua ujung; handle yang sedang ditarik amber (via
  variabel global `DRAGGING` yang diset VideoLabel).

## Editing (VideoLabel)

- Mode edit: klik kiri di dekat salah satu ujung (jarak < 60px) → drag bebas
  x & y, clamp dalam frame; lepas → simpan ke JSON.
- Hover di atas handle saat edit → kursor pointing hand.

## Error handling

- `counting_lines.json` rusak → fallback ke default 4 garis.

## Testing

`tests/test_geometry.py` — skrip tanpa dependensi Qt/cv2, kasus:
- H, V, diagonal: crossing terdeteksi
- Tidak crossing jika hanya menyentuh ujung
- Garis panjang 0 diabaikan
- (semantik masuk/keluar lama tetap diuji sebagai utilitas cadangan)
