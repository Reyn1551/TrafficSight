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


def collinear(a, b, c, eps=1e-2):
    """True jika 3 titik praktis segaris: deviasi < eps × span.

    Cross dinormalisasi terhadap |ab|·|ac| sehingga threshold relatif
    terhadap skala koordinat (tahan noise pengukuran Google Earth).
    """
    (ax, ay), (bx, by), (cx, cy) = a, b, c
    cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    denom = math.hypot(bx - ax, by - ay) * math.hypot(cx - ax, cy - ay)
    if denom < 1e-12:
        return True
    return abs(cross) / denom < eps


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


def free_bev_display_matrix(world_points, ppm_scale):
    """Matriks skala+translasi 3x3 agar titik dunia (meter) masuk kanvas BEV [0..dst_w, 0..dst_h].

    Mode 'bebas' memetakan piksel CCTV langsung ke meter relatif titik 1 (bisa negatif).
    Untuk merender pratinjau warpPerspective yang benar, kalikan S @ M.
    Mengembalikan (S_matrix_3x3, dst_w, dst_h).
    """
    xs = [p[0] for p in world_points]
    ys = [p[1] for p in world_points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    dst_w = max(1, int(round((max_x - min_x) * ppm_scale)))
    dst_h = max(1, int(round((max_y - min_y) * ppm_scale)))

    # Orientasi gambar: Y ke bawah, sedangkan lat/Y dunia positif ke utara (atas).
    # Balik sumbu Y agar utara di atas pada pratinjau Bird's-Eye View.
    scale = float(ppm_scale)
    tx = -min_x * scale
    ty = max_y * scale
    S = [
        [scale, 0.0, tx],
        [0.0, -scale, ty],
        [0.0, 0.0, 1.0],
    ]
    return S, dst_w, dst_h
