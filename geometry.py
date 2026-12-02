# -*- coding: utf-8 -*-
# TrafficSight — geometri garis hitung (fungsi murni, tanpa Qt/cv2).
EPS = 1e-9


def _orient(a, b, c):
    """Orientasi titik c terhadap garis a→b. >0 kiri, <0 kanan, ~0 segaris."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, p):
    """True jika p berada pada segmen a→b (inklusi ujung)."""
    return (min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS and
            min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS)


def segment_intersect(p, q, a, b):
    """True jika segmen pq memotong segmen ab (termasuk sentuhan ujung)."""
    o1 = _orient(a, b, p)
    o2 = _orient(a, b, q)
    o3 = _orient(p, q, a)
    o4 = _orient(p, q, b)

    if o1 == 0 and _on_segment(a, b, p):
        return True
    if o2 == 0 and _on_segment(a, b, q):
        return True
    if o3 == 0 and _on_segment(p, q, a):
        return True
    if o4 == 0 and _on_segment(p, q, b):
        return True

    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def crossing_event(prev, cur, p1, p2):
    """Event kendaraan menyeberang garis berarah p1→p2.

    Catatan koordinat gambar (y ke bawah): cross(d, P-p1) > 0 berarti P berada
    di sisi KANAN panah. Maka:
    "masuk"  = kendaraan datang dari sisi kiri panah → berakhir di kanan
    "keluar" = kendaraan datang dari sisi kanan panah → berakhir di kiri
    None     = tidak menyeberang, bergerak di atas garis, atau garis degenerasi.
    """
    if prev == cur or p1 == p2:
        return None
    if not segment_intersect(prev, cur, p1, p2):
        return None

    d = (p2[0] - p1[0], p2[1] - p1[1])
    s_prev = d[0] * (prev[1] - p1[1]) - d[1] * (prev[0] - p1[0])
    s_cur  = d[0] * (cur[1] - p1[1]) - d[1] * (cur[0] - p1[0])

    if abs(s_prev) <= EPS and abs(s_cur) <= EPS:
        return None
    if abs(s_prev) <= EPS:
        return "masuk" if s_cur < 0 else "keluar"
    if abs(s_cur) <= EPS:
        return "masuk" if s_prev < 0 else "keluar"
    if s_prev < 0 and s_cur > 0:
        return "masuk"
    if s_prev > 0 and s_cur < 0:
        return "keluar"
    return None


def point_segment_dist(p, a, b):
    """Jarak titik p ke segmen ab."""
    if a == b:
        return ((p[0] - a[0]) ** 2 + (p[1] - a[1]) ** 2) ** 0.5
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    qx, qy = a[0] + t * dx, a[1] + t * dy
    return ((p[0] - qx) ** 2 + (p[1] - qy) ** 2) ** 0.5
