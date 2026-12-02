# -*- coding: utf-8 -*-
# Tes fungsi murni geometry.py — tanpa Qt/cv2.
# Jalankan: python3 tests/test_geometry.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry import segment_intersect, crossing_event, point_segment_dist

passed = 0


def check(name, actual, expected):
    global passed
    ok = actual == expected
    passed += ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  (got {actual!r})")
    if not ok:
        print(f"       expected {expected!r}")


# ── segment_intersect ──
check("irisan tengah", segment_intersect((0, 5), (10, 5), (5, 0), (5, 10)), True)
check("irisan diagonal", segment_intersect((0, 0), (10, 10), (0, 10), (10, 0)), True)
check("tidak irisan", segment_intersect((0, 0), (1, 1), (5, 5), (6, 6)), False)
check("paralel", segment_intersect((0, 0), (10, 0), (0, 5), (10, 5)), False)
check("sentuh ujung", segment_intersect((0, 0), (5, 5), (5, 5), (10, 0)), True)
check("segaris tumpang", segment_intersect((0, 0), (10, 0), (5, 0), (15, 0)), True)
check("segaris tidak tumpang", segment_intersect((0, 0), (10, 0), (20, 0), (30, 0)), False)

# ── crossing_event (garis berarah p1→p2) ──
H = (0, 10), (100, 10)   # garis horizontal, panah ke kanan
check("H: lewat atas→bawah = masuk (dari kiri panah)", crossing_event((40, 5), (40, 15), *H), "masuk")
check("H: lewat bawah→atas = keluar", crossing_event((40, 15), (40, 5), *H), "keluar")
check("H: di luar span x tidak cross", crossing_event((200, 5), (200, 15), *H), None)
check("H: tidak menyeberang", crossing_event((40, 5), (60, 5), *H), None)

V = (50, 0), (50, 100)   # garis vertikal, panah ke bawah
check("V: layar-kiri→kanan = keluar (dari sisi kanan panah)", crossing_event((40, 50), (60, 50), *V), "keluar")
check("V: layar-kanan→kiri = masuk (dari sisi kiri panah)", crossing_event((60, 50), (40, 50), *V), "masuk")

D = (0, 0), (100, 100)   # diagonal, panah ke kanan-bawah
check("D: dari sisi kanan panah = keluar", crossing_event((20, 60), (60, 20), *D), "keluar")
check("D: dari sisi kiri panah = masuk", crossing_event((60, 20), (20, 60), *D), "masuk")

check("mulai tepat di garis (prev on line)", crossing_event((25, 25), (40, 40), *D), None)
check("garis degenerasi", crossing_event((10, 10), (20, 20), (5, 5), (5, 5)), None)
check("titik sama", crossing_event((10, 10), (10, 10), (0, 0), (100, 100)), None)

# ── point_segment_dist ──
check("jarak ke tengah garis", round(point_segment_dist((50, 20), (0, 10), (100, 10)), 2), 10.0)
check("jarak ke ujung", round(point_segment_dist((-5, 10), (0, 10), (100, 10)), 2), 5.0)
check("jarak titik segaris", point_segment_dist((50, 10), (0, 10), (100, 10)), 0.0)

print(f"\n{passed} passed")
sys.exit(0 if passed == 27 else 1)
