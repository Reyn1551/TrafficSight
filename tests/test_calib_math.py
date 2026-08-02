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

def test_collinear_near_world():
    # Landmark nyaris segaris (noise Google Earth ~0.1 m pada span 10 m)
    assert calib_math.collinear((0.0, 0.0), (10.0, 0.1), (20.0, 0.25))

def test_collinear_not_near_world():
    # Deviasi nyata 1 m pada span 20 m → bukan segaris
    assert not calib_math.collinear((0.0, 0.0), (20.0, 0.0), (40.0, 1.0))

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
