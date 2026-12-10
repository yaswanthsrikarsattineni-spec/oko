from wardrl.geometry import segment_hits_aabb, panel_corners, front_side
from wardrl import topology

AP2 = (10.0, 5.0, 3.3)
P8 = (10.0, 2.3, 1.0)
RIS1 = (6.4, 0.0, 2.5)
LO = (9.8, 3.5, 0.0)
HI = (10.2, 3.8, 2.5)


def test_direct_ap2_to_p8_blocked():
    assert segment_hits_aabb(AP2, P8, LO, HI) is True


def test_ap2_to_ris1_clear():
    assert segment_hits_aabb(AP2, RIS1, LO, HI) is False


def test_ris1_to_p8_clear():
    assert segment_hits_aabb(RIS1, P8, LO, HI) is False


def test_clean_link_far_away():
    assert segment_hits_aabb((1.0, 1.0, 1.0), (2.0, 1.0, 1.0),
                             (5.0, 5.0, 5.0), (6.0, 6.0, 6.0)) is False


def test_reflected_leg_obstructed_but_direct_into_ris_clear():
    lo = (8.0, 1.0, 1.0)
    hi = (8.5, 1.5, 2.0)
    assert segment_hits_aabb(RIS1, P8, lo, hi) is True
    assert segment_hits_aabb(AP2, RIS1, lo, hi) is False


def test_panel_normals_point_inward(cfg):
    t = topology.build(cfg)
    r1 = next(r for r in t["ris"] if r.id == 1)
    r2 = next(r for r in t["ris"] if r.id == 2)
    interior = (10.0, 5.0, 2.5)
    assert front_side(interior, r1.centre, r1.normal)
    assert front_side(interior, r2.centre, r2.normal)


def test_panel_corners_within_wall(cfg):
    t = topology.build(cfg)
    for r in t["ris"]:
        for (x, y, z) in panel_corners(r.centre, r.normal, r.width, r.height):
            assert 0.0 <= x <= 20.0
            assert 0.0 <= z <= 3.5
            expected_y = 0.0 if r.id == 1 else 10.0
            assert abs(y - expected_y) < 1e-9