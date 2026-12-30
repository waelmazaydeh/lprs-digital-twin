import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lprs_twin.geometry import Road, auto_frame, min_readable_distance
from lprs_twin.traffic import _pack
from lprs_twin.readability import Criteria, evaluate_track, segments_hit_boxes

PLATE = {"width": 0.52, "height": 0.11, "char_height": 0.077}


def test_min_distance_is_the_incidence_boundary():
    d = min_readable_distance(9.75, 5.5, 35.0)
    los = np.array([9.75, 5.5, d])
    assert np.isclose(np.degrees(np.arccos(d / np.linalg.norm(los))), 35.0)


def test_slab():
    o = np.array([0.0, 6.0, 0.0])
    t = np.array([[[0.0, 0.5, 10.0]]])
    hit = lambda rear: segments_hit_boxes(o, t, np.array([[[-1, 0, rear - 4.5]]]), np.array([[[1, 1.5, rear]]]))[0, 0]
    assert hit(9.0) and not hit(7.0)


def test_following_vehicle_gap_formula():
    """A leader of height 1.5 m hides a follower's plate at distance d iff gap < d*(1.0/5.5)."""
    road, d = Road(), 10.0
    cam = auto_frame((0.0, 6.0, 0.0), [1], (8, 12), road)
    for gap, expected in ((d / 5.5 - 0.15, False), (d / 5.5 + 0.15, True)):
        veh = _pack([(1, 0.0, d, 1.0, "car"), (1, 0.0, d - gap - 4.5, 1.0, "car")], road)
        res = evaluate_track(cam, 0, veh, np.array([0.0]), PLATE, Criteria(visible_min=0.5))
        assert bool(res["ok"][0]) is expected


def test_visibility_is_reported_for_marginal_frames():
    """A frame outside the angle limit is not readable, but its visible fraction must still be known."""
    road = Road()
    cam = auto_frame((6.25, 6.0, 0.0), [0, 1, 2], (8, 12), road)
    veh = _pack([(0, 0.0, 10.0, 1.0, "car")], road)
    res = evaluate_track(cam, 0, veh, np.array([0.0]), PLATE, Criteria())
    assert not res["ok"][0] and res["theta"][0] > 35 and res["visible"][0] == 1.0


def test_or_is_upper_bound_for_binary_rules():
    for l in (0, 1):
        for r in (0, 1):
            assert (l and r) <= (l or r)


def test_cef_score_keeps_order_where_the_product_rounds_to_one():
    from lprs_twin.fusion import cef
    frames = lambda n, c: [[(np.zeros(7, int), np.full(7, c), 1.0)] * n]
    a, b = cef(frames(20, .97))[1], cef(frames(20, .99))[1]
    assert 1 - np.exp(-a) > 1 - 1e-11 and b > a
    p = 1 - np.exp(-cef(frames(1, .6))[1])            # one frame: product of seven posteriors
    assert np.isclose(p, .6 ** 7)


def test_refined_range_bound_is_close_to_the_simulated_one():
    from lprs_twin.geometry import max_readable_distance
    from lprs_twin.layouts import matched_layouts
    road = Road()
    for theta in (30.0, 35.0):
        cam = matched_layouts(road, theta_max=theta)["Right-side"][0]
        z = np.arange(10, 40, .01)
        veh = _pack([(0, 0.0, 45.0, 1.0, "car")], road)
        r = evaluate_track(cam, 0, veh, 45.0 - z, PLATE, Criteria(theta_max_deg=theta, blur_max_ratio=9))
        end = z[r["h_px"] >= 15].max()
        bound = max_readable_distance(cam.f_px, .077, 15, 9.75, 5.5)
        assert bound <= end < bound * 1.04
