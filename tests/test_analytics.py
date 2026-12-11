import math

import numpy as np
import pytest

from dronetrack.analytics import Analytics, AnalyticsConfig, Zone, compass_label, fit_velocity, heading_deg, point_in_polygon


def test_fit_velocity_recovers_slope():
    t = np.linspace(0, 1, 11)
    assert fit_velocity(t, 5 + 30 * t) == pytest.approx(30)
    assert fit_velocity(np.array([1.0]), np.array([2.0])) == 0.0


@pytest.mark.parametrize("vx,vy,deg,label", [(0, -1, 0, "N"), (1, 0, 90, "E"), (0, 1, 180, "S"), (-1, 0, 270, "W"), (1, -1, 45, "NE")])
def test_heading_is_compass_bearing_on_screen(vx, vy, deg, label):
    assert heading_deg(vx, vy) == pytest.approx(deg)
    assert compass_label(deg) == label


def test_point_in_polygon():
    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert point_in_polygon(0.5, 0.5, sq)
    assert not point_in_polygon(1.5, 0.5, sq)
    tri = [(0, 0), (1, 0), (0, 1)]
    assert point_in_polygon(0.2, 0.2, tri) and not point_in_polygon(0.8, 0.8, tri)


def fly(an, path, fps=30.0, w=640, h=480, size=20.0, tid=1):
    """Feed one drone along `path` [(x, y), ...]; returns all events."""
    events = []
    for i, (x, y) in enumerate(path):
        tr = np.array([[x - size / 2, y - size / 2, x + size / 2, y + size / 2, tid, 0.9]])
        events += an.update(i / fps, tr, w, h)
    return events


def test_speed_and_heading_for_steady_flight():
    an = Analytics(config=AnalyticsConfig(drone_span_m=0.35))
    path = [(100 + 60 * i / 30, 200) for i in range(60)]  # 60 px/s to the right
    fly(an, path, size=35)
    s = an.tracks[1]
    assert s.speed_px == pytest.approx(60, rel=1e-3)
    assert s.heading == pytest.approx(90)
    assert s.speed_ms == pytest.approx(60 * 0.35 / 35, rel=1e-3)  # box is 35 px = 0.35 m
    assert not s.hovering


def test_hovering_drone_keeps_last_heading():
    an = Analytics()
    fly(an, [(100, 200 - 3 * i) for i in range(30)] + [(100, 110)] * 30)
    assert an.tracks[1].hovering
    assert an.tracks[1].heading == pytest.approx(0)


def test_track_must_be_confirmed_before_announced():
    an = Analytics(config=AnalyticsConfig(confirm_frames=5))
    ev = fly(an, [(100, 100)] * 4)
    assert ev == [] and an.active() == []
    ev = fly(an, [(100, 100)] * 2)
    assert [e.kind for e in ev] == ["NEW"]
    assert an.label(1) == "D-01"


def test_zone_enter_exit_loiter_with_debounce():
    zone = Zone("A", [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)])
    an = Analytics([zone], AnalyticsConfig(loiter_s=2.0, zone_debounce_s=0.2))
    path = [(100 + 10 * i, 240) for i in range(40)] + [(500, 240)] * 90 + [(100, 240)] * 30
    kinds = [e.kind for e in fly(an, path)]
    assert kinds.count("ENTER") == 1 and kinds.count("LOITER") == 1 and kinds.count("EXIT") == 1
    assert kinds.index("ENTER") < kinds.index("LOITER") < kinds.index("EXIT")


def test_zone_flicker_at_the_edge_does_not_spam_alerts():
    zone = Zone("A", [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)])
    an = Analytics([zone], AnalyticsConfig(zone_debounce_s=0.4))
    path = [(318 if i % 2 else 322, 240) for i in range(120)]  # jitters across x=320
    assert not [e for e in fly(an, path) if e.kind in ("ENTER", "EXIT")]


def test_threat_levels():
    zone = Zone("A", [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)])
    an = Analytics([zone])
    assert an.threat_level() == "CLEAR"
    fly(an, [(100, 100)] * 10)
    assert an.threat_level() == "TRACKING"
    fly(an, [(500, 100)] * 30)
    assert an.threat_level() == "ALERT"


def test_lost_track_is_announced_and_removed():
    an = Analytics(config=AnalyticsConfig(lost_after_s=0.5))
    fly(an, [(100, 100)] * 10)
    ev = an.update(2.0, np.zeros((0, 6)), 640, 480)
    assert [e.kind for e in ev] == ["LOST"] and 1 not in an.tracks


def test_approach_warning_when_drone_grows():
    an = Analytics(config=AnalyticsConfig(approach_growth=0.3))
    events = []
    for i in range(120):  # apparent size grows ~45% per second (drone flying at the camera)
        size = 20 * math.exp(0.45 * i / 30)
        events += an.update(i / 30, np.array([[300 - size / 2, 200 - size / 2, 300 + size / 2, 200 + size / 2, 1, 0.9]]), 640, 480)
    assert "APPROACH" in [e.kind for e in events]
