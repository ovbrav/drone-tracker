import numpy as np

from dronetrack.analytics import Analytics, Zone
from dronetrack.hud import Console


def test_console_renders_alert_frame():
    zone = Zone("ZONE A", [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)])
    an = Analytics([zone])
    for i in range(40):
        an.update(i / 30, np.array([[400 + i, 100, 420 + i, 115, 1, 0.8]]), 640, 480)
    frame = np.full((480, 640, 3), 180, np.uint8)
    con = Console(640, 480)
    img = con.render(frame, an, fps=30.0, det_ms=20.0)
    assert img.shape == (720, con.vw + 400, 3)
    assert an.threat_level() == "ALERT"
    # the alert banner at the bottom of the video area is red-tinted
    b, g, r = img[710, 20]
    assert r > g + 40
