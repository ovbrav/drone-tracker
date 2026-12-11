"""Turn raw tracks into what an operator cares about: speed, heading, zones and alerts.

Everything here is plain Python and numpy, with no model, so it is fast and fully unit-tested.

Conventions
- Image coordinates: x to the right, y down, in pixels.
- Heading is a compass bearing on screen: 0 = up, 90 = right, 180 = down, 270 = left.
- Speed is measured in pixels per second. A rough real-world speed in m/s is
  estimated from the drone's apparent size, assuming a typical small quadcopter is
  about `drone_span_m` wide (0.35 m, roughly a DJI Phantom). It is labelled "est."
  everywhere because it is only as good as that assumption.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

# ------------------------------------------------------------------ kinematics


def fit_velocity(ts: np.ndarray, xs: np.ndarray) -> float:
    """Least-squares slope of xs over ts (units per second). 0 if fewer than 2 points."""
    if len(ts) < 2 or np.ptp(ts) == 0:
        return 0.0
    t = ts - ts.mean()
    return float((t * (xs - xs.mean())).sum() / (t * t).sum())


def heading_deg(vx: float, vy: float) -> float:
    """Compass bearing of an on-screen velocity (0 = up, clockwise)."""
    return (math.degrees(math.atan2(vx, -vy)) + 360.0) % 360.0


def compass_label(deg: float) -> str:
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((deg + 22.5) % 360) // 45)]


@dataclass
class TrackState:
    track_id: int
    first_t: float
    history: deque = field(default_factory=lambda: deque(maxlen=600))  # (t, cx, cy, w, h, conf)
    last_t: float = 0.0
    hits: int = 0
    zones_inside: set = field(default_factory=set)
    zone_change_t: dict = field(default_factory=dict)  # zone -> when the inside/outside state first differed
    zone_enter_t: dict = field(default_factory=dict)
    loiter_alerted: set = field(default_factory=set)
    confirmed: bool = False
    approaching_alerted: bool = False
    # filled in by `update_kinematics`
    vx: float = 0.0
    vy: float = 0.0
    speed_px: float = 0.0
    heading: float = 0.0
    speed_ms: float | None = None
    hovering: bool = False
    growth: float = 0.0  # relative change in apparent size per second (+ = getting closer)

    @property
    def cx(self) -> float:
        return self.history[-1][1]

    @property
    def cy(self) -> float:
        return self.history[-1][2]

    @property
    def box(self) -> tuple[float, float, float, float]:
        _, cx, cy, w, h, _ = self.history[-1]
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    @property
    def conf(self) -> float:
        return self.history[-1][5]

    @property
    def age(self) -> float:
        return self.last_t - self.first_t

    def trail(self, now: float, seconds: float) -> list[tuple[float, float, float]]:
        """(t, cx, cy) points from the last `seconds`."""
        return [(t, x, y) for t, x, y, *_ in self.history if now - t <= seconds]


HOVER_PX_S = 0.15  # below this many box-widths per second a drone counts as hovering


def update_kinematics(s: TrackState, window_s: float = 0.6, growth_window_s: float = 1.5,
                      drone_span_m: float = 0.35) -> None:
    pts = [p for p in s.history if s.last_t - p[0] <= window_s]
    if len(pts) < 3:
        return
    a = np.asarray(pts, dtype=np.float64)
    ts, cx, cy, w = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    s.vx, s.vy = fit_velocity(ts, cx), fit_velocity(ts, cy)
    s.speed_px = math.hypot(s.vx, s.vy)
    width = float(np.median(w))
    s.hovering = width > 0 and s.speed_px < HOVER_PX_S * width
    if not s.hovering:
        s.heading = heading_deg(s.vx, s.vy)  # keep the last heading while hovering
    s.speed_ms = s.speed_px * drone_span_m / width if width > 0 else None
    # apparent size trend over a longer window: box sizes are noisy frame to frame
    g = np.asarray([p for p in s.history if s.last_t - p[0] <= growth_window_s], dtype=np.float64)
    if len(g) >= 10 and g[-1, 0] - g[0, 0] >= 0.8 * growth_window_s:
        size = np.sqrt(g[:, 3] * g[:, 4])
        s.growth = fit_velocity(g[:, 0], size) / float(np.median(size))
    else:
        s.growth = 0.0


# ----------------------------------------------------------------------- zones


def point_in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    """Ray casting. `poly` is a list of (x, y) vertices."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xin:
                inside = not inside
    return inside


@dataclass
class Zone:
    """A named area of the frame. `polygon` is in normalized (0-1) image coordinates
    so the same zone file works at any resolution. `level` is "restricted" (alarm)
    or "warning" (caution)."""

    name: str
    polygon: list[tuple[float, float]]
    level: str = "restricted"

    def contains(self, x: float, y: float, w: int, h: int) -> bool:
        return point_in_polygon(x / w, y / h, self.polygon)

    def pixels(self, w: int, h: int) -> np.ndarray:
        return np.array([(px * w, py * h) for px, py in self.polygon], dtype=np.int32)

    @classmethod
    def from_dict(cls, d: dict) -> Zone:
        return cls(d["name"], [tuple(p) for p in d["polygon"]], d.get("level", "restricted"))


# ---------------------------------------------------------------------- events


@dataclass
class Event:
    t: float
    kind: str  # NEW, LOST, ENTER, EXIT, LOITER, APPROACH
    track_id: int
    severity: str  # info, warning, alert
    message: str
    zone: str | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class AnalyticsConfig:
    confirm_frames: int = 5  # a track must be seen this many times before it is announced
    zone_debounce_s: float = 0.4  # must stay inside/outside this long before ENTER/EXIT fires
    lost_after_s: float = 1.0  # announce LOST after this long unseen
    loiter_s: float = 5.0  # inside a zone this long -> LOITER alert
    approach_growth: float = 0.3  # apparent size growing >30%/s (over 1.5 s) -> APPROACH warning
    drone_span_m: float = 0.35
    track_label: str = "D"


class Analytics:
    """Feeds on tracker output frame by frame and keeps per-track state and an event log."""

    def __init__(self, zones: list[Zone] | None = None, config: AnalyticsConfig | None = None):
        self.zones = zones or []
        self.cfg = config or AnalyticsConfig()
        self.tracks: dict[int, TrackState] = {}
        self.events: list[Event] = []
        self.announced_ids: list[int] = []  # display numbering: D-01, D-02, ... in order of confirmation
        self.now = 0.0

    def label(self, track_id: int) -> str:
        n = self.announced_ids.index(track_id) + 1 if track_id in self.announced_ids else 0
        return f"{self.cfg.track_label}-{n:02d}" if n else f"{self.cfg.track_label}-??"

    def _emit(self, *args, **kw) -> Event:
        e = Event(*args, **kw)
        self.events.append(e)
        return e

    def update(self, t: float, tracks: np.ndarray, frame_w: int, frame_h: int) -> list[Event]:
        """`tracks` is (M, 6) [x1, y1, x2, y2, id, conf]. Returns the events raised this frame."""
        self.now = t
        start = len(self.events)
        cfg = self.cfg
        for x1, y1, x2, y2, tid, conf in tracks:
            tid = int(tid)
            s = self.tracks.get(tid)
            if s is None:
                s = self.tracks[tid] = TrackState(tid, t)
            s.history.append((t, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, float(conf)))
            s.last_t = t
            s.hits += 1
            update_kinematics(s, drone_span_m=cfg.drone_span_m)
            if not s.confirmed and s.hits >= cfg.confirm_frames:
                s.confirmed = True
                self.announced_ids.append(tid)
                self._emit(t, "NEW", tid, "info", f"{self.label(tid)} acquired")
            if not s.confirmed:
                continue
            for z in self.zones:
                inside = z.contains(s.cx, s.cy, frame_w, frame_h)
                was = z.name in s.zones_inside
                if inside == was:
                    s.zone_change_t.pop(z.name, None)
                elif t - s.zone_change_t.setdefault(z.name, t) >= cfg.zone_debounce_s:
                    s.zone_change_t.pop(z.name, None)
                    sev = "alert" if z.level == "restricted" else "warning"
                    if inside:
                        s.zones_inside.add(z.name)
                        s.zone_enter_t[z.name] = t
                        self._emit(t, "ENTER", tid, sev, f"{self.label(tid)} entered {z.name}", z.name)
                    else:
                        s.zones_inside.discard(z.name)
                        s.loiter_alerted.discard(z.name)
                        self._emit(t, "EXIT", tid, "info", f"{self.label(tid)} left {z.name}", z.name)
                if z.name in s.zones_inside and z.name not in s.loiter_alerted:
                    if t - s.zone_enter_t[z.name] >= cfg.loiter_s:
                        s.loiter_alerted.add(z.name)
                        self._emit(t, "LOITER", tid, "alert",
                                   f"{self.label(tid)} loitering in {z.name} ({cfg.loiter_s:.0f}s+)", z.name)
            if s.growth > cfg.approach_growth and not s.approaching_alerted and s.age > 2.0:
                s.approaching_alerted = True
                self._emit(t, "APPROACH", tid, "warning", f"{self.label(tid)} closing on camera")
            elif s.growth < 0:
                s.approaching_alerted = False
        for tid, s in list(self.tracks.items()):
            if t - s.last_t > cfg.lost_after_s:
                if s.confirmed:
                    self._emit(t, "LOST", tid, "info", f"{self.label(tid)} lost after {s.age:.1f}s")
                del self.tracks[tid]
        return self.events[start:]

    def active(self, max_gap_s: float = 0.25) -> list[TrackState]:
        """Confirmed tracks seen recently, in display order."""
        live = [s for s in self.tracks.values() if s.confirmed and self.now - s.last_t <= max_gap_s]
        return sorted(live, key=lambda s: self.announced_ids.index(s.track_id))

    def threat_level(self) -> str:
        """CLEAR, TRACKING, WARNING or ALERT for the status light."""
        act = self.active()
        if not act:
            return "CLEAR"
        levels = {z.name: z.level for z in self.zones}
        if any(levels.get(n) == "restricted" for s in act for n in s.zones_inside):
            return "ALERT"
        if any(s.zones_inside for s in act) or any(s.approaching_alerted for s in act):
            return "WARNING"
        return "TRACKING"

    def track_level(self, s: TrackState) -> str:
        levels = [z.level for z in self.zones if z.name in s.zones_inside]
        if "restricted" in levels:
            return "alert"
        if levels or s.approaching_alerted:
            return "warning"
        return "normal"
