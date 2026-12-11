"""Draw the operator console: the video with track overlays, plus a side panel.

Shapes are drawn with OpenCV (fast, anti-aliased) and text with Pillow (real fonts).
Colors are RGB tuples; frames are converted at the edges.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analytics import Analytics, compass_label

# palette (RGB)
BG = (9, 13, 19)
PANEL = (17, 24, 33)
PANEL_2 = (23, 32, 43)
LINE = (38, 50, 64)
TEXT = (230, 237, 243)
MUTED = (125, 139, 153)
CYAN = (61, 214, 245)
GREEN = (61, 220, 151)
AMBER = (255, 176, 32)
RED = (255, 77, 79)
LEVEL_COLOR = {"normal": CYAN, "warning": AMBER, "alert": RED}
STATUS_COLOR = {"CLEAR": GREEN, "TRACKING": CYAN, "WARNING": AMBER, "ALERT": RED}
SEVERITY_COLOR = {"info": MUTED, "warning": AMBER, "alert": RED}

FONT_DIRS = [Path("/usr/share/fonts"), Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path.home() / "Library/Fonts"]
FONT_CANDIDATES = {
    "sans": ["Inter-Regular.otf", "Inter-Regular.ttf", "DejaVuSans.ttf", "Helvetica.ttc", "Arial.ttf"],
    "bold": ["Inter-Bold.otf", "Inter-Bold.ttf", "DejaVuSans-Bold.ttf", "Helvetica.ttc", "Arial Bold.ttf"],
    "mono": ["DejaVuSansMono.ttf", "JetBrainsMono-Regular.ttf", "Menlo.ttc", "Courier New.ttf"],
    "mono_bold": ["DejaVuSansMono-Bold.ttf", "JetBrainsMono-Bold.ttf", "Menlo.ttc", "Courier New Bold.ttf"],
}


@cache
def _font_path(kind: str) -> str | None:
    for name in FONT_CANDIDATES[kind]:
        for d in FONT_DIRS:
            if d.exists():
                hits = list(d.rglob(name))
                if hits:
                    return str(hits[0])
    return None


@cache
def font(kind: str, size: int) -> ImageFont.ImageFont:
    p = _font_path(kind)
    return ImageFont.truetype(p, size) if p else ImageFont.load_default(size)


def fmt_clock(t: float) -> str:
    m, s = divmod(max(t, 0.0), 60)
    return f"{int(m):02d}:{s:04.1f}"


def _bgr(c):
    return (c[2], c[1], c[0])


class Console:
    """Renders one output frame per call to `render`."""

    def __init__(self, frame_w: int, frame_h: int, out_h: int = 720, panel_w: int = 400,
                 title: str = "DRONE TRACKER", camera: str = "CAM-01", footer: str = ""):
        self.fw, self.fh = frame_w, frame_h
        self.out_h = out_h
        self.scale = out_h / frame_h
        self.vw = int(round(frame_w * self.scale)) // 2 * 2
        self.panel_w = panel_w
        self.W, self.H = self.vw + panel_w, out_h
        self.title, self.camera, self.footer = title, camera, footer

    # --------------------------------------------------------------- helpers
    def _p(self, x: float, y: float) -> tuple[int, int]:
        return int(round(x * self.scale)), int(round(y * self.scale))

    @staticmethod
    def _blend(img: np.ndarray, overlay: np.ndarray, alpha: float) -> None:
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)

    # ---------------------------------------------------------- video layer
    def _draw_video(self, canvas: np.ndarray, frame_bgr: np.ndarray, an: Analytics) -> None:
        v = canvas[:, : self.vw]
        v[:] = cv2.resize(frame_bgr, (self.vw, self.H), interpolation=cv2.INTER_LINEAR)
        W, H = self.fw, self.fh

        # zones: translucent fill + outline
        if an.zones:
            ov = v.copy()
            for z in an.zones:
                pts = (z.pixels(W, H) * self.scale).astype(np.int32)
                c = RED if z.level == "restricted" else AMBER
                cv2.fillPoly(ov, [pts], _bgr(c))
            self._blend(v, ov, 0.13)
            for z in an.zones:
                pts = (z.pixels(W, H) * self.scale).astype(np.int32)
                c = RED if z.level == "restricted" else AMBER
                cv2.polylines(v, [pts], True, _bgr(c), 2, cv2.LINE_AA)

        # trails: older half faded, recent half solid
        tracks = an.active()
        ov = v.copy()
        for s in tracks:
            c = _bgr(LEVEL_COLOR[an.track_level(s)])
            pts = [self._p(x, y) for _, x, y in s.trail(an.now, 4.0)]
            if len(pts) > 1:
                cv2.polylines(ov, [np.array(pts, np.int32)], False, c, 2, cv2.LINE_AA)
        self._blend(v, ov, 0.45)
        for s in tracks:
            c = _bgr(LEVEL_COLOR[an.track_level(s)])
            pts = [self._p(x, y) for _, x, y in s.trail(an.now, 1.0)]
            if len(pts) > 1:
                cv2.polylines(v, [np.array(pts, np.int32)], False, c, 2, cv2.LINE_AA)

        # reticles + velocity vectors
        for s in tracks:
            c = _bgr(LEVEL_COLOR[an.track_level(s)])
            x1, y1, x2, y2 = s.box
            (x1, y1), (x2, y2) = self._p(x1, y1), self._p(x2, y2)
            pad = max(6, int(0.15 * max(x2 - x1, y2 - y1)))
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            half = max(18, (max(x2 - x1, y2 - y1) // 2) + pad)
            x1, y1, x2, y2 = cx - half, cy - half, cx + half, cy + half
            L = max(7, half // 2)
            for (ax, ay), (dx, dy) in (((x1, y1), (1, 1)), ((x2, y1), (-1, 1)), ((x1, y2), (1, -1)), ((x2, y2), (-1, -1))):
                cv2.line(v, (ax, ay), (ax + dx * L, ay), c, 2, cv2.LINE_AA)
                cv2.line(v, (ax, ay), (ax, ay + dy * L), c, 2, cv2.LINE_AA)
            cv2.circle(v, (cx, cy), 2, c, -1, cv2.LINE_AA)
            if not s.hovering:
                ex, ey = self._p(s.cx + s.vx * 0.5, s.cy + s.vy * 0.5)
                cv2.arrowedLine(v, (cx, cy), (ex, ey), c, 2, cv2.LINE_AA, tipLength=0.25)
            s._reticle = (x1, y1, x2, y2)  # remembered for text placement

        # dark strips behind the top HUD text and the alert banner
        ov = v.copy()
        cv2.rectangle(ov, (0, 0), (self.vw, 40), (0, 0, 0), -1)
        level = an.threat_level()
        if level == "ALERT":
            cv2.rectangle(ov, (0, self.H - 52), (self.vw, self.H), _bgr(RED), -1)
        self._blend(v, ov, 0.55)

    def _video_text(self, d: ImageDraw.ImageDraw, an: Analytics, fps: float | None, frame_idx: int) -> None:
        f_mono = font("mono_bold", 15)
        rec_on = (frame_idx // 15) % 2 == 0
        d.ellipse((14, 14, 26, 26), fill=RED if rec_on else (90, 30, 30))
        d.text((34, 11), f"LIVE  {self.camera}  T+{fmt_clock(an.now)}", font=f_mono, fill=TEXT)
        right = f"TRACKS {len(an.active())}" + (f"   {fps:4.1f} FPS" if fps else "")
        tw = d.textlength(right, font=f_mono)
        d.text((self.vw - tw - 14, 11), right, font=f_mono, fill=TEXT)

        f_lab = font("mono_bold", 13)
        for z in an.zones:
            px, py = z.polygon[0]
            x, y = int(px * self.vw) + 8, int(py * self.H) + 6
            c = RED if z.level == "restricted" else AMBER
            d.text((x, y), f"{z.level.upper()} · {z.name}", font=f_lab, fill=c)

        for s in an.active():
            c = LEVEL_COLOR[an.track_level(s)]
            x1, y1, x2, y2 = s._reticle
            spd = f"{s.speed_ms:.1f} m/s" if s.speed_ms is not None else "-- m/s"
            hdg = "HOVER" if s.hovering else f"{s.heading:03.0f}°"
            lab = f"{an.label(s.track_id)}  {spd}  {hdg}"
            tw = d.textlength(lab, font=f_lab)
            tx = min(max(4, x1), self.vw - tw - 10)
            ty = y1 - 22 if y1 - 22 > 44 else y2 + 6
            d.rounded_rectangle((tx - 5, ty - 2, tx + tw + 5, ty + 17), radius=4, fill=(0, 0, 0))
            d.text((tx, ty), lab, font=f_lab, fill=c)

        if an.threat_level() == "ALERT":
            bad = [s for s in an.active() if an.track_level(s) == "alert"]
            zones = sorted({n for s in bad for n in s.zones_inside})
            msg = f"⚠  RESTRICTED AIRSPACE BREACH  ·  {', '.join(an.label(s.track_id) for s in bad)}  ·  {', '.join(zones)}"
            fb = font("bold", 19)
            tw = d.textlength(msg, font=fb)
            d.text(((self.vw - tw) / 2, self.H - 38), msg, font=fb, fill=(255, 255, 255))

    # ----------------------------------------------------------- side panel
    def _panel(self, d: ImageDraw.ImageDraw, an: Analytics, fps: float | None, det_ms: float | None,
               frame_bgr_small: np.ndarray | None, canvas: np.ndarray) -> None:
        x0, W, H = self.vw, self.panel_w, self.H
        pad = 18
        d.rectangle((x0, 0, x0 + W, H), fill=PANEL)
        d.line((x0, 0, x0, H), fill=LINE, width=1)
        X = x0 + pad
        R = x0 + W - pad

        # header
        d.text((X, 14), self.title, font=font("bold", 20), fill=TEXT)
        d.text((X, 40), f"Counter-UAS console  ·  {self.camera}", font=font("sans", 13), fill=MUTED)

        # status block
        level = an.threat_level()
        col = STATUS_COLOR[level]
        y = 70
        d.rounded_rectangle((X, y, R, y + 64), radius=8, fill=PANEL_2)
        d.rounded_rectangle((X, y, X + 6, y + 64), radius=3, fill=col)
        d.text((X + 18, y + 8), "THREAT STATUS", font=font("sans", 11), fill=MUTED)
        d.text((X + 18, y + 24), level, font=font("bold", 26), fill=col)
        sub = {
            "CLEAR": "No drones in view",
            "TRACKING": f"{len(an.active())} drone{'s' if len(an.active()) != 1 else ''}, no zone",
            "WARNING": "Drone in caution zone or closing",
            "ALERT": "Drone inside restricted zone",
        }[level]
        sw = d.textlength(sub, font=font("sans", 12))
        d.text((R - sw - 12, y + 36), sub, font=font("sans", 12), fill=TEXT)

        # KPI tiles
        y = 146
        tiles = [("ACTIVE", f"{len(an.active())}"), ("TOTAL IDS", f"{len(an.announced_ids)}"),
                 ("FPS", f"{fps:.0f}" if fps else "--")]
        tw = (R - X - 16) / 3
        for i, (k, val) in enumerate(tiles):
            tx = X + i * (tw + 8)
            d.rounded_rectangle((tx, y, tx + tw, y + 58), radius=8, fill=PANEL_2)
            d.text((tx + 12, y + 8), k, font=font("sans", 11), fill=MUTED)
            d.text((tx + 12, y + 24), val, font=font("bold", 24), fill=TEXT)

        # track table
        y = 218
        d.text((X, y), "TRACKS", font=font("sans", 11), fill=MUTED)
        y += 18
        cols = [("ID", 0), ("SPEED est.", 62), ("HDG", 152), ("CONF", 218), ("ZONE", 274)]
        for name, dx in cols:
            d.text((X + dx, y), name, font=font("sans", 10), fill=MUTED)
        y += 16
        d.line((X, y, R, y), fill=LINE)
        rows = an.active()[:5]
        if not rows:
            d.text((X, y + 8), "—  no active tracks", font=font("mono", 13), fill=MUTED)
        fm = font("mono", 13)
        for s in rows:
            y += 6
            c = LEVEL_COLOR[an.track_level(s)]
            d.ellipse((X, y + 4, X + 8, y + 12), fill=c)
            d.text((X + 14, y), an.label(s.track_id), font=font("mono_bold", 13), fill=TEXT)
            spd = f"{s.speed_ms:4.1f} m/s" if s.speed_ms is not None else "  -- m/s"
            d.text((X + 62, y), spd, font=fm, fill=TEXT)
            hdg = "HOVER" if s.hovering else f"{s.heading:03.0f} {compass_label(s.heading):<2}"
            d.text((X + 152, y), hdg, font=fm, fill=MUTED if s.hovering else TEXT)
            d.text((X + 218, y), f"{s.conf:.2f}", font=fm, fill=TEXT)
            zn = ",".join(sorted(s.zones_inside)) or "—"
            d.text((X + 274, y), zn[:9], font=fm, fill=c if s.zones_inside else MUTED)
            y += 18
            d.line((X, y + 2, R, y + 2), fill=LINE)
        # track plot (mini map of the camera view with trails)
        y = 366
        d.text((X, y), "TRACK PLOT  ·  last 10 s", font=font("sans", 11), fill=MUTED)
        y += 18
        mw = R - X
        mh = int(mw * self.fh / self.fw)
        mh = min(mh, 150)
        mw_eff = int(mh * self.fw / self.fh)
        mx = X + (mw - mw_eff) // 2
        self._mm_rect = (mx, y, mw_eff, mh)
        y += mh + 16

        # event log
        d.text((X, y), "EVENT LOG", font=font("sans", 11), fill=MUTED)
        y += 18
        evs = an.events[-((H - 30 - y) // 19):] if an.events else []
        if not evs:
            d.text((X, y), "—  waiting for activity", font=fm, fill=MUTED)
        fe = font("mono", 12)
        for e in reversed(evs):
            if y > H - 44:
                break
            c = SEVERITY_COLOR[e.severity]
            d.text((X, y), fmt_clock(e.t), font=fe, fill=MUTED)
            d.text((X + 58, y), f"{e.kind:<8}", font=font("mono_bold", 12), fill=c)
            d.text((X + 128, y), e.message[:30], font=fe, fill=TEXT if e.severity != "info" else (190, 200, 210))
            y += 19

        # footer
        d.line((X, H - 30, R, H - 30), fill=LINE)
        footer = self.footer + (f"  ·  det {det_ms:.0f} ms" if det_ms else "")
        d.text((X, H - 22), footer, font=font("sans", 11), fill=MUTED)

    def _minimap(self, canvas, an: Analytics, x, y, w, h, frame_small) -> None:
        # dimmed thumbnail of the live view so the plot reads as "this camera"
        roi = canvas[y : y + h, x : x + w]
        if frame_small is not None:
            thumb = cv2.resize(frame_small, (w, h), interpolation=cv2.INTER_AREA)
            roi[:] = (thumb * 0.22 + np.array(_bgr(PANEL_2)) * 0.55).astype(np.uint8)
        else:
            roi[:] = _bgr(PANEL_2)
        for gx in range(1, 4):
            cv2.line(roi, (gx * w // 4, 0), (gx * w // 4, h), _bgr(LINE), 1)
        for gy in range(1, 3):
            cv2.line(roi, (0, gy * h // 3), (w, gy * h // 3), _bgr(LINE), 1)
        sx, sy = w / self.fw, h / self.fh
        for z in an.zones:
            pts = (z.pixels(self.fw, self.fh) * [sx, sy]).astype(np.int32)
            cv2.polylines(roi, [pts], True, _bgr(RED if z.level == "restricted" else AMBER), 1, cv2.LINE_AA)
        for s in an.tracks.values():
            if not s.confirmed:
                continue
            live = an.now - s.last_t <= 0.25
            c = _bgr(LEVEL_COLOR[an.track_level(s)] if live else MUTED)
            pts = np.array([(px * sx, py * sy) for _, px, py in s.trail(an.now, 10.0)], np.int32)
            if len(pts) > 1:
                cv2.polylines(roi, [pts], False, c, 1, cv2.LINE_AA)
            if live:
                cv2.circle(roi, (int(s.cx * sx), int(s.cy * sy)), 3, c, -1, cv2.LINE_AA)

    # ----------------------------------------------------------------- main
    def render(self, frame_bgr: np.ndarray, an: Analytics, fps: float | None = None, det_ms: float | None = None,
               frame_idx: int = 0) -> np.ndarray:
        canvas = np.empty((self.H, self.W, 3), np.uint8)
        self._draw_video(canvas, frame_bgr, an)
        # 1) panel boxes and text (Pillow), 2) minimap (OpenCV), 3) video text (Pillow)
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        self._panel(ImageDraw.Draw(img), an, fps, det_ms, None, None)
        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        mx, my, mw, mh = self._mm_rect
        self._minimap(bgr, an, mx, my, mw, mh, frame_bgr)
        cv2.rectangle(bgr, (mx, my), (mx + mw, my + mh), _bgr(LINE), 1)
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self._video_text(ImageDraw.Draw(img), an, fps, frame_idx)
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
