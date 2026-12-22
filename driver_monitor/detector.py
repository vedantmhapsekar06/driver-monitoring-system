"""Per-frame analysis plus the temporal logic that turns measurements into alerts.

Usage::

    monitor = DriverMonitor()
    result = monitor.process(frame_bgr)          # timestamp defaults to time.monotonic()
    result["status"], result["alerts"], result["metrics"]
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import landmarks as L
from . import metrics as M
from .config import MonitorConfig
from .eye_cnn import EyeStateCNN
from .face_mesh import FaceMeshDetector

ALERT_TEXT = {
    "microsleep": ("critical", "Eyes closed - wake up!"),
    "no_face": ("critical", "Driver not visible"),
    "distracted": ("warning", "Eyes off the road"),
    "fatigue_perclos": ("warning", "Fatigue: eyes closing frequently"),
    "fatigue_yawn": ("warning", "Fatigue: frequent yawning"),
}


@dataclass
class _Calibration:
    active: bool = True
    started_at: float | None = None
    ear: list = field(default_factory=list)
    yaw: list = field(default_factory=list)
    pitch: list = field(default_factory=list)
    gaze_x: list = field(default_factory=list)
    gaze_y: list = field(default_factory=list)
    # Results (defaults used until calibration completes)
    ear_open: float | None = None
    yaw0: float = 0.0
    pitch0: float = 0.0
    gaze_x0: float = 0.0
    gaze_y0: float = 0.0


class _Ema:
    def __init__(self, alpha: float):
        self.alpha, self.value = alpha, None

    def __call__(self, x: float) -> float:
        self.value = x if self.value is None else self.alpha * x + (1 - self.alpha) * self.value
        return self.value

    def reset(self):
        self.value = None


class DriverMonitor:
    def __init__(self, config: MonitorConfig | None = None, cnn_model_path=None,
                 face_detector: FaceMeshDetector | None = None):
        self.config = config or MonitorConfig()
        self.face = face_detector or FaceMeshDetector()
        self.cnn = EyeStateCNN(cnn_model_path) if cnn_model_path else EyeStateCNN()
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.calib = _Calibration()
        self._last_t: float | None = None
        self._closed_since: float | None = None
        self._mouth_open_since: float | None = None
        self._off_road_since: float | None = None
        self._no_face_since: float | None = None
        self._closure_samples: deque = deque()   # (t, dt, closed)
        self._blinks: deque = deque()
        self._yawns: deque = deque()
        self._last_alert_at: dict[str, float] = {}
        self._yaw_f, self._pitch_f, self._roll_f = _Ema(0.5), _Ema(0.5), _Ema(0.5)
        self._gx_f, self._gy_f = _Ema(0.4), _Ema(0.4)
        self.frames = 0

    def start_calibration(self) -> None:
        """Re-run calibration (driver looks straight ahead with eyes open)."""
        self.calib = _Calibration()

    # --------------------------------------------------------------- per frame
    def process(self, frame_bgr: np.ndarray, timestamp: float | None = None) -> dict:
        t = time.monotonic() if timestamp is None else float(timestamp)
        dt = 0.0 if self._last_t is None else min(max(t - self._last_t, 0.0), 0.5)
        self._last_t = t
        self.frames += 1
        h, w = frame_bgr.shape[:2]
        cfg = self.config

        pts = self.face.detect(frame_bgr)
        if pts is None:
            return self._no_face_result(t, w, h)
        self._no_face_since = None

        # ---- raw measurements
        ear_r = M.eye_aspect_ratio(pts, L.RIGHT_EYE_EAR)
        ear_l = M.eye_aspect_ratio(pts, L.LEFT_EYE_EAR)
        ear = (ear_r + ear_l) / 2.0
        mar = M.mouth_aspect_ratio(pts)
        pose = M.head_pose(pts, w, h)
        if pose is not None:
            yaw, pitch, roll = self._yaw_f(pose[0]), self._pitch_f(pose[1]), self._roll_f(pose[2])
            axes = M.pose_axes_2d(pose[3], pose[4], w, h)
        else:
            yaw = self._yaw_f.value or 0.0
            pitch = self._pitch_f.value or 0.0
            roll = self._roll_f.value or 0.0
            axes = None
        gx_raw, gy_raw = M.gaze_ratio(pts)
        gx, gy = self._gx_f(gx_raw), self._gy_f(gy_raw)

        # ---- CNN eye state
        cnn_probs = []
        if self.cnn.available:
            crops = []
            for contour in (L.RIGHT_EYE_CONTOUR, L.LEFT_EYE_CONTOUR):
                x0, y0, x1, y1 = M.eye_crop_box(pts, contour)
                x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
                if x1 - x0 >= 8 and y1 - y0 >= 8:
                    crops.append(frame_bgr[y0:y1, x0:x1])
            if len(crops) == 2:
                cnn_probs = self.cnn.predict(crops)

        # ---- calibration
        self._update_calibration(t, ear, yaw, pitch, gx, gy)
        c = self.calib
        ear_thr = c.ear_open * cfg.ear_closed_ratio if c.ear_open else cfg.ear_closed_default
        yaw_rel, pitch_rel = yaw - c.yaw0, pitch - c.pitch0
        gx_rel, gy_rel = gx - c.gaze_x0, gy - c.gaze_y0

        # ---- eye closure (fusion of geometry and CNN)
        p_ear = 1.0 / (1.0 + math.exp((ear - ear_thr) / max(0.12 * ear_thr, 1e-3)))
        p_cnn = float(np.mean(cnn_probs)) if cnn_probs else None
        p_closed = p_ear if p_cnn is None else (1 - cfg.cnn_weight) * p_ear + cfg.cnn_weight * p_cnn
        eyes_closed = p_closed > 0.5

        closure_s = self._update_closure(t, dt, eyes_closed)
        perclos, perclos_span = self._perclos(t)
        blink_rate = self._blink_rate(t)

        # ---- yawning (hysteresis on MAR)
        yawning, yawn_s = self._update_yawn(t, mar)
        yawns_recent = len(self._yawns)

        # ---- distraction: head pose or gaze off the road
        reasons = []
        if abs(yaw_rel) > cfg.yaw_limit_deg:
            reasons.append("head turned " + ("left" if yaw_rel > 0 else "right"))
        if pitch_rel > cfg.pitch_down_limit_deg:
            reasons.append("head down")
        elif pitch_rel < -cfg.pitch_up_limit_deg:
            reasons.append("head up")
        if not eyes_closed and len(pts) >= 478:
            if abs(gx_rel) > cfg.gaze_horizontal_limit:
                reasons.append("gaze " + ("left" if gx_rel > 0 else "right"))
            if gy_rel > cfg.gaze_vertical_limit:
                reasons.append("gaze down")
        if reasons and not c.active:
            if self._off_road_since is None:
                self._off_road_since = t
        else:
            self._off_road_since = None
        off_road_s = 0.0 if self._off_road_since is None else t - self._off_road_since

        # ---- alerts
        active = []
        if closure_s >= cfg.microsleep_seconds:
            active.append("microsleep")
        if off_road_s >= cfg.distraction_seconds:
            active.append("distracted")
        if perclos_span >= cfg.perclos_min_seconds and perclos >= cfg.perclos_warning:
            active.append("fatigue_perclos")
        if yawns_recent >= cfg.yawn_warning_count:
            active.append("fatigue_yawn")

        fatigue = max(min(perclos / cfg.perclos_warning, 1.0) if perclos_span >= cfg.perclos_min_seconds else 0.0,
                      min(yawns_recent / cfg.yawn_warning_count, 1.0),
                      min(closure_s / cfg.microsleep_seconds, 1.0))
        distraction = min(off_road_s / cfg.distraction_seconds, 1.0)

        metrics = {
            "ear": ear, "ear_left": ear_l, "ear_right": ear_r, "ear_threshold": ear_thr,
            "mar": mar, "mar_threshold": cfg.mar_yawn,
            "p_closed": p_closed, "p_closed_ear": p_ear, "p_closed_cnn": p_cnn,
            "eyes_closed": eyes_closed, "closure_seconds": closure_s,
            "perclos": perclos, "perclos_window_seconds": perclos_span,
            "blink_rate_per_min": blink_rate,
            "yawning": yawning, "yawn_seconds": yawn_s, "yawns_recent": yawns_recent,
            "yaw": yaw_rel, "pitch": pitch_rel, "roll": roll,
            "gaze_x": gx_rel, "gaze_y": gy_rel,
            "gaze_direction": _gaze_label(gx_rel, gy_rel, cfg),
            "head_direction": _head_label(yaw_rel, pitch_rel, cfg),
            "distraction_reasons": reasons, "off_road_seconds": off_road_s,
            "fatigue_score": round(fatigue * 100), "distraction_score": round(distraction * 100),
        }
        return self._result(t, w, h, active, metrics, pts, axes)

    # ----------------------------------------------------------- helpers
    def _update_calibration(self, t, ear, yaw, pitch, gx, gy):
        c = self.calib
        if not c.active:
            return
        if c.started_at is None:
            c.started_at = t
        c.ear.append(ear); c.yaw.append(yaw); c.pitch.append(pitch)
        c.gaze_x.append(gx); c.gaze_y.append(gy)
        if t - c.started_at >= self.config.calibration_seconds and len(c.ear) >= 10:
            ears = np.array(c.ear)
            # Blinks during calibration would drag the mean down; use the upper part.
            c.ear_open = float(np.percentile(ears, 75))
            c.yaw0 = float(np.median(c.yaw))
            c.pitch0 = float(np.median(c.pitch))
            c.gaze_x0 = float(np.median(c.gaze_x))
            c.gaze_y0 = float(np.median(c.gaze_y))
            c.active = False

    def _update_closure(self, t, dt, closed) -> float:
        cfg = self.config
        if dt > 0:
            self._closure_samples.append((t, dt, closed))
        while self._closure_samples and t - self._closure_samples[0][0] > cfg.perclos_window_seconds:
            self._closure_samples.popleft()
        if closed:
            if self._closed_since is None:
                self._closed_since = t
            return t - self._closed_since
        if self._closed_since is not None:
            if 0.05 <= t - self._closed_since <= 0.5:
                self._blinks.append(t)
            self._closed_since = None
        return 0.0

    def _perclos(self, t):
        if not self._closure_samples:
            return 0.0, 0.0
        total = sum(s[1] for s in self._closure_samples)
        closed = sum(s[1] for s in self._closure_samples if s[2])
        return (closed / total if total > 0 else 0.0), total

    def _blink_rate(self, t):
        while self._blinks and t - self._blinks[0] > 60.0:
            self._blinks.popleft()
        span = min(60.0, sum(s[1] for s in self._closure_samples)) or 1.0
        return len(self._blinks) * 60.0 / max(span, 10.0)

    def _update_yawn(self, t, mar):
        cfg = self.config
        while self._yawns and t - self._yawns[0] > cfg.yawn_window_seconds:
            self._yawns.popleft()
        if mar >= cfg.mar_yawn:
            if self._mouth_open_since is None:
                self._mouth_open_since = t
        elif mar < cfg.mar_yawn * 0.8 and self._mouth_open_since is not None:
            if t - self._mouth_open_since >= cfg.yawn_min_seconds:
                self._yawns.append(t)
            self._mouth_open_since = None
        dur = 0.0 if self._mouth_open_since is None else t - self._mouth_open_since
        return dur >= cfg.yawn_min_seconds, dur

    def _no_face_result(self, t, w, h):
        if self._no_face_since is None:
            self._no_face_since = t
        missing = t - self._no_face_since
        self._closed_since = None
        self._off_road_since = None
        self._mouth_open_since = None
        active = ["no_face"] if missing >= self.config.no_face_seconds else []
        return self._result(t, w, h, active, {"face_missing_seconds": missing}, None, None)

    def _result(self, t, w, h, active_ids, metrics, pts, axes):
        new_events = []
        for aid in active_ids:
            last = self._last_alert_at.get(aid)
            if last is None or t - last >= self.config.alert_cooldown_seconds:
                self._last_alert_at[aid] = t
                new_events.append(aid)
        alerts = [{"id": a, "level": ALERT_TEXT[a][0], "message": ALERT_TEXT[a][1]} for a in active_ids]
        if any(a["level"] == "critical" for a in alerts):
            status = "ALERT"
        elif alerts:
            status = "WARNING"
        elif pts is None:
            status = "NO FACE"
        elif self.calib.active:
            status = "CALIBRATING"
        else:
            status = "ATTENTIVE"

        c = self.calib
        calib_progress = 1.0
        if c.active:
            calib_progress = 0.0 if c.started_at is None else min((t - c.started_at) / self.config.calibration_seconds, 1.0)
        return {
            "status": status,
            "face_detected": pts is not None,
            "alerts": alerts,
            "new_events": [{"id": e, "level": ALERT_TEXT[e][0], "message": ALERT_TEXT[e][1]} for e in new_events],
            "metrics": metrics,
            "calibration": {"active": c.active, "progress": calib_progress,
                            "ear_open": c.ear_open, "yaw0": c.yaw0, "pitch0": c.pitch0},
            "cnn_available": self.cnn.available,
            "frame_size": [w, h],
            "overlay": _overlay(pts, axes, w, h) if pts is not None else None,
        }

    def close(self):
        self.face.close()


def _gaze_label(gx, gy, cfg):
    parts = []
    if gy > cfg.gaze_vertical_limit:
        parts.append("down")
    if gx > cfg.gaze_horizontal_limit:
        parts.append("left")
    elif gx < -cfg.gaze_horizontal_limit:
        parts.append("right")
    return "-".join(parts) or "center"


def _head_label(yaw, pitch, cfg):
    parts = []
    if pitch > cfg.pitch_down_limit_deg:
        parts.append("down")
    elif pitch < -cfg.pitch_up_limit_deg:
        parts.append("up")
    if yaw > cfg.yaw_limit_deg:
        parts.append("left")
    elif yaw < -cfg.yaw_limit_deg:
        parts.append("right")
    return "-".join(parts) or "forward"


def _overlay(pts, axes, w, h):
    """Normalised (0-1) point lists for the frontend to draw."""
    def norm(idx):
        return [[round(float(pts[i][0]) / w, 4), round(float(pts[i][1]) / h, 4)] for i in idx]

    out = {
        "right_eye": norm(L.RIGHT_EYE_CONTOUR),
        "left_eye": norm(L.LEFT_EYE_CONTOUR),
        "mouth": norm(L.INNER_LIPS),
        "face_oval": norm(L.FACE_OVAL),
    }
    if len(pts) >= 478:
        out["right_iris"] = norm(L.RIGHT_IRIS)
        out["left_iris"] = norm(L.LEFT_IRIS)
    if axes is not None:
        out["pose_axes"] = [[round(x / w, 4), round(y / h, 4)] for x, y in axes]
    return out
