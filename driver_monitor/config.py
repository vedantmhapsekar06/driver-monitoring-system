"""Tunable thresholds for the driver monitor.

All durations are in seconds so the logic behaves the same at 10 FPS or 30 FPS.
Eye / head thresholds are *relative to a per-driver calibration* where noted,
because eye shape and camera mounting differ between people and cars.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass
class MonitorConfig:
    # --- Calibration -------------------------------------------------------
    calibration_seconds: float = 3.0      # driver looks ahead, eyes open
    # Eyes count as closed when EAR < baseline_ear * this ratio.
    ear_closed_ratio: float = 0.70
    # Used until calibration finishes (typical open-eye EAR is 0.25-0.35).
    ear_closed_default: float = 0.20

    # --- Eye closure / drowsiness -----------------------------------------
    microsleep_seconds: float = 1.2       # continuous closure => critical alert
    perclos_window_seconds: float = 60.0  # rolling window for PERCLOS
    perclos_warning: float = 0.15         # >15% of time closed => fatigue
    perclos_min_seconds: float = 10.0     # need this much history before judging PERCLOS
    cnn_weight: float = 0.5               # fusion weight of the CNN vs. EAR geometry

    # --- Yawning -------------------------------------------------------------
    mar_yawn: float = 0.55                # mouth aspect ratio for an open, yawning mouth
    yawn_min_seconds: float = 0.8         # mouth must stay open this long to count
    yawn_window_seconds: float = 300.0    # count yawns in the last 5 minutes
    yawn_warning_count: int = 3

    # --- Head pose / gaze / distraction ---------------------------------------
    yaw_limit_deg: float = 30.0           # |yaw| beyond this = looking away
    pitch_down_limit_deg: float = 20.0    # looking down (phone, lap)
    pitch_up_limit_deg: float = 25.0
    gaze_horizontal_limit: float = 0.55   # normalised iris offset, -1..1
    gaze_vertical_limit: float = 0.60
    distraction_seconds: float = 2.0      # sustained off-road attention => alert
    no_face_seconds: float = 2.0          # driver not visible

    # --- Alerts ---------------------------------------------------------------
    alert_cooldown_seconds: float = 4.0   # don't repeat the same alert faster than this

    def update(self, values: dict) -> None:
        """Update from a dict (e.g. from the web UI), ignoring unknown keys."""
        known = {f.name: f.type for f in fields(self)}
        for key, value in values.items():
            if key not in known:
                continue
            current = getattr(self, key)
            setattr(self, key, type(current)(value))

    def to_dict(self) -> dict:
        return asdict(self)
