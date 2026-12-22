"""Build synthetic 478-point Face Mesh landmark arrays with known properties."""
from __future__ import annotations

import math

import cv2
import numpy as np

from driver_monitor import landmarks as L
from driver_monitor import metrics as M

W, H = 640, 480


def euler_to_rvec(yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
    """Inverse of metrics.rotation_to_euler's sign conventions."""
    x, y, z = math.radians(pitch), math.radians(-yaw), math.radians(roll)
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    rvec, _ = cv2.Rodrigues(rz @ ry @ rx)
    return rvec


def make_face(ear=0.30, mar=0.05, yaw=0.0, pitch=0.0, roll=0.0, gaze_x=0.0, gaze_y=0.0) -> np.ndarray:
    """gaze_x > 0 = iris shifted towards the driver's left (image right)."""
    pts = np.tile([W / 2, H / 2], (478, 1)).astype(np.float64)
    rvec = euler_to_rvec(yaw, pitch, roll)
    tvec = np.array([[0.0], [0.0], [1500.0]])
    proj, _ = cv2.projectPoints(M._MODEL_POINTS, rvec, tvec, M.camera_matrix(W, H), np.zeros(4))
    proj = proj.reshape(-1, 2)
    for idx, p in zip(L.POSE_LANDMARKS, proj):
        pts[idx] = p

    def eye(outer_idx, inner_idx, ear_idx, iris_idx, inward):
        outer = pts[outer_idx]
        ew = 40.0
        inner = outer + [inward * ew, 0.0]
        pts[inner_idx] = inner
        p1, p2, p3, p4, p5, p6 = ear_idx
        cx = (outer[0] + inner[0]) / 2
        cy = outer[1]
        half = ear * ew / 2
        left_x, right_x = min(outer[0], inner[0]), max(outer[0], inner[0])
        # p2,p3 upper lid, p6,p5 lower lid (order along the eye doesn't change EAR)
        pts[p2] = [cx - 6, cy - half]; pts[p3] = [cx + 6, cy - half]
        pts[p6] = [cx - 6, cy + half]; pts[p5] = [cx + 6, cy + half]
        pts[iris_idx] = [cx + gaze_x * (right_x - left_x) / 2, cy + gaze_y * ew * 0.25]

    eye(33, 133, L.RIGHT_EYE_EAR, L.RIGHT_IRIS[0], +1)
    eye(263, 362, L.LEFT_EYE_EAR, L.LEFT_IRIS[0], -1)

    mw = 60.0
    mc = (pts[61] + pts[291]) / 2
    pts[L.MOUTH_CORNERS[0]] = mc - [mw / 2, 0]
    pts[L.MOUTH_CORNERS[1]] = mc + [mw / 2, 0]
    for k, (a, b) in enumerate(L.MOUTH_VERTICAL_PAIRS):
        x = mc[0] + (k - 1) * 10
        pts[a] = [x, mc[1] - mar * mw / 2]
        pts[b] = [x, mc[1] + mar * mw / 2]
    return pts


class FakeFace:
    """Stands in for FaceMeshDetector; returns whatever ``next`` is set to."""

    backend = "fake"

    def __init__(self):
        self.next = make_face()

    def detect(self, frame):
        return self.next

    def close(self):
        pass
