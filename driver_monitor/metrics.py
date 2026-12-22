"""Geometric measurements computed from Face Mesh landmarks.

Every function takes ``pts``: an (N, 2) array of landmark pixel coordinates.

Direction conventions (all from the *driver's* point of view, assuming an
un-mirrored camera that faces the driver):
  yaw   > 0  -> head turned to the driver's left
  pitch > 0  -> head tilted down (chin towards chest)
  roll  > 0  -> head tilted towards the driver's left shoulder
  gaze_x > 0 -> eyes looking to the driver's left
  gaze_y > 0 -> eyes looking down
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import landmarks as L


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio(pts: np.ndarray, idx: tuple[int, ...]) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|). ~0.3 open, ~0.1 closed."""
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    width = _dist(p1, p4)
    if width < 1e-6:
        return 0.0
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * width)


def mouth_aspect_ratio(pts: np.ndarray) -> float:
    """Mean inner-lip opening divided by inner-mouth width. ~0 closed, >0.5 yawning."""
    left, right = (pts[i] for i in L.MOUTH_CORNERS)
    width = _dist(left, right)
    if width < 1e-6:
        return 0.0
    opening = np.mean([_dist(pts[a], pts[b]) for a, b in L.MOUTH_VERTICAL_PAIRS])
    return float(opening / width)


# Generic 3D face model (mm) in camera-style axes: x right, y down, z away from
# the camera. Order matches landmarks.POSE_LANDMARKS.
_MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # nose tip            (1)
    (0.0, 330.0, 65.0),       # chin                (152)
    (225.0, -170.0, 135.0),   # driver's left eye outer corner  (263, image right)
    (-225.0, -170.0, 135.0),  # driver's right eye outer corner (33, image left)
    (150.0, 150.0, 125.0),    # driver's left mouth corner  (291)
    (-150.0, 150.0, 125.0),   # driver's right mouth corner (61)
], dtype=np.float64)


def camera_matrix(width: int, height: int) -> np.ndarray:
    """Pinhole approximation: focal length ~ image width, principal point at centre."""
    f = float(width)
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1]], dtype=np.float64)


def rotation_to_euler(rmat: np.ndarray) -> tuple[float, float, float]:
    """Return (yaw, pitch, roll) in degrees using the module's sign conventions."""
    sy = math.hypot(rmat[0, 0], rmat[1, 0])
    if sy > 1e-6:
        x = math.atan2(rmat[2, 1], rmat[2, 2])
        y = math.atan2(-rmat[2, 0], sy)
        z = math.atan2(rmat[1, 0], rmat[0, 0])
    else:  # gimbal lock, practically never reached by a real head
        x = math.atan2(-rmat[1, 2], rmat[1, 1])
        y = math.atan2(-rmat[2, 0], sy)
        z = 0.0
    # Rotation about camera x (y down, z away): positive rotation moves the chin
    # away from the camera and the forehead towards it, i.e. looking down.
    pitch = math.degrees(x)
    # Rotation about camera y: a negative rotation pushes the image-right side of
    # the face away from the camera, i.e. the driver turns to their left.
    yaw = -math.degrees(y)
    roll = math.degrees(z)
    return yaw, _wrap(pitch), roll


def _wrap(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def head_pose(pts: np.ndarray, width: int, height: int):
    """Estimate head pose with solvePnP.

    Returns (yaw, pitch, roll, rvec, tvec) or None if solvePnP fails.
    """
    image_points = np.array([pts[i] for i in L.POSE_LANDMARKS], dtype=np.float64)
    cam = camera_matrix(width, height)
    ok, rvec, tvec = cv2.solvePnP(_MODEL_POINTS, image_points, cam, np.zeros(4),
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    if tvec[2, 0] < 0:  # mirrored solution behind the camera
        return None
    rmat, _ = cv2.Rodrigues(rvec)
    yaw, pitch, roll = rotation_to_euler(rmat)
    return yaw, pitch, roll, rvec, tvec


def pose_axes_2d(rvec, tvec, width: int, height: int, length: float = 150.0) -> list[list[float]]:
    """Project the head's x/y/z axes (from the nose tip) for drawing."""
    axes = np.array([[0, 0, 0], [length, 0, 0], [0, length, 0], [0, 0, -length]], dtype=np.float64)
    proj, _ = cv2.projectPoints(axes, rvec, tvec, camera_matrix(width, height), np.zeros(4))
    return proj.reshape(-1, 2).tolist()


def _iris_ratio_one_eye(pts, corners, iris_center_idx):
    """Horizontal/vertical iris offset for one eye, roughly in [-1, 1]."""
    a, b = pts[corners[0]], pts[corners[1]]
    # Order corners left-to-right in the image.
    if a[0] > b[0]:
        a, b = b, a
    axis = b - a
    width = float(np.linalg.norm(axis))
    if width < 1e-6:
        return 0.0, 0.0
    iris = pts[iris_center_idx]
    t = float(np.dot(iris - a, axis) / (width ** 2))      # 0 = image-left corner, 1 = image-right
    h = (t - 0.5) * 2.0                                    # >0 iris towards image right
    normal = np.array([-axis[1], axis[0]]) / width         # points image-down for a level eye
    v = float(np.dot(iris - (a + b) / 2.0, normal)) / (width * 0.25)
    return h, v


def gaze_ratio(pts: np.ndarray) -> tuple[float, float]:
    """Average iris offset of both eyes. Requires iris landmarks (478 points)."""
    if len(pts) < 478:
        return 0.0, 0.0
    rh, rv = _iris_ratio_one_eye(pts, L.RIGHT_EYE_CORNERS, L.RIGHT_IRIS[0])
    lh, lv = _iris_ratio_one_eye(pts, L.LEFT_EYE_CORNERS, L.LEFT_IRIS[0])
    h = float(np.clip((rh + lh) / 2.0, -1.0, 1.0))
    v = float(np.clip((rv + lv) / 2.0, -1.0, 1.0))
    # Image right == driver's left for an un-mirrored camera.
    return h, v


def eye_crop_box(pts: np.ndarray, contour: tuple[int, ...], scale: float = 1.5):
    """Square box (x0, y0, x1, y1) around an eye, used to crop CNN input."""
    eye = np.array([pts[i] for i in contour])
    cx, cy = eye.mean(axis=0)
    w = eye[:, 0].max() - eye[:, 0].min()
    side = max(w * scale, 8.0)
    half = side / 2.0
    return int(cx - half), int(cy - half), int(cx + half), int(cy + half)
