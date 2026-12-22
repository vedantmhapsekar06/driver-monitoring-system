"""Thin wrapper over MediaPipe's face landmarker (478 landmarks incl. iris).

Newer MediaPipe releases only ship the Tasks API, which needs the
``face_landmarker.task`` model file (downloaded by ``scripts/download_models.py``).
Older releases also have the legacy ``mp.solutions.face_mesh`` with the model
bundled. We prefer the Tasks API and fall back to the legacy one.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")


def download_model(path: Path = MODEL_PATH) -> Path:
    """Fetch Google's Face Landmarker model (~3.6 MB) once."""
    import urllib.request

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe face model to {path} ...")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.replace(path)
    return path


class FaceMeshDetector:
    """``detect(frame_bgr)`` -> (478, 2) array of pixel coordinates, or None."""

    def __init__(self, model_path: str | Path = MODEL_PATH, min_confidence: float = 0.5):
        import mediapipe as mp

        self._mp = mp
        self._landmarker = None
        self._legacy = None
        self._last_ts = -1
        model_path = Path(model_path)
        legacy_available = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
        if not model_path.exists() and not legacy_available and model_path == MODEL_PATH:
            download_model()

        if model_path.exists():
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision

            options = vision.FaceLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=min_confidence,
                min_face_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            self.backend = "tasks"
        elif legacy_available:
            self._legacy = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=min_confidence, min_tracking_confidence=min_confidence)
            self.backend = "legacy"
        else:
            raise FileNotFoundError(
                f"MediaPipe face model not found at {model_path}.\n"
                f"Run:  python scripts/download_models.py   (downloads {MODEL_URL})")

    def detect(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self._landmarker is not None:
            # VIDEO mode needs strictly increasing timestamps (ms).
            import time
            ts = int(time.monotonic() * 1000)
            if ts <= self._last_ts:
                ts = self._last_ts + 1
            self._last_ts = ts
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self._landmarker.detect_for_video(image, ts)
            if not res.face_landmarks:
                return None
            lms = res.face_landmarks[0]
            return np.array([(p.x * w, p.y * h) for p in lms], dtype=np.float64)

        rgb.flags.writeable = False
        res = self._legacy.process(rgb)
        if not res.multi_face_landmarks:
            return None
        lms = res.multi_face_landmarks[0].landmark
        return np.array([(p.x * w, p.y * h) for p in lms], dtype=np.float64)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
        if self._legacy is not None:
            self._legacy.close()
