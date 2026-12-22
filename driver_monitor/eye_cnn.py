"""CNN eye-state classifier (open vs. closed), run with OpenCV's DNN module.

The network is trained in PyTorch (see ``training/``) and exported to ONNX, so
the runtime app does not need PyTorch installed. If no model file is present
the monitor falls back to pure landmark geometry (EAR).

Preprocessing must match training exactly: grayscale -> histogram
equalisation -> resize to INPUT_SIZE -> scale to [-1, 1].
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

INPUT_SIZE = 32
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "eye_cnn.onnx"


def preprocess(eye_bgr_or_gray: np.ndarray) -> np.ndarray:
    """Return a float32 (INPUT_SIZE, INPUT_SIZE) image in [-1, 1]."""
    img = eye_bgr_or_gray
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.equalizeHist(img)
    img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    return (img.astype(np.float32) / 255.0 - 0.5) / 0.5


class EyeStateCNN:
    """Wraps the ONNX model. ``predict`` returns P(closed) per eye crop."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL):
        self.model_path = Path(model_path)
        self.net = None
        self.closed_index = 0
        if self.model_path.exists():
            self.net = cv2.dnn.readNetFromONNX(str(self.model_path))
            meta = self.model_path.with_suffix(".json")
            if meta.exists():
                info = json.loads(meta.read_text())
                self.closed_index = int(info.get("classes", ["closed", "open"]).index("closed"))

    @property
    def available(self) -> bool:
        return self.net is not None

    def predict(self, crops: list[np.ndarray]) -> list[float]:
        if not self.available or not crops:
            return []
        batch = np.stack([preprocess(c) for c in crops])[:, None, :, :]  # N,1,H,W
        self.net.setInput(batch)
        logits = self.net.forward().reshape(len(crops), -1)
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        return probs[:, self.closed_index].astype(float).tolist()
