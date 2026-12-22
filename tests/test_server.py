"""API and WebSocket round-trip (skipped when MediaPipe isn't installed, e.g. in CI)."""
import json

import cv2
import numpy as np
import pytest

pytest.importorskip("mediapipe")
from fastapi.testclient import TestClient  # noqa: E402

from app.server import app  # noqa: E402


def test_health_and_config():
    client = TestClient(app)
    assert client.get("/api/health").json()["status"] == "ok"
    assert "microsleep_seconds" in client.get("/api/config").json()
    assert client.get("/").status_code == 200


def test_websocket_frame_and_commands():
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        assert json.loads(ws.receive_text())["type"] == "hello"
        ok, jpg = cv2.imencode(".jpg", np.full((240, 320, 3), 90, np.uint8))
        ws.send_bytes(jpg.tobytes())
        res = json.loads(ws.receive_text())
        assert res["type"] == "result" and res["face_detected"] is False
        ws.send_text(json.dumps({"type": "config", "values": {"microsleep_seconds": 2.0}}))
        assert json.loads(ws.receive_text())["config"]["microsleep_seconds"] == 2.0
