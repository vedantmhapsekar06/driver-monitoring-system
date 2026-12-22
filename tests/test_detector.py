"""Temporal alert logic, driven by synthetic landmarks and explicit timestamps."""
import numpy as np
import pytest

from driver_monitor import DriverMonitor, MonitorConfig
from tests.synthetic import H, W, FakeFace, make_face

FRAME = np.zeros((H, W, 3), dtype=np.uint8)
FPS = 20.0


@pytest.fixture
def setup():
    face = FakeFace()
    mon = DriverMonitor(MonitorConfig(), cnn_model_path="does-not-exist.onnx", face_detector=face)
    return mon, face


def run(mon, face, seconds, t0, **face_kwargs):
    face.next = None if face_kwargs.get("absent") else make_face(**{k: v for k, v in face_kwargs.items() if k != "absent"})
    r, t = None, t0
    for _ in range(int(seconds * FPS)):
        t += 1 / FPS
        r = mon.process(FRAME, t)
    return r, t


def calibrate(mon, face, **kw):
    r, t = run(mon, face, 3.5, 0.0, **kw)
    assert not r["calibration"]["active"]
    return t


def test_calibration_sets_personal_ear_threshold(setup):
    mon, face = setup
    r, _ = run(mon, face, 1.0, 0.0, ear=0.36)
    assert r["status"] == "CALIBRATING"
    calibrate(mon, face, ear=0.36)
    assert mon.calib.ear_open == pytest.approx(0.36, abs=1e-6)
    r, _ = run(mon, face, 0.2, 10.0, ear=0.36)
    assert r["metrics"]["ear_threshold"] == pytest.approx(0.36 * 0.70, abs=1e-6)
    assert r["status"] == "ATTENTIVE"


def test_short_blink_is_not_an_alert_but_is_counted(setup):
    mon, face = setup
    t = calibrate(mon, face)
    r, t = run(mon, face, 0.2, t, ear=0.08)       # 200 ms blink
    assert r["metrics"]["eyes_closed"]
    r, t = run(mon, face, 0.5, t, ear=0.30)
    assert r["status"] == "ATTENTIVE"
    assert len(mon._blinks) == 1


def test_microsleep_raises_critical_alert(setup):
    mon, face = setup
    t = calibrate(mon, face)
    r, t = run(mon, face, 1.0, t, ear=0.08)
    assert "microsleep" not in [a["id"] for a in r["alerts"]]
    r, t = run(mon, face, 0.5, t, ear=0.08)
    assert r["status"] == "ALERT"
    assert "microsleep" in [a["id"] for a in r["alerts"]]


def test_yawns_trigger_fatigue_warning(setup):
    mon, face = setup
    t = calibrate(mon, face)
    for _ in range(3):
        r, t = run(mon, face, 1.5, t, mar=0.8)
        assert r["metrics"]["yawning"]
        r, t = run(mon, face, 2.0, t, mar=0.05)
    assert r["metrics"]["yawns_recent"] == 3
    assert "fatigue_yawn" in [a["id"] for a in r["alerts"]]


def test_talking_is_not_a_yawn(setup):
    mon, face = setup
    t = calibrate(mon, face)
    for _ in range(5):                            # brief mouth openings
        r, t = run(mon, face, 0.3, t, mar=0.7)
        r, t = run(mon, face, 0.3, t, mar=0.1)
    assert r["metrics"]["yawns_recent"] == 0


@pytest.mark.parametrize("kwargs,reason", [
    ({"yaw": 45}, "head turned left"), ({"yaw": -45}, "head turned right"),
    ({"pitch": 30}, "head down"), ({"gaze_x": 0.8}, "gaze left"),
])
def test_sustained_distraction(setup, kwargs, reason):
    mon, face = setup
    t = calibrate(mon, face)
    r, t = run(mon, face, 1.0, t, **kwargs)
    assert reason in r["metrics"]["distraction_reasons"]
    assert r["status"] == "ATTENTIVE"             # a mirror check is fine
    r, t = run(mon, face, 1.5, t, **kwargs)
    assert "distracted" in [a["id"] for a in r["alerts"]]


def test_calibration_absorbs_camera_offset(setup):
    """Camera mounted off to the side: the driver's normal pose must not count as distraction."""
    mon, face = setup
    t = calibrate(mon, face, yaw=35)
    r, t = run(mon, face, 3.0, t, yaw=35)
    assert r["status"] == "ATTENTIVE"
    assert abs(r["metrics"]["yaw"]) < 3


def test_perclos_fatigue(setup):
    mon, face = setup
    t = calibrate(mon, face)
    # 0.6 s closed every 2 s -> PERCLOS ~30% with no single microsleep
    for _ in range(8):
        r, t = run(mon, face, 0.6, t, ear=0.08)
        r, t = run(mon, face, 1.4, t, ear=0.30)
    assert r["metrics"]["perclos"] > 0.2
    assert "fatigue_perclos" in [a["id"] for a in r["alerts"]]


def test_no_face_alert(setup):
    mon, face = setup
    t = calibrate(mon, face)
    r, t = run(mon, face, 1.0, t, absent=True)
    assert r["status"] == "NO FACE"
    r, t = run(mon, face, 1.5, t, absent=True)
    assert r["status"] == "ALERT" and r["alerts"][0]["id"] == "no_face"


def test_alert_events_respect_cooldown(setup):
    mon, face = setup
    t = calibrate(mon, face)
    events = 0
    face.next = make_face(ear=0.08)
    for _ in range(int(6 * FPS)):
        t += 1 / FPS
        events += sum(1 for e in mon.process(FRAME, t)["new_events"] if e["id"] == "microsleep")
    assert events == 2                            # at ~1.2 s and ~5.2 s, cooldown 4 s
