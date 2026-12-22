import pytest

from driver_monitor import landmarks as L
from driver_monitor import metrics as M
from tests.synthetic import H, W, make_face


@pytest.mark.parametrize("ear", [0.1, 0.2, 0.3, 0.35])
def test_eye_aspect_ratio(ear):
    pts = make_face(ear=ear)
    assert M.eye_aspect_ratio(pts, L.RIGHT_EYE_EAR) == pytest.approx(ear, abs=1e-6)
    assert M.eye_aspect_ratio(pts, L.LEFT_EYE_EAR) == pytest.approx(ear, abs=1e-6)


@pytest.mark.parametrize("mar", [0.0, 0.3, 0.8])
def test_mouth_aspect_ratio(mar):
    assert M.mouth_aspect_ratio(make_face(mar=mar)) == pytest.approx(mar, abs=1e-6)


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (25, 0, 0), (-25, 0, 0), (0, 20, 0),
                                            (0, -15, 0), (0, 0, 15), (20, 10, -5)])
def test_head_pose_recovers_angles(yaw, pitch, roll):
    est = M.head_pose(make_face(yaw=yaw, pitch=pitch, roll=roll), W, H)
    assert est is not None
    assert est[0] == pytest.approx(yaw, abs=2.0)
    assert est[1] == pytest.approx(pitch, abs=2.0)
    assert est[2] == pytest.approx(roll, abs=2.0)


def test_head_pose_direction_semantics():
    """Check the synthetic faces (and so the sign conventions) against real head motion."""
    eyes_mid = lambda p: (p[33] + p[263]) / 2  # noqa: E731
    front = make_face()
    # Driver turns to their left -> nose moves towards image right relative to the eyes.
    left = make_face(yaw=30)
    assert (left[1][0] - eyes_mid(left)[0]) > (front[1][0] - eyes_mid(front)[0]) + 10
    # Driver looks down -> nose tip drops further below the eyes.
    down = make_face(pitch=20)
    assert (down[1][1] - eyes_mid(down)[1]) > (front[1][1] - eyes_mid(front)[1]) + 10
    # Driver tilts head to their left shoulder -> image-right eye (driver's left) drops.
    tilt = make_face(roll=15)
    assert tilt[263][1] > tilt[33][1] + 5


@pytest.mark.parametrize("gx,gy", [(0, 0), (0.6, 0), (-0.6, 0), (0, 0.7)])
def test_gaze_ratio(gx, gy):
    h, v = M.gaze_ratio(make_face(gaze_x=gx, gaze_y=gy))
    assert h == pytest.approx(gx, abs=1e-6)
    assert v == pytest.approx(gy, abs=1e-6)


def test_eye_crop_box_is_square_and_contains_eye():
    pts = make_face()
    x0, y0, x1, y1 = M.eye_crop_box(pts, L.RIGHT_EYE_EAR)
    assert x1 - x0 == pytest.approx(y1 - y0, abs=1)
    assert x0 <= pts[33][0] <= x1
