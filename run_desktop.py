"""Standalone OpenCV window version (no browser needed).

    python run_desktop.py                 # default webcam
    python run_desktop.py --source 1      # another camera
    python run_desktop.py --source clip.mp4

Keys: q = quit, c = recalibrate, m = mute.
"""
from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np

from driver_monitor import DriverMonitor

COLORS = {"ATTENTIVE": (113, 191, 47), "CALIBRATING": (255, 163, 74), "WARNING": (59, 169, 242),
          "ALERT": (75, 75, 239), "NO FACE": (59, 169, 242)}


def beep():
    if sys.platform == "win32":
        import winsound
        winsound.Beep(1200, 120)
    else:
        print("\a", end="", flush=True)


def draw(frame, r):
    h, w = frame.shape[:2]
    o, m = r["overlay"], r["metrics"]
    if o:
        def pts(key):
            return (np.array(o[key]) * [w, h]).astype(np.int32)
        eye_col = (75, 75, 239) if m["eyes_closed"] else (113, 191, 47)
        cv2.polylines(frame, [pts("face_oval")], True, (120, 120, 120), 1, cv2.LINE_AA)
        cv2.polylines(frame, [pts("right_eye"), pts("left_eye")], True, eye_col, 1, cv2.LINE_AA)
        cv2.polylines(frame, [pts("mouth")], True, (59, 169, 242) if m["yawning"] else (255, 125, 199), 1, cv2.LINE_AA)
        for k in ("right_iris", "left_iris"):
            if k in o and not m["eyes_closed"]:
                c = pts(k)[0]
                cv2.circle(frame, tuple(int(v) for v in c), 2, (255, 163, 74), -1, cv2.LINE_AA)
        if "pose_axes" in o:
            a = pts("pose_axes")
            for p, col in zip(a[1:], [(75, 75, 239), (113, 191, 47), (255, 163, 74)]):
                cv2.line(frame, tuple(map(int, a[0])), tuple(map(int, p)), col, 2, cv2.LINE_AA)

    status = r["status"]
    color = COLORS.get(status, (200, 200, 200))
    cv2.rectangle(frame, (0, 0), (w, 36), (20, 20, 20), -1)
    text = status if not r["alerts"] else " | ".join(a["message"] for a in r["alerts"])
    cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    if status == "ALERT":
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 8)
    if r["face_detected"]:
        lines = [
            f"EAR {m['ear']:.3f} (thr {m['ear_threshold']:.3f})  P(closed) {m['p_closed']:.2f}"
            + (f"  CNN {m['p_closed_cnn']:.2f}" if m["p_closed_cnn"] is not None else ""),
            f"MAR {m['mar']:.2f}  yawns(5m) {m['yawns_recent']}  PERCLOS {m['perclos'] * 100:.1f}%  blinks/min {m['blink_rate_per_min']:.0f}",
            f"yaw {m['yaw']:+.0f}  pitch {m['pitch']:+.0f}  roll {m['roll']:+.0f}  head {m['head_direction']}  gaze {m['gaze_direction']}",
            f"fatigue {m['fatigue_score']}  distraction {m['distraction_score']}",
        ]
        for i, line in enumerate(lines):
            y = h - 12 - (len(lines) - 1 - i) * 22
            cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    if r["calibration"]["active"] and r["face_detected"]:
        cv2.putText(frame, f"Calibrating: look ahead, eyes open {r['calibration']['progress'] * 100:.0f}%",
                    (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["CALIBRATING"], 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index or video path")
    args = ap.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"Could not open video source {args.source!r}")

    monitor = DriverMonitor()
    muted, last_beep, fps, t_prev = False, 0.0, 0.0, time.perf_counter()
    is_file = not isinstance(src, int)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            # Video files use their own timeline so results don't depend on processing speed.
            ts = frame_idx / video_fps if is_file else None
            r = monitor.process(frame, ts)
            view = frame if is_file else cv2.flip(frame, 1)
            if not is_file and r["overlay"]:  # mirror overlay coordinates to match the flipped view
                r["overlay"] = {k: [[1 - x, y] for x, y in v] for k, v in r["overlay"].items()}
            draw(view, r)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            cv2.putText(view, f"{fps:.0f} fps", (view.shape[1] - 80, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            if r["status"] == "ALERT" and not muted and now - last_beep > 0.5:
                beep(); last_beep = now
            cv2.imshow("Driver Monitoring System", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                monitor.start_calibration()
            if key == ord("m"):
                muted = not muted
    finally:
        cap.release()
        monitor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
