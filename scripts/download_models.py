"""Download the MediaPipe Face Landmarker model (~3.6 MB) into models/.

The app also does this automatically on first run; this script is for
pre-fetching (e.g. before going offline).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from driver_monitor.face_mesh import MODEL_PATH, download_model  # noqa: E402

if __name__ == "__main__":
    if MODEL_PATH.exists():
        print(f"Already present: {MODEL_PATH}")
    else:
        download_model()
        print(f"Saved {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")
