# Driver Monitoring System

Real-time driver **fatigue** and **distraction** detection from an ordinary webcam, with a live web dashboard.

Built with **Python · OpenCV · MediaPipe Face Mesh · a CNN eye-state classifier · FastAPI**.

![Live dashboard: the driver has kept their head turned for over 2 s, so the distraction alert fires](docs/dashboard.jpg)

<sub>Dashboard running on a test video made from a public-domain portrait: head turned right for 2 s → "Eyes off the road" alert. The trained CNN is active (top right).</sub>

**Eye-state CNN: 97.7% accuracy on people it never saw in training** (MRL Eye Dataset, split by person).

## What it detects

| Feature | How it works |
|---|---|
| **Eye closure** | Eye Aspect Ratio (EAR) from 6 eye landmarks, fused with a CNN that classifies each eye crop as open/closed. The closed threshold is personal: 70% of the driver's own open-eye EAR, measured during calibration. |
| **Microsleep** | Eyes continuously closed for ≥ 1.2 s → critical alert. Blinks (< 0.5 s) are counted, not alerted. |
| **PERCLOS** | Percentage of time the eyes were closed over the last 60 s. ≥ 15% → fatigue warning (the standard drowsiness measure in driver-fatigue research). |
| **Yawning** | Mouth Aspect Ratio (MAR) from the inner lips. Mouth must stay wide open ≥ 0.8 s to count, so talking doesn't trigger it. 3 yawns in 5 min → fatigue warning. |
| **Head pose** | Yaw / pitch / roll from `cv2.solvePnP` on 6 landmarks against a 3D face model. |
| **Gaze direction** | Iris centre position (MediaPipe iris landmarks) between the eye corners → left / right / down / centre. |
| **Distraction** | Head turned, head down or gaze off-road for ≥ 2 s → warning. Short mirror checks are ignored. |
| **Driver not visible** | No face for ≥ 2 s → critical alert. |
| **Real-time alerts** | Dashboard banner + red flashing frame, beeps (Web Audio) and spoken messages; the desktop version beeps through the OS. |

Everything is time-based (seconds, not frame counts), so it behaves the same at 10 or 30 FPS.

### Calibration — why there are no hard-coded "magic" thresholds for the person

People have different eye shapes and cameras are mounted at different angles. For the first 3 seconds the driver looks ahead with eyes open; the system records their open-eye EAR (75th percentile, so blinks don't skew it) and their neutral head yaw/pitch and gaze. Later measurements are relative to that baseline — a camera mounted 35° off to the side doesn't make the driver look permanently distracted (covered by a unit test). Press **Recalibrate** any time.

## Architecture

```
Browser (frontend/)                       Python backend (app/ + driver_monitor/)
┌───────────────────────┐   JPEG frames   ┌──────────────────────────────────────────┐
│ webcam / video file   │ ──WebSocket──►  │ FaceMeshDetector  (MediaPipe, 478 pts)   │
│ overlay, gauges,      │                 │ metrics.py   EAR · MAR · solvePnP · iris │
│ charts, alerts, sound │ ◄──JSON result─ │ EyeStateCNN  (ONNX via OpenCV DNN)       │
└───────────────────────┘                 │ DriverMonitor  calibration + timers +    │
                                          │                PERCLOS + alert cooldowns │
                                          └──────────────────────────────────────────┘
```

* All analysis runs in Python on your machine; the browser only captures frames and draws results. Nothing leaves your computer.
* One frame is in flight at a time, so the frame rate adapts to how fast the backend is.
* The CNN is exported to ONNX and run with OpenCV's DNN module, so the app itself doesn't need PyTorch.

## Quick start

Requires Python 3.9–3.12 and a webcam.

```powershell
git clone https://github.com/vedantmhapsekar06/driver-monitoring-system.git
cd driver-monitoring-system
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**Web dashboard**

```powershell
python -m uvicorn app.server:app --port 8000
```

Open <http://localhost:8000>, click **Start camera**, look ahead for 3 seconds to calibrate. No webcam? Click **Analyse a video file**.

**Desktop window (OpenCV only)**

```powershell
python run_desktop.py            # --source 1 for another camera, or --source clip.mp4
```

Keys: `q` quit · `c` recalibrate · `m` mute.

On first run the MediaPipe face model (`face_landmarker.task`, 3.6 MB) is downloaded automatically into `models/`.

## The CNN eye-state classifier

* **Data:** [MRL Eye Dataset](https://mrl.cs.vsb.cz/eyedataset.html) — 84,898 eye images from 37 people.
* **Split by person:** 26 people train, 6 validate, 5 test. The test score is on people the model never saw, which is what matters for a new driver.
* **Model:** small VGG-style CNN, 32×32 grayscale input, ~0.4 M parameters, < 1 ms per eye on CPU.
* **Robustness:** histogram equalisation plus brightness/contrast/gamma/blur/noise/crop augmentation, because MRL is infrared and a webcam isn't.
* **Fusion:** `P(closed) = 0.5·P_EAR + 0.5·P_CNN` (weight adjustable in the dashboard). Without a trained model the app runs on EAR alone and says so in the header.

### Results

The trained model is included in [`models/eye_cnn.onnx`](models/eye_cnn.onnx) (1.6 MB); full metrics and training history are in [`models/eye_cnn.json`](models/eye_cnn.json).

| Test set: 5 people never seen in training (7,460 eye images) | |
|---|---|
| Accuracy | **97.7%** |
| Closed-eye recall (closed eyes caught) | **98.0%** |
| Closed-eye precision | **97.5%** |
| Closed-eye F1 | **0.977** |
| OpenCV DNN vs PyTorch output difference | 1.2 × 10⁻⁶ (same model) |

![CNN training curves and test confusion matrix](docs/cnn_training.png)

### Train it on Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vedantmhapsekar06/driver-monitoring-system/blob/main/training/train_eye_cnn_colab.ipynb)

The repo already ships a trained model; retrain only if you want to change it.

1. Open the notebook above, choose **Runtime → Change runtime type → T4 GPU**, then **Run all** (~10–15 min).
2. It downloads MRL, trains, checks that OpenCV's ONNX output matches PyTorch, and downloads `eye_cnn.onnx` + `eye_cnn.json`.
3. Put both files in `models/` and restart the app — the header shows **CNN: active**.

Or locally: `pip install -r training/requirements.txt` then `python training/train_eye_cnn.py --data path/to/mrlEyes_2018_01`.

## Tuning

Every threshold lives in [`driver_monitor/config.py`](driver_monitor/config.py) and the most useful ones are adjustable live in the dashboard (**Thresholds** button).

## Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

The tests build synthetic face landmarks with known geometry and check that EAR/MAR/gaze are exact, solvePnP recovers known head angles, and the timing logic behaves: blinks aren't alerts, 1.2 s closures are; talking isn't yawning; mirror checks aren't distraction; PERCLOS, no-face and alert cooldowns work; calibration absorbs a camera mounted off to the side.

## Project layout

```
driver_monitor/   core library: face mesh, metrics, CNN wrapper, temporal detector, config
app/server.py     FastAPI + WebSocket backend, serves the dashboard
frontend/         dashboard (plain HTML/CSS/JS, no build step)
run_desktop.py    OpenCV window version
training/         CNN training script + Colab notebook
tests/            unit tests with synthetic landmarks
```

## Limitations

* A webcam is not an automotive infrared camera: at night, or with sunglasses, eye detection degrades.
* Head pose uses a generic 3D face model, so absolute angles are approximate; calibration makes relative angles reliable.
* This is a portfolio / research project, not a certified safety system.

## License

MIT
