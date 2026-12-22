# models/

* `face_landmarker.task` - MediaPipe face model, downloaded automatically on first run (not committed).
* `eye_cnn.onnx` + `eye_cnn.json` - the trained eye-state CNN. Produce them with `training/train_eye_cnn_colab.ipynb` and drop them here; the app picks them up on restart.
