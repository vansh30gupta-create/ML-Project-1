# SilentSpeak Architecture & Operational Runbooks

## 1. Layered Architecture
- **Input Layer (`silentspeak/capture.py`)**: OpenCV webcam stream (720p, 30 FPS) processed strictly in memory; horizontal mirror flip and 3-second watchdog timer.
- **Perception Layer (`silentspeak/landmarks.py`)**: MediaPipe Holistic Landmarker (`holistic_landmarker.task`) extracting 9 upper-body pose landmarks (27 floats), 21 left-hand landmarks (63 floats), 21 right-hand landmarks (63 floats) = 153 raw spatial features, plus face subset landmarks as secondary cues.
- **Intelligence Layer (`silentspeak/features.py`, `silentspeak/model.py`, `silentspeak/postprocess.py`, `silentspeak/sentence_builder.py`)**:
  - Anatomical shoulder normalization (midpoint + shoulder width)
  - Wrist-relative palm-scaled hand normalization
  - Geometric fingertip & hand-to-body distance descriptors + inter-frame velocities (454 engineered features/frame)
  - 30-frame sliding window evaluated via ONNX Runtime (`silentspeak_v2.onnx`, Compact CNN-BiGRU) on CPU
  - Confidence + margin gating, majority-vote temporal smoothing, and cooldown debounce
  - Domain phrase packs (`General`, `Hospital`, `Bank`) and multi-sign phrase composition (English & Hindi)
- **Output Layer (`silentspeak/ui.py`, `silentspeak/tts.py`)**: PyQt6 desktop GUI with high-contrast live captions, adjustable offline `pyttsx3` voice speed/volume, metrics panel, and PIN-protected Admin Collector.
- **Local Storage (`silentspeak/database.py`)**: SQLite ER schema (`MODEL_VERSION`, `GESTURE`, `TRAINING_SAMPLE`, `SESSION`, `TRANSLATION_LOG`, `SETTING`). Logging is **disabled by default**.

## 2. Operational Runbooks (Section 15.4)
- **Low FPS (< 15 FPS for 10 s)**: Close background applications, reduce camera resolution in `config.yaml` (`640x480`), or increase `inference.frame_skip` to `2`.
- **High Latency (> 400 ms)**: Ensure TTS runs asynchronously, verify `CPUExecutionProvider` ONNX model is loaded, or set `inference.frame_skip: 2`.
- **Low Confidence (< 0.60 mean over 20 frames)**: Improve front lighting, position signer 0.5–2.0 m from the webcam, or collect additional signer samples in the Admin tab.
- **Camera Not Found (> 3 s watchdog)**: Check Windows camera permissions, adjust `camera.index` in `config.yaml`, and restart the application.
