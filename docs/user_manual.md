# SilentSpeak User Manual

## Quick Start
1. Activate `.venv` and run `python main.py`.
2. Select a **Domain Pack** (`General`, `Hospital`, or `Bank`) and **Language** (`English` or `Hindi`).
3. Click **Start Camera**. A green privacy banner confirms processing is 100% offline and in-memory.
4. Stand 0.5–2 m in front of the webcam in good lighting and perform any supported gesture.
5. Watch the high-contrast caption appear and listen to offline spoken audio (toggleable with **Auto-Speak Offline TTS**).

## Adding Custom Gestures (Admin Mode)
1. Open the **Collector & Admin** tab and click **Unlock Admin Mode** (default PIN: `1234`, configurable in `config.yaml`).
2. Start the camera on Tab 1, enter a gesture label (e.g., `Pain`), domain, spoken phrase, and anonymous signer code (`S01`, `S02`).
3. Click **Record 30-Frame Sample** to capture anonymous landmark sequences (`.npy` only — zero video frames are saved).
4. Click **Retrain & Hot-Reload ONNX Model** to retrain and immediately update the live detector.

## Volunteer Consent & Privacy Notice
- Only anonymous numeric landmark coordinates (`(30, 153)` float32 arrays) are stored for training.
- No raw webcam images or video are written to disk or transmitted over any network.
- Optional local SQLite translation logs are **OFF by default** and can be deleted anytime via **Delete All Logs**.
