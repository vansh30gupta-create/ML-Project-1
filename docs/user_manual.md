# SilentSpeak User Manual

## Quick Start
1. Activate `.venv` and run `python main.py`.
2. Select a **Domain Pack** (`General`, `Hospital`, or `Bank`) and **Language** (`English` or `Hindi`).
3. Click **Start Camera**. A green privacy banner confirms processing is 100% offline and in-memory.
4. Stand 0.5–2 m in front of the webcam in good lighting and perform any supported gesture.
5. Watch the high-contrast caption appear and listen to offline spoken audio (toggleable with **Auto-Speak Offline TTS**).

## Bundled Offline Hindi Voices
SilentSpeak includes two Hindi voices in the installer: **Hindi Female (Offline)** and **Hindi Male (Offline)**. They run locally with the bundled ONNX model and do not require a Windows Hindi voice, internet access, or a separate download.

1. Open **Settings -> Voice (Offline Speech)**.
2. Select **Hindi Female (Offline)** or **Hindi Male (Offline)** and click **Test Voice**.
3. With **Auto (Match Active Language)** selected, choosing Hindi as the active language uses the bundled female voice automatically.

Windows voices remain available in the same list. The bundled Hindi voices also use the existing speech rate and volume settings. Model and runtime attribution is included in `THIRD_PARTY_NOTICES.txt`.

## Adding Custom Gestures (Admin Mode)
1. Open the **Collector & Admin** tab and click **Unlock Admin Mode** (on first unlock you will be prompted to set a custom Admin PIN).
2. Start the camera on Tab 1, enter a gesture label (e.g., `Pain`), domain, spoken phrase, and anonymous signer code (`S01`, `S02`).
3. Click **Record 30-Frame Sample** to capture anonymous landmark sequences (`.npy` only — zero video frames are saved).
4. In the developer source build, click **Retrain & Hot-Reload ONNX Model** to retrain and update the live detector (retraining is disabled in the standalone Windows installer).

## Volunteer Consent & Privacy Notice
- Only anonymous numeric landmark coordinates (`(30, 153)` float32 arrays) are stored for training.
- No raw webcam images or video are written to disk or transmitted over any network.
- Optional local SQLite translation logs are **OFF by default** and can be deleted anytime via **Delete All Logs**.
