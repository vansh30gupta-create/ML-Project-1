# Changelog

All notable changes to SilentSpeak will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.0] - 2026-12-04

### Added
- Two bundled offline Hindi voices (female and male) using a pinned ONNX model, with voice selection in Settings and no runtime model downloads.
- Standalone Windows 10/11 PyInstaller one-folder distribution (`SilentSpeak.spec`, `scripts/build_windows.ps1`) with multi-size application icon (`silentspeak/assets/app.ico`), Windows version metadata, and console debug variant.
- Offline Inno Setup 6 installer (`packaging/SilentSpeak.iss`, `scripts/build_installer.ps1`) bundling Microsoft Visual C++ 2015-2022 Redistributable (x64) with conditional installation (`PrepareToInstall`) and no internet downloads.
- Release automation (`scripts/make_release.ps1`) generating `dist/installer/SHA256SUMS.txt`.
- Centralized version module (`silentspeak/__version__.py`), frozen-safe path helpers (`silentspeak/paths.py`), offline `--selftest` CLI mode, Windows single-instance mutex (`Local\SilentSpeakSingleInstanceMutex`), and rotating `%APPDATA%\SilentSpeak\logs\app.log`.
- `artifacts/model_info.json` and Settings **About** display (`App 1.2.0 · Model v2`).
- Schema-versioned user settings (`settings_version`) with migration and automatic corrupt-file backup/recovery (`silentspeak/ui_settings.py`).
- Upgrade-safe custom vocabulary (`vocabulary_custom.json`) and custom Sign Directory (`manifest_custom.json`) overlays in `%APPDATA%\SilentSpeak`, plus timestamp-aware model override precedence.
- `LICENSE` (GNU GPL v3.0) and `THIRD_PARTY_NOTICES.txt`.

### Changed
- Standardized deployed word recognition model on Compact CNN-BiGRU (`artifacts/models/silentspeak_v2.onnx`, 36 classes, 90.07% mirrored webcam test accuracy / 86.52% unmirrored test accuracy on 141 held-out samples) and removed silent fallback to legacy `silentspeak.onnx`.
- Missing or unreadable configured models now fail clearly with an error dialog (`QMessageBox.critical`) instead of degrading silently.
- Made `torch` imports lazy in `silentspeak/model.py` so frozen runtime inference runs via ONNX Runtime without PyTorch.
- Disabled in-app **Retrain** button with an explanatory message in frozen builds while preserving `.npy` sample collection in `%APPDATA%\SilentSpeak`.

## [1.0.0] - 2026-12-01

### Added
- Initial offline CPU-only ISL translator combining dynamic 36-word sign recognition, A-Z MobileNetV3-Small fingerspelling, MediaPipe Holistic & prebuilt gestures, lip-cue multimodal fusion, PyQt6 desktop UI, offline SAPI5/pyttsx3 TTS, SQLite local schema, Sign Directory, and PIN-protected Admin collector.
