# SilentSpeak – Real-Time Multimodal Sign Language, Alphabet & Lip-Cue Engine

**Team 90** | GLA University, Mini-Project (CS AIML)  
Vansh Gupta • Shatrudhan Pandey • Anshul Kumar Singh

---

## Overview
**SilentSpeak** is a real-time, 100% offline sign-language-to-text-and-speech desktop engine built for accessibility in hospitals, banks, and public service desks. Using an ordinary laptop webcam on CPU only, it combines:
1. **Dynamic ISL Word/Phrase Recognition** (`silentspeak.onnx`, Residual Dilated 1D-CNN): **36 ISL classes** (`Greetings`, `Places`, `Pronouns`) trained on 757 real ISL videos with 454-dim wrist-relative, shoulder-normalized, and velocity features (**91.22% test accuracy**, **0.35 ms** ONNX CPU latency).
2. **ISL A–Z Fingerspelling** (`silentspeak_alphabet.onnx`, fine-tuned pretrained **MobileNetV3-Small**): **26 classes (A–Z)** trained on 14,347 hand-cropped ISL images for spelling names, account numbers, and custom words.
3. **Google MediaPipe Prebuilt Gesture Recognizer** (`gesture_recognizer.task`): Instant zero-shot support for `Thumb_Up`, `Thumb_Down`, `Open_Palm`, `Closed_Fist`, `Victory`, `Pointing_Up`, and `ILoveYou`.
4. **Lip-Reading & Mouth-Cue Multimodal Stream** (`silentspeak/lip_reader.py` + `silentspeak_lipcue.onnx`): Tracks 40 MediaPipe lip landmarks (`MAR`, lip energy, mouth state) to fuse visual speech cues with signing and supports LRW / LRS2 / LRS3 lip-clip feature extraction.

## Tech Stack
- **Python**: 3.14 (`.venv`)
- **Perception**: OpenCV + MediaPipe Tasks (`HolisticLandmarker` + `GestureRecognizer`)
- **Deep Learning & Inference**: PyTorch + torchvision (`MobileNetV3-Small`) + ONNX + ONNX Runtime (CPU)
- **Dataset & Hub Tooling**: Kaggle API (`kaggle`), Hugging Face Hub (`huggingface_hub`, `datasets`), NumPy, scikit-learn
- **Desktop GUI & Offline TTS**: PyQt6 + `pyttsx3` (non-blocking worker thread, English & Hindi)
- **Local Storage**: SQLite (`MODEL_VERSION`, `GESTURE`, `TRAINING_SAMPLE`, `SESSION`, `TRANSLATION_LOG`, `SETTING`)
- **Quality & CI**: `pytest`, `flake8`, GitHub Actions

## Quick Commands
```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 1. Train dynamic 36-class ISL word model (TCN / CNN-BiGRU / BiLSTM -> ONNX)
python scripts\prepare_dataset.py --aug 4
python scripts\train.py --arch all --epochs 55
python scripts\evaluate.py

# 2. Train pretrained MobileNetV3-Small ISL A-Z fingerspelling model -> ONNX
python scripts\train_alphabet.py --epochs 6 --batch-size 64

# 3. Train Lip-Cue ONNX model (uses data/lip_raw/ if LRW/LRS clips extracted)
python scripts\train_lip_model.py --epochs 25

# 4. Download external datasets via Kaggle API / Hugging Face / LRW adapter
python scripts\download_datasets.py --list-catalog
python scripts\download_datasets.py --kaggle-slug prathumarikeri/indian-sign-language-isl
python scripts\download_datasets.py --hf-dataset dkourem/Multimodal_Greek_Sign_Language_and_Lip_Reading
python scripts\download_datasets.py --prepare-lrw-dir path\to\lrw_clips

# 5. Verify privacy, lint, and run tests
python scripts\verify_privacy.py
flake8 silentspeak scripts tests main.py
pytest

# 6. Launch Desktop GUI
python main.py
```

### Kaggle & LRW/LRS2/LRS3 Notes
- **Kaggle API**: Place your `kaggle.json` in `C:\Users\<user>\.kaggle\kaggle.json` (or set `KAGGLE_USERNAME` & `KAGGLE_KEY`), then run `download_datasets.py --kaggle-slug ...` or use the **Collector, Datasets & Admin** tab.
- **LRW / LRS2 / LRS3**: Official Oxford/BBC lip-reading datasets require institutional license approval (~50–300 GB). Once obtained, pass `--prepare-lrw-dir` to extract 24-dim `(15, 24)` lip-landmark `.npy` sequences and retrain with `train_lip_model.py`.
