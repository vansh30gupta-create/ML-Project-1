"""Unit tests for ISL A-Z alphabet, lip-cue multimodal fusion, and prebuilt gestures."""

import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from silentspeak.alphabet import (
    AlphabetClassifier,
    FingerspellingBuilder,
    crop_hand_roi,
)
from silentspeak.lip_reader import (
    LIP_FEATURE_DIM,
    LipActivityTracker,
    extract_lip_features,
    fuse_multimodal_confidence,
)
from silentspeak.prebuilt_gestures import PREBUILT_PHRASE_MAP


@pytest.mark.requires_torch
def test_alphabet_onnx_and_fingerspelling(tmp_path: Path) -> None:
    from scripts.train_alphabet import build_mobilenet_v3, export_alphabet_onnx
    classes = ["A", "B", "C"]
    cls_path = tmp_path / "alpha.json"
    cls_path.write_text(json.dumps(classes), encoding="utf-8")

    model = build_mobilenet_v3(num_classes=len(classes), pretrained=False)
    onnx_path = tmp_path / "alpha.onnx"
    export_alphabet_onnx(model, onnx_path, image_size=128)

    clf = AlphabetClassifier(onnx_path, cls_path, image_size=128)
    fake_frame = np.full((240, 240, 3), 128, dtype=np.uint8)
    fake_lms = [SimpleNamespace(x=0.3 + 0.01 * i, y=0.3 + 0.01 * i) for i in range(21)]
    crop = crop_hand_roi(fake_frame, fake_lms)
    assert crop is not None

    letter, conf, probs = clf.predict(crop)
    assert letter in classes
    assert 0.0 <= conf <= 1.0
    assert probs.shape == (len(classes),)

    builder = FingerspellingBuilder(confidence_threshold=0.0, window_size=3, min_votes=2)
    builder.update("A", 0.9)
    emitted = builder.update("A", 0.9)
    assert emitted == "A"
    builder.add_space()
    builder.backspace()
    assert builder.text == "A"


def test_lip_tracker_and_multimodal_fusion() -> None:
    face_lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(468)]
    face_lms[61] = SimpleNamespace(x=0.45, y=0.60, z=0.0)
    face_lms[291] = SimpleNamespace(x=0.55, y=0.60, z=0.0)
    face_lms[13] = SimpleNamespace(x=0.50, y=0.58, z=0.0)
    face_lms[14] = SimpleNamespace(x=0.50, y=0.63, z=0.0)

    feat = extract_lip_features(face_lms)
    assert feat.shape == (LIP_FEATURE_DIM,)

    tracker = LipActivityTracker()
    state = tracker.update(face_lms)
    assert state.face_detected
    assert state.is_articulating

    probs = np.array([0.70, 0.20, 0.10], dtype=np.float32)
    fused = fuse_multimodal_confidence(probs, state, boost=0.05)
    assert fused[0] > probs[0]
    assert np.isclose(np.sum(fused), 1.0)


def test_prebuilt_phrase_coverage() -> None:
    for gesture in ("Thumb_Up", "Thumb_Down", "Open_Palm", "Closed_Fist"):
        assert gesture in PREBUILT_PHRASE_MAP
        assert "Hospital" in PREBUILT_PHRASE_MAP[gesture]["en"]
        assert "Bank" in PREBUILT_PHRASE_MAP[gesture]["hi"]


def test_square_padding_unpad_and_capture_watchdog() -> None:
    from silentspeak.capture import WebcamCapture
    from silentspeak.landmarks import _unpad_landmark_list, pad_to_square_rgb

    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    sq, h, w, side, pad_top, pad_left = pad_to_square_rgb(rgb)
    assert sq.shape == (640, 640, 3)
    assert (h, w, side, pad_top, pad_left) == (480, 640, 640, 80, 0)

    lm_center = [SimpleNamespace(x=0.5, y=0.5, z=0.1)]
    _unpad_landmark_list(lm_center, h, w, side, pad_top, pad_left)
    assert np.isclose(lm_center[0].x, 0.5)
    assert np.isclose(lm_center[0].y, 0.5)

    lm_top_edge = [SimpleNamespace(x=0.0, y=80.0 / 640.0, z=0.0)]
    _unpad_landmark_list(lm_top_edge, h, w, side, pad_top, pad_left)
    assert np.isclose(lm_top_edge[0].x, 0.0)
    assert np.isclose(lm_top_edge[0].y, 0.0)

    cap = WebcamCapture()
    assert not cap.is_opened()
    cap.reset_watchdog()
    assert not cap.is_watchdog_expired()
    cap.close()


def test_offline_tts_multiple_utterances() -> None:
    import time
    from silentspeak.tts import OfflineTTS

    tts = OfflineTTS(enabled=True, rate=220, volume=0.0)
    try:
        tts.speak("First test")
        tts.speak("Second test")
        tts.speak("Third test")
        deadline = time.perf_counter() + 8.0
        while tts._spoken_count < 3 and time.perf_counter() < deadline:
            time.sleep(0.1)
        assert tts._spoken_count == 3
    finally:
        tts.shutdown()


def test_hindi_tts_phonetic_fallback_and_utterances() -> None:
    import time
    from silentspeak.tts import (
        OfflineTTS,
        build_hindi_ssml,
        contains_devanagari,
        devanagari_to_phonetic,
    )

    hindi = "नमस्ते, मुझे अस्पताल का रास्ता बताएं।"
    assert contains_devanagari(hindi)
    assert not contains_devanagari("Hello world")

    phonetic = devanagari_to_phonetic(hindi)
    assert phonetic
    assert not contains_devanagari(phonetic)
    assert "namaste" in phonetic.lower()
    assert "aspataal" in phonetic.lower()

    ssml = build_hindi_ssml(hindi)
    assert ssml.startswith("<speak ")
    assert 'alphabet="ipa"' in ssml
    assert "nəˈməsteː" in ssml
    assert not contains_devanagari(ssml)

    # Fallback transliterates for English SAPI voices, native preserves raw Devanagari
    assert not contains_devanagari(OfflineTTS._prepare_spoken_text(hindi, "hi", False))
    assert OfflineTTS._prepare_spoken_text(hindi, "hi", True) == hindi
    assert OfflineTTS._prepare_spoken_text("Hello world", "en", False) == "Hello world"

    tts = OfflineTTS(enabled=True, rate=220, volume=0.0)
    try:
        tts.set_language("hi")
        tts.speak("नमस्ते, आपसे मिलकर अच्छा लगा।", force=True)
        tts.speak("कृपया मुझे अस्पताल का रास्ता बताएं।", force=True)
        deadline = time.perf_counter() + 8.0
        while tts._spoken_count < 2 and time.perf_counter() < deadline:
            time.sleep(0.1)
        assert tts._spoken_count == 2
    finally:
        tts.shutdown()
