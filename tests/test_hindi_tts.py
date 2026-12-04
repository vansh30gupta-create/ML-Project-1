from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from silentspeak.settings_page import _enumerate_local_voices
from silentspeak.tts import OfflineTTS
from silentspeak.tts_voices import (
    AUTO_VOICE_NAME,
    HINDI_MODEL_VOICE_OPTIONS,
    model_voice_for_selection,
)


@pytest.mark.parametrize(
    ("voice_name", "language", "expected"),
    [
        (AUTO_VOICE_NAME, "hi", "female"),
        (AUTO_VOICE_NAME, "en", None),
        ("Hindi Female (Offline)", "en", "female"),
        ("Hindi Male (Offline)", "hi", "male"),
    ],
)
def test_model_voice_selection(voice_name: str, language: str, expected: str | None) -> None:
    assert model_voice_for_selection(voice_name, language) == expected


def test_bundled_hindi_voices_are_listed() -> None:
    voices = _enumerate_local_voices()
    assert {label for label, _ in HINDI_MODEL_VOICE_OPTIONS}.issubset(voices)


@pytest.mark.parametrize(
    ("voice_name", "voice_id"),
    [
        ("Hindi Female (Offline)", "female"),
        ("Hindi Male (Offline)", "male"),
    ],
)
def test_bundled_voice_uses_model_and_configured_playback(
    monkeypatch: pytest.MonkeyPatch,
    voice_name: str,
    voice_id: str,
) -> None:
    sample = np.array([0.5, -0.5], dtype=np.float32)
    synthesized: list[tuple[str, str, float]] = []
    played: list[tuple[np.ndarray, int]] = []

    class FakeModel:
        sample_rate = 24000

        def synthesize(self, text: str, *, voice: str, speed: float) -> np.ndarray:
            synthesized.append((text, voice, speed))
            return sample

    fake_audio = SimpleNamespace(
        play=lambda data, *, samplerate: played.append((data, samplerate)),
        wait=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_audio)

    tts = OfflineTTS.__new__(OfflineTTS)
    tts._headless = False
    tts._language = "hi"
    tts._voice_name = voice_name
    tts._hindi_tts = FakeModel()
    tts._rate = 198
    tts._volume = 0.5

    tts._speak_once("none", None, "नमस्ते")

    assert synthesized == [("नमस्ते", voice_id, 1.2)]
    assert len(played) == 1
    np.testing.assert_allclose(played[0][0], sample * 0.5)
    assert played[0][1] == 24000
