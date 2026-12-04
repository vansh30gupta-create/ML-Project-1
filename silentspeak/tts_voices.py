"""Shared labels and selection logic for bundled offline TTS voices."""

AUTO_VOICE_NAME = "Auto (Match Active Language)"

HINDI_MODEL_VOICE_OPTIONS = (
    ("Hindi Female (Offline)", "female"),
    ("Hindi Male (Offline)", "male"),
)
HINDI_MODEL_VOICE_IDS = dict(HINDI_MODEL_VOICE_OPTIONS)
HINDI_MODEL_VOICE_NAMES = tuple(label for label, _ in HINDI_MODEL_VOICE_OPTIONS)


def model_voice_for_selection(voice_name: str, language: str) -> str | None:
    """Resolve a selected bundled Hindi voice, or Auto when the active language is Hindi."""
    if voice_name in HINDI_MODEL_VOICE_IDS:
        return HINDI_MODEL_VOICE_IDS[voice_name]
    if voice_name == AUTO_VOICE_NAME and language == "hi":
        return "female"
    return None
