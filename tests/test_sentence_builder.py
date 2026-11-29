"""Unit tests for domain phrase packs, compositions, and Hindi support."""

from pathlib import Path
import shutil

from silentspeak.sentence_builder import SentenceBuilder

VOCAB_SRC = Path(__file__).resolve().parent.parent / "data" / "vocabulary.json"


def test_domain_phrases_and_composition(tmp_path: Path) -> None:
    vocab_copy = tmp_path / "vocabulary.json"
    shutil.copy2(VOCAB_SRC, vocab_copy)

    sb = SentenceBuilder(vocab_copy, domain="Hospital", language="en")
    p1 = sb.add_gesture("I")
    assert "help" in p1.lower()
    p2 = sb.add_gesture("Hospital")
    assert "doctor" in p2.lower() and "hospital" in p2.lower()

    sb.set_domain("Bank")
    sb.clear()
    assert "bank" in sb.add_gesture("Bank").lower()


def test_hindi_output_and_custom_registration(tmp_path: Path) -> None:
    vocab_copy = tmp_path / "vocabulary.json"
    shutil.copy2(VOCAB_SRC, vocab_copy)

    sb = SentenceBuilder(vocab_copy, domain="General", language="hi")
    hi_hello = sb.add_gesture("Hello")
    assert "नमस्ते" in hi_hello

    sb.register_custom_gesture("Pain", phrase="I am in pain.", domain="Hospital")
    sb.set_language("en")
    sb.set_domain("Hospital")
    assert sb.add_gesture("Pain") == "I am in pain."
