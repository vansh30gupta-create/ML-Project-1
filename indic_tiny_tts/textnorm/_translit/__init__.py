"""Latin -> native-script transliteration for the tiny Indic ASR labels (see README.md)."""

from .core import (  # noqa: F401
    LEXICON_DIR, SUPPORTED_LANGS, TRANSLIT_VERSION, coverage, is_acronym_like, load_lexicon, spell_letters,
    translit, translit_word,
)
