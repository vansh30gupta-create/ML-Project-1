"""Project-owned tables of the latin-read-1.2 caps rule (``textnorm.latin``, TTS side only; labels stay translit).

The tables are versioned data: ``textnorm/_data/caps_words.tsv`` (``# version:`` header, one source per row; format in
its header). This module loads it with the stdlib only and keeps the names (and dict shapes) other code uses.

An ALL-CAPS Latin run of 2-6 letters (``BAPS``, ``OCR``; plural ``PDFs``) is read as spaced letter names, except
(latin-read-1.3b: an unlisted pronounceable run of 4-6 letters keeps translit's word reading, see ``textnorm.latin``):

``KEEP_AS_WORD``
    acronyms that Indian speakers say as a word. ``key: (lexicon keys, respelling, langs without lexicon use)``.
    The reading of a language is the vendored translit lexicon value of the first lexicon key that hits (and is not
    the letter spelling), else the respelling read by translit's rules (``textnorm._translit.rules``); ``+`` in a
    respelling glues two pieces as one consonant cluster (``em+s``: the rules alone would write an anusvara for m
    before s).
``KEEP_AS_WORD_NATIVE``
    ``key: {lang: native reading}``: a documented common spelling that neither the lexicon nor the rules give
    (ta SEBI); wins over ``KEEP_AS_WORD`` for that language.
``TTS_LETTER_NAMES``
    ``lang: {letter: name}``: TTS-side letter names that replace the vendored translit letter table
    (``textnorm._translit.letters``, unchanged; labels keep it) where the common written form of initialisms in
    the language differs (te long vowels: TV, OTT, BJP).
``HYPHEN_WORDS``
    hyphenated Latin words read as the joined lexicon word (``Wi-Fi`` -> ``wifi``), when that lexicon key exists.
``HYPHEN_PART_RESPELL``
    ``(first, second)`` part of a hyphenated Latin word -> (respelling of the second part read by translit's rules,
    languages): ``CRISPR-Cas9``: hi reads ``Cas`` from ``kais``.
``LEXICON_TTS``
    ``lang: {lowercase Latin word: reading}``: the TTS-side reading of a word whose vendored translit lexicon value
    stays the label (``wifi``: one word in the lexicon, two words in the common written form ``वाई-फ़ाई``). Used wherever
    the lexicon value of the word is read (``Wi-Fi``, ``WiFi``, ``wifi``, ``WIFI``).
    v1.4 (hi): ``isbn`` (the lexicon value is a mistyped letter spelling: read as the letter names in every case) and the
    garbled lexicon readings of ``bias`` / ``arcs`` / ``pity`` / ``obey`` / ``wavy`` (read as the English words).
    Since latin-read-1.4 the hi English-word rows (the TTS reading of English words and names that the hi lexicon
    lacks, reads by the rules fallback or reads with an unattested spelling) live in their own data file
    ``textnorm/_data/lexicon_tts_hi.tsv`` (same format, ``lexicon_tts`` rows only; ``EXTRA_FILES``). They apply to
    words read by the rules fallback too (``textnorm.latin._tts_of`` is used for every word reading).
``SPLIT_WORDS``
    (6.2, B2) lower / mixed case compounds read as their parts (``pincode`` -> ``pin`` + ``code``).
``SPELL_LETTERS``
    caps acronyms of 4-6 letters that are always spelled (TTS side only): (1) keys whose vendored hi lexicon entry is a
    mistyped letter spelling (``isbn`` -> the names of I S B and the bare consonant n): without this table the
    "4+ letters + lexicon word" test takes them for English words and keeps the garbled reading; (2) since
    latin-read-1.3b, pronounceable acronyms that people say letter by letter (``BAPS``, ``IDBI``): without this
    table the pronounceability rule (``textnorm.latin._pronounceable``) would read them as a word.
    v1.4: initialisms said letter by letter that the lexicon or the rules read as a rough word (``AIBE``, ``IBAN``,
    ``UEFI``) or as joined letters (``MSEC``, ``DSUM``), and ``NAAC`` (stated explicitly).

Shipped with textnorm (``tts.release.build_hf.TEXTNORM_SHIP`` has ``*.tsv``; the Space vendors and bundles all of
textnorm).
"""
from __future__ import annotations

import os
import unicodedata

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_data", "caps_words.tsv")
#: further data files of ``lexicon_tts`` rows only (same format, no version header), loaded after ``DATA_FILE``
EXTRA_FILES = (os.path.join(os.path.dirname(os.path.abspath(__file__)), "_data", "lexicon_tts_hi.tsv"),)
_TABLES = ("keep_as_word", "keep_as_word_native", "letter_name_tts", "hyphen_word", "hyphen_part", "split_word",
           "spell_letters", "lexicon_tts")
#: languages of the per-language tables (== ``textnorm.latin.READ_LANGS``; a test checks it)
_LANGS = ("as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te")


def _list(field: str) -> tuple:
    return () if field == "-" else tuple(x for x in field.split(",") if x)


def load(path: str = DATA_FILE, extra: tuple = ()) -> dict:
    """Parse the data file (and the ``extra`` files: ``lexicon_tts`` rows only) into the module tables. Raises
    ValueError on a malformed row or a key in two files (a build error, caught by the tests; the files are fixed
    data, never user input)."""
    out = {"version": None, "keep_as_word": {}, "keep_as_word_native": {}, "letter_name_tts": {},
           "hyphen_word": {}, "hyphen_part": {}, "split_word": {}, "spell_letters": {},
           "lexicon_tts": {}}
    _read(path, out, _TABLES, main=True)
    for p in extra:
        _read(p, out, ("lexicon_tts",), main=False)
    both = set(out["spell_letters"]) & set(out["keep_as_word"])
    if both:
        raise ValueError(f"{path}: keys both in spell_letters and keep_as_word: {sorted(both)}")
    stray = set(out["keep_as_word_native"]) - set(out["keep_as_word"])
    if stray:
        raise ValueError(f"{path}: keep_as_word_native keys not in keep_as_word: {sorted(stray)}")
    if not out["version"]:
        raise ValueError(f"{path}: missing '# version:' header")
    return out


def _read(path: str, out: dict, tables: tuple, main: bool) -> None:
    """Add the rows of one data file to ``out`` (only rows of ``tables``; the version header only from the main file)."""
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if main and line.startswith("# version:"):
                out["version"] = line.split(":", 1)[1].strip()
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) != 6 or cols[0] not in tables or not all(c and c.strip() == c for c in cols):
                raise ValueError(f"{path}:{n}: expected 6 non-empty TAB-separated columns, table in {tables}")
            if unicodedata.normalize("NFC", line) != line:
                raise ValueError(f"{path}:{n}: not NFC")
            table, a, b, c, d, _source = cols
            if table == "keep_as_word":
                key, val, tab = a, (_list(b), c, _list(d)), out[table]
            elif table == "keep_as_word_native":
                key, val, tab = b, c, out[table].setdefault(a, {})
            elif table == "letter_name_tts":
                if len(b) != 1 or not "a" <= b <= "z":
                    raise ValueError(f"{path}:{n}: letter must be one of a-z")
                if a not in _LANGS or c == "-":
                    raise ValueError(f"{path}:{n}: letter_name_tts needs a language of {_LANGS} and a reading")
                key, val, tab = b, c, out[table].setdefault(a, {})
            elif table == "hyphen_word":
                key, val, tab = a, b, out[table]
            elif table == "hyphen_part":
                key, val, tab = (a, b), (c, _list(d)), out[table]
            elif table == "lexicon_tts":
                if not (a.isascii() and a.isalpha() and a.islower()):
                    raise ValueError(f"{path}:{n}: lexicon_tts key must be lowercase a-z")
                if b not in _LANGS or c == "-":
                    raise ValueError(f"{path}:{n}: lexicon_tts needs a language of {_LANGS} and a reading")
                key, val, tab = a, c, out[table].setdefault(b, {})
            elif table == "spell_letters":
                if not (4 <= len(a) <= 6 and a.isascii() and a.isalpha() and a.isupper()):
                    raise ValueError(f"{path}:{n}: spell_letters key must be 4-6 capitals A-Z")
                key, val, tab = a, True, out[table]
            else:
                key, val, tab = a, _list(b), out[table]
            if key in tab:
                raise ValueError(f"{path}:{n}: duplicate {table} entry {key!r}")
            tab[key] = val


_D = load(DATA_FILE, EXTRA_FILES)
#: version string of the data file (``# version:`` header)
DATA_VERSION = _D["version"]
#: key: (lexicon keys, respelling, no-lexicon langs)
KEEP_AS_WORD = _D["keep_as_word"]
#: key: {lang: native reading}
KEEP_AS_WORD_NATIVE = _D["keep_as_word_native"]
#: lang: {letter: TTS letter name}
TTS_LETTER_NAMES = _D["letter_name_tts"]
#: hyphenated spelling -> lexicon key of the joined word (used only when the key is in the language's lexicon)
HYPHEN_WORDS = _D["hyphen_word"]
#: (first, second) -> (respelling of the second part, languages)
HYPHEN_PART_RESPELL = _D["hyphen_part"]
#: lang: {lowercase word: TTS reading that replaces its lexicon value (label unchanged)}
LEXICON_TTS = _D["lexicon_tts"]
#: lower-cased Latin word -> its parts, each read by translit (label unchanged); only where no caller override applies
SPLIT_WORDS = _D["split_word"]
#: caps acronyms (4-6 letters) always spelled: hi lexicon letter-spelling typos and pronounceable letter-by-letter acronyms
SPELL_LETTERS = frozenset(_D["spell_letters"])
del _D
