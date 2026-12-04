"""Romanised Indic -> native script, word by word (opt-in; stdlib only, never raises).

``to_native(text, lang) -> str`` rewrites the romanised Indic words of ``text`` (``mujhe kal ghar jaana hai``) in
the native script of ``lang`` before the inference cleaner reads it. It is OFF unless a caller asks for it:
``normalize_for_inference(text, lang, latin="read", romanised="native")`` or the model config
``"frontend": {..., "romanised": "native"}``. With the option off nothing here is imported or run.

What is converted
    Only lines (``\\n``-separated) whose ``textnorm.script_report`` status is ``romanised_input``; any other line
    (native, code-mixed native, English) is returned byte for byte. Inside such a line a word is a run of ASCII
    letters not glued to a digit, an apostrophe, ``@``, ``_``, a hyphen or a dotted continuation (URLs, e-mails,
    ``Wi-Fi``, ``don't`` stay). A word is replaced when its lower-case form is a key of the per-language table
    (``_data/romanised/<lang>.tsv.gz``) and it is none of:
      * an ALL-CAPS word of 2+ letters (an acronym: the Latin reader spells it);
      * a key of the language's own translit lexicon, or an English word entry of the hi translit lexicon (the
        words the Latin reader already reads as English; ``main``, ``computer``): they are read as before.
    Everything else (numbers, punctuation, unknown words) is left to the cleaner and the Latin reader as before.
    Only the TTS text changes: ASR labels (``textnorm.latin.spoken_form(...).label_text``) stay the translit ones.

Tables
    ``_data/romanised/<lang>.tsv.gz``: header ``#<ROMANISED_VERSION>\\troman\\tnative``, then one ``roman<TAB>native``
    row per word (the most frequent romanised spellings of the most frequent native words; built offline from the
    Dakshina dataset, CC BY-SA 4.0, see ``_data/romanised/NOTICE``). ``ROMANISED_LANGS``: the languages with a
    table; any other language is returned unchanged.
"""
from __future__ import annotations

import gzip
import os
import re

ROMANISED_VERSION = "rom-native-1.0"
#: languages with a shipped table (each passed a test-sentence check: see _data/romanised/NOTICE)
ROMANISED_LANGS = ("bn", "gu", "hi", "kn", "ml", "mr", "pa", "ta", "te")
ROMANISED_MODES = ("native",)
TABLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_data", "romanised")

#: an ASCII-letter word not glued to digits, apostrophes, @ _ - or a dotted continuation (URL / e-mail / initials)
_WORD = re.compile(r"(?<![A-Za-z0-9'@_\-.])[A-Za-z]+(?![A-Za-z0-9'@_\-]|\.[A-Za-z0-9])")
_TABLES: dict = {}


def load_table(lang: str) -> dict:
    """roman -> native table of ``lang`` (loaded once; ``{}`` for a language without a table, or when the file cannot
    be read or has another version header: that result is cached too, so a broken file is tried once, not per call)."""
    tab = _TABLES.get(lang)
    if tab is not None:
        return tab
    tab = {}
    path = os.path.join(TABLE_DIR, f"{lang}.tsv.gz")
    if lang in ROMANISED_LANGS and os.path.exists(path):
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                header = f.readline().rstrip("\n")
                if not header.startswith("#" + ROMANISED_VERSION):
                    raise ValueError(f"romanised table {lang}: header {header!r} is not {ROMANISED_VERSION}")
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) == 2 and parts[0] and parts[1]:
                        tab[parts[0]] = parts[1]
        except (OSError, EOFError, UnicodeDecodeError, ValueError):
            tab = {}  # the option then leaves the text unchanged
    _TABLES[lang] = tab
    return tab


def _read_as_english(key: str, lang: str) -> bool:
    """``key`` is read by the Latin reader from a translit lexicon (the language's own, or a word of the hi one)."""
    from ._translit import core as _tc

    if key in _tc.load_lexicon(lang):
        return True
    hit = _tc.load_lexicon("hi").get(key)
    return hit is not None and hit != _tc.spell_letters(key, "hi")


def _convert_line(line: str, lang: str, tab: dict) -> str:
    def sub(m):
        word = m.group(0)
        if len(word) >= 2 and word.isupper():
            return word
        key = word.lower()
        native = tab.get(key)
        if native is None or _read_as_english(key, lang):
            return word
        return native

    return _WORD.sub(sub, line)


def to_native(text: str, lang: str) -> str:
    """``text`` with the romanised Indic words of its ``romanised_input`` lines in native script (see the module
    docstring). Any other line, language or input is returned unchanged; never raises."""
    try:
        if not isinstance(text, str) or lang not in ROMANISED_LANGS:
            return text
        tab = load_table(lang)
        if not tab:
            return text
        from .script import script_report

        out = []
        for line in text.splitlines(keepends=True):
            if script_report(line, lang)["status"] == "romanised_input":
                line = _convert_line(line, lang, tab)
            out.append(line)
        return "".join(out)
    except Exception:  # an opt-in reading aid must never break synthesis
        return text
