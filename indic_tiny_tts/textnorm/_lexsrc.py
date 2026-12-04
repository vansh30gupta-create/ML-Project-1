"""Sha-checked reader of the vendored translit lexicons that keeps the ``source`` column.

``textnorm._translit.core.load_lexicon`` stays the value source of every reading; it drops the source column and
returns ``{}`` for a missing file. This module reads the same ``lexicon/<lang>.tsv.gz`` files, checks each against
``lexicon/MANIFEST.json`` (sha256) on first use, and keeps the source of every entry, so ``textnorm.latin`` can
report the A6 span kind and fail loudly (``LexiconError``) instead of reading with an empty lexicon.

Stdlib only; it does not import ``_translit`` (the lexicon directory is located by path).
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os

LEXICON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_translit", "lexicon")

#: lexicon ``source`` column -> A6 span kind. ``ctrl`` (ctrl + letters, e.g. ctrlc) is an expansion like ``expand``.
SOURCE_KIND = {
    "xlit": "lexicon",
    "cmu": "lexicon",
    "letters": "letters",
    "expand": "expand",
    "ctrl": "expand",
    "override": "override",
    "rules": "rules",
}

_SOURCES: dict = {}
_MANIFEST: dict = {}


class LexiconError(RuntimeError):
    """A lexicon file is missing, does not match MANIFEST.json, or has an unknown source."""

    def __init__(self, lang: str, msg: str):
        super().__init__(f"translit lexicon {lang!r}: {msg}")
        self.lang = lang


def _manifest() -> dict:
    if not _MANIFEST:
        path = os.path.join(LEXICON_DIR, "MANIFEST.json")
        try:
            with open(path, encoding="utf-8") as f:
                _MANIFEST.update(json.load(f))
        except FileNotFoundError:
            raise LexiconError("*", f"{path} is missing") from None
    return _MANIFEST


def read_sources(lang: str) -> dict:
    """``{latin: (native, source)}`` of ``lang``'s lexicon, loaded once and checked against MANIFEST.json.

    Raises ``LexiconError`` when the file is missing, its sha256 or entry count differs from MANIFEST, its header
    version differs from MANIFEST's ``translit_version``, or a row has a source outside ``SOURCE_KIND``.
    Duplicate keys: the last row wins (as in ``core.load_lexicon``).
    """
    got = _SOURCES.get(lang)
    if got is not None:
        return got
    man = _manifest()
    entry = man.get("langs", {}).get(lang)
    if entry is None:
        raise LexiconError(lang, "not listed in MANIFEST.json")
    path = os.path.join(LEXICON_DIR, f"{lang}.tsv.gz")
    try:
        with open(path, "rb") as f:
            data = f.read()
    except FileNotFoundError:
        raise LexiconError(lang, f"{path} is missing") from None
    if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
        raise LexiconError(lang, "sha256 does not match MANIFEST.json")
    out = {}
    with gzip.open(io.BytesIO(data), "rt", encoding="utf-8") as f:
        header = f.readline().rstrip("\n")
        if not header.startswith("#") or header[1:].split("\t", 1)[0] != man.get("translit_version"):
            raise LexiconError(lang, f"header {header!r} does not match {man.get('translit_version')!r}")
        rows = 0
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0] and not parts[0].startswith("#"):
                src = parts[2] if len(parts) >= 3 else ""
                if src not in SOURCE_KIND:
                    raise LexiconError(lang, f"unknown source {src!r} for {parts[0]!r}")
                out[parts[0]] = (parts[1], src)
                rows += 1
    if rows != entry.get("entries"):
        raise LexiconError(lang, f"{rows} entries, MANIFEST.json says {entry.get('entries')}")
    _SOURCES[lang] = out
    return out


def check_lexicon(lang: str) -> None:
    """Presence + sha check of ``lang``'s lexicon; raises ``LexiconError``."""
    read_sources(lang)


def source_of(word: str, lang: str):
    """Raw lexicon source of the lexicon key ``word`` (``"xlit"``, ``"override"``, ...), or None if not a key."""
    hit = read_sources(lang).get(word)
    return None if hit is None else hit[1]


def kind_of(word: str, lang: str):
    """A6 span kind of the lexicon key ``word`` (``SOURCE_KIND``), or None if not a key."""
    src = source_of(word, lang)
    return None if src is None else SOURCE_KIND[src]


def lexicon_sha256(lang: str) -> str:
    """MANIFEST sha256 of ``lang``'s lexicon (for ``SpokenForm.versions``)."""
    entry = _manifest().get("langs", {}).get(lang)
    if entry is None:
        raise LexiconError(lang, "not listed in MANIFEST.json")
    return entry["sha256"]
