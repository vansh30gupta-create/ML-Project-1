"""Latin -> native-script transliteration for Indic label text (runtime; stdlib only).

``translit(text, lang)`` rewrites only the Latin letter runs of ``text``; native-script text, digits, other
characters and every whitespace character are kept byte-for-byte. Each Latin run is looked up (exact, lower-cased)
in the frozen per-language lexicon; a miss is spelled with English letter names when it looks like an acronym
(no vowel letter, or a single letter), otherwise it goes through the rule-based fallback (``rules.py``).
"""

from __future__ import annotations

import gzip
import os
import re
import unicodedata
from functools import lru_cache

from .letters import LETTERS
from .rules import LANGS, rule_translit

#: bump on ANY change that alters output (lexicon content, rules, letter names, tokenisation)
TRANSLIT_VERSION = "translit-1.2"
SUPPORTED_LANGS = LANGS  # hi mr bn as pa gu or ta te kn ml

LEXICON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lexicon")

#: a Latin run: ASCII letters, optionally joined by single internal apostrophes (ma'am, don't)
_LATIN_RUN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
_HAS_LATIN = re.compile(r"[A-Za-z]")
#: ASCII letters plus the Latin-1 Supplement / Latin Extended-A/B / Latin Extended Additional ranges
_ANY_LATIN = re.compile("[A-Za-z" + chr(0x00C0) + "-" + chr(0x024F) + chr(0x1E00) + "-" + chr(0x1EFF) + "]")
_WS_SPLIT = re.compile(r"(\s+)")
_VOWELS = frozenset("aeiouy")

#: Latin letters that NFKD does not reduce to ASCII (same table as asrnorm)
_LATIN_EXTRA = {
    0x00DF: "ss", 0x00E6: "ae", 0x00C6: "ae", 0x0153: "oe", 0x0152: "oe", 0x00F8: "o", 0x00D8: "o",
    0x0111: "d", 0x0110: "d", 0x0142: "l", 0x0141: "l", 0x0131: "i", 0x00F0: "d", 0x00DE: "th", 0x00FE: "th",
}

_LEX: dict = {}


def _lexicon_path(lang: str) -> str:
    return os.path.join(LEXICON_DIR, f"{lang}.tsv.gz")


def load_lexicon(lang: str) -> dict:
    """Frozen lexicon of ``lang`` (latin -> native), loaded once. Missing file -> empty lexicon."""
    lex = _LEX.get(lang)
    if lex is not None:
        return lex
    lex = {}
    path = _lexicon_path(lang)
    if os.path.exists(path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            header = f.readline().rstrip("\n")
            if not header.startswith("#") or TRANSLIT_VERSION not in header:
                raise RuntimeError(f"lexicon {path} header {header!r} does not match {TRANSLIT_VERSION}")
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2 and parts[0] and not parts[0].startswith("#"):
                    lex[parts[0]] = parts[1]
    _LEX[lang] = lex
    return lex


def spell_letters(word: str, lang: str) -> str:
    """Spell a Latin word with English letter names in native script, joined (atm -> letter names of a,t,m)."""
    table = LETTERS[lang]
    return "".join(table[ord(c) - 97] for c in word if "a" <= c <= "z")


def is_acronym_like(word: str) -> bool:
    """Single letters and words without any vowel letter (a e i o u y), e.g. sbi is NOT, hdfc is."""
    return len(word) == 1 or not (_VOWELS & set(word))


@lru_cache(maxsize=1 << 18)
def _miss(word: str, lang: str) -> tuple:
    """(native, kind) for a lower-case a-z/apostrophe word that is not in the lexicon."""
    bare = word.replace("'", "")
    lex = load_lexicon(lang)
    if bare != word and bare in lex:
        return lex[bare], "lexicon"
    if not bare:
        return "", "fallback"
    if is_acronym_like(bare):
        return spell_letters(bare, lang), "letters"
    return rule_translit(bare, lang), "fallback"


def _ascii_latin(token: str) -> str:
    """Fold accented / non-ASCII Latin letters to ASCII; other characters unchanged."""
    out = []
    for ch in token:
        if ch.isascii():
            out.append(ch)
            continue
        if ch.isalpha() and "LATIN" in unicodedata.name(ch, ""):
            extra = _LATIN_EXTRA.get(ord(ch))
            if extra is not None:
                out.append(extra)
            else:
                base = "".join(c for c in unicodedata.normalize("NFKD", ch) if c.isascii())
                out.append(base if base else ch)
        else:
            out.append(ch)
    return "".join(out)


def _word(run: str, lang: str, stats) -> str:
    """Transliterate one Latin run (letters and internal apostrophes)."""
    w = run.lower()
    lex = load_lexicon(lang)
    hit = lex.get(w)
    if hit is not None:
        kind = "lexicon"
    else:
        hit, kind = _miss(w, lang)
    if stats is not None:
        stats[kind] += 1
    return hit


#: a token that is one Latin run glued to one non-ASCII run (either order), e.g. a gloss ``fileఫైల్`` / ``एकोecho``
_GLOSS = re.compile(r"^(?:([A-Za-z]+(?:'[A-Za-z]+)*)([^\x00-\x7f]+)|([^\x00-\x7f]+)([A-Za-z]+(?:'[A-Za-z]+)*))$")


def _token(tok: str, lang: str, stats) -> str:
    if not tok.isascii():
        tok = _ascii_latin(tok)
    if not _HAS_LATIN.search(tok):
        return tok
    m = _GLOSS.match(tok)
    if m:  # translit-1.1: a native gloss of the Latin word is kept once (fileఫైల్ -> ఫైల్, not ఫైల్ఫైల్)
        latin, native = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
        out = _word(latin, lang, stats)
        return native if out == native else (out + native if m.group(1) else native + out)
    return _LATIN_RUN.sub(lambda m: _word(m.group(0), lang, stats), tok)


def translit(text, lang: str, return_stats: bool = False):
    """Transliterate the Latin words of ``text`` into ``lang``'s script.

    Only Latin letter runs change; everything else (native text, digits, punctuation, whitespace) is kept as is.
    Mixed tokens are split at script boundaries (``tutorialX`` -> native(tutorial) + X). ``lang`` outside
    ``SUPPORTED_LANGS`` (e.g. ``en``) or a non-string ``text`` returns the input unchanged.
    With ``return_stats=True`` returns ``(text, stats)``; stats counts Latin runs by how they were resolved:
    ``lexicon``, ``letters`` (acronym spelled with letter names), ``fallback`` (rules).
    """
    stats = {"lexicon": 0, "letters": 0, "fallback": 0} if return_stats else None
    if not isinstance(text, str) or lang not in SUPPORTED_LANGS or not text:
        out = text
    else:
        lex = load_lexicon(lang)
        parts = _WS_SPLIT.split(text)
        for i in range(0, len(parts), 2):  # even indices are tokens, odd ones the whitespace between them
            tok = parts[i]
            if not tok:
                continue
            hit = lex.get(tok)
            if hit is not None:  # fast path: whole token is a lexicon key (already lower-case a-z)
                parts[i] = hit
                if stats is not None:
                    stats["lexicon"] += 1
            elif not _ANY_LATIN.search(tok):
                continue
            else:
                parts[i] = _token(tok, lang, stats)
        out = "".join(parts)
    return (out, stats) if return_stats else out


def translit_word(word: str, lang: str) -> str:
    """Transliterate a single word (same rules as ``translit``)."""
    return translit(word, lang)


def coverage(text, lang: str) -> dict:
    """Counts of Latin runs in ``text`` resolved by lexicon / letters / fallback (plus ``total``)."""
    _, st = translit(text, lang, return_stats=True)
    st["total"] = sum(st.values())
    return st
