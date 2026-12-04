"""The ``latin-v1`` reading of Latin-script runs for the 11 Indic character models.

A deterministic letter-to-sound approximation: no lexicon, stdlib + ``textnorm`` only. It is the Hindi reader
``hi-latin-v1`` (the staged hi-latin-v1 reader of the hi 0.2.0 package) generalised to every
Indic language: the tokeniser, the English-spelling unit machine and the spell rule are shared, and only the
rendering of the abstract units is per language (a frozen :class:`ScriptTable`). For ``hi`` the output is byte for
byte the output of the staged hi-latin-v1 reader (golden test ``tests/textnorm/data/hi_latin_v1_golden.json``).

``read_latin(text, lang)`` runs AFTER the cleaner, on text whose digits are already words ("5G" arrives as
"पाँच G"); text without a Latin letter is returned unchanged (the same string object). Steps:
  1. "http(s)://" is dropped; dotted initials ("U.S.A.", "e.g.") are spelled letter by letter (dots dropped).
  2. URL / e-mail chains ``word([./@]word)+``: the separators become the table's separator words
     (hi: डॉट, एट, स्लैश; the other languages: translit-1.2's readings of "dot", "at", "slash", frozen here).
  3. Accents are removed (NFKD), an apostrophe inside a word is dropped, a hyphen between Latin words splits it,
     case-mixed words split at case changes ("iPhone" -> "i" + "Phone").
  4. SPELL with the letter names of ``textnorm`` inference mode (``LETTERS[lang]``) when the piece is a single
     letter, ALL CAPS of 2-4 letters, or has no vowel letter (kg, TV, HTML).
  5. Otherwise TRANSLITERATE the lower-cased piece: the unit machine emits ``("C", key)`` consonants,
     ``("V", key)`` vowels and ``("N",)`` nasals; the language's table renders them (cluster joiner, matra vs
     independent vowel, word-final policy, nasal sign). The spelling rules are those of the staged hi-latin-v1 reader.

Every table value is built from code points with ``chr()`` (project rule) and checked by the tests to lie in the
language's released vocabulary and to be a ``normalize_for_chars`` fixpoint. Limits: English spelling is
irregular, so this is an approximation ("get" -> जेट, "the" -> थी), and 2-4 letter ALL-CAPS words are always
spelled ("NASA" -> एन ए एस ए). Readings for the 10 non-hi languages have not been checked by native speakers.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from . import _inference_tables, core

LATIN_V1_VERSION = "latin-v1"
LATIN_V1_LANGS = ("as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te")


def _s(*cps: int) -> str:
    return "".join(chr(cp) for cp in cps)


# ------------------------------------------------------------------------------------------------ script tables
@dataclass(frozen=True)
class ScriptTable:
    """How one language renders the units of the shared machine. Immutable (mappings are read-only views)."""

    lang: str
    letters: tuple                      # A..Z letter names (textnorm inference LETTERS[lang])
    cons: Mapping[str, str]             # consonant key -> letter(s)
    cons_medial: Mapping[str, str]      # consonant key -> letter used when not word-initial (ta n = ன)
    vowels: Mapping[str, tuple]         # vowel key -> (independent form, sign after a consonant; "" = inherent)
    bare_tail: Mapping[str, str]        # vowel key -> key of the consonant its value ends with, left bare (OY = ..y)
    joiner: str                         # put between two consonants of a cluster (virama, or "" for pa)
    join_before: Mapping[str, str]      # consonant key -> joiner used before it instead (pa: virama before r)
    no_join_before: frozenset           # consonant keys never joined to the previous consonant
    glide_sign: Mapping[str, str]       # consonant key -> vowel sign used after a bare consonant; the next vowel is
                                        # then written independent (bn w: কুইন, টুইটার)
    coda_cons: Mapping[str, str]        # consonant key -> letter used after a vowel and before a consonant, with no
                                        # joiner (ml chillus ർ ൾ: ഇന്റർനെറ്റ്-type codas)
    initial_cons: Mapping[str, str]     # consonant key -> letter(s) used word-initially before a vowel (bn/as y)
    final: str                          # appended to a word-final bare consonant ("" = left bare)
    final_cons: Mapping[str, str]       # consonant key -> replacement when word-final after a vowel (ml chillus)
    nasal: str                          # unit N (ng / nk after a vowel)
    nasal_after: Mapping[str, str]      # previous vowel key -> nasal used instead (pa tippi)
    drop_final_ng: bool                 # word-final "ng": the nasal sign alone, no g (bn শপিং, ta கிங்)
    sep: Mapping[str, str]              # "." "@" "/" -> word


CONS_KEYS = ("k", "kh", "g", "gh", "ch", "j", "z", "t", "d", "th", "dh", "n", "p", "f", "ph", "b", "m", "y", "r",
             "l", "v", "w", "wh", "sh", "s", "h")
VOWEL_KEYS = ("A", "E", "I", "O", "SCHWA", "EE", "OO", "OW", "AI", "OH", "AY", "AW", "OY", "EW", "Y_AI")

# Devanagari values = the constants of the staged hi-latin-v1 reader (as code points).
_DEV_CONS = {
    "k": (0x0915,), "kh": (0x0916,), "g": (0x0917,), "gh": (0x0917,), "ch": (0x091A,), "j": (0x091C,),
    "z": (0x091C, 0x093C), "t": (0x091F,), "d": (0x0921,), "th": (0x0925,), "dh": (0x0927,), "n": (0x0928,),
    "p": (0x092A,), "f": (0x092B,), "ph": (0x092B,), "b": (0x092C,), "m": (0x092E,), "y": (0x092F,),
    "r": (0x0930,), "l": (0x0932,), "v": (0x0935,), "w": (0x0935,), "wh": (0x0935,), "sh": (0x0936,),
    "s": (0x0938,), "h": (0x0939,),
}
_DEV_VOWELS = {
    "A": ((0x0905,), (0x093E,)),
    "E": ((0x090F,), (0x0947,)),
    "I": ((0x0907,), (0x093F,)),
    "O": ((0x0911,), (0x0949,)),
    "SCHWA": ((0x0905,), ()),
    "EE": ((0x0908,), (0x0940,)),
    "OO": ((0x090A,), (0x0942,)),
    "OW": ((0x0906, 0x0909), (0x093E, 0x0909)),
    "AI": ((0x0906, 0x0907), (0x093E, 0x0907)),
    "OH": ((0x0913,), (0x094B,)),
    "AY": ((0x090F,), (0x0947,)),
    "AW": ((0x0911,), (0x0949,)),
    "OY": ((0x0911, 0x092F), (0x0949, 0x092F)),
    "EW": ((0x092F, 0x0942), (0x094D, 0x092F, 0x0942)),
    "Y_AI": ((0x0906, 0x0908), (0x093E, 0x0908)),
}
_DEV_VIRAMA = 0x094D
_DEV_ANUSVARA = 0x0902
_HI_SEP = {".": (0x0921, 0x0949, 0x091F), "@": (0x090F, 0x091F), "/": (0x0938, 0x094D, 0x0932, 0x0948, 0x0936)}

#: Start of each script's block; the Indic blocks are ISCII-parallel to Devanagari (0x0900).
_BLOCK = {"hi": 0x0900, "mr": 0x0900, "bn": 0x0980, "as": 0x0980, "pa": 0x0A00, "gu": 0x0A80, "or": 0x0B00,
          "ta": 0x0B80, "te": 0x0C00, "kn": 0x0C80, "ml": 0x0D00}

#: Separator words of the 10 non-hi languages: translit-1.2 ``translit_word`` of
#: "dot", "at", "slash", frozen as code points (latin_v1 never imports the translit package).
_SEP_TRANSLIT = {
    "mr": ((0x0921, 0x0949, 0x091F), (0x090D, 0x091F), (0x0938, 0x094D, 0x0932, 0x0945, 0x0936)),
    "gu": ((0x0AA1, 0x0ACB, 0x0A9F), (0x0A8F, 0x0A9F), (0x0AB8, 0x0ACD, 0x0AB2, 0x0AC7, 0x0AB6)),
    "pa": ((0x0A21, 0x0A3E, 0x0A1F), (0x0A10, 0x0A1F), (0x0A38, 0x0A32, 0x0A48, 0x0A38, 0x0A3C)),
    "bn": ((0x09A1, 0x099F), (0x0985, 0x09CD, 0x09AF, 0x09BE, 0x099F),
           (0x09B8, 0x09CD, 0x09B2, 0x09CD, 0x09AF, 0x09BE, 0x09B6)),
    "as": ((0x09A1, 0x099F), (0x098F, 0x099F), (0x09B6, 0x09CD, 0x09B2, 0x09C7, 0x099A)),
    "or": ((0x0B21, 0x0B1F, 0x0B4D), (0x0B06, 0x0B1F, 0x0B4D), (0x0B38, 0x0B4D, 0x0B32, 0x0B36)),
    "ta": ((0x0B9F, 0x0BBE, 0x0B9F, 0x0BCD), (0x0B85, 0x0B9F, 0x0BCD),
           (0x0BB8, 0x0BCD, 0x0BB2, 0x0BBE, 0x0BB7, 0x0BCD)),
    "te": ((0x0C21, 0x0C3E, 0x0C1F, 0x0C4D), (0x0C05, 0x0C1F, 0x0C4D), (0x0C38, 0x0C4D, 0x0C32, 0x0C36, 0x0C4D)),
    "kn": ((0x0CA1, 0x0CBE, 0x0C9F, 0x0CCD), (0x0C85, 0x0C9F, 0x0CCD), (0x0CB8, 0x0CCD, 0x0CB2, 0x0CB6, 0x0CCD)),
    "ml": ((0x0D21, 0x0D4B, 0x0D1F, 0x0D4D, 0x0D1F, 0x0D4D), (0x0D06, 0x0D31, 0x0D4D, 0x0D31, 0x0D4D),
           (0x0D38, 0x0D4D, 0x0D32, 0x0D3E, 0x0D37, 0x0D4D)),
}

# Per-language overrides, as Devanagari-relative code points (shifted to the script's block) unless noted.
# Consonants (keys with no letter in the script, or another conventional letter).
_CONS_OVR = {
    "pa": {"sh": (0x0938, 0x093C), "z": (0x091C, 0x093C), "f": (0x092B, 0x093C)},   # ਸ਼ ਜ਼ ਫ਼ (decomposed = NFC)
    "bn": {"y": (0x092F, 0x093C), "v": (0x092D,), "z": (0x091C,),                   # য় ভ জ
           "w": (0x0913, 0x092F, 0x093C), "wh": (0x0913, 0x092F, 0x093C)},          # ওয়
    "as": {"y": (0x092F, 0x093C), "z": (0x091C,), "s": (0x091A,), "sh": (0x091A,),  # য় জ চ (as s/sh = চ)
           "r": "abs:" + _s(0x09F0), "v": (0x092D,), "w": "abs:" + _s(0x09F1),
           "wh": "abs:" + _s(0x09F1)},                                              # ৰ ভ ৱ
    "or": {"y": "abs:" + _s(0x0B5F), "v": (0x092D,), "w": "abs:" + _s(0x0B71),
           "wh": "abs:" + _s(0x0B71), "z": (0x091C,)},                              # ୟ ଭ ୱ ଜ
    "mr": {"z": (0x091D,)},                                                         # झ (Marathi spelling of z)
    "gu": {"z": (0x091D,)},                                                         # ઝ (Gujarati spelling of z)
    "ta": {"kh": (0x0915,), "g": (0x0915,), "gh": (0x0915,), "d": (0x091F,), "th": (0x0924,), "dh": (0x0924,),
           "b": (0x092A,), "f": "abs:" + _s(0x0B83, 0x0BAA), "ph": "abs:" + _s(0x0B83, 0x0BAA),
           "sh": (0x0937,), "z": (0x091C,)},                                        # க ட த ப ஃப ஷ ஜ
    "te": {"z": (0x091C,)}, "kn": {"z": (0x091C,)}, "ml": {"z": (0x091C,)},
}
_VOWEL_OVR = {
    # bn/as: schwa = ā (the inherent vowel is /ɔ/); bn/as/or: candra o = the inherent vowel (translit: ডট অনলাইন
    # ଡଟ୍); or keeps the inherent vowel for schwa (translit ବସ୍, ନମ୍ବର)
    "bn": {"SCHWA": ((0x0906,), (0x093E,)), "O": ((0x0905,), ()), "AW": ((0x0905,), ()),
           "OY": ((0x0905, 0x092F, 0x093C), (0x092F, 0x093C)), "EW": ((0x0907, 0x0909), (0x093F, 0x0909))},
    "as": {"SCHWA": ((0x0906,), (0x093E,)), "O": ((0x0905,), ()), "AW": ((0x0905,), ()),
           "OY": ((0x0905, 0x092F, 0x093C), (0x092F, 0x093C)), "EW": ((0x0907, 0x0909), (0x093F, 0x0909))},
    "or": {"O": ((0x0905,), ()), "AW": ((0x0905,), ()),
           "OY": ("abs:" + _s(0x0B05, 0x0B5F), "abs:" + _s(0x0B5F)),
           "EW": ("abs:" + _s(0x0B5F, 0x0B42), "abs:" + _s(0x0B4D, 0x0B5F, 0x0B42))},  # ୟୂ ୍ୟୂ (ya = ୟ)
    # pa: candra o = ā; vowel carriers after a vowel are long (ਲਾਈਨ, ਡਾਊਨ); ew = ਿਊ (ਨਿਊ, ਕੰਪਿਊਟਰ)
    "pa": {"O": ((0x0906,), (0x093E,)), "AW": ((0x0906,), (0x093E,)),
           "OY": ((0x0906, 0x092F), (0x093E, 0x092F)), "AI": ((0x0906, 0x0908), (0x093E, 0x0908)),
           "OW": ((0x0906, 0x090A), (0x093E, 0x090A)), "EW": ((0x092F, 0x0942), (0x093F, 0x090A))},
    "ml": {"O": ((0x0913,), (0x094B,)), "AW": ((0x0913,), (0x094B,)), "OY": ((0x0913, 0x092F), (0x094B, 0x092F)),
           "OW": ((0x0914,), "abs:" + _s(0x0D57))},
}
for _l in ("ta", "te", "kn"):
    _VOWEL_OVR[_l] = {"O": ((0x0906,), (0x093E,)), "AW": ((0x0906,), (0x093E,)),
                      "OY": ((0x0906, 0x092F), (0x093E, 0x092F)), "OW": ((0x0914,), (0x094C,))}
for _l in ("ta", "te", "kn", "ml"):  # Dravidian: short e for E, long ē for AY; ai sign for the /ai/ diphthong
    _VOWEL_OVR[_l].update({"E": ((0x090E,), (0x0946,)), "AI": ((0x0910,), (0x0948,)),
                           "Y_AI": ((0x0910,), (0x0948,))})

_FINAL_VIRAMA = ("or", "ta", "te", "kn", "ml")


def _shift(cps, base: int) -> str:
    if isinstance(cps, str):  # "abs:<chars>": an absolute value
        return cps[4:]
    return "".join(chr(cp - 0x0900 + base) for cp in cps)


def _build(lang: str) -> ScriptTable:
    base = _BLOCK[lang]
    cons = {k: _shift(_CONS_OVR.get(lang, {}).get(k, v), base) for k, v in _DEV_CONS.items()}
    vowels = {k: tuple(_shift(x, base) for x in _VOWEL_OVR.get(lang, {}).get(k, v)) for k, v in _DEV_VOWELS.items()}
    virama = chr(_DEV_VIRAMA - 0x0900 + base)
    joiner, join_before, no_join, nasal, nasal_after, final_cons = virama, {}, frozenset(), "", {}, {}
    glide, coda, initial = {}, {}, {}
    cons_medial = {"n": _s(0x0BA9)} if lang == "ta" else {}  # Tamil: dental ந only word-initially, else ன
    final = virama if lang in _FINAL_VIRAMA else ""
    # the y ending the OY value ("boy") is a consonant of its own: it takes a final virama / joins the next
    # consonant (பாய், பாய்ஸ்) and carries a following vowel sign (টয়টা). hi keeps hi-latin-v1 (बॉयस, टॉयऑटा).
    bare_tail = {} if lang == "hi" else {"OY": "y"}
    if lang == "pa":  # Gurmukhi clusters are written without a virama, except subjoined ra (ਪ੍ਰਿੰਟ)
        joiner, join_before = "", {"r": virama}
    if lang == "bn":  # w after a consonant = u sign + independent vowel (কুইন, সুইম); word-initial w = ওয় (ওয়েব)
        glide = {"w": _s(0x09C1), "wh": _s(0x09C1)}
    if lang in ("bn", "as"):  # word-initial y before a vowel = ইয় (ইয়েস, ইয়ার, ইয়ং)
        initial = {"y": _s(0x0987, 0x09AF, 0x09BC)}
    if lang == "ta":  # no anusvara in Tamil: ங்
        nasal = _s(0x0B99, 0x0BCD)
    else:
        nasal = chr(_DEV_ANUSVARA - 0x0900 + base)
    if lang == "pa":  # tippi after the inherent vowel and short i / u, bindi otherwise
        tippi = _s(0x0A70)
        nasal_after = {"SCHWA": tippi, "I": tippi, "OO": tippi}
    if lang == "ml":  # word-final n / l / r: chillu, final m: anusvara (ടൈം); r / l closing a syllable: chillu
        final_cons = {"n": _s(0x0D7B), "l": _s(0x0D7D), "r": _s(0x0D7C), "m": _s(0x0D02)}
        coda = {"r": _s(0x0D7C), "l": _s(0x0D7E)}
    if lang == "hi":
        sep = {k: _s(*v) for k, v in _HI_SEP.items()}
    else:
        sep = dict(zip(".@/", (_s(*v) for v in _SEP_TRANSLIT[lang])))
    ro = MappingProxyType
    return ScriptTable(lang=lang, letters=tuple(_inference_tables.LETTERS[lang]), cons=ro(cons),
                       cons_medial=ro(cons_medial), vowels=ro(vowels), bare_tail=ro(bare_tail), joiner=joiner,
                       join_before=ro(join_before), no_join_before=no_join, glide_sign=ro(glide),
                       coda_cons=ro(coda), initial_cons=ro(initial), final=final, final_cons=ro(final_cons),
                       nasal=nasal, nasal_after=ro(nasal_after), drop_final_ng=lang in ("as", "bn", "or", "ta"),
                       sep=ro(sep))


TABLES: Mapping[str, ScriptTable] = MappingProxyType({lang: _build(lang) for lang in LATIN_V1_LANGS})
del _l

# ------------------------------------------------------------------------------------- shared tokeniser + machine
_VOWEL_LETTERS = "aeiou"
_VOWELISH = "aeiouy"
_VOWEL_DIGRAPHS = (("igh", "AI"), ("ee", "EE"), ("ea", "EE"), ("ie", "EE"), ("oo", "OO"), ("ue", "OO"),
                   ("ui", "OO"), ("ou", "OW"), ("ow", "OW"), ("ai", "AY"), ("ay", "AY"), ("ei", "AY"),
                   ("au", "AW"), ("aw", "AW"), ("oa", "OH"), ("oi", "OY"), ("oy", "OY"), ("ew", "EW"), ("eu", "EW"))
_VOWEL_SINGLE = {"a": "A", "e": "E", "i": "I", "o": "O", "u": "SCHWA"}
_MAGIC = {"a": "AY", "e": "EE", "i": "AI", "o": "OH", "u": "OO"}  # vowel + one consonant + final e
_FINAL = {"a": "A", "i": "EE", "o": "OH", "u": "OO"}              # vowel letter at the end of a longer word

_LAT = core._LATIN  # the Latin letter class of textnorm (A-Z a-z and Latin-1 / Extended-A/B letters)
_HAS_LATIN = re.compile("[" + _LAT + "]")
_APOS = "'" + _s(0x2019)
_WORD = "[" + _LAT + "]+(?:[" + _APOS + "][" + _LAT + "]+)*"
_HYPHENS = "-" + _s(0x2010, 0x2011)
_URL_SCHEME = re.compile(r"\bhttps?://", re.I)
_DOTTED = re.compile("(?<![" + _LAT + "])[A-Za-z](?:\\.[A-Za-z])+\\.?(?![" + _LAT + "])(?!\\.[A-Za-z])")
_CHAIN = re.compile("(?<![" + _LAT + _APOS + "])" + _WORD + "(?:[./@]" + _WORD + ")+")  # no restart inside a word
_TOKEN = re.compile(_WORD + "(?:[" + _HYPHENS + "]" + _WORD + ")*")
_PIECES = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[A-Za-z]")
_HYPHEN_SPLIT = re.compile("[" + _HYPHENS + "]")
_SEP_RE = re.compile(r"[./@]")
_ORDINAL = re.compile(r"(?<=[0-9])(?:st|nd|rd|th)\b", re.I)


def strip_url_scheme(text: str) -> str:
    """Drop "http://" / "https://" (step 1 of `read_latin`); to run before a cleaner that would split the scheme."""
    return _URL_SCHEME.sub("", text) if _URL_SCHEME.search(text) else text


def strip_ordinal_suffixes(text: str) -> str:
    """"2nd" / "5th" -> "2" / "5" (to run BEFORE the digits are read); text without digit+suffix is returned as is."""
    return _ORDINAL.sub("", text) if _ORDINAL.search(text) else text


def _spell(letters: str, table: ScriptTable) -> str:
    return " ".join(table.letters[ord(ch) - 0x61] for ch in letters.lower() if "a" <= ch <= "z")


def _fold(word: str) -> str:
    """NFKD without combining marks, apostrophes dropped."""
    word = "".join(ch for ch in unicodedata.normalize("NFKD", word) if not unicodedata.combining(ch))
    return "".join(ch for ch in word if ch not in _APOS)


_ASCII_LETTER = re.compile("[A-Za-z]")


def unread_letters(text: str) -> list:
    """The Latin letters of `text` that `read_latin` drops silently: letters with no ASCII base after NFKD
    (ß ø æ ł ı ...), in order, each once. Empty when nothing is lost."""
    out: list = []
    for ch in _HAS_LATIN.findall(text):
        if ch not in out and not _ASCII_LETTER.search(_fold(ch)):
            out.append(ch)
    return out


def _units(w: str) -> list:
    """Lower-case ASCII word -> units ``("C", cons key)`` / ``("V", vowel key)`` / ``("N",)`` (script-agnostic)."""
    n = len(w)
    nvow = sum(1 for ch in w if ch in _VOWELISH)
    units: list = []
    i = 0

    def vowel_at(k: int) -> bool:
        return 0 <= k < n and w[k] in _VOWEL_LETTERS

    while i < n:
        ch = w[i]
        rest = w[i:i + 5]  # a window: every rule below looks at most 5 letters ahead (linear time)
        after_vowel = bool(units) and units[-1][0] == "V"
        # ---- multi-letter consonant units
        if rest.startswith(("tion", "sion")):
            units += [("C", "sh"), ("V", "SCHWA"), ("C", "n")]; i += 4; continue
        if rest.startswith("ture") and i > 0:
            units += [("C", "ch"), ("V", "SCHWA"), ("C", "r")]; i += 4; continue
        if rest.startswith("sch"):
            units += [("C", "s"), ("C", "k")]; i += 3; continue
        if rest.startswith("tch"):
            units.append(("C", "ch")); i += 3; continue
        if rest.startswith("qu"):
            units += [("C", "k"), ("C", "w")]; i += 2; continue
        if rest.startswith("ck"):
            units.append(("C", "k")); i += 2; continue
        if rest.startswith(("ng", "nk")) and after_vowel:
            units += [("N",), ("C", w[i + 1])]; i += 2; continue
        if i == 0 and rest.startswith("kn"):
            units.append(("C", "n")); i += 2; continue
        if i == 0 and rest.startswith("wr"):
            units.append(("C", "r")); i += 2; continue
        if w[i:i + 2] in ("sh", "ch", "th", "ph", "kh", "gh", "dh", "wh"):
            units.append(("C", w[i:i + 2])); i += 2; continue
        if ch == "x":
            units += [("C", "k"), ("C", "s")]; i += 1; continue
        # ---- y: a vowel after a consonant when not followed by a vowel (gym, happy, my), else a consonant
        if ch == "y" and i > 0 and not vowel_at(i - 1) and w[i - 1] != "y" and not vowel_at(i + 1):
            units.append(("V", ("EE" if nvow > 1 else "Y_AI") if i == n - 1 else "I")); i += 1; continue
        # ---- vowels
        if ch in _VOWEL_LETTERS:
            if ch == "e" and i == n - 1 and i > 0 and not vowel_at(i - 1):  # final e: silent, or ई in he / the
                if nvow == 1:
                    units.append(("V", "EE"))
                i += 1; continue
            digraph = next((d for d, _ in _VOWEL_DIGRAPHS if rest.startswith(d)), None)
            if digraph is not None:
                units.append(("V", dict(_VOWEL_DIGRAPHS)[digraph])); i += len(digraph)
                continue
            if (ch in "eiu" and w[i + 1:i + 2] == "r") or (i > 0 and nvow > 1 and i + 2 == n and rest in ("or", "al")):
                units.append(("V", "SCHWA")); i += 1; continue  # er ir ur, and final -or / -al (doctor, digital)
            if (i + 3 == n and w[i + 2] == "e" and w[i + 1] not in _VOWELISH + "wxq") or (
                    i + 4 == n and w[i + 2:i + 4] == "le" and w[i + 1] not in _VOWELISH + "wxql"):  # magic e
                units.append(("V", _MAGIC[ch])); i += 1; continue
            if i == n - 1 and i > 0 and ch in _FINAL:
                units.append(("V", _FINAL[ch])); i += 1; continue
            units.append(("V", _VOWEL_SINGLE[ch])); i += 1; continue
        # ---- single consonants (doubled letters collapse)
        if ch == "c":
            key = "s" if w[i + 1:i + 2] and w[i + 1] in "eiy" else "k"   # soft c
        elif ch == "g":
            key = "j" if w[i + 1:i + 2] and w[i + 1] in "eiy" else "g"   # soft g
        elif ch == "q":
            key = "k"
        else:
            key = ch if ch in _CONS_KEYSET else None
        i += 1
        if key is None:
            continue
        units.append(("C", key))
        while i < n and w[i] == ch:
            i += 1
    return units


_CONS_KEYSET = frozenset(CONS_KEYS)


def _render(units: list, table: ScriptTable) -> str:
    if table.drop_final_ng and len(units) > 2 and units[-2] == ("N",) and units[-1] == ("C", "g"):
        units = units[:-1]
    out: list = []
    bare = None  # the key of the last emitted consonant while it still waits for its vowel, else None
    prev_vowel = None
    joined = False  # the last consonant was joined to the previous one (a joiner was put before it)
    after_vowel = False  # the last consonant directly follows a vowel unit
    for j, u in enumerate(units):
        if u[0] == "C":
            key = u[1]
            if bare is not None and key in table.glide_sign:  # bn: kw -> ku + independent vowel
                out.append(table.glide_sign[key])
                bare, joined, after_vowel = None, False, False
                continue
            joined = False
            if bare is not None:
                if bare in table.coda_cons and after_vowel and out[-1] == table.cons[bare]:  # ml chillu, no joiner
                    out[-1] = table.coda_cons[bare]
                elif key not in table.no_join_before:
                    out.append(table.join_before.get(key, table.joiner))
                    joined = True
            after_vowel = bool(units[:j]) and units[j - 1][0] == "V" and bare is None
            if not out and key in table.initial_cons and j + 1 < len(units) and units[j + 1][0] == "V":
                out.append(table.initial_cons[key])
            else:
                out.append(table.cons_medial.get(key, table.cons[key]) if out else table.cons[key])
            bare = key
        elif u[0] == "V":
            indep, sign = table.vowels[u[1]]
            out.append(sign if bare is not None else indep)
            bare, prev_vowel = table.bare_tail.get(u[1]), u[1]
            joined = after_vowel = False
        else:
            out.append(table.nasal_after.get(prev_vowel, table.nasal))
            bare = None
    if bare is not None and out:  # word-final bare consonant
        if bare in table.final_cons and not joined and out[-1] == table.cons[bare]:  # no chillu after a virama
            out[-1] = table.final_cons[bare]
        else:
            out.append(table.final)
    return "".join(out)


def _transliterate(w: str, table: ScriptTable) -> str:
    return _render(_units(w), table)


def _read_piece(piece: str, table: ScriptTable) -> str:
    if len(piece) == 1 or not any(ch in _VOWELISH for ch in piece.lower()) or (piece.isupper() and len(piece) <= 4):
        return _spell(piece, table)
    return _transliterate(piece.lower(), table)


def _read_word(token: str, table: ScriptTable) -> str:
    """One Latin token (words joined by hyphens) -> native words separated by spaces."""
    words = [_read_piece(p, table) for part in _HYPHEN_SPLIT.split(token) for p in _PIECES.findall(_fold(part))]
    return " ".join(w for w in words if w)


def _read_chain(token: str, table: ScriptTable) -> str:
    out, pos = [], 0
    for sep in _SEP_RE.finditer(token):
        out += [_read_word(token[pos:sep.start()], table), table.sep[sep.group(0)]]
        pos = sep.end()
    out.append(_read_word(token[pos:], table))
    return " ".join(x for x in out if x)


def _sub(rx: re.Pattern, fn, text: str) -> str:
    """rx.sub with a space added on a side only where a letter, mark or digit touches the match."""
    def wordish(ch: str) -> bool:
        return unicodedata.category(ch)[0] in "LMN"

    def repl(m: re.Match) -> str:
        left = " " if m.start() > 0 and wordish(m.string[m.start() - 1]) else ""
        right = " " if m.end() < len(m.string) and wordish(m.string[m.end()]) else ""
        return left + fn(m.group(0)) + right

    return rx.sub(repl, text)


def read_latin(text: str, lang: str) -> str:
    """Rewrite the Latin-script runs of `text` (already cleaned text of `lang`) into the script of `lang`.

    Returns `text` itself (the identical string) when it holds no Latin letter. Raises ``ValueError`` for a
    language outside ``LATIN_V1_LANGS`` (en included)."""
    table = TABLES.get(lang)
    if table is None:
        raise ValueError(f"latin-v1: unsupported language {lang!r} (expected one of {LATIN_V1_LANGS})")
    if not _HAS_LATIN.search(text):
        return text
    text = strip_url_scheme(text)
    text = _sub(_DOTTED, lambda t: _spell(t.replace(".", ""), table), text)
    text = _sub(_CHAIN, lambda t: _read_chain(t, table), text)
    text = _sub(_TOKEN, lambda t: _read_word(t, table), text)
    return re.sub(r"\s+", " ", text).strip()
