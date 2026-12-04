"""textnorm.latin: the public Latin reader (Latin words in Indic text read in the native script).

Stdlib only. ``import textnorm`` does not import this module; its public names are lazy exports of the package
``__getattr__`` (``textnorm.spoken_form``, ``textnorm.SpokenForm`` ...). ``vocab_of`` / ``fit_vocab`` /
``PAUSE_LIKE`` are defined in ``textnorm.inference`` (it ships in every released runtime) and re-exported here:
``textnorm.latin.fit_vocab is textnorm.inference.fit_vocab``.

``spoken_form(text, lang)`` returns two strings for code-mixed Indic text:

``label_text`` (the ASR label, A2)
    ``translit`` (vendored translit-1.2, ``textnorm._translit``) applied per whitespace token on the NFC /
    whitespace-normalised input: native bytes, punctuation and whitespace are untouched, nothing is padded and no
    textnorm rule runs on it. Standalone digits stay raw (the ASR label normaliser reads them); a token that glues digits
    to Latin (``4G``, ``COVID-19``) is read by us (digit runs by ``textnorm.cardinal``, Latin runs by translit).
    URLs / e-mails get a spoken reading (``url_read``). Overrides replace a token or a run in both strings.
``tts_text`` (what a released character model reads, A7)
    The same translit readings substituted into the raw text (acronyms as space-separated letter names, dotted
    initials spaced, a space only where the neighbour is not a native letter or mark), then
    ``normalize_for_inference(latin="drop")`` (numbers, symbols, punctuation) and ``fit_vocab``. Latin that is
    part of a number (``Rs``/``INR`` before an amount, ``lakh``/``crore``/``cr`` after one, ``x`` between numbers)
    is left for the cleaner, which reads it (since latin-read-1.2 also a unit after a number, ``US$`` and an ordinal
    suffix where the language has the ordinal word); ``am``/``pm`` after a number are spelled; other
    ``st``/``nd``/``rd``/``th`` glued to a number are left out (the cardinal is read, as drop mode does).

``strict=True`` (default) raises ``SpokenFormError`` when anything would be lost silently: symbols / emoji and
leftover Latin (``reason="dropped_span"``), an out-of-vocabulary letter (``"oov_char"``) or a sign / range /
fraction separator next to a number that the vocabulary cannot say (``"meaning_dropped"``). Punctuation that is
mapped or removed never raises (``punct_fitted``, ``removed_chars``). ``strict=False`` flags instead.

``reading`` selects the TTS-side reader: ``"translit"`` (above) or ``"latin-v1"`` (latin-read-v1.1:
``textnorm.latin_v1.read_latin``, a lexicon-free letter-to-sound reader). With ``"latin-v1"``, ``tts_text`` =
``fit_vocab(read_latin(normalize_for_inference(strip_ordinal_suffixes(S'), latin="keep").text))`` where ``S'`` is
the input with override spans replaced by their reading; every non-number span gets ``tts_reader="latin-v1"`` and
its context-free ``read_latin`` reading as ``tts`` (spans of a caller's ``overrides`` keep the override; translit's
own lexicon overrides do not apply to this reader); flag ``latin_v1_read``.
Labels, span kinds and span labels are the translit ones in every reading.

Versions: ``latin-read-1.0`` (translit-1.2 reader, runtime 0.3.0). ``latin-read-1.4`` (inference 6.5): more
keep-as-word / spell / English-word rows (``caps-words-2026.12.05`` + the hi English-word lexicon file), bare
domains (``amazon.in``), te long letter names for a lone capital, grouped ordinals (``1,000th``).
``latin-read-1.3b`` (inference 6.4): unlisted
ALL-CAPS runs of 4-6 letters (not on the keep-as-word or spell tables of ``caps-words-2026.12.04``) keep translit's
word reading (the latin-read-1.0 reading) when pronounceable (``_pronounceable``: a vowel, English onset / coda
clusters; ``NAFED``, ``AYUSH``), else are spelled as before (``NTPC``); ``INTERPOL`` (8 letters) from the keep-as-word
table; English-style alphanumerics.
``latin-read-1.3a`` (inference 6.3): the
cleaner's 6.3 number rules (cue words, ordinals, times and dates, units: new units, ``<unit>/<unit>``, price rates, single
letters), hi URL endings and the ``caps-words-2026.12.03`` keep-as-word rows; the other reader rules as in 1.2. ``latin-read-1.2`` (inference 6.2; TTS side
only, ``label_text`` unchanged): an ALL-CAPS run of 2-6 letters (plural ``s`` allowed: ``PDFs``) is spelled as letter
names by default, except the project keep-as-word table ``textnorm._caps_words.KEEP_AS_WORD`` (``NASA``, ``ISRO``,
``AIIMS`` ...; data file ``textnorm/_data/caps_words.tsv``), English words of 4+ letters and shouted all-caps
sentences; the TTS letter names are translit's except the project table ``_caps_words.TTS_LETTER_NAMES`` (te: the long
vowels of the common written form, ``TV`` -> టీ వీ); hyphen words (``Wi-Fi``, ``e-mail``) are
read joined; a native suffix after ``<Latin>-`` is glued to the stem reading without the hyphen (``folder-ல``);
Latin that belongs to a number (a unit after a number, ``US$``, an ordinal suffix with a native ordinal word,
``am``/``pm``) is marked ``keep`` by ``_bound`` and left to the cleaner (``normalize_for_inference``), which reads it.
"""
from __future__ import annotations

import os
import re
import unicodedata
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache

from . import _caps_words as _CW
from . import _inference_tables as _T
from . import _lexsrc
from . import inference as _inf
from . import numbers as _N
from ._translit import core as _tc
from ._translit.letters import LETTERS as _TL_LETTERS
from ._translit.rules import rule_translit as _rule_translit
from .core import NORMALIZATION_VERSION, nfc_whitespace
from .inference import INFERENCE_VERSION, PAUSE_LIKE, fit_vocab, normalize_for_inference, vocab_of

__all__ = [
    "LATIN_READER_VERSION", "PAUSE_LIKE", "READINGS", "READ_LANGS", "SPAN_KINDS", "SPOKEN_FLAGS", "Span",
    "SpokenForm", "SpokenFormError", "fit_vocab", "label_unsupported_status", "spoken_form", "vocab_of",
]

LATIN_READER_VERSION = "latin-read-1.4"
READ_LANGS = ("as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te")  # == _translit.SUPPORTED_LANGS
READINGS = ("translit", "latin-v1")
_AVAILABLE_READINGS = READINGS  # "latin-v1": textnorm.latin_v1 (latin-read-v1.1)
#: A6 span kinds
SPAN_KINDS = ("lexicon", "letters", "expand", "rules", "override", "number", "url", "mixed")
#: every flag ``SpokenForm.flags`` can hold
SPOKEN_FLAGS = (
    "lexicon_used", "letters_used", "override_used", "expand_used", "latin_rules_fallback", "latin_v1_read",
    "number_read", "url_read", "label_unsupported", "punct_fitted", "meaning_dropped", "latin_dropped",
    "symbol_dropped", "oov_char",
)
ERROR_REASONS = ("dropped_span", "oov_char", "meaning_dropped", "bad_lang", "lexicon_missing")

assert set(READ_LANGS) == set(_tc.SUPPORTED_LANGS)


class SpokenFormError(ValueError):
    """``spoken_form`` refused the input. ``.reason`` is one of ``ERROR_REASONS``; ``.items`` holds the
    offending pieces."""

    def __init__(self, reason: str, msg: str, items=()):
        if reason not in ERROR_REASONS:
            raise ValueError(f"unknown SpokenFormError reason {reason!r}")
        super().__init__(f"{reason}: {msg}")
        self.reason = reason
        self._msg = msg
        self.items = tuple(items)

    def __reduce__(self):  # picklable across processes (ProcessPoolExecutor / multiprocessing workers)
        return type(self), (self.reason, self._msg, self.items)


@dataclass(frozen=True)
class Span:
    """One read piece of the input. ``start``/``end`` are offsets into ``nfc_whitespace(text)``."""

    src: str
    start: int
    end: int
    kind: str
    tts: str
    label: str
    tts_reader: str = "translit"

    def as_dict(self) -> dict:
        return {"src": self.src, "start": self.start, "end": self.end, "kind": self.kind, "tts": self.tts,
                "label": self.label, "tts_reader": self.tts_reader}


@dataclass(frozen=True)
class SpokenForm:
    tts_text: str
    label_text: str
    spans: tuple = ()
    flags: frozenset = frozenset()
    dropped_spans: tuple = ()
    removed_chars: tuple = ()
    versions: dict = field(default_factory=dict)


# ------------------------------------------------------------------ small helpers

_DIGITS = _N.DIGIT_CHARS
_DIGIT_SET = frozenset(_DIGITS)
_D = re.escape(_DIGITS)
_MINUS = _inf._c(0x2212)
#: a number in a Latin-free token: digit runs joined by single separators, with a sign typed before it
_NUMBER_RE = re.compile(rf"(?:(?<![\w])[-{_MINUS}])?[{_D}]+(?:[.,:/\-{_MINUS}][{_D}]+)*")
_SEP_IN_NUMBER_RE = re.compile(rf"[{_D}][.,:/][{_D}]")
#: separators whose loss next to a number changes the meaning (sign, range, fraction / date)
_MEANING_CHARS = frozenset("-/" + _MINUS)
#: a range / list of two numbers that ``_NUMBER_RE`` does not join: a spaced or en / em dash separator, or an
#: ``am`` / ``pm`` before it (``5 - 10``, ``5–10``, ``9am-5pm``)
_RANGE_SEPS = "-/" + _MINUS + _inf._c(0x2013, 0x2014)
_RANGE_RE = re.compile(rf"(?<![{_D}\w])[{_D}]+(?:\s*[ap]\.?m\.?)?\s*[{re.escape(_RANGE_SEPS)}]\s*[{_D}]+", re.I)
_AMPM_RE = re.compile(r"[ap]\.?m\.?", re.I)
_LATIN_ANY = re.compile(rf"[{_inf._LATIN_INF}]")
#: a digit run or a translit Latin run (letters with internal apostrophes)
_MIXED_PART_RE = re.compile(rf"[{_D}]+|{_tc._LATIN_RUN.pattern}")
_ZWJ = _inf._ZWJ
_DEGREE = _inf._DEGREE
#: currency signs the cleaner reads as words (``_CUR_PREFIX_RE`` / ``_CUR_SUFFIX_RE``); other Sc signs are lost
_READ_CURRENCY = frozenset("$" + _inf._RUPEE_SIGN + _inf._TAKA_SIGN + _inf._GU_RUPEE_SIGN + _inf._TA_RUPEE_SIGN)
#: symbols the cleaner reads as words (not "fitted" punctuation)
_READ_SYMBOLS = frozenset("%+&@/" + _inf._c(0x00D7) + _DEGREE) | _READ_CURRENCY

_warned_no_vocab = False
_warned_mismatch: set = set()


def _warn_label_mismatch(tok: str, lang: str) -> None:
    """The reader's walk and ``translit`` disagree on a word (a bug, not expected): warn once per (word, lang)."""
    if (tok, lang) not in _warned_mismatch:
        _warned_mismatch.add((tok, lang))
        warnings.warn(f"textnorm.latin: reader label of {tok!r} ({lang}) differs from translit; the label uses "
                      "translit, tts keeps the reader's reading", RuntimeWarning, stacklevel=4)


@lru_cache(maxsize=4096)
def _alone(piece: str, lang: str) -> str:
    """Context-free reading of a span (``Span.tts`` of numbers and mixed tokens)."""
    return normalize_for_inference(piece, lang).text


@lru_cache(maxsize=4096)
def _alone_result(piece: str, lang: str) -> tuple:
    r = normalize_for_inference(piece, lang)
    return r.text, tuple(r.flags)


def _is_native(ch: str) -> bool:
    """A letter or mark that is not Latin (the neighbour test of the padding rule)."""
    return (unicodedata.category(ch)[0] in "LM" or ch in _inf._NEW_INDIC_LETTERS) and not _LATIN_ANY.match(ch)


def _spaced_letters(word: str, lang: str) -> str:
    """translit's letter names, space-separated (the vendored table; the TTS uses ``_tts_letters``)."""
    table = _TL_LETTERS[lang]
    return " ".join(table[ord(c) - 97] for c in word if "a" <= c <= "z")


def _tts_letter(c: str, lang: str) -> str:
    """TTS letter name of ``c`` (a-z): the project table ``_caps_words.TTS_LETTER_NAMES`` (te long vowels), else
    translit's (labels always keep translit's)."""
    return _CW.TTS_LETTER_NAMES.get(lang, {}).get(c) or _TL_LETTERS[lang][ord(c) - 97]


def _has_tts_names(lang: str) -> bool:
    """True when ``lang`` has project TTS letter names that differ from translit's (te)."""
    return bool(_tts_only_names(lang))


def _tts_only_names(lang: str) -> frozenset:
    """The project TTS letter names of ``lang`` that differ from translit's (te long vowels; empty elsewhere)."""
    return frozenset(n for c, n in _CW.TTS_LETTER_NAMES.get(lang, {}).items() if n != _TL_LETTERS[lang][ord(c) - 97])


_NAME_TOKEN_RE = re.compile(rf"[{_inf._W}]+")


def _tts_letters(word: str, lang: str) -> str:
    """A word spelled for the TTS: its letter names (``_tts_letter``), space-separated."""
    return " ".join(_tts_letter(c, lang) for c in word if "a" <= c <= "z")


def _tts_of(native: str, key: str, lang: str) -> str:
    """The TTS form of a reading: letter names space-separated when the reading is the word spelled (A3); the project
    reading of the word (``_caps_words.LEXICON_TTS``: ``wifi`` as two words) where the language has one."""
    own = _CW.LEXICON_TTS.get(lang)
    if own and key in own:
        return own[key]
    letters = key.replace("'", "")
    if len(letters) > 1 and letters.isascii() and letters.isalpha() and native == _tc.spell_letters(letters, lang):
        return _tts_letters(letters, lang)
    return native


def _digit_words(run: str, lang: str) -> str:
    """A digit run inside a Latin token (A4: ``4G`` -> four, ``MP3`` -> three): a cardinal, digit by digit when it
    has a leading zero or more than ``MAX_CARDINAL_DIGITS`` digits."""
    ascii_ = _N._ascii(run)
    if len(ascii_) > _N.MAX_CARDINAL_DIGITS or (len(ascii_) > 1 and ascii_[0] == "0"):
        return _N.read_digits(run, lang)
    return _N.cardinal(int(ascii_), lang)


def _fold(tok: str):
    """translit's accent fold (``_ascii_latin``, per character) and, for each folded character, the index of its
    source character in ``tok`` (None when ``tok`` is ASCII: the identity)."""
    if tok.isascii():
        return tok, None
    pieces = [_tc._ascii_latin(ch) for ch in tok]
    return "".join(pieces), [i for i, p in enumerate(pieces) for _ in p]


def _check_overrides(overrides) -> dict:
    if not overrides:
        return {}
    if not isinstance(overrides, Mapping):
        raise TypeError("overrides must be a mapping {latin: native text or '@letters'}")
    out = {}
    for key, value in overrides.items():
        if not isinstance(key, str) or not key or not isinstance(value, str):
            raise TypeError(f"overrides: bad entry {key!r}: {value!r}")
        if value != "@letters":
            value = unicodedata.normalize("NFC", value)
            if _LATIN_ANY.search(value) or any(ch.isdigit() or ch in _DIGIT_SET for ch in value):
                raise ValueError(f"overrides[{key!r}] = {value!r}: a value is native text or '@letters' "
                                 "(no Latin letters or digits)")
        out[key] = value
    return out


def _lookup(ov: dict, key: str):
    """Override for ``key``: the exact key, then the lower-cased key."""
    if not ov:
        return None
    hit = ov.get(key)
    return ov.get(key.lower()) if hit is None else hit


def _override_reading(value: str, run: str, lang: str):
    """(label, tts) of an override value."""
    if value == "@letters":
        letters = _tc._ascii_latin(run).lower()
        return _tc.spell_letters(letters, lang), _tts_letters(letters, lang)
    return value, value


def _run(run: str, lang: str, ov: dict):
    """(label, tts, kind) of one Latin run (letters and internal apostrophes), exactly as ``translit``'s
    ``_word`` reads it, plus the A6 kind from the lexicon source column (``_lexsrc``)."""
    v = _lookup(ov, run)
    if v is not None:
        return (*_override_reading(v, run, lang), "override")
    w = run.lower()
    hit = _tc.load_lexicon(lang).get(w)
    if hit is not None:
        return hit, _tts_of(hit, w, lang), _lexsrc.kind_of(w, lang) or "lexicon"
    hit, how = _tc._miss(w, lang)
    bare = w.replace("'", "")
    if how == "lexicon":
        kind = _lexsrc.kind_of(bare, lang) or "lexicon"
    else:
        kind = "letters" if how == "letters" else "rules"
    return hit, _tts_of(hit, bare, lang), kind


# ------------------------------------------------------------------ caps rule + hyphen suffix (latin-read-1.2, TTS)

#: an ALL-CAPS run of 2-6 letters, with an optional plural ``s`` (``PDFs``)
_CAPS_RUN_RE = re.compile(r"([A-Z]{2,6})(s?)")
#: latin-read-1.3b: a 7-8 letter ALL-CAPS run, read by the caps rule only when it is a keep-as-word key (``INTERPOL``)
_LONG_KEEP_RE = re.compile(r"([A-Z]{7,8})(s?)")
#: a whitespace token that is ALL-CAPS Latin (edge punctuation allowed): the shouted-text guard
_CAPS_TOKEN_RE = re.compile(r"[^\sA-Za-z0-9]*([A-Z]+(?:['\-][A-Z]+)*)[^\sA-Za-z0-9]*")
#: a hyphenated Latin word (``Wi-Fi``) not glued to more Latin letters
_HYPHEN_WORD_RE = re.compile(r"(?<![A-Za-z'])[A-Za-z]+(?:-[A-Za-z]+)+(?![A-Za-z'])")
_VOWEL_LETTER_NAMES = frozenset(("A", "AA", "I", "II", "U", "UU", "E", "EE", "AI", "O", "OO", "AU"))
#: scripts whose lexicon writes a final cluster without the virama (bn/as: gems as GEMS, pa likewise): glue only
_NO_VIRAMA_GLUE = frozenset({"as", "bn", "pa"})
#: languages whose model vocabulary has no ``-``: a hyphen between two Latin parts is read as a space
_HYPHEN_AS_SPACE = frozenset({"te"})
_ZW = _inf._c(0x200C, 0x200D)


def _is_consonant(ch: str) -> bool:
    """An Indic consonant letter (not a vowel letter, not a Malayalam chillu, not a sign)."""
    name = unicodedata.name(ch, "")
    if " LETTER " not in name or "CHILLU" in name:
        return False
    tail = name.split(" LETTER ", 1)[1]
    return tail not in _VOWEL_LETTER_NAMES and not tail.startswith("VOCALIC")


def _glue(a: str, b: str, lang: str) -> str:
    """``a`` + ``b`` as one word: a virama between two consonant letters (hi F + s -> one cluster), except in the
    scripts that write such clusters without it."""
    if a and b and lang not in _NO_VIRAMA_GLUE and _is_consonant(a[-1]) and _is_consonant(b[0]):
        return a + unicodedata.lookup(unicodedata.name(a[-1]).split()[0] + " SIGN VIRAMA") + b
    return a + b


@lru_cache(maxsize=None)
def _plural_tail(lang: str) -> str:
    """The plural ``s`` after a spelled acronym: the final consonant (+ virama) of the letter name of ``s``."""
    name = _tts_letter("s", lang)
    return name[max(i for i, ch in enumerate(name) if _is_consonant(ch)):]


def _lexicon_word(key: str, lang: str) -> bool:
    """``key`` is a lexicon entry read as a word (not as its letter names)."""
    hit = _tc.load_lexicon(lang).get(key)
    return hit is not None and hit != _tc.spell_letters(key, lang)


def _english_word(key: str) -> bool:
    """Language-independent test "``key`` is an English word, not an acronym": a word entry of the hi lexicon (the
    curated one: the other lexicons also hold machine readings of acronyms, e.g. ongc / ncert / baps). Keys of
    ``_caps_words.SPELL_LETTERS`` (a mistyped letter spelling in the hi lexicon, ``isbn``) are not words."""
    return key.upper() not in _CW.SPELL_LETTERS and _lexicon_word(key, "hi")


# latin-read-1.3b: is an unlisted ALL-CAPS stem pronounceable as an English-spelled word? The cluster lists are the
# spellings of the English onset and coda clusters listed in Wikipedia, "English phonology", section "Phonotactics"
# (subsections "Onset" and "Coda"), https://en.wikipedia.org/wiki/English_phonology#Phonotactics (read 2026-12-02),
# plus the one-sound consonant digraphs of English spelling (ch sh th ph wh; codas ck ng tch and the doubled ff ll ss zz). Onsets with a silent
# letter (kn wr gn ps pn), /j/ onsets (spelled with a vowel letter) and rare loan clusters are left out on purpose:
# a token outside the lists is spelled (the safe side).
_PR_VOWELS = frozenset("aeiou")
#: vowel letter pairs that spell one vowel sound in English (digraphs); two-syllable pairs (ia io ua eo: hiatus,
#: IANS UAPA NIOS) and longer runs (IAEA) are not taken as a word
_PR_VOWEL_PAIRS = frozenset(
    "ai au aw ay ea ee ei eu ew ey ie oa oe oi oo ou ow oy ue ui".split())
#: word-initial consonant clusters (2-3 letters); any single consonant letter but q is an onset too
_PR_ONSETS = frozenset(
    "pl bl cl kl gl pr br tr dr cr kr gr tw dw gw qu fl sl fr thr shr chr phr wh sw thw sp st sk sc sm sn sph "
    "spl scl spr str scr squ sch ch sh th ph".split())
#: word-final consonant clusters (2-4 letters); any single consonant letter but q is a coda too
_PR_CODAS = frozenset(
    "lp lb lt ld lch lk rp rb rt rd rch rk rg lf lv lth ls lz lsh rf rv rth rs rz rsh lm ln rm rn rl mp nt nd nch "
    "nk ng ms nth ns nz ngs ngth ft sp st sk pt kt ct ps bs ts ds ks cks gs pth dth "
    "pts kts cts lpt lps lts lst lkt lks rpt rps rts rst rld rkt rks mpt mps nts nks nct ngst "
    "xt fth ch sh th ck ph tch ff ll ss zz".split())


def _pr_units(stem: str) -> list:
    """``stem`` (lower case) as (is_vowel, letters) runs. ``y`` is a vowel unless a vowel follows it (``yoga``);
    ``w`` after a vowel and not before one closes a vowel pair (``aw``, ``ow``); ``u`` after ``q`` is part of the
    consonant (``qu``)."""
    kinds = []
    for i, ch in enumerate(stem):
        nxt = stem[i + 1] if i + 1 < len(stem) else ""
        if ch == "u" and i and stem[i - 1] == "q":
            kinds.append(False)
        elif ch in _PR_VOWELS:
            kinds.append(True)
        elif ch == "y":
            kinds.append(nxt not in _PR_VOWELS)
        elif ch == "w":
            kinds.append(bool(kinds) and kinds[-1] and nxt not in _PR_VOWELS and nxt != "y")
        else:
            kinds.append(False)
    runs = []
    for ch, v in zip(stem, kinds):
        if runs and runs[-1][0] == v:
            runs[-1][1] += ch
        else:
            runs.append([v, ch])
    return [(v, s) for v, s in runs]


def _pr_onset(c: str) -> bool:
    return (len(c) == 1 and c != "q") or c in _PR_ONSETS


def _pr_coda(c: str) -> bool:
    return (len(c) == 1 and c != "q") or c in _PR_CODAS


@lru_cache(maxsize=4096)
def _pronounceable(stem: str) -> bool:
    """latin-read-1.3b: an ALL-CAPS stem (plural ``s`` removed) that English spelling lets one read as a word: 4+
    letters, at least one vowel letter (``y`` counts when no vowel follows it), every vowel run one vowel or an English
    vowel pair (``_PR_VOWEL_PAIRS``), the first consonant run a legal onset, the last one a legal coda, and every inner
    consonant run a legal coda + legal onset (either part may be empty). ``q`` only before ``u``. ``NASA`` ``SEBI``
    ``AYUSH`` ``NAFED`` yes; ``NTPC`` ``ONGC`` ``CBSE`` ``IAEA`` ``NDTV`` no."""
    s = stem.lower()
    if len(s) < 4 or not s.isascii() or not s.isalpha():
        return False
    runs = _pr_units(s)
    if not any(v for v, _ in runs) or "q" in s.replace("qu", ""):
        return False
    for i, (vowel, part) in enumerate(runs):
        if vowel:
            if len(part) > 2 or (len(part) == 2 and part not in _PR_VOWEL_PAIRS):
                return False
        elif i == 0:
            if not _pr_onset(part):
                return False
        elif i == len(runs) - 1:
            if not _pr_coda(part):
                return False
        elif not any((not part[:k] or _pr_coda(part[:k])) and (not part[k:] or _pr_onset(part[k:]))
                     for k in range(len(part) + 1)):
            return False
    return True


@lru_cache(maxsize=4096)
def _keep_word(stem: str, lang: str):
    """Reading of an acronym said as a word (``_caps_words.KEEP_AS_WORD``; a per-language native reading of
    ``_caps_words.KEEP_AS_WORD_NATIVE`` wins), or None."""
    native = _CW.KEEP_AS_WORD_NATIVE.get(stem, {}).get(lang)
    if native is not None:
        return native
    entry = _CW.KEEP_AS_WORD.get(stem)
    if entry is None:
        return None
    keys, respell, no_lex = entry
    if lang not in no_lex:
        for key in keys:
            if _lexicon_word(key, lang):
                return _tc.load_lexicon(lang)[key]
    out = ""
    for piece in respell.split("+"):
        out = _glue(out, _rule_translit(piece, lang), lang)
    return out


def _shout_word(word: str) -> bool:
    """A caps word of 4+ letters that is an English word (``_english_word``), not an acronym of the keep table (short
    words such as ``AM`` / ``OK`` / ``US`` do not make a run of acronyms shouted text)."""
    return any(len(p) >= 4 and p not in _CW.KEEP_AS_WORD and _english_word(p.lower())  # I AM OK, TV US
               for p in re.split(r"['\-]", word))


def _shouted(S: str) -> frozenset:
    """Offsets of the tokens of shouted text: >= 3 consecutive ALL-CAPS tokens, not all of them acronyms. Their
    letters keep translit's reading (no letter spelling)."""
    out, group = set(), []

    def close():
        if len(group) >= 3 and any(_shout_word(w) for _, _, w in group):
            for s, e, _ in group:
                out.update(range(s, e))
        group.clear()

    for m in re.finditer(r"\S+", S):
        c = _CAPS_TOKEN_RE.fullmatch(m.group(0))
        if c:
            group.append((m.start(), m.end(), c.group(1)))
        else:
            close()
    close()
    return frozenset(out)


def _hyphen_part(first: str, run: str, lang: str, tts: str, kind: str):
    """(tts, kind) of the Latin part ``run`` after ``first-``: a project respelling (``_caps_words.HYPHEN_PART_RESPELL``,
    ``CRISPR-Cas9`` -> hi कैस) or the reading as it was."""
    entry = _CW.HYPHEN_PART_RESPELL.get((first.lower(), run.lower()))
    if entry is None or lang not in entry[1]:
        return tts, kind
    return _rule_translit(entry[0], lang), "override"


def _respelt_part_digit(raw: str, parts: list, raws: list, lang: str) -> bool:
    """6.4: a digit 1-9 glued to the second part of a hyphenated Latin word that has a project respelling in ``lang``
    (``HYPHEN_PART_RESPELL``: ``CRISPR-Cas9``) is read as the English number word, like ``5G``."""
    if len(raw) != 1 or raw == "0" or len(parts) < 3 or raws[-2] != "-" or parts[-1][0] != "l" or parts[-3][0] != "l":
        return False
    entry = _CW.HYPHEN_PART_RESPELL.get((raws[-3].lower(), raws[-1].lower()))
    return entry is not None and lang in entry[1] and parts[-1][3] is None


def _suffix_tts(rest: str) -> str:
    """TTS form of what follows the last Latin run of a token: ``-`` + a native suffix (``folder-ல``) -> the suffix
    glued to the stem, no hyphen; a trailing hyphen (``images-``) is dropped. Anything else is unchanged."""
    if not rest.startswith("-"):
        return rest
    tail = rest[1:]
    i = 0
    while i < len(tail) and (_is_native(tail[i]) or (i and tail[i] in _ZW)):
        i += 1
    if all(unicodedata.category(c)[0] == "P" for c in tail[i:]):
        return tail
    return rest


# ------------------------------------------------------------------ Latin bound to a number

#: am/pm after a number, with or without dots ("10am", "10:30 p.m.")
_AMPM_RE = re.compile(rf"(?<=[{_D}])\s*([AaPp])\.?\s?([Mm])\.?(?![A-Za-z])")
#: English ordinal suffix glued to a number ("2nd", "21st")
_ORDINAL_RE = re.compile(rf"(?<=[{_D}])(st|nd|rd|th)(?![A-Za-z])", re.I)
_VULGAR_AS_DIGIT = {ord(ch): "2" for ch in _inf._VULGAR}  # a vulgar fraction stands for a number before a unit
#: the 1-4 digits an ordinal suffix follows (6.3: 100th; 6.5: grouped, 1,000th)
_TRAILING_DIGITS_RE = re.compile(rf"(?<![{_D}.,])(?:[{_D}]{{1,3}}(?:,[{_D}]{{3}})+|[{_D}]{{1,4}})\Z")
#: a Latin scale word after a number (the cleaner's ``_LATIN_SCALE_RE`` as it sees the text after its
#: alphanumeric split, so ``5lakh`` counts too)
_SCALE_RE = re.compile(rf"(?<=[{_D}])\s*(?:(thousands?|lakhs?|lacs?|crores?|millions?|billions?)|(crs?))(?!\w)", re.I)


def _bound(S: str, lang: str = None) -> tuple:
    """Latin that belongs to a number, by offset in ``S``: ``{offset: role}`` and the classes seen.
    ``keep`` = left raw for the cleaner, which reads it (currency ``Rs``/``INR``/``US$``/``USD``, scale words,
    ``x`` between numbers, a unit after a number such as ``kg`` ``km/h`` ``°C`` when ``lang`` has its word);
    ``ampm`` = spelled; ``ordinal`` = left out of ``tts``."""
    roles, seen = {}, set()

    def mark(s: int, e: int, role: str, name: str):
        for i in range(s, e):
            if "A" <= S[i] <= "Z" or "a" <= S[i] <= "z":
                roles[i] = role
        seen.add(name)

    for m in _inf._CUR_PREFIX_RE.finditer(S):
        cur = m.group("cur").strip().rstrip(".")
        if cur in ("Rs", "INR", "USD") or cur.endswith("$"):
            mark(*m.span("cur"), "keep", "currency")
    if lang is not None:  # 6.2 units after a number (the cleaner reads them; only where it has the word)
        for m in _inf._UNIT_RE.finditer(S.translate(_VULGAR_AS_DIGIT)):  # "1/2 kg" and "½ kg" (same offsets)
            if _inf._unit_rewrite(m, lang) is not None:
                for g in ("unit", "den", "temp", "cden", "pden"):  # 6.3: price rates (25 ₹/kg, ₹60/kg)
                    if m.group(g):
                        mark(*m.span(g), "keep", "unit")
    for m in _inf._cur_letter_regexes(None)[0].finditer(S):  # 6.2 ``₹5L`` / ``$5M``: the letter is a scale word
        if _inf._currency_letter_word(m.group("cur"), m.group("letter")):
            mark(*m.span("letter"), "keep", "unit")
    for m in _SCALE_RE.finditer(S):
        g = 1 if m.group(1) else 2
        mark(*m.span(g), "keep", "scale" if g == 1 else "scale_abbr")
    for m in _inf._BY_SIGN_RE.finditer(S):
        mark(*m.span(), "keep", "by")
    for m in _AMPM_RE.finditer(S):
        mark(m.start(1), m.end(2), "ampm", "ampm")
    for m in _ORDINAL_RE.finditer(S):
        # 6.2 (design 2.4): the suffix of ``1st`` / ``2nd`` / ``21st`` stays raw for the cleaner (inference.py) when the
        # language has the native ordinal word, which reads the number as an ordinal; else it is left out as before.
        digits = _TRAILING_DIGITS_RE.search(S, max(0, m.start(1) - 8), m.start(1))  # bounded; 8 > 5 chars (9,999)
        word = (lang is not None and digits is not None
                and _inf._ordinal_word(digits.group(0).replace(",", ""), lang) is not None
                and not _inf._month_adjacent(S, digits.start(), m.end(1), lang))
        mark(*m.span(1), "keep" if word else "ordinal", "ordinal")
    return roles, seen


#: bound classes whose label (translit of the Latin, digits raw) asrnorm would read wrongly or not at all
_UNSUPPORTED_BOUND = frozenset({"currency", "scale_abbr", "by", "ampm", "ordinal"})


#: 6.3: TTS readings of URL / e-mail pieces where translit's reading is not what people say (the label keeps
#: translit's). A TLD key is used only after a dot in the last labels of the host (``www.example.com``, ``x.co.in``);
#: ``example`` (the placeholder domain) anywhere in a URL / e-mail. hi: कॉम ऑर्ग इन नेट एडु गव को एग्ज़ाम्पल (the
#: gold readings of the acceptance pack); other languages keep translit's readings unless listed.
_URL_TLDS = frozenset("com org in net edu gov co io".split())
_URL_WORDS = {
    "hi": {"com": _inf._c(0x0915, 0x0949, 0x092E), "org": _inf._c(0x0911, 0x0930, 0x094D, 0x0917),
           "in": _inf._c(0x0907, 0x0928), "net": _inf._c(0x0928, 0x0947, 0x091F), "edu": _inf._c(0x090F, 0x0921, 0x0941),
           "gov": _inf._c(0x0917, 0x0935), "co": _inf._c(0x0915, 0x094B),
           "example": _inf._c(0x090F, 0x0917, 0x094D, 0x091C, 0x093C, 0x093E, 0x092E, 0x094D, 0x092A, 0x0932)},
}
#: the rest of a URL body after a TLD piece: more short labels, then the end, a path, a port or a query
_URL_HOST_TAIL_RE = re.compile(r"(?:\.[A-Za-z]{2,6})*(?:[/:?#]|\Z)")
#: 6.5: a bare domain token (``amazon.in``, ``shop.example.com``): dot-separated ASCII labels (each with a letter) and a
#: lower-case TLD of ``_URL_TLDS`` as the whole token, optionally in brackets / quotes and followed by sentence
#: punctuation; read like the host of a URL (``amazon dot in``). Not a domain: an abbreviation label (``etc.in``,
#: ``Mr.in``, ``e.g.in``: every label has 2+ characters), a path / port / query behind it (``amazon.in/shop``: left as before), digits only (``3.in``).
_BARE_DOMAIN_RE = re.compile(
    r"(?P<lead>[(\[{\"'" + _inf._c(0x201C, 0x2018) + r"]*)"
    r"(?P<dom>(?:[A-Za-z0-9-]+\.)+(?:" + "|".join(sorted(_URL_TLDS)) + r"))"
    r"(?P<tail>[.,;:!?)\]}\"'" + _inf._c(0x201D, 0x2019) + r"]*)\Z")
_NOT_A_DOMAIN_LABEL = frozenset("etc vs eg ie mr mrs ms dr st no approx".split())
#: the longest host name (RFC 1035); a longer token is not read as a bare domain (also bounds the regex work)
_BARE_DOMAIN_MAX = 253


def _bare_domain(tok: str):
    """``(lead, domain, tail)`` of a whole-token bare domain, else None (``_BARE_DOMAIN_RE``). The regex has no nested
    quantifier (linear time on any token); "each label has a letter" is checked here."""
    m = (_BARE_DOMAIN_RE.match(tok) if "." in tok and tok.isascii() and len(tok) <= _BARE_DOMAIN_MAX + 8
         else None)
    if m is None or len(m.group("dom")) > _BARE_DOMAIN_MAX or any(
            lab.lower() in _NOT_A_DOMAIN_LABEL or len(lab) < 2 or lab[0] == "-" or lab[-1] == "-"
            or not any(c.isalpha() for c in lab) for lab in m.group("dom").split(".")):
        return None
    return m.group("lead"), m.group("dom"), m.group("tail")


class _Reader:
    """Reads one input (one call of ``spoken_form``); collects the spans and the span kinds."""

    _URL_SEPS = {".": "dot", "@": "at", "/": "slash", "-": "dash", "_": "underscore", ":": "colon"}

    def __init__(self, S: str, lang: str, ov: dict):
        self.S, self.lang, self.ov = S, lang, ov
        self.roles, seen = _bound(S, lang)
        self.shouted = _shouted(S) if _CAPS_RUN_RE.search(S) else frozenset()
        self.spans: list = []
        self.kinds: set = set()
        self.label_unsupported = bool(seen & _UNSUPPORTED_BOUND)
        # 6.4: offsets of the English-style alphanumerics (``5G``, ``B2B``: ``inference._EN_ALNUM_RE``) whose Latin no
        # number rule claims (a unit, scale or currency letter keeps its reading)
        self.en_alnum = set()
        for s, e in _inf._en_alnum_spans(S, lang):
            if not any(i in self.roles for i in range(s, e)):
                self.en_alnum.update(range(s, e))

    def _span(self, start: int, end: int, kind: str, tts: str, label: str):
        self.kinds.add(kind)
        self.spans.append(Span(self.S[start:end], start, end, kind, tts, label))

    def _caps(self, run: str, start: int, tts: str, kind: str):
        """Caps rule, TTS side (the label stays translit's). An ALL-CAPS run of 2-6 letters (plural ``s`` allowed),
        in this order: a caller's override wins (handled by the caller); the keep-as-word table
        (``_caps_words.KEEP_AS_WORD``, read as that word; since latin-read-1.3b also a listed run of 7-8 letters,
        ``INTERPOL``); inside shouted text or an English word of 4+ letters (``FREE``, ``GATE``): translit's word
        stays; the spell table (``_caps_words.SPELL_LETTERS``): spelled; since latin-read-1.3b a pronounceable run of
        4+ letters (``_pronounceable`` on the stem, ``NAFED``, ``AYUSH``) keeps translit's word reading (the
        latin-read-1.0 reading), unless that reading is itself the letter spelling; anything else is read as spaced
        letter names (``_tts_letters``). Returns (tts, kind)."""
        m = _CAPS_RUN_RE.fullmatch(run)
        if (m is None and len(run) == 1 and run.isupper() and run.isascii() and run not in "AI"
                and _has_tts_names(self.lang) and _lookup(self.ov, run) is None
                and tts == _spaced_letters(run.lower(), self.lang)):
            return _tts_letter(run.lower(), self.lang), kind  # 6.5: a lone capital: the TTS letter name (te ``plan B``)
        if m is None:
            m = _LONG_KEEP_RE.fullmatch(run)
            if m is None or m.group(1) not in _CW.KEEP_AS_WORD:
                return tts, kind
        if _lookup(self.ov, run) is not None:
            return tts, kind
        stem, plural = m.groups()
        lang = self.lang
        word = _keep_word(stem, lang)
        if word is not None:
            new = _glue(word, _plural_tail(lang), lang) if plural else word
            return (tts, kind) if new == tts else (new, "override")
        key = stem.lower()
        if start in self.shouted or (len(stem) >= 4 and _english_word(key)):
            return tts, kind
        if (stem not in _CW.SPELL_LETTERS and _pronounceable(stem) and kind != "letters"
                and tts != _spaced_letters(run.lower(), lang)):
            return tts, kind
        new = _tts_letters(key, lang)
        if plural:
            new = _glue(new, _plural_tail(lang), lang)
        return (tts, kind) if new == tts else (new, "letters")

    def _hyphen_word(self, f: str, at):
        """(start, end, tts, kind) of a hyphenated word read as its joined lexicon word (``Wi-Fi`` -> ``wifi``,
        ``_caps_words.HYPHEN_WORDS``), or None. Offsets are into the folded token ``f``."""
        m = _HYPHEN_WORD_RE.search(f)
        if m is None:
            return None
        key = _CW.HYPHEN_WORDS.get(m.group(0).lower())
        hit = _tc.load_lexicon(self.lang).get(key) if key else None
        if hit is None or any(at(i) in self.roles for i in range(*m.span())) \
                or any(_lookup(self.ov, p) is not None for p in m.group(0).split("-")):
            return None
        return m.start(), m.end(), _tts_of(hit, key, self.lang), "override"  # a project-table reading (A6)

    @staticmethod
    def _offsets(base: int, index, n: int):
        """folded index -> offset in S (``index`` from ``_fold``; ``n`` = len of the source token)."""
        if index is None:
            return lambda i: base + i
        return lambda i: base + (index[i] if i < len(index) else n)

    def word_piece(self, tok: str, base: int):
        """(label, tts) of a digit-free token that holds Latin, at offset ``base`` of ``S``. Without overrides the
        label is what ``translit(tok)`` returns (the same lookups in the same order)."""
        lang, ov = self.lang, self.ov
        v = _lookup(ov, tok)
        if v is not None:
            label, tts = _override_reading(v, tok, lang)
            self._span(base, base + len(tok), "override", tts, label)
            return label, tts
        hit = _tc.load_lexicon(lang).get(tok)
        bound = any(base + i in self.roles for i in range(len(tok)))
        if hit is not None and not bound:  # translit's fast path: the whole token is a lexicon key
            tts = _tts_of(hit, tok, lang)
            self._span(base, base + len(tok), _lexsrc.kind_of(tok, lang) or "lexicon", tts, hit)
            return hit, tts
        f, index = _fold(tok)
        if not _tc._HAS_LATIN.search(f):
            return f, f
        at = self._offsets(base, index, len(tok))
        m = _tc._GLOSS.match(f)
        if m:  # translit-1.1 gloss rule: Latin glued to native text (phoneல, SMSसे, fileఫైల్)
            g = 1 if m.group(1) else 4
            lab, tts, kind = _run(m.group(g), lang, ov)
            tts, kind = self._caps(m.group(g), at(m.start(g)), tts, kind)
            if self.roles.get(at(m.start(g))) == "keep":  # B1 6.2: "°C" (unit after a number) is read by the cleaner
                tts, kind = m.group(g), "number"
            native = m.group(2) if g == 1 else m.group(3)
            self._span(at(m.start(g)), at(m.end(g) - 1) + 1, kind, tts, lab)
            if lab == native:
                return native, native
            return (lab + native, tts + native) if g == 1 else (native + lab, native + tts)
        dotted = [d.span(1) for d in _inf._DOTTED_RE.finditer(f)]
        hyphen = self._hyphen_word(f, at)
        out_l, out_t, pos, prev_role, prev_run = [], [], 0, None, ""
        for r in _tc._LATIN_RUN.finditer(f):
            s, e = r.span()
            between = f[pos:s]
            role = self.roles.get(at(s))
            lab, tts, kind = _run(r.group(0), lang, ov)
            if role == "keep":
                tts, kind = r.group(0), "number"
            elif role == "ampm":
                tts, kind = _tts_letters(r.group(0).lower(), lang), "number"
            elif role == "ordinal":
                tts, kind = "", "number"
            elif hyphen and hyphen[0] <= s < hyphen[1]:  # Wi-Fi -> the reading of wifi, on its first run
                tts, kind = (hyphen[2] if s == hyphen[0] else ""), hyphen[3]
            else:
                tts, kind = self._caps(r.group(0), at(s), tts, kind)
                parts = _CW.SPLIT_WORDS.get(r.group(0).lower())
                if parts and _lookup(self.ov, r.group(0)) is None and _tc.load_lexicon(lang).get(r.group(0).lower()) is None:
                    # pincode -> pin code (B2 6.2), only where translit's lexicon has no reading of the whole word
                    tts, kind = " ".join(_run(w, lang, ov)[1] for w in parts), "override"
                if between == "-":
                    tts, kind = _hyphen_part(prev_run, r.group(0), lang, tts, kind)
            out_l += [between, lab]
            in_dotted = any(a <= pos < b for a, b in dotted)  # the dot before this run is inside U.P.I
            if between == "." and (in_dotted or (role == "ampm" and prev_role == "ampm")):
                between = " "  # U.P.I -> letter names, spaced; a.m -> a m
            elif hyphen and hyphen[0] < s < hyphen[1]:
                between = ""
            elif between == "-" and lang in _HYPHEN_AS_SPACE:
                between = " "
            out_t += [between, tts]
            self._span(at(s), at(e - 1) + 1, kind, tts, lab)
            pos, prev_role, prev_run = e, role, r.group(0)
        out_l.append(f[pos:])
        out_t.append(_suffix_tts(f[pos:]))
        return "".join(out_l), "".join(out_t)

    def mixed_piece(self, tok: str, base: int):
        """(label, tts) of a token that glues digits to Latin (4G, COVID-19, MP3, Rs250, 10am, 2nd)."""
        lang, ov = self.lang, self.ov
        v = _lookup(ov, tok)
        if v is not None:
            label, tts = _override_reading(v, tok, lang)
            self._span(base, base + len(tok), "override", tts, label)
            return label, tts
        f, index = _fold(tok)
        at = self._offsets(base, index, len(tok))
        parts = []  # (type, label, tts, role): type "d" digits, "l" Latin run, "o" other
        raws = []
        pos = 0
        for m in _MIXED_PART_RE.finditer(f):
            if m.start() > pos:
                parts.append(("o", f[pos:m.start()], f[pos:m.start()], None))
                raws.append(f[pos:m.start()])
            raw = m.group(0)
            if raw[0] in _DIGIT_SET:
                tts = raw
                if at(m.start()) in self.en_alnum or _respelt_part_digit(raw, parts, raws, lang):  # 6.4
                    tts = _inf._en_digit_word(raw, lang)
                    self.kinds.add("override")
                parts.append(("d", _digit_words(raw, lang), tts, None))
            else:
                lab, tts, kind = _run(raw, lang, ov)
                role = self.roles.get(at(m.start()))
                if role is not None:
                    tts = {"keep": raw, "ampm": _tts_letters(raw.lower(), lang), "ordinal": ""}[role]
                    kind = "number"
                elif at(m.start()) in self.en_alnum and len(raw) == 1 and kind != "override":
                    # 6.4: the letter of 5G / B2B: its TTS letter name (a caller's override of the letter wins)
                    tts, kind = _tts_letter(raw.lower(), lang), "letters"
                else:
                    tts, kind = self._caps(raw, at(m.start()), tts, kind)
                    if len(parts) >= 2 and raws[-1] == "-" and parts[-2][0] == "l":
                        tts, kind = _hyphen_part(raws[-2], raw, lang, tts, kind)
                self.kinds.add(kind)
                parts.append(("l", lab, tts, role))
            raws.append(raw)
            pos = m.end()
        if pos < len(f):
            parts.append(("o", f[pos:], f[pos:], None))
        out_l, out_t = [], []
        for i, (typ, lab, tts, role) in enumerate(parts):
            prev = parts[i - 1] if i else None
            if prev and {prev[0], typ} == {"d", "l"}:
                out_l.append(" ")
                latin = parts[i] if typ == "l" else prev
                if latin[3] != "keep" and latin[2]:  # a native reading next to raw digits
                    out_t.append(" ")
            elif (typ == "d" and prev and prev[0] == "o" and prev[2] == "-" and i >= 2 and parts[i - 2][0] == "l"
                  and parts[i - 2][3] is None):
                out_t[-1] = " "  # COVID-19 -> COVID 19 (the cleaner's alphanumeric split)
            elif (typ == "l" and prev and prev[2] == "-" and i >= 2 and parts[i - 2][0] == "l"
                  and lang in _HYPHEN_AS_SPACE):
                out_t[-1] = " "  # te: CRISPR-Cas9 -> two words
            elif typ == "d" and prev and prev[0] == "o" and _is_native(prev[1][-1]):
                out_l.append(" ")
            elif typ == "o" and prev and prev[0] == "d" and _is_native(lab[0]):
                out_l.append(" ")
            out_l.append(lab)
            out_t.append(tts)
        label, tts = "".join(out_l), "".join(out_t)
        if _SEP_IN_NUMBER_RE.search(f):
            self.label_unsupported = True  # 1.5GB, 10:30pm: the label reads the digit runs one by one
        self._span(base, base + len(tok), "mixed", _alone(tts, lang), label)
        return label, tts

    def url_piece(self, u: str, base: int):
        """(label, tts) of a URL or e-mail: scheme dropped, ``www`` spelled, separators said (dot, at, slash,
        dash, underscore, colon in translit's readings), words by translit, digit runs as numbers."""
        lang, ov = self.lang, self.ov
        body = re.sub(r"^https?://", "", u, flags=re.I)
        labels, ttss = [], []
        for m in re.finditer(rf"[A-Za-z]+|[{_D}]+|[^A-Za-z{_D}]", body):
            p = m.group(0)
            if p.isascii() and p.isalpha():
                if p.lower() == "www":
                    lab, tts = _tc.spell_letters("www", lang), _tts_letters("www", lang)
                else:
                    lab, tts, kind = _run(p, lang, ov)
                    self.kinds.add(kind)
                    word = _URL_WORDS.get(lang, {}).get(p.lower())
                    if word and _lookup(ov, p) is None and (p.lower() not in _URL_TLDS or (
                            m.start() > 0 and body[m.start() - 1] == "." and _URL_HOST_TAIL_RE.match(body, m.end()))):
                        tts = word  # 6.3: TLD / placeholder domain (the label stays translit's)
            elif p[0] in _DIGIT_SET:
                lab = tts = _digit_words(p, lang)
            elif p in self._URL_SEPS:
                lab, tts, _ = _run(self._URL_SEPS[p], lang, {})
            else:
                continue  # ? = & # % ~ + inside a URL are not spoken
            labels.append(lab)
            ttss.append(tts)
        label, tts = " ".join(labels), " ".join(ttss)
        self._span(base, base + len(u), "url", tts, label)
        self.label_unsupported = True
        return label, tts


def _pad(piece: str, S: str, start: int, end: int) -> str:
    """A space between an inserted reading and a neighbour that is a letter, mark or digit but not a native
    letter or mark (never next to native text: ``ऐपमें`` stays one word)."""
    if not piece:
        return piece
    before = S[start - 1] if start > 0 else ""
    after = S[end] if end < len(S) else ""
    if before and (before.isalnum() or unicodedata.category(before)[0] == "M") and not _is_native(before):
        piece = " " + piece
    if after and (after.isalnum() or unicodedata.category(after)[0] == "M") and not _is_native(after):
        piece = piece + " "
    return piece


# ------------------------------------------------------------------ strict pre-scan


def _symbols(S: str, lang: str, skip) -> list:
    """Characters the cleaner would remove without reading them: So/Sk/Co/Cn symbols and emoji (``©``, ``™``,
    ``°`` when the language has no degree word), variation selectors / keycaps / tag characters, a ZWJ inside an
    emoji sequence, and currency signs other than those read (``€``). Punctuation is never listed here."""
    keep = _T.PUNCT_OK.get(lang, "")
    degree = _inf._w("degree", lang)
    out = []
    for i, ch in enumerate(S):
        if skip(i) or (ch == _DEGREE and degree) or ch in keep or ch in _inf._NEW_INDIC_LETTERS:
            continue
        cp, cat = ord(ch), unicodedata.category(ch)
        if cat in ("So", "Sk", "Co", "Cn") or cp in _inf._STRIP_EMPTY or any(a <= cp <= b for a, b in _inf._EMOJI_RANGES):
            out.append(ch)
        elif cat == "Sc" and ch not in _READ_CURRENCY:
            out.append(ch)
        elif ch == _ZWJ:
            near = S[i - 1:i] + S[i + 1:i + 2]
            if any(unicodedata.category(c) in ("So", "Sk") or ord(c) in _inf._STRIP_EMPTY
                   or any(a <= ord(c) <= b for a, b in _inf._EMOJI_RANGES) for c in near):
                out.append(ch)
    return out


def _only_in_numbers(text: str, c: str) -> bool:
    """Every ``c`` in ``text`` touches a digit (``10:30``, ``1.5``, ``5-10``): read with the number, not fitted."""
    return all((i > 0 and text[i - 1] in _DIGIT_SET) or (i + 1 < len(text) and text[i + 1] in _DIGIT_SET)
               for i, ch in enumerate(text) if ch == c)


def _meaning_dropped(S: str, lang: str, vocab, skip) -> list:
    """Numbers whose sign / range / fraction separator would be lost: the cleaner reads it digit by digit
    (``5/10``), or keeps a ``-`` / ``−`` / ``/`` that the vocabulary lacks (te ``-5``, ``5-10``). Context-free:
    each number is read on its own."""
    out = []
    joined = []
    for m in _NUMBER_RE.finditer(S):
        src = m.group(0)
        if skip(m.start()) or not (_MEANING_CHARS & set(src)):
            continue
        joined.append(m.span())
        r = _alone_result(src, lang)
        lost = vocab is not None and any(c in _MEANING_CHARS and c not in vocab for c in r[0])
        if lost or "numeric_fallback" in r[1]:
            out.append(src)
    # spaced / dash ranges (``5 - 10``, ``5–10``, ``9am-5pm``): the numbers and the separator read alone (am / pm
    # left out); lost when the vocabulary fit removes the separator the cleaner kept (read as a word: kept)
    for m in _RANGE_RE.finditer(S):
        if skip(m.start()) or any(a <= m.start() and m.end() <= b for a, b in joined):
            continue
        text, flags = _alone_result(_AMPM_RE.sub("", m.group(0)), lang)
        seps = [c for c in text if c in _RANGE_SEPS]
        kept = text if vocab is None else fit_vocab(text, vocab)[0]
        if "numeric_fallback" in flags or (seps and sum(c in _RANGE_SEPS for c in kept) < len(seps)):
            out.append(m.group(0))
    return out


# ------------------------------------------------------------------ asrnorm drop classes (predicted)
# Mirror of the numeral classifier of the ASR label normaliser (asrnorm-1.1, the version released with
# translit-1.2): the digit tokens asrnorm cannot read (it drops the row). Code points, not pasted text. Pinned by a
# parity test against asrnorm's own output.

_ASR_UNVERIFIED_UNITS = {
    "mr": frozenset({74, 76}),
    "gu": frozenset({59, 60, 62, 66, 69}),
    "pa": frozenset({29, 31, 39, 45, 47, 59, 69, 73, 76, 89} | set(range(91, 100))),
    "as": frozenset({45, 46, 55, 65, 66, 75, 76}),
    "or": frozenset({35, 65, 69, 75}),
}
_ASR_HUNDRED_YEAR = frozenset({"hi", "bn", "mr"})
_ASR_DECIMAL_OK = frozenset({"en", "hi", "bn", "ta"})
_ASR_PRIORITY = ("phone_id", "time", "date", "range", "unit", "ordinal", "year", "decimal", "unverified", "other",
                 "leftover")
_ASR_QUOTES = "'\"" + _inf._c(0x2019, 0x201D, 0x2032, 0x2033)
_ASR_UNIT_AFTER_RE = re.compile(
    r"\s?(?:%|" + _DEGREE + "|[" + _ASR_QUOTES + r"]|km|kg|cm|mm|ml|mg|gm|kmph|mph|kb|mb|gb|tb|mhz|ghz|hz|ft|lbs|"
    r"oz|rs\.?|inr|usd|sq)(?![A-Za-z])", re.I)
_ASR_CURRENCY_BEFORE_RE = re.compile(r"(?:[" + _inf._RUPEE_SIGN + "$" + _inf._c(0x20AC, 0x00A3, 0x00A5)
                                     + r"]|\b(?:rs|inr|usd)\.?)\s?$", re.I)
_ASR_TIME_WORDS = (  # numerals._TIME_WORD_RE
    (0x092C, 0x091C, 0x0947), (0x0935, 0x093E, 0x091C, 0x0924, 0x093E), (0x0935, 0x093E, 0x091C, 0x0932, 0x0947),
    (0x099F, 0x09BE), (0x099F, 0x09BE, 0x09AF, 0x09BC), (0x09AC, 0x099C, 0x09BE, 0x09A4),
    (0x0B2C, 0x0B3E, 0x0B1C, 0x0B3F), (0x0B1F, 0x0B3E), (0x0B18, 0x0B23, 0x0B4D, 0x0B1F, 0x0B3E),
    (0x0BAE, 0x0BA3, 0x0BBF), (0x0C17, 0x0C02, 0x0C1F, 0x0C15, 0x0C41),
    (0x0C17, 0x0C02, 0x0C1F, 0x0C32, 0x0C15, 0x0C41), (0x0A97, 0x0ABE, 0x0AB3, 0x0AC7),
    (0x0AB5, 0x0ABE, 0x0A97, 0x0ACD, 0x0AAF, 0x0AC7), (0x0A35, 0x0A1C, 0x0A47), (0x0C97, 0x0C82, 0x0C9F, 0x0CC6),
    (0x0D2E, 0x0D23, 0x0D3F),
)
_ASR_TIME_WORD_RE = re.compile(r"\s?(?:am|pm|a\.m|p\.m|o'clock|" + "|".join(_inf._c(*w) for w in _ASR_TIME_WORDS)
                               + r")(?!\w)", re.I)
_ASR_MONEY_WORDS = (  # numerals._MONEY_WORD_RE
    (0x0930, 0x0941, 0x092A, 0x092F, 0x0947), (0x0930, 0x0941, 0x092A, 0x092F, 0x093E),
    (0x0930, 0x0941, 0x092A, 0x090F), (0x099F, 0x09BE, 0x0995, 0x09BE), (0x0BB0, 0x0BC2, 0x0BAA, 0x0BBE, 0x0BAF, 0x0BCD),
    (0x0C30, 0x0C42, 0x0C2A, 0x0C3E, 0x0C2F, 0x0C32, 0x0C41), (0x0C30, 0x0C42, 0x0C2A, 0x0C3E, 0x0C2F, 0x0C3F),
    (0x0CB0, 0x0CC2, 0x0CAA, 0x0CBE, 0x0CAF, 0x0CBF), (0x0D30, 0x0D42, 0x0D2A),
    (0x0AB0, 0x0AC2, 0x0AAA, 0x0ABF, 0x0AAF, 0x0ABE), (0x0A30, 0x0A41, 0x0A2A, 0x0A0F),
    (0x0B1F, 0x0B19, 0x0B4D, 0x0B15, 0x0B3E),
)
_ASR_MONEY_WORD_RE = re.compile(r"\s?(?:" + "|".join(_inf._c(*w) for w in _ASR_MONEY_WORDS)
                                + r"|rupees?|dollars?)(?!\w)", re.I)
_ASR_TOKEN_RE = re.compile(r"\d+(?:[.,:/\-]\d+)*")
_ASR_PHONE_GROUPS_RE = re.compile(r"(?<!\d)\d{3,}(?: \d{3,})+(?!\d)")
_ASR_RANGE_RE = re.compile(r"\d+(?:\.\d+)?\s*[-" + _inf._c(0x2013, 0x2014) + r"]+\s*\d+")
_ASR_DATE_RE = re.compile(r"\d{1,4}([/.\-])\d{1,2}\1\d{1,4}")
_ASR_WESTERN_RE = re.compile(r"\d{1,3}(?:,\d{3})+")
_ASR_INDIAN_RE = re.compile(r"\d{1,2}(?:,\d{2})+,\d{3}")
_ASR_SIGN_MINUS = "-" + _inf._c(0x2212, 0x2013)


def _asr_verified(n: int, lang: str) -> bool:
    bad = _ASR_UNVERIFIED_UNITS.get(lang)
    if bad:
        crore, rest = divmod(n, 10 ** 7)
        lakh, rest = divmod(rest, 10 ** 5)
        thousand, rest = divmod(rest, 1000)
        hundred, rest = divmod(rest, 100)
        if {v for v in (crore, lakh, thousand, hundred, rest) if v} & bad:
            return False
    if lang == "te" and (1100 <= n <= 1199 or (n >= 100000 and n % 100000)):
        return False
    return True


def _asr_lm(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LM"


def _asr_classify(tok: str, text: str, start: int, end: int, lang: str) -> str:
    """asrnorm ``_classify`` + ``_expand``'s verification: a drop class, or ``"expanded"``."""
    # (asrnorm searches the whole prefix; only its last characters can match ``_ASR_CURRENCY_BEFORE_RE``)
    before, left = text[max(0, start - 8):start], (text[start - 1] if start else "")
    right = text[end] if end < len(text) else ""
    if left and (left == "+" or (left in _ASR_SIGN_MINUS and not (start > 1 and text[start - 2].isalnum()))):
        return "other"
    if _ASR_CURRENCY_BEFORE_RE.search(before) or _ASR_UNIT_AFTER_RE.match(text, end):
        return "unit"
    if ":" in tok:
        return "time"
    if "-" in tok:
        return "date" if _ASR_DATE_RE.fullmatch(tok) else "range"
    if "/" in tok:
        return "date"
    if tok.count(".") >= 2:
        return "date" if _ASR_DATE_RE.fullmatch(tok) else "other"
    if (right and _asr_lm(right)) or (left and _asr_lm(left)):
        return "ordinal"  # (asrnorm's English-ordinal branch is for en only, which is not a READ_LANG)
    if "." in tok:
        ip, fp = tok.split(".")
        if "," in ip:
            if not (_ASR_WESTERN_RE.fullmatch(ip) or _ASR_INDIAN_RE.fullmatch(ip)):
                return "other"
            ip = ip.replace(",", "")
        if len(fp) == 2 and int(ip) <= 24 and int(fp) <= 59:
            return "time"
        if len(fp) == 2 and _ASR_TIME_WORD_RE.match(text, end):
            return "time"
        if _ASR_MONEY_WORD_RE.match(text, end):
            return "unit"
        if not (1 <= len(fp) <= 3) or (len(ip) > 1 and ip[0] == "0"):
            return "other"
        if lang not in _ASR_DECIMAL_OK:
            return "decimal"
        return "expanded" if _asr_verified(int(ip), lang) else "unverified"
    if "," in tok:
        if _ASR_WESTERN_RE.fullmatch(tok) or _ASR_INDIAN_RE.fullmatch(tok):
            digits = tok.replace(",", "")
            if len(digits) > 7:
                return "phone_id"
            return "expanded" if _asr_verified(int(digits), lang) else "unverified"
        return "other"
    if len(tok) >= 8 or (len(tok) > 1 and tok[0] == "0"):
        return "phone_id"
    n = int(tok)
    if len(tok) == 4 and 1100 <= n <= 1999:
        if lang not in _ASR_HUNDRED_YEAR:
            return "year"
        high, low = divmod(n, 100)
        ok = _asr_verified(n, lang) and _asr_verified(high, lang) and (low == 0 or _asr_verified(low, lang))
        return "expanded" if ok else "unverified"
    return "expanded" if _asr_verified(n, lang) else "unverified"


def label_unsupported_status(label_text: str, lang: str) -> str:
    """Predicted asrnorm-1.1 ``num_status`` of ``label_text``: ``"none"``, ``"expanded"`` or
    ``"ambiguous:<class>"`` (asrnorm drops such a row). A mirror of asrnorm's numeral classes, so a
    prediction: asrnorm itself decides."""
    text = "".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" and not c.isascii() else c
                   for c in label_text)
    if not any(c.isdigit() for c in text):
        if any(unicodedata.category(c) in ("No", "Nl") for c in text):
            return "ambiguous:leftover"
        return "none"
    classes = set()

    def cover(rx):  # span id per character (0 = none), so that "token inside a span" is O(1)
        ids = [0] * len(text)
        for k, m in enumerate(rx.finditer(text), 1):
            ids[m.start():m.end()] = [k] * (m.end() - m.start())
        return lambda s, e: ids[s] != 0 and ids[s] == ids[e - 1]

    in_phone, in_range = cover(_ASR_PHONE_GROUPS_RE), cover(_ASR_RANGE_RE)
    for m in _ASR_TOKEN_RE.finditer(text):
        s, e = m.span()
        tok = m.group(0)
        if in_phone(s, e):
            classes.add("phone_id")
        elif in_range(s, e) or ("-" in tok and not _ASR_DATE_RE.fullmatch(tok)):
            classes.add("range")
        else:
            classes.add(_asr_classify(tok, text, s, e, lang))
    amb = [c for c in _ASR_PRIORITY if c in classes]
    return "ambiguous:" + amb[0] if amb else "expanded"


# ------------------------------------------------------------------ API


def _versions(lang: str, reading: str) -> dict:
    return {"latin_reader": LATIN_READER_VERSION, "translit": _tc.TRANSLIT_VERSION,
            "lexicon_sha256": _lexsrc.lexicon_sha256(lang), "textnorm": NORMALIZATION_VERSION,
            "inference": INFERENCE_VERSION, "reading": reading,
            **({"latin_v1": _latin_v1_version()} if reading == "latin-v1" else {})}


def _latin_v1_version() -> str:
    from .latin_v1 import LATIN_V1_VERSION

    return LATIN_V1_VERSION


def _resolve_vocab(vocab, model_folder):
    if model_folder is not None:
        if vocab is not None:
            raise TypeError("pass vocab or model_folder, not both")
        return vocab_of(model_folder)
    if vocab is None:
        return None
    if isinstance(vocab, (str, os.PathLike, Mapping)):
        return vocab_of(vocab)
    return frozenset(vocab)


def _read(text: str, lang: str, overrides, vocab, reading: str, strict: bool):
    """(SpokenForm, the inner ``normalize_for_inference`` result of ``tts_text``)."""
    if lang not in READ_LANGS:
        raise SpokenFormError("bad_lang", f"lang {lang!r} is not one of {READ_LANGS}")
    if reading not in _AVAILABLE_READINGS:
        if reading in READINGS:
            raise ValueError(f"reading={reading!r} is not available in {LATIN_READER_VERSION} (it "
                             "lands with textnorm.latin_v1); use reading='translit'")
        raise ValueError(f"reading must be one of {READINGS}, got {reading!r}")
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    try:
        _lexsrc.check_lexicon(lang)
    except _lexsrc.LexiconError as exc:
        raise SpokenFormError("lexicon_missing", str(exc)) from None
    ov = _check_overrides(overrides)
    S = nfc_whitespace(text)
    rd = _Reader(S, lang, ov)

    # URLs / e-mails and HTML tags are read (or removed) whole; everything else per whitespace token
    special = sorted(_inf._url_email_spans(S) + [(m.start(), m.end(), "tag") for m in _inf._HTML_TAG_RE.finditer(S)])
    cut = []
    for s, e, k in special:  # no overlaps (a tag inside a URL belongs to the URL)
        if not cut or s >= cut[-1][1]:
            cut.append((s, e, k))
    label_parts, tts_parts = [], []
    latin_tts = []  # the tts the reader made of the Latin (for the cleaner's letter-name recognisers)

    def plain(seg: str, base: int):
        pos = 0
        for m in re.finditer(r"\S+", seg):
            label_parts.append(seg[pos:m.start()])
            tts_parts.append(seg[pos:m.start()])
            tok, start = m.group(0), base + m.start()
            if not _tc._ANY_LATIN.search(tok):  # native / digits / punctuation: byte for byte
                label_parts.append(tok)
                tts_parts.append(tok)
                for n in _NUMBER_RE.finditer(tok):
                    rd._span(start + n.start(), start + n.end(), "number", _alone(n.group(0), lang), n.group(0))
            elif (dom := _bare_domain(tok)) is not None:  # 6.5: amazon.in -> amazon dot in (the label stays translit's)
                lead, host, tail = dom
                lab, tts = rd.url_piece(host, start + len(lead))
                label_parts.append(_tc.translit(tok, lang))
                tts_parts.append(_pad(lead + tts + tail, S, start, start + len(tok)))
                latin_tts.append(tts)
            else:
                n_spans = len(rd.spans)
                if any(ch in _DIGIT_SET for ch in tok):
                    lab, tts = rd.mixed_piece(tok, start)
                else:
                    lab, tts = rd.word_piece(tok, start)
                    if not any(sp.kind == "override" for sp in rd.spans[n_spans:]):
                        ref = _tc.translit(tok, lang)
                        if lab != ref:  # not expected (the walk does translit's lookups): the label stays translit's
                            _warn_label_mismatch(tok, lang)
                            lab = ref
                label_parts.append(lab)
                tts_parts.append(_pad(tts, S, start, start + len(tok)))
                latin_tts.append(tts)
            pos = m.end()
        label_parts.append(seg[pos:])
        tts_parts.append(seg[pos:])

    pos = 0
    for s, e, k in cut:
        plain(S[pos:s], pos)
        if k == "tag":
            # an HTML tag is not spoken: removed from tts; the label keeps translit's reading of it, which the ASR
            # label normaliser cannot read (``<br>`` -> ``<बीआर>``), so the row is flagged. A tag glued to a word cuts
            # the whitespace token there (``fileఫైల్<br>``: ``fileఫైల్`` is read as its own token).
            rd.label_unsupported = True
            label_parts.append(_tc.translit(S[s:e], lang))
            tts_parts.append(" ")
        else:
            lab, tts = rd.url_piece(S[s:e], s)
            label_parts.append(lab)
            tts_parts.append(_pad(tts, S, s, e))
            latin_tts.append(tts)
        pos = e
    plain(S[pos:], pos)
    pre_label, pre_tts = "".join(label_parts), "".join(tts_parts)

    left_latin: list = []
    if reading == "latin-v1":  # same label / spans, the TTS side read by textnorm.latin_v1
        from . import latin_v1 as _lv1

        def lv1(text: str) -> str:
            # the scheme goes first: the keep pass would split "https://" into "https:, , " (read_latin drops it)
            text = _lv1.strip_url_scheme(_lv1.strip_ordinal_suffixes(text))
            return _lv1.read_latin(normalize_for_inference(text, lang, latin="keep").text, lang)

        def user_override(sp) -> bool:  # kind "override" also marks translit's own lexicon overrides (A6)
            return sp.kind == "override" and _lookup(rd.ov, sp.src) is not None

        pos, parts = 0, []
        for sp in sorted((sp for sp in rd.spans if user_override(sp)), key=lambda sp: sp.start):
            parts += [S[pos:sp.start], sp.tts]  # a caller's override wins in tts too (applied before read_latin)
            pos = sp.end
        pre_tts = "".join(parts) + S[pos:]
        inner = normalize_for_inference(_lv1.strip_url_scheme(_lv1.strip_ordinal_suffixes(pre_tts)), lang,
                                        latin="keep")
        text_out = _lv1.read_latin(inner.text, lang)
        left_latin = [m.group(0) for m in re.finditer(rf"[{_inf._LATIN_INF}]+", text_out)]
        left_latin += _lv1.unread_letters(inner.text)  # ß ø æ ł: no reading, dropped by read_latin
        rd.spans = [sp if sp.kind == "number" else
                    replace(sp, tts_reader="latin-v1", tts=sp.tts if user_override(sp) else lv1(sp.src))
                    for sp in rd.spans]
    else:
        # the project TTS letter names (te long vowels) count as letter names for the cleaner only where the reader
        # emitted them for this text's Latin (``9.30 PM`` -> am/pm, ``CTC 12L``, ``phone 128 GB``); native-only text
        # keeps its pre-B1c reading (``9.30 <te pee em>`` typed in Telugu is a decimal, as before)
        names = _tts_only_names(lang)
        emitted = frozenset(w for t in latin_tts for w in _NAME_TOKEN_RE.findall(t) if w in names) if names else ()
        token = _inf._READER_TTS_NAMES.set(frozenset(emitted))
        try:
            inner = normalize_for_inference(pre_tts, lang, latin="drop")
        finally:
            _inf._READER_TTS_NAMES.reset(token)
        text_out = inner.text
    if vocab is None:
        global _warned_no_vocab
        if strict and not _warned_no_vocab:
            _warned_no_vocab = True
            warnings.warn("textnorm.latin.spoken_form(strict=True) without vocab= / model_folder=: the vocabulary "
                          "check (A7) is skipped", stacklevel=3)
        fitted, removed = text_out, ()
    else:
        fitted, removed = fit_vocab(text_out, vocab)

    special_at = bytearray(len(S))
    for a, b, _ in cut:
        special_at[a:b] = b"\x01" * (b - a)

    def in_special(i: int) -> bool:
        return bool(special_at[i])

    dropped = [d for d in inner.dropped_spans if d] + left_latin
    symbols = _symbols(S, lang, in_special)
    oov = [c for c in removed if unicodedata.category(c)[0] in "LM"]
    meaning = _meaning_dropped(S, lang, vocab, in_special)
    if strict:
        if dropped or symbols:
            raise SpokenFormError("dropped_span", f"would be dropped: {dropped + symbols}", dropped + symbols)
        if oov:
            raise SpokenFormError("oov_char", f"not in the model vocabulary: {oov}", oov)
        if meaning:
            raise SpokenFormError("meaning_dropped", f"sign / range / fraction lost in: {meaning}", meaning)
    flags = set()
    for cond, flag in ((dropped, "latin_dropped"), (symbols, "symbol_dropped"), (oov, "oov_char"),
                       (meaning, "meaning_dropped")):
        if cond:
            flags.add(flag)
    punct_removed = {c for c in removed if unicodedata.category(c)[0] not in "LM"}
    for c in set(pre_tts) - set(text_out):  # mapped / removed by the cleaner's punctuation policy
        if unicodedata.category(c)[0] in "PS" and c not in _READ_SYMBOLS and c not in symbols \
                and not _only_in_numbers(pre_tts, c):
            punct_removed.add(c)
    if punct_removed:
        flags.add("punct_fitted")
    for kind, flag in (("lexicon", "lexicon_used"), ("letters", "letters_used"), ("override", "override_used"),
                       ("expand", "expand_used"), ("rules", "latin_rules_fallback"), ("url", "url_read")):
        if kind in rd.kinds:
            flags.add(flag)
    if reading == "latin-v1":
        flags.add("latin_v1_read")
    if rd.kinds & {"number", "mixed"}:
        flags.add("number_read")
    label_rest = any(ch in _READ_SYMBOLS for ch in pre_label)  # (URL readings hold none)
    if rd.label_unsupported or label_rest or label_unsupported_status(pre_label, lang).startswith("ambiguous"):
        flags.add("label_unsupported")  # also: a symbol tts reads but asrnorm's character filter deletes (500₹, &)
    sf = SpokenForm(
        tts_text=fitted,
        label_text=pre_label,
        spans=tuple(sorted(rd.spans, key=lambda sp: (sp.start, sp.end))),
        flags=frozenset(flags),
        dropped_spans=tuple(dropped + symbols),
        removed_chars=tuple(sorted(punct_removed)),
        versions=_versions(lang, reading),
    )
    return sf, inner


def spoken_form(text: str, lang: str, *, overrides=None, vocab=None, model_folder=None, reading: str = "translit",
                strict: bool = True) -> SpokenForm:
    """Read the Latin (and the numbers) of ``text`` for a ``lang`` model: ``SpokenForm(tts_text, label_text,
    spans, flags, dropped_spans, removed_chars, versions)``. See the module docstring.

    ``overrides``: ``{latin: native text | "@letters"}`` (exact key, then lower-case; a whole token or one Latin
    run; wins over the lexicon in both strings). ``vocab``: the model's characters (``vocab_of(...)``, a config
    path / dict, or any set of characters); ``model_folder``: shorthand for ``vocab=vocab_of(model_folder)``.
    ``reading``: ``"translit"`` (default) or ``"latin-v1"`` (TTS side only; labels unchanged).
    ``strict``: raise ``SpokenFormError`` instead of flagging a silent loss."""
    return _read(text, lang, overrides, _resolve_vocab(vocab, model_folder), reading, strict)[0]


def _read_for_inference(text: str, lang: str, reading: str):
    """``normalize_for_inference(text, lang, latin="read", reading=...)`` : ``spoken_form``
    with ``strict=False`` and no vocabulary, as a ``NormalizationResult``."""
    from .core import FLAGS, NormalizationResult

    sf, inner = _read(text, lang, None, None, reading, strict=False)
    flags = set(inner.flags) | (sf.flags & {"latin_dropped", "symbol_dropped"})
    return NormalizationResult(
        text=sf.tts_text,
        lang=lang,
        normalization_applied=["latin_read"] + list(inner.normalization_applied),
        latin_spans=[],
        flags=[f for f in FLAGS + _inf.INFERENCE_FLAGS if f in flags],
        dropped_spans=list(sf.dropped_spans),
    )
