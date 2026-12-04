"""Inference-mode text cleaner of ``textnorm`` (since NORMALIZATION_VERSION "5"): :func:`normalize_for_inference`.

For text typed into a released model (an app, a demo, a benchmark prompt), never for building the dataset. The
dataset contract is ``normalize_for_chars`` (v5 left it byte-identical to v4; v6 added three script fixes to it,
so they now run in both modes, see stage B). This function returns the
same canonical ``text_char`` form, so a vocabulary built from dataset rows covers its output, but it also reads
what the dataset path leaves raw: every number (no digit is ever left), Latin acronyms (native letter names),
other Latin words (dropped by default), symbols and emoji.

Pipeline
---------------------------------------
(A) Pre-pass on the raw text, for what ``normalize_for_chars`` would otherwise destroy or misread:
    NFC + whitespace collapse; fullwidth U+FF01-FF5E -> ASCII (digits and letters too); NFKC fold of the Latin
    ligatures U+FB00-FB06, the mathematical alphanumerics U+1D400-1D7FF and the letters of the Letterlike
    Symbols block U+2100-214F (``ℹ`` -> ``i``) only; HTML tags (known tag names, ``<b>``, ``<br/>``,
    ``<a href=...>``) removed; Indic + ``latin="drop"``: URLs and e-mails / UPI handles cut as one span each
    (``dropped_spans``), before a digit inside them can be split off or read (a handle = the last domain label
    has a letter and the local part is empty, has a Latin letter or holds >= 7 ASCII/native digits; ``20@kg``
    and ``@Rs.40`` are "at the rate of"); ``°`` -> degree word; variation selectors,
    keycap, tag characters, emoji and other So/Sk symbols removed; P4 mr र्‍ -> ऱ् (the bn/as ত্‍ -> ৎ rule is
    dataset mode since v6); OM where the vocabulary has no sign; ॥ per language; bn ৻ at a sentence end;
    ta number signs ௰ ௱ ௲; formal clock times (ALL ``H:MM`` and ``24:00``, ``H.MM`` before an o'clock
    word, en ``am``/``pm``; before the v4 corpus conventions); ``dd-mm-yyyy`` dates; Latin scale words after a
    number (also ``cr``/``cr.``/``crs``); currency (₹ Rs. Rs INR $ ৳ ૱ ௹) -> the digits stay and the currency
    word goes after them (after a following scale word, then always plural; gu: before, for a sign typed before
    the amount); ``x`` between numbers -> ``×``; mixed alphanumerics split (``4G`` -> ``4 G``, ``COVID-19`` ->
    ``COVID 19``); en: all-caps ``X&Y`` -> spelled letters + "and" (``AT&T`` -> ``A T and T``).
    6.2 (B1, Indic, every latin mode): units right after a number (``5 kg``, ``40 km/h``, ``37°C``, ``200 ml``,
    ``5000 mAh``; ``<unit>/<unit>`` = "per"; ``T.UNIT_WORDS``, a language without the word reads as before); exactly
    two decimals after a rupee / dollar amount -> major + minor unit (``₹45.75`` -> रुपये + पैसे, ``$5.25`` -> cents);
    ``US$`` / ``A$`` / ``USD`` = the dollar sign; ``H.MM`` + am/pm (``3.30 pm``) is a formal clock time like ``H:MM``.
    6.2 (B2, Indic, every latin mode): digits within 1-3 tokens after a cue word (PIN / pincode / phone / mobile / call /
    dial / helpline / tel, native words and their translit readings, ``T.CUE_WORDS``) are read digit by digit per group
    (``1800 123 4567``); fractions (``1/2`` ``3/4`` ``1/3`` ``2/3``, ``½ ¼ ¾``, mixed ``1½`` / ``2 1/2``, any other small
    ``a/b`` as "<a> by <b>"; dates, month/year and decimals excluded); English ordinal suffixes glued to 1-2 digits
    (``1st`` ``21st`` -> पहला इक्कीसवाँ; not next to a month name) and native ordinal suffixes after digits (``1ला``
    ``1வது``); grouped or currency-sign amounts of 10-13 digits -> crore words (``1,00,00,00,000`` -> सौ करोड़; bare
    10+ digit strings stay digit by digit). ``numbers.MAX_CARDINAL_DIGITS`` is untouched.
(B) ``normalize_for_chars`` unchanged (dataset rules, including the v4 conventions for dates/percent and, since
    v6, bn/as ত্‍ -> ৎ, ml AU sign ൌ -> ൗ and ml dot reph ൎ+C -> ർ+C / ൎയ്യ -> ര്യ). If it
    verbalized digits, it runs once more: its context rules (hi/pa I-danda, a Latin gloss after a word) saw the
    raw digit as the neighbour and may fire now that the number is a word.
(C) Post-pass on its output: numbers still raw (generic decimal, percent, ``dd/mm/yyyy`` and ``dd.mm.yyyy``
    dates, then the digit-by-digit fallback, flag ``numeric_fallback``); Indic + ``latin="drop"``: all-caps
    ``X&Y``, dotted acronyms (``U.S.A.``), ``[A-Z]{2,6}`` acronyms and single capitals -> letter names, then
    every other Latin span is dropped (``Latin & Latin`` is one span; the Latin class here also covers Latin
    Extended Additional / C / D / E and the IPA blocks, ``Việt``, ``ẞ``; ``core._LATIN`` is unchanged; flag
    ``latin_dropped``, text in ``dropped_spans``); ``& / @ + × % =`` read or removed; markup ``< > _ * #``
    stripped; ``…`` -> ``.``; punctuation the language's training vocabulary lacks is mapped to one it has or
    dropped (flag ``symbol_dropped``); empty brackets and orphan punctuation left by a drop are removed; last,
    te nakaara pollu U+0C5D -> న്. (The v5 ml script fixes moved to dataset mode in v6; stage D applies them to
    whatever the post-pass changed, e.g. a dot reph before a letter name.)
Call it per sentence: the cost grows with length and with the number of digit groups (corpus p95 <= 0.5 ms;
a 330-character digit-heavy text takes about 1.7 ms).

(D) ``normalize_for_chars`` again: canonicalizes table spellings (as র -> ৰ, nukta, chillu). The result is
    a fixpoint of ``normalize_for_chars`` and ``normalize_for_inference`` is idempotent in both ``latin`` modes
    (tests, the all-row check and the fuzz runs).

``latin="keep"`` (IPA / eSpeak consumers, whose Latin reading is ``phonemes``' en-us voice): Latin text and
acronyms stay; everything else is as above. ``en`` never drops or spells Latin.
``latin="read"`` (since INFERENCE_VERSION "6.1"): Indic Latin is read in native script by
``textnorm.latin.spoken_form(text, lang, reading=..., strict=False)`` (translit-1.2 readings, imported lazily),
then the ``drop`` pipeline runs on the result (step ``latin_read``); en: same as ``keep``. In "6.1" ``drop`` /
``keep`` output was byte-identical to "6"; "6.2" changes it only for the number classes listed under (A).
``result.text`` is ``text_char`` form; eSpeak consumers call ``espeak_layer(result.text, lang)``.

Flags: ``normalize_for_chars`` flags except ``numeric_unsupported`` (always resolved here), plus
``INFERENCE_FLAGS``. All tables are in ``_inference_tables.py`` (generated, code points only).
Known limits: see the package docstring.
"""

from __future__ import annotations

import contextvars
import json
import os
import re
import string
import unicodedata
from collections.abc import Iterable, Mapping

from . import _caps_words as _CW
from . import _inference_tables as T
from . import numbers as N
from .core import FLAGS, NormalizationResult, _check_lang, _LATIN, nfc_whitespace, normalize_for_chars

__all__ = ["INFERENCE_FLAGS", "INFERENCE_STEPS", "INFERENCE_VERSION", "LATIN_MODES", "PAUSE_LIKE", "fit_vocab",
           "normalize_for_inference", "vocab_of"]

#: Version of the inference cleaner. "6.1" = v6 plus ``latin="read"`` (``drop`` / ``keep`` byte-identical to "6").
#: "6.2" = 6.1 plus the number rules of design_v9_b1 (units after a number, two-decimal currency with paise/cents,
#: ``US$``, ``H.MM am/pm`` times, fractions, English / native ordinals, grouped or currency amounts of 10-13 digits,
#: digits after a cue word): ``drop`` / ``keep`` output differs from "6.1" ONLY for inputs of those classes
#: (pinned golden ``inference_golden_d8570df3.json``). The dataset contract stays ``NORMALIZATION_VERSION`` "6".
#: "6.3" (latin-read-1.3a) = 6.2 plus more digit cue words (OTP, WhatsApp / toll-free spellings, a service number
#: before dial / call), Hindi-family irregular ordinals after a written suffix (``1वां`` -> पहला) and ordinals past 99
#: (``100th``), a bare hour + am/pm (``6 pm`` -> छह बजे पी एम), hour 0 read as 12 (``00:45``), a ``dd/mm`` date
#: without a year (``15/08``), more units (``sq ft``, ``m²``, ``ha``, ``dL``, ``Mbps`` ...), ``<unit>/<unit>`` for any two
#: known units and price rates (``25 ₹/kg``), single letters after a number (``5 g``, ``2 L``, ``10 m``, ``60 W``) and,
#: in the Latin reader, hi URL endings (``.com`` ...) and the keep-as-word table of ``caps-words-2026.12.03``;
#: ``drop`` / ``keep`` differ from "6.2" only for inputs of those classes (the URL and acronym rows are read mode only).
#: "6.4" (latin-read-1.3b) = 6.3 plus English-style alphanumerics, more fraction forms and the pronounceable
#: ALL-CAPS rule of the Latin reader; ``drop`` / ``keep`` differ from "6.3" only for inputs of those classes.
#: "6.5" (latin-read-1.4) = 6.4 plus more acronym / English-word tables, gender from context for English-style
#: ordinals (hi mr gu pa), bare domains, grouped ordinals, ``MM:SS`` durations, ``K`` / ``B`` after a currency, more
#: fraction cue nouns, half words and units, and the opt-in romanised-input option; ``drop`` / ``keep`` differ
#: from "6.4" only for inputs of those classes.
INFERENCE_VERSION = "6.5"
#: Flags only ``normalize_for_inference`` sets (kept apart from the dataset ``FLAGS``).
INFERENCE_FLAGS = ("numeric_fallback", "latin_dropped", "symbol_dropped")
#: ``"read"``: Latin read by ``textnorm.latin.spoken_form`` (Indic); en: = ``"keep"``.
LATIN_MODES = ("drop", "keep", "read")
#: Inference step names (in ``normalization_applied``, around the ``normalize_for_chars`` steps).
PRE_STEPS = (
    "inf_fullwidth", "inf_compat_fold", "inf_tags_stripped", "inf_url_email_dropped", "inf_en_alnum", "inf_cued_digits",
    "inf_vulgar",
    "inf_units", "inf_ordinals", "inf_fractions", "inf_degree",
    "inf_symbols_stripped", "inf_zwj_sequences", "inf_om_ganda", "inf_double_danda", "inf_ta_number_signs",
    "inf_time", "inf_date", "inf_by_sign", "inf_en_caps_ampersand", "inf_alnum_split", "inf_latin_scale",
    "inf_currency", "inf_big_numbers",
)
POST_STEPS = (
    "inf_numbers", "inf_numeric_fallback", "inf_caps_ampersand", "inf_acronyms", "inf_latin_dropped",
    "inf_symbols_read", "inf_markup_stripped", "inf_punct_mapped", "inf_orphans_removed", "inf_script_fixes",
)
#: the step of ``latin="read"``: ``textnorm.latin`` replaced the Latin before the ``drop`` pipeline ran
READ_STEPS = ("latin_read",)
INFERENCE_STEPS = PRE_STEPS + POST_STEPS + READ_STEPS


def _c(*cps: int) -> str:
    return "".join(map(chr, cps))


_D = re.escape(N.DIGIT_CHARS)
_DIGIT_SET = frozenset(N.DIGIT_CHARS)
#: word characters: \w plus every Indic letter and mark (vowel signs are not \w)
_W = r"\w" + _c(0x0900) + "-" + _c(0x0DFF)

# ------------------------------------------------------------------ (A) pre-pass tables

_FULLWIDTH = {c: c - 0xFEE0 for c in range(0xFF01, 0xFF5F)}
_FULLWIDTH[0x3000] = 0x20  # ideographic space
#: NFKC-folded in the pre-pass (NFC keeps them): Latin ligatures U+FB00-FB06 (``ﬁ`` -> ``fi``),
#: mathematical alphanumerics U+1D400-1D7FF (bold/italic letters and digits) and the letters (category
#: L) of the Letterlike Symbols block U+2100-214F whose NFKC form is Latin (``ℹ`` -> ``i``, ``ℓ`` -> ``l``), so
#: that they drop as Latin; the Hebrew/Greek ones (``ℵ`` -> Hebrew alef, ``Ω``) are left as typed.
#: Nothing else is NFKC-folded.
_LETTERLIKE = "".join(
    chr(cp) for cp in range(0x2100, 0x2150)
    if unicodedata.category(chr(cp))[0] == "L" and unicodedata.normalize("NFKC", chr(cp)) != chr(cp)
    and all("LATIN" in unicodedata.name(ch, "") for ch in unicodedata.normalize("NFKC", chr(cp))))
_COMPAT_FOLD_RE = re.compile("[" + _c(0xFB00) + "-" + _c(0xFB06) + _c(0x1D400) + "-" + _c(0x1D7FF)
                             + re.escape(_LETTERLIKE) + "]")
#: an HTML/XML tag (``<b>``, ``</b>``, ``<br/>``, ``<a href=...>``), removed before ``/`` is read.
#: Known tag names only, and attributes only when they contain ``=`` (``x<y and y>z`` is not a tag).
_HTML_TAGS = ("a abbr b big blockquote body br center cite code dd del div dl dt em font h1 h2 h3 h4 h5 h6 head "
              "hr html i img ins kbd li mark ol p pre q s small span strike strong sub sup table tbody td th "
              "thead tr tt u ul")
_HTML_TAG_RE = re.compile(r"</?(?:" + "|".join(_HTML_TAGS.split()) + r")(?![A-Za-z0-9])"
                          r"(?:\s+[^<>=]*=[^<>]*?)?\s*/?>", re.I)
_DEGREE = _c(0x00B0)
_STRIP_EMPTY = frozenset([*range(0xFE00, 0xFE10), 0x20E3, *range(0xE0020, 0xE0080)])  # VS, keycap, tags
_EMOJI_RANGES = ((0x1F000, 0x1FAFF), (0x2600, 0x27BF))
_ZWJ = _c(0x200D)
_EYELASH_RA_OLD = _c(0x0930, 0x094D, 0x200D)       # र्‍
_EYELASH_RA = _c(0x0931, 0x094D)                   # ऱ्
_TE_NAKAARA_POLLU, _TE_NA_VIRAMA = _c(0x0C5D), _c(0x0C28, 0x0C4D)
_OM_SIGNS = _c(0x0950, 0x0AD0)                     # ॐ, gu ૐ
_DANDA, _DOUBLE_DANDA = _c(0x0964), _c(0x0965)
#: ॥: hi bn or mr as -> ।; gu -> "." (no danda in gu); pa keeps it; as: after a number
#: it means "and a half" (৭॥ = 7½, 6 of 8 corpus rows). Other languages: the punctuation policy below.
_DOUBLE_DANDA_MAP = {"hi": _DANDA, "bn": _DANDA, "or": _DANDA, "mr": _DANDA, "as": _DANDA, "gu": "."}
_AS_HALF_RE = re.compile(rf"([{_D}]+)\s?{_DOUBLE_DANDA}")
_BN_GANDA_END_RE = re.compile(_c(0x09FB) + r"(?=\s|$)")
_TA_SIGNS = {chr(0x0BF0): 10, chr(0x0BF1): 100, chr(0x0BF2): 1000}
_TA_SIGN_RUN_RE = re.compile("[" + _c(0x0BE6) + "-" + _c(0x0BF2) + "]*[" + _c(0x0BF0) + "-" + _c(0x0BF2) + "]["
                             + _c(0x0BE6) + "-" + _c(0x0BF2) + "]*")
#: H:MM, or H.MM when an o'clock word (or en am/pm) follows (``10.30`` alone stays a decimal)
_TIME_RE = re.compile(rf"(?<![{_D}:.,/])([{_D}]{{1,2}})([:.])([{_D}]{{2}})(?![{_D}]|[:.,/][{_D}])")
#: en: ``am`` / ``pm`` / ``a.m.`` after a time (read "a m" / "p m"). The dot after ``am`` is never
#: taken (it is a full stop); the final dot of ``a.m.`` is handled in ``_times``
_EN_AMPM_RE = re.compile(r"\s*([AaPp])(\.)?\s?[Mm](?![A-Za-z])")
_SPACES_RE = re.compile(r"\s+")
_HYPHEN_DATE_RE = re.compile(rf"(?<![{_D}\-])([{_D}]{{1,2}})-([{_D}]{{1,2}})-([{_D}]{{4}})(?![{_D}]|-[{_D}])")
_NEXT_WORD_RE = re.compile(r"\s+(\S+)")
#: a Latin scale word after a number; ``cr`` / ``cr.`` / ``crs`` = crore (the abbreviation dot is
#: consumed unless it ends the text)
_LATIN_SCALE_RE = re.compile(rf"(?<=[{_D}])\s*\b(?:(thousands?|lakhs?|lacs?|crores?|millions?|billions?)\b"
                             rf"|(crs?)\b(?:\.(?!\s*$))?)", re.I)
_RUPEE_SIGN, _TAKA_SIGN = _c(0x20B9), _c(0x09F3)
_GU_RUPEE_SIGN, _TA_RUPEE_SIGN = _c(0x0AF1), _c(0x0BF9)
_NUM = rf"[{_D}](?:[{_D}]|[,.](?=[{_D}]))*"
#: ``US$`` / ``A$`` / ``S$`` (1-2 capitals) / ``USD`` before the amount belong to the dollar sign (6.2: ``US$ 5`` was "यू एस पाँच डॉलर" / "असपाँच डॉलर")
_CUR_PREFIX_RE = re.compile(
    rf"(?P<cur>{_RUPEE_SIGN}|{_TAKA_SIGN}|{_GU_RUPEE_SIGN}|{_TA_RUPEE_SIGN}|(?:(?<![A-Za-z])[A-Z]{{1,2}})?\$"
    rf"|(?<![A-Za-z])(?:Rs\.?|INR|USD)(?![A-Za-z]))"
    rf"\s?(?P<num>{_NUM})(?P<dash>\s*/-)?")
_CUR_SUFFIX_RE = re.compile(
    rf"(?<![{_D}.,])(?P<num>{_NUM})\s?(?P<cur>{_RUPEE_SIGN}|{_TAKA_SIGN}|{_GU_RUPEE_SIGN}|{_TA_RUPEE_SIGN})"
    rf"(?P<dash>\s*/-)?")
_BY_SIGN_RE = re.compile(rf"(?<=[{_D}])\s*[xX]\s*(?=[{_D}])")
_ALNUM_RE = re.compile(r"[A-Za-z]+")
_CAPS_AMP_RE = re.compile(r"(?<![A-Za-z])([A-Z]{1,6})\s*&\s*([A-Z]{1,6})(?![A-Za-z])")

# ---- 6.2: units after a number (design 2.2). Words: ``T.UNIT_WORDS`` (CLDR long names + a 2nd source per word,
# see ``_inference_tables.py``); a unit a language has no 2-source word for is left as before.
#: symbol -> concept key of ``T.UNIT_WORDS``. Only directly after a number. Single letters (m l L g W) are units since
#: 6.3 (``_UNIT_SYMBOLS_63`` and the guards of ``_unit_letter_ok``; V is not; ``L`` after a rupee amount is lakh,
#: ``m`` after a dollar amount million, see ``_currency_letters``). All-caps CM / MM / ML / MG are left alone (titles, ``2024 ML``);
#: ``in`` / ``s`` / ``h`` are not units here. Storage units (``_LETTER_UNIT_SYMBOLS``: KB MB GB TB) are not converted
#: either: ``128 GB`` keeps the 0.3.0 reading, its letter names (hi जी बी, what people say), not the CLDR long name
#: (गीगाबाइट). As the numerator of a rate (``85 MB/s``) a storage unit keeps the 6.2 per-rule reading with the
#: ``T.UNIT_WORDS`` word (hi "पचासी मेगाबाइट प्रति सेकंड", every mode), where the language has ``T.UNIT_PER`` and the
#: denominator word; elsewhere the rate is left as before (te "ఎం బీ లేదా ఎస్").
_LETTER_UNIT_SYMBOLS = ("KB", "MB", "GB", "TB")
_UNIT_SYMBOLS = {
    "km": "km", "Km": "km", "KM": "km", "kms": "km", "Kms": "km", "cm": "cm", "mm": "mm", "ft": "ft",
    "kg": "kg", "Kg": "kg", "KG": "kg", "kgs": "kg", "Kgs": "kg", "gm": "g", "gms": "g", "mg": "mg",
    "ml": "ml", "mL": "ml",
    "mAh": "mAh", "kW": "kW", "KW": "kW", "MW": "MW", "kWh": "kWh",
    "Hz": "Hz", "kHz": "kHz", "MHz": "MHz", "GHz": "GHz",
    "hr": "hr", "hrs": "hr", "min": "min", "mins": "min", "sec": "sec", "secs": "sec",
}
#: speed units: whole pattern from CLDR (``T.UNIT_SPEED``)
_UNIT_SPEED_SYMBOLS = {"mph": "mph", "km/h": "kmph", "Km/h": "kmph", "KM/H": "kmph", "km/hr": "kmph", "kmph": "kmph",
                       "Kmph": "kmph", "KMPH": "kmph", "kmh": "kmph", "m/s": "mps"}
#: ``<unit>/<unit>`` -> "<unit> per <unit>" (languages with ``T.UNIT_PER``): the denominator symbols
_UNIT_DENOMINATORS = {"h": "hr", "hr": "hr", "s": "sec", "sec": "sec", "min": "min", "m": "m", "l": "l", "L": "l",
                      "kg": "kg", "g": "g"}
_UNIT_DEGREES = _c(0x00B0, 0x00BA, 0x02DA)  # ° º ˚ (before C / F); ℃ ℉ are one character
_UNIT_CELSIUS, _UNIT_FAHRENHEIT = _c(0x2103), _c(0x2109)

# ---- 6.3: more units, ``<unit>/<unit>`` for any two known units, price rates, single letters after a number
# (single letters). Words: ``T.UNIT_WORDS_63`` (CLDR 49 long names + a 2nd source; ``_unit_words`` merges it with ``T.UNIT_WORDS``);
# per word: ``T.UNIT_PER`` and ``T.UNIT_PER_63`` (bn, the word of its CLDR speed patterns). The 6.3 symbols are kept out
# of ``_UNIT_SYMBOLS`` so that the quantity words of the digit cues (``_unit_readings``) stay as in 6.2.
_SUP2, _SUP3 = _c(0x00B2), _c(0x00B3)  # superscript two / three (m2 / m3 written with them)
_UNIT_SYMBOLS_63 = {
    "m" + _SUP2: "sqm", "m" + _SUP3: "m3", "ha": "ha", "dL": "dl", "dl": "dl",
    # single letters after a number (6.3), with the guards of ``_unit_letter_ok`` (V stays a letter)
    "g": "g", "L": "l", "l": "l", "m": "m", "W": "W",
}
_UNIT_LETTERS_63 = frozenset(("g", "L", "l", "m", "W"))
#: 6.5 units (``T.UNIT_WORDS_65`` / ``T.UNIT_SPEED_65``: CLDR long names + a 2nd source per word); symbols that are not
#: ambiguous right after a number. Like the 6.3 ones they stay out of ``_UNIT_SYMBOLS`` (digit-cue quantity words).
_UNIT_SYMBOLS_65 = {
    "ton": "ton", "tons": "ton", "tonne": "ton", "tonnes": "ton", "HP": "hp", "hp": "hp", "tbsp": "tbsp", "Tbsp": "tbsp",
    "tsp": "tsp", "lb": "lb", "lbs": "lb", "oz": "oz", "kcal": "kcal", "Kcal": "kcal", "px": "px",
}
#: rate symbols: (numerator concept, denominator concept), read "<numerator word> <per> <denominator word>"
_UNIT_RATE_63 = {"Mbps": ("Mbit", "sec"), "Gbps": ("Gbit", "sec"), "kbps": ("kbit", "sec"), "Kbps": ("kbit", "sec"),
                 "bpm": ("beat", "min"), "wpm": ("word", "min")}
#: only as the numerator of ``<unit>/<unit>``: a word concept (``words/min``) or None = letter names (``cc/min``)
_UNIT_NUMERATOR_63 = {"words": "word", "word": "word", "cc": None}
#: ``sq ft`` / ``sq. ft.`` / ``sqft`` / ``Sq ft`` / ``sq m``; a final dot only before more text (``1200 sq. ft. का``)
_UNIT_SQ = r"[Ss][Qq]\.?\s?(?:[Ff](?:[Tt]|eet)|[Mm])(?:\.(?=\s+[^\sA-Z]))?"
_UNIT_SQ_RE = re.compile(_UNIT_SQ)
_UNIT_DENOMINATORS_63 = {"day": "day", "days": "day", "ha": "ha", "dL": "dl", "dl": "dl", "ml": "ml", "mL": "ml",
                         "m" + _SUP2: "sqm", "m" + _SUP3: "m3", "km": "km", "cm": "cm", "mm": "mm", "ft": "ft",
                         "mg": "mg", "Kg": "kg", "KG": "kg", "W": "W", "kW": "kW", "kWh": "kWh", "hrs": "hr",
                         "mins": "min", "secs": "sec"}
_UNIT_DEN_ALL = {**_UNIT_DENOMINATORS, **_UNIT_DENOMINATORS_63}
#: the currency sign after the amount of a price rate (``25 ₹/kg``), the signs of ``_CUR_SUFFIX_RE``
_UNIT_CUR_SUFFIX = f"{_RUPEE_SIGN}|{_TAKA_SIGN}|{_GU_RUPEE_SIGN}|{_TA_RUPEE_SIGN}"
#: a label word directly before the number makes a capital ``L`` / ``W`` a label (``Plot 5 W``, hi "<plot> 5 W")
_UNIT_LABELS_LATIN = frozenset("class std standard grade plot flat room block sector gate platform pf ward phase row seat "
                               "coach berth bay hall floor wing tower unit section sec lane road street shop door house "
                               "quarter pocket zone part chapter level stage no number apartment apt villa model "
                               "version ver bus route".split())
_UNIT_LABELS_NATIVE = {"hi": frozenset((  # कक्षा प्लॉट प्लाट फ़्लैट फ्लैट कमरा ब्लॉक सेक्टर गेट प्लेटफ़ॉर्म प्लेटफॉर्म प्लेटफार्म वार्ड सीट कोच
    # मकान नंबर नं भाग अध्याय खंड फ़ेज़ टावर क्वार्टर पॉकेट ज़ोन मंज़िल
    _c(0x0915, 0x0915, 0x094D, 0x0937, 0x093E), _c(0x092A, 0x094D, 0x0932, 0x0949, 0x091F),
    _c(0x092A, 0x094D, 0x0932, 0x093E, 0x091F), _c(0x092B, 0x093C, 0x094D, 0x0932, 0x0948, 0x091F),
    _c(0x092B, 0x094D, 0x0932, 0x0948, 0x091F), _c(0x0915, 0x092E, 0x0930, 0x093E),
    _c(0x092C, 0x094D, 0x0932, 0x0949, 0x0915), _c(0x0938, 0x0947, 0x0915, 0x094D, 0x091F, 0x0930),
    _c(0x0917, 0x0947, 0x091F), _c(0x092A, 0x094D, 0x0932, 0x0947, 0x091F, 0x092B, 0x093C, 0x0949, 0x0930, 0x094D, 0x092E),
    _c(0x092A, 0x094D, 0x0932, 0x0947, 0x091F, 0x092B, 0x0949, 0x0930, 0x094D, 0x092E),
    _c(0x092A, 0x094D, 0x0932, 0x0947, 0x091F, 0x092B, 0x093E, 0x0930, 0x094D, 0x092E),
    _c(0x0935, 0x093E, 0x0930, 0x094D, 0x0921), _c(0x0938, 0x0940, 0x091F), _c(0x0915, 0x094B, 0x091A),
    _c(0x092E, 0x0915, 0x093E, 0x0928), _c(0x0928, 0x0902, 0x092C, 0x0930), _c(0x0928, 0x0902),
    _c(0x092D, 0x093E, 0x0917), _c(0x0905, 0x0927, 0x094D, 0x092F, 0x093E, 0x092F), _c(0x0916, 0x0902, 0x0921),
    _c(0x092B, 0x093C, 0x0947, 0x091C, 0x093C), _c(0x091F, 0x093E, 0x0935, 0x0930),
    _c(0x0915, 0x094D, 0x0935, 0x093E, 0x0930, 0x094D, 0x091F, 0x0930), _c(0x092A, 0x0949, 0x0915, 0x0947, 0x091F),
    _c(0x091C, 0x093C, 0x094B, 0x0928), _c(0x092E, 0x0902, 0x091C, 0x093C, 0x093F, 0x0932)))}
_UNIT_LETTER_PREV_OK = frozenset("([{\"'-:" + _c(0x201C, 0x2018, 0x2013, 0x2014))
_UNIT_PREV_WORD_RE = re.compile(rf"([{_W}]+)\.?\s*\Z")
#: ``2 h 30 m`` / ``1h 5m`` (before) and ``5 m 30 s`` (after): ``m`` is minutes there, not metres
_UNIT_HOURS_BEFORE_RE = re.compile(rf"[{_D}]\s?(?:h|hr|hrs)\.?\s*\Z")
_UNIT_SECONDS_AFTER_RE = re.compile(rf"\s*[{_D}]+\s?(?:s|sec|secs)(?![A-Za-z])")
#: initials / a longer Latin token after the letter: ``2 L.K. Advani``, ``5 L-shaped``, ``2 L K Advani``
#: (a hyphen followed by anything but a space or a digit: ``5 L-शेप``; ``1 L-2 L`` stays a range)
_UNIT_LETTER_AFTER_RE = re.compile(r"-[^\s\d]|[.'" + _c(0x2019) + r"&]?[A-Za-z]|\.\s*[A-Z](?![a-z])|\s+[A-Z](?![A-Za-z])")
#: capital ``L`` = lakh, not a litre, next to a salary / audience word (``salary 10L``, ``10L+``, ``5L views``):
#: Latin words in every language, hi native words (सैलरी पैकेज वेतन सालाना / व्यूज़ डाउनलोड)
_LAKH_WORDS_LATIN = frozenset("salary package income ctc lpa views view downloads download installs subscribers "
                              "followers".split())
_LAKH_WORDS_NATIVE = {"hi": frozenset((
    _c(0x0938, 0x0948, 0x0932, 0x0930, 0x0940), _c(0x092A, 0x0948, 0x0915, 0x0947, 0x091C), _c(0x0935, 0x0947, 0x0924, 0x0928),
    _c(0x0938, 0x093E, 0x0932, 0x093E, 0x0928, 0x093E), _c(0x0935, 0x094D, 0x092F, 0x0942, 0x095B),
    _c(0x0935, 0x094D, 0x092F, 0x0942, 0x091C, 0x093C), _c(0x0935, 0x094D, 0x092F, 0x0942, 0x091C),
    _c(0x0921, 0x093E, 0x0909, 0x0928, 0x0932, 0x094B, 0x0921), _c(0x0921, 0x093E, 0x0909, 0x0928, 0x0932, 0x094B, 0x0921, 0x094D, 0x0938),
    _c(0x0921, 0x093E, 0x0909, 0x0928, 0x0932, 0x094B, 0x0921, 0x0938)))}
_UNIT_NEXT_WORD_RE = re.compile(rf"\s+([{_W}]+)")

_UNIT_ALT = "|".join([_UNIT_SQ] + [re.escape(k) for k in sorted(
    {*_UNIT_SYMBOLS, *_UNIT_SPEED_SYMBOLS, *_LETTER_UNIT_SYMBOLS, *_UNIT_SYMBOLS_63, *_UNIT_SYMBOLS_65, *_UNIT_RATE_63,
     *_UNIT_NUMERATOR_63},
    key=len, reverse=True)])
_UNIT_DEN_ALT = "|".join([_UNIT_SQ] + [re.escape(k) for k in sorted(_UNIT_DEN_ALL, key=len, reverse=True)])
_UNIT_END = rf"(?![A-Za-z{_D}{_SUP2}{_SUP3}])"
_UNIT_RE = re.compile(
    rf"(?<![A-Za-z{_D}.,])(?P<num>[{_D}](?:[{_D}]|[,.](?=[{_D}]))*)(?P<sp>\s?)"
    rf"(?:(?P<temp>[{_UNIT_DEGREES}]\s?[CF](?![A-Za-z{_D}])|[{_UNIT_CELSIUS}{_UNIT_FAHRENHEIT}])"
    rf"|(?P<unit>{_UNIT_ALT})(?:\s?/\s?(?P<den>{_UNIT_DEN_ALT}))?{_UNIT_END}(?!\s?/\s?[A-Za-z])"
    rf"|(?P<cur>{_UNIT_CUR_SUFFIX})\s?/\s?(?P<cden>{_UNIT_DEN_ALT}){_UNIT_END}"  # 6.3 price rate: 25 ₹/kg
    rf"|/\s?(?P<pden>{_UNIT_DEN_ALT}){_UNIT_END})")  # 6.3 price rate ₹60/kg (after a currency sign only)

# ------------------------------------------------------------------ (C) post-pass tables

_DOTTED_RE = re.compile(r"(?<![A-Za-z.])((?:[A-Z]\.)+[A-Z])(?![A-Za-z])")
_ACRONYM_RE = re.compile(r"(?<![A-Za-z])[A-Z]{2,6}(?![A-Za-z])")
#: a single capital (Vitamin D, Plan B, 4G); not an English "A"/"I" before a lowercase word ("A cat")
_SINGLE_CAP_RE = re.compile(r"(?<![A-Za-z'" + _c(0x2019) + r".])(?:[B-HJ-Z]|[AI](?!\s+[a-z]))(?![A-Za-z'"
                            + _c(0x2019) + "])")
#: inference-only Latin letter class: ``core._LATIN`` (U+0041-024F letters, unchanged: dataset mode)
#: plus the other Latin letter blocks (IPA and phonetic extensions, Latin Extended Additional / C / D / E / F / G,
#: superscript/subscript Latin letters), so that drop mode leaves no Latin letter (``Việt``, ``ẞ``)
_LATIN_INF = _LATIN + "".join(_c(a) + "-" + _c(b) for a, b in (
    (0x0250, 0x02AF), (0x1D00, 0x1DBF), (0x1E00, 0x1EFF), (0x2090, 0x209C), (0x2C60, 0x2C7F), (0xA720, 0xA7FF),
    (0xAB30, 0xAB6F), (0x10780, 0x107BF), (0x1DF00, 0x1DFFF))) + _c(0x2071, 0x207F)
_COMBINING = _c(0x0300) + "-" + _c(0x036F)  # combining diacritics that NFC cannot compose stay with their letter
_LATIN_WORD_INF = (rf"[{_LATIN_INF}][{_LATIN_INF}{_COMBINING}]*(?:['{_c(0x2019)}.-][{_LATIN_INF}]"
                   rf"[{_LATIN_INF}{_COMBINING}]*)*")
_LATIN_SPAN_INF_RE = re.compile(rf"{_LATIN_WORD_INF}(?:\s+{_LATIN_WORD_INF})*")
#: a URL: ASCII only, trailing sentence punctuation is not part of it
_URL_RE = re.compile(r"(?<![A-Za-z0-9])(?:https?://|www\.)[!-~]+", re.I)
_URL_TRAIL = frozenset(".,;:!?'\")]}")
#: an e-mail / UPI handle candidate: a local part of ASCII letters/digits/``._%+-`` or native digits (a comma
#: between digits belongs to it, as corpus ``98,277,997973@hdfcbank``), or none (``নয়@okicici``: the Indic word
#: stays), then ``@`` and an ASCII domain. ``_is_handle`` decides.
_EMAIL_RE = re.compile(rf"(?:[A-Za-z0-9._%+-]|[{_D}]|(?<=[{_D}]),(?=[{_D}]))*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*")
_HANDLE_MIN_DIGITS = 7  # a digits-only local part is a phone-number UPI handle from this length on
_LATIN_DROP_RE = re.compile(rf"{_LATIN_WORD_INF}(?:(?:\s+|\s*[&/+]\s*){_LATIN_WORD_INF})*")
_HAS_LATIN_RE = re.compile(rf"[{_LATIN_INF}]")
_KEEP_AMP_RE = re.compile(rf"(?<=[{_LATIN_INF}])\s*&\s*(?=[{_LATIN_INF}])")
_SLASH_DASH_RE = re.compile(r"\s*/-")
_SLASH_WORDS_RE = re.compile(rf"(?<=[{_W}])\s*/\s*(?=[{_W}])")
_MARKUP_RE = re.compile(r"[<>_*#~^{}\\`]")
_EMPTY_BRACKETS_RE = re.compile(r"\(\s*\)|\[\s*\]|\{\s*\}|\"\s*\"")
_PUNCT_RUN_RE = re.compile(r"([,;:])(?:\s*[,;:])+")
_LEADING_PUNCT_RE = re.compile(r"^[\s,;:.|\-" + _DANDA + "]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+(?=[,;:.!?" + _DANDA + "])")
_APOSTROPHES = frozenset("'" + _c(0x2019, 0x2018, 0x02BC))
#: always mapped, whatever the vocabulary (P3 acceptance): … -> ".", « » -> '"', • removed
_ALWAYS_MAP = {_c(0x2026): ".", _c(0x00AB): '"', _c(0x00BB): '"', _c(0x2022): " "}
#: a symbol not in the language's PUNCT_OK goes to the first of these that is, else it is dropped
_PUNCT_FALLBACK = {
    **{ch: ('"', "'") for ch in _c(0x201C, 0x201D, 0x201E, 0x201F, 0x2033, 0x0022)},
    **{ch: ("'", _c(0x2019)) for ch in _c(0x2018, 0x2019, 0x201A, 0x201B, 0x2032, 0x0027)},
    **{ch: ("-", ",") for ch in _c(0x2013, 0x2014, 0x2015, 0x2212, 0x2010, 0x2011)},
    _DANDA: (".",),
    _DOUBLE_DANDA: (_DANDA, "."),
    _c(0x09F7): (_DANDA, "."),   # ৷ (Bengali four-numerator typed as a danda)
    "|": (_DANDA, "."),
    ";": (",",), ":": (",",), "!": (".",), "?": (".",), _c(0x00B7): (".",),
}


# ------------------------------------------------------------------ helpers


def _int(digits: str) -> int:
    return int(N._ascii(digits))


def _card(n: int, lang: str) -> str:
    return N.cardinal(n, lang)


def _letters(caps: str, lang: str) -> str:
    """Letter names of ``caps`` (translit's table). 6.5: where the language has project TTS letter names
    (``_CW.TTS_LETTER_NAMES``, te long vowels) drop mode says the same names as the Latin reader; a lone ``A`` / ``I``
    keeps translit's name (it may be an English word)."""
    ov = _CW.TTS_LETTER_NAMES.get(lang)
    if not ov or (len(caps) == 1 and caps in "AI"):
        ov = {}
    return " ".join(ov.get(ch.lower()) or T.LETTERS[lang][ord(ch) - 0x41] for ch in caps)


#: The project TTS letter names (``_caps_words.TTS_LETTER_NAMES``, te long vowels) that the Latin reader emitted for
#: the Latin of the text being cleaned (set by ``latin._read`` around its cleaner call, empty otherwise). Only these
#: count as letter names for the cleaner's recognisers (am/pm, CTC, quantity words, unit readings): the te long names
#: are ordinary words too (ఏ "which", టీ "tea", జీ), so native-only text is read exactly as before B1c in every mode.
_READER_TTS_NAMES: contextvars.ContextVar = contextvars.ContextVar("textnorm_reader_tts_names", default=frozenset())


def _letter_sets(lang: str) -> list:
    """The A..Z letter-name tables a spelled acronym in the text may use: ``T.LETTERS`` (= translit's) and, when the
    Latin reader spelled this text's Latin with project TTS names (``_READER_TTS_NAMES``, te), a table holding those
    names (every other letter keeps translit's name)."""
    letters = T.LETTERS.get(lang)
    if not letters:
        return []
    ov, emitted = _CW.TTS_LETTER_NAMES.get(lang), _READER_TTS_NAMES.get()
    if not ov or not emitted:
        return [letters]
    tts = [name if (name := ov.get(chr(0x61 + i), n)) in emitted else n for i, n in enumerate(letters)]
    return [letters] if tts == list(letters) else [letters, tts]


def _letter_key(lang: str):
    """Cache key of the recognisers built from ``_letter_sets``."""
    return lang, _READER_TTS_NAMES.get() if lang in _CW.TTS_LETTER_NAMES else frozenset()


def _w(key: str, lang: str):
    """A word from the tables (English from T.EN)."""
    if lang == "en":
        return T.EN.get(key)
    return {
        "decimal": T.DECIMAL, "percent": T.PERCENT, "rupee": T.RUPEE, "rupee_one": T.RUPEE_ONE,
        "dollar": T.DOLLAR, "taka": T.TAKA, "or": T.OR_WORD, "plus": T.PLUS_WORD, "by": T.BY_WORD,
        "at": T.AT_WORD, "and": T.EN_AND, "degree": T.DEGREE, "million": T.MILLION, "billion": T.BILLION,
        "om": T.OM,
    }[key].get(lang)


def _scale_word(key: str, lang: str):
    if lang == "en":
        return T.EN[key]
    if key in ("million", "billion"):
        return _w(key, lang)
    if key == "thousand" and lang in N._FUSED_THOUSANDS:
        return N._FUSED_THOUSANDS[lang]["special"][1][0]
    return N._SCALES[lang][key][0]


def _scale_key(word: str) -> str:
    w = word.lower().rstrip("s")
    return {"lac": "lakh", "cr": "crore"}.get(w, w)


def _pad(words: str, text: str, start: int, end: int, lang: str) -> str:
    """Spacing of inserted words, as in numbers.verbalize_digits: joined to an Indic letter (case suffix),
    separated from a Latin letter (and in en)."""
    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""
    if before.isalpha() and (lang == "en" or N._is_latin_letter(before)):
        words = " " + words
    if after.isalpha() and (lang == "en" or N._is_latin_letter(after)):
        words = words + " "
    return words


def _hour_word(h: int, lang: str) -> str:
    """The hour before an o'clock word: attributive ta/ml ஒரு/ഒരു for 1, te ఒంటి (from ``hour_one``)."""
    t = T.TIME[lang]
    if h == 1 and "hour_one" in t:
        return t["hour_one"].split()[0]
    one = N._ONE_ATTRIBUTIVE.get(lang)
    return one if (h == 1 and one) else _card(h, lang)


def _time_words(h: int, m: int, lang: str) -> str:
    """Formal clock reading. en: ten thirty / seven oh five / ten o'clock."""
    if lang == "en":
        if m == 0:
            return f"{_card(h, lang)} o'clock"
        return f"{_card(h, lang)} {'oh ' if m < 10 else ''}{_card(m, lang)}"
    t = T.TIME[lang]
    one = N._ONE_ATTRIBUTIVE.get(lang)
    if h == 1 and "hour_one" in t:
        if m == 0:
            return t["hour_one"]
        head = t["hour_one"] + " "
    else:
        hw = _hour_word(h, lang)
        if m == 0:
            return hw + t["oclock"]
        head = hw + t["conn"]
    mw = one if (m == 1 and one) else _card(m, lang)
    return head + mw + (t.get("minute_one", t["minute"]) if m == 1 else t["minute"])


def _year(digits: str, lang: str) -> str:
    # v4 year readings in both modes (the research's or/pa/gu/te/kn year styles are a backlog item)
    return N._integer(N._ascii(digits), lang, year_style=len(digits) == 4)


def _date_words(d: int, mo: int, year_digits: str, lang: str):
    if not (1 <= d <= 31 and 1 <= mo <= 12):
        return None
    year = _year(year_digits, lang)
    if lang == "en":
        return f"{N._en_ordinal(d)} {T.EN['months'][mo - 1]} {year}"
    order = T.DATE_ORDER[lang]
    if order == "TA":
        stem = N._drop_final_u(_card(d, lang))
        if stem is not None:
            return f"{N._TA_MONTHS[mo - 1]} {stem}{N._TA_ORDINAL} {N._TA_DATE_WORD} {year}"
        order = "DMY"
    if order == "DMY_NUM":
        return f"{_card(d, lang)} {_card(mo, lang)} {year}"
    if order == "YMD":
        return f"{year} {T.MONTHS[lang][mo - 1]} {_card(d, lang)}"
    return f"{_card(d, lang)} {T.MONTHS[lang][mo - 1]} {year}"


def _day_month_words(seps: str, lang: str):
    """6.3: ``dd/mm`` without a year -> day + month name (``15/08`` -> पंद्रह अगस्त). Guard against
    fractions / scores: both fields two digits, a valid day (1-31) and month (1-12), and the day >= 13 or a field
    zero-padded (``15/08``, ``05/06``, ``25/12``); ``1/2``, ``3/4``, ``10/12``, ``11/12`` stay as before. as (numeric
    dates) and en are not changed."""
    dm = re.fullmatch(r"(\d{2})/(\d{2})", seps)
    if not dm or lang == "en" or lang not in T.MONTHS:
        return None
    d, mo = int(dm.group(1)), int(dm.group(2))
    if not (1 <= d <= 31 and 1 <= mo <= 12 and (d >= 13 or "0" in (dm.group(1)[0], dm.group(2)[0]))):
        return None
    order = T.DATE_ORDER[lang]
    if order == "TA":
        stem = N._drop_final_u(_card(d, lang))
        return f"{N._TA_MONTHS[mo - 1]} {stem}{N._TA_ORDINAL} {N._TA_DATE_WORD}" if stem is not None else None
    if order == "YMD":
        return f"{T.MONTHS[lang][mo - 1]} {_card(d, lang)}"
    if order == "DMY":
        return f"{_card(d, lang)} {T.MONTHS[lang][mo - 1]}"
    return None


#: ``dd/mm`` is a score / marks, not a date, next to these words (``08/10 अंक``, ``स्कोर 25/10``, ``12/05 out of``): Latin in
#: every language, the Devanagari loanwords in hi and mr (अंक नंबर रन विकेट स्कोर, read mode मार्क्स रन्स विकेट्स)
_SCORE_WORDS_LATIN = frozenset("marks mark score scored runs run wickets wicket points out".split())
_SCORE_WORDS_DEVANAGARI = frozenset((
    _c(0x0905, 0x0902, 0x0915), _c(0x0928, 0x0902, 0x092C, 0x0930), _c(0x0930, 0x0928), _c(0x0935, 0x093F, 0x0915, 0x0947, 0x091F),
    _c(0x0938, 0x094D, 0x0915, 0x094B, 0x0930),
    # what the Latin reader makes of "marks" / "runs" / "wickets" in hi / mr read mode: मार्क्स रन्स विकेट्स
    _c(0x092E, 0x093E, 0x0930, 0x094D, 0x0915, 0x094D, 0x0938), _c(0x0930, 0x0928, 0x094D, 0x0938),
    _c(0x0935, 0x093F, 0x0915, 0x0947, 0x091F, 0x094D, 0x0938)))


def _score_context(text: str, start: int, end: int, lang: str) -> bool:
    """A score / marks word right before or after the ``dd/mm`` (or a unit word / symbol after it: ``12/05 kg``)."""
    native = _SCORE_WORDS_DEVANAGARI if lang in ("hi", "mr") else ()
    nxt = _next_word(text, end)
    prv = _PREV_WORD_RE.search(text, max(0, start - 24), start)
    for w in ((text[nxt[0]:nxt[1]] if nxt else ""), (prv.group(1) if prv else "")):
        if w.lower() in _SCORE_WORDS_LATIN or w in native:
            return True
    if nxt:
        w = text[nxt[0]:nxt[1]]
        return w in _unit_word_set(lang) or w in _UNIT_ALL_SYMBOLS
    return False


_unit_word_set_cache: dict = {}
_UNIT_ALL_SYMBOLS = frozenset((*_UNIT_SYMBOLS, *_UNIT_SYMBOLS_63, *_UNIT_SYMBOLS_65, *_UNIT_SPEED_SYMBOLS, *_LETTER_UNIT_SYMBOLS))


def _unit_word_set(lang: str) -> frozenset:
    """Every unit word (singular / plural) of the language's unit tables."""
    got = _unit_word_set_cache.get(lang)
    if got is None:
        got = _unit_word_set_cache[lang] = frozenset(w for forms in _unit_words(lang).values() for w in forms)
    return got


def _number_words(body: str, lang: str):
    """Integer / grouped / decimal body -> words, else None."""
    if any(ch in body for ch in ":/") or body.count(".") > 1:
        return None
    if "." in body:
        int_part, frac = body.split(".")
        int_digits = N._grouped(int_part) if "," in int_part else int_part
        if int_digits is None or "," in frac:
            return None
        return f"{N._integer(int_digits, lang, year_style=False)} {_w('decimal', lang)} {N.read_digits(frac, lang)}"
    if "," in body:
        digits = N._grouped(body)
        return N._integer(digits, lang, year_style=False) if digits else None
    return N._integer(body, lang, year_style=True)


def _fallback_words(token: str, lang: str) -> str:
    """Digit-by-digit reading of every digit run; separators become spaces."""
    parts = re.findall(rf"[{_D}]+", token)
    return " ".join(N.read_digits(p, lang) for p in parts)


# ------------------------------------------------------------------ (A) pre-pass


#: candidates for the symbol strip: not a word char, not space, not in the Indic blocks (vowel signs are not \w)
_SYMBOL_CANDIDATE_RE = re.compile(r"[^\w\s" + _c(0x0900) + "-" + _c(0x0DFF) + "]")


def _strip_symbols(text: str, lang: str) -> str:
    keep = T.PUNCT_OK.get(lang, "")

    def repl(m: re.Match) -> str:
        ch = m.group(0)
        cp = ord(ch)
        if cp in _STRIP_EMPTY:
            return ""
        if any(a <= cp <= b for a, b in _EMOJI_RANGES):
            return " "
        if unicodedata.category(ch) in ("So", "Sk") and ch not in keep:
            return " "
        return ch

    return _SYMBOL_CANDIDATE_RE.sub(repl, text)


def _ta_sign_value(run: str) -> int:
    total, cur, i = 0, None, 0
    while i < len(run):
        ch = run[i]
        if ch in _TA_SIGNS:
            term, last = (cur if cur is not None else 1) * _TA_SIGNS[ch], _TA_SIGNS[ch]
            cur = None
            i += 1
            while i < len(run) and run[i] in _TA_SIGNS and _TA_SIGNS[run[i]] > last:
                last = _TA_SIGNS[run[i]]
                term *= last
                i += 1
            total += term
        else:
            j = i
            while j < len(run) and run[j] not in _TA_SIGNS:
                j += 1
            cur = _int(run[i:j])
            i = j
    return total + (cur or 0)


def _next_word(text: str, end: int):
    """(start, end) of the letters/marks run after whitespace at ``end`` (trailing punctuation excluded)."""
    sp = _SPACES_RE.match(text, end)
    if not sp:
        return None
    j = sp.end()
    while j < len(text) and unicodedata.category(text[j])[0] in "LM":
        j += 1
    return (sp.end(), j) if j > sp.end() else None


#: 6.2 (design 2.7): ``H.MM`` followed by am / pm is a clock time, not a decimal: the am/pm is raw (``3.30 pm``,
#: ``3.30pm``, ``3.30 p.m.``; drop mode drops it afterwards, as for ``3:30 pm``) or the letter names the Latin
#: reader spelled for it (read mode: ``3.30 पी एम``). It is not consumed; only ``H:MM`` gets its reading today.
_AMPM_AFTER_RAW = r"\s?[AaPp]\.?\s?[Mm](?![A-Za-z]|-[A-Za-z])"  # (not AM-FM)
_ampm_after_cache: dict = {}
#: letters whose names are ordinary words in some languages (hi के जी ई आई): a spelled ए एम / पी एम followed by such a name
#: is still a time (``6 पी एम के लिए``). Followed by exactly one other letter name (then a word) it is a 3-letter acronym
#: (``PMO``, ``AMU``); a longer run of letter names after it is another acronym (``10 AM IST``, ``9 am MP3``: a time)
_AMPM_WORD_LETTERS = "EGIK"


def _ampm_after(text: str, end: int, lang: str):
    key = _letter_key(lang)
    rx = _ampm_after_cache.get(key)
    if rx is None:
        spelled = "|".join(sorted({re.escape(letters[ord(a) - 0x41] + " " + letters[ord("M") - 0x41])
                                   for letters in _letter_sets(lang) for a in "AP"}, key=len, reverse=True))
        names = "|".join(sorted({re.escape(letters[ord(c) - 0x41]) for letters in _letter_sets(lang)
                                 for c in string.ascii_uppercase if c not in _AMPM_WORD_LETTERS}, key=len, reverse=True))
        rx = _ampm_after_cache[key] = re.compile(
            rf"(?:{_AMPM_AFTER_RAW}|\s?(?:{spelled})(?![{_W}])(?!-(?![{_D}])[A-Za-z{_W}])(?!\s(?:{names})(?![{_W}])(?!\s(?:{names})(?![{_W}]))))")
    return rx.match(text, end)


def _duration(text: str, m: re.Match, lang: str):
    """6.5: ``MM:SS`` right before a typed seconds word (hi ``00:45 सेकंड``) is a duration, not a clock: ``<MM> <minute
    word> <SS>`` (``<SS>`` alone for ``00``) with the typed word kept after it. Returns (words, end) or None (another
    separator, a language without a seconds / minute word, ``SS`` > 59 or ``00``, or no seconds word next)."""
    words = _unit_words(lang)
    sec, minute = words.get("sec"), words.get("min")
    if m.group(2) != ":" or not (sec and minute):
        return None
    mm, ss = _int(m.group(1)), _int(m.group(3))
    nxt = _next_word(text, m.end())
    if not (1 <= ss <= 59) or nxt is None or text[nxt[0]:nxt[1]] not in {*sec, *T.DURATION_SEC_WORDS.get(lang, ())}:
        return None
    if mm == 0:
        return _card(ss, lang), m.end()
    return f"{_card(mm, lang)} {minute[0] if mm == 1 else minute[1]} {_card(ss, lang)}", m.end()


def _times(text: str, lang: str) -> str:
    """Formal times. A typed o'clock word after the time (``10:30 बजे``, ``10:00 மணிக்கு``):
    - H:00: only the hour is read (attributive one), the typed word supplies "o'clock";
    - H:MM and exactly the o'clock word: it is absorbed (``दस बजकर तीस मिनट``);
    - H:MM and an inflected o'clock word (ta மணிக்கு, te గంటలకు, kn ಗಂಟೆಗೆ): the word is kept with its case and
      the time is read "<H> <MM>" (no doubled o'clock word); as (v4 corpus convention ``বজাত``): বজা is
      replaced by the formal reading and its case suffix stays on মিনিট.
    ``H.MM`` is a time only before such a word (or en am/pm). 24:00 is read like any H:00; en ``am``/``pm``
    after a time -> "a m" / "p m" (no "o'clock")."""
    stem = None if lang == "en" else T.TIME[lang].get("stem")
    oclock = None if lang == "en" else T.TIME[lang]["oclock"].strip()
    out, pos = [], 0
    for m in _TIME_RE.finditer(text):
        h, mi = _int(m.group(1)), _int(m.group(3))
        dur = _duration(text, m, lang) if lang != "en" else None  # 6.5: 00:45 सेकंड = 45 seconds
        if dur is not None:
            out.append(text[pos:m.start()])
            out.append(_pad(dur[0], text, m.start(), dur[1], lang))
            pos = dur[1]
            continue
        if not (h <= 23 and mi <= 59 or h == 24 and mi == 0):
            continue
        if h == 0 and lang != "en" and m.group(2) == ":":  # 6.3: 00:45 / 0:45 -> बारह बजकर पैंतालीस मिनट
            h = 12
        start, end = m.span()
        nxt = _next_word(text, end) if stem else None
        word = text[nxt[0]:nxt[1]] if nxt else ""
        typed = bool(stem and word.startswith(stem))
        ampm = _EN_AMPM_RE.match(text, end) if lang == "en" else None
        dotted_ampm = (m.group(2) == "." and lang != "en" and 1 <= h <= 12 and not typed
                       and _ampm_after(text, end, lang) is not None)
        if m.group(2) == "." and not (typed or ampm or dotted_ampm):
            continue  # a decimal
        if m.group(2) == "." and _currency_before(text, start):
            continue  # "₹3.30 pm": an amount, read by the currency pass
        if ampm:
            words = (_card(h, lang) if mi == 0 else _time_words(h, mi, lang)) + f" {ampm.group(1).lower()} m"
            end = ampm.end()
            if ampm.group(2) and text.startswith(".", end):  # "a.m.": its final dot is taken; it is also the
                end += 1                                      # full stop at the end or before a capital
                rest = text[end:]
                if not rest.strip() or (rest[0].isspace() and rest.lstrip()[0].isupper()):
                    words += "."
        elif typed and mi == 0:
            words = _hour_word(h, lang)
        elif typed and word == oclock:
            words, end = _time_words(h, mi, lang), nxt[1]
        elif typed and lang == "as":
            words, end = _time_words(h, mi, lang), nxt[0] + len(stem)
        elif typed:
            words = f"{_card(h, lang)} {_card(mi, lang)}"
        else:
            words = _time_words(h, mi, lang)
        out.append(text[pos:start])
        out.append(_pad(words, text, start, end, lang))
        pos = end
    out.append(text[pos:])
    return "".join(out)


#: 6.3: a bare hour (1-12) right before am / pm (raw, or the letter names the reader spelled): ``6 pm`` -> छह बजे पी एम
_BARE_HOUR_RE = re.compile(rf"(?<![{_W}.,:/])([{_D}]{{1,2}})(?![{_D}]|[.,:/][{_D}])")  # not glued to a word (MP3 am)
_ampm_before_cache: dict = {}


def _ampm_before(text: str, end: int, lang: str) -> bool:
    """The text before ``end`` ends in am / pm (raw, or the letter names the reader spelled): ``9am`` | ``-5pm``."""
    key = _letter_key(lang)
    rx = _ampm_before_cache.get(key)
    if rx is None:
        spelled = "|".join(sorted({re.escape(letters[ord(a) - 0x41] + " " + letters[ord("M") - 0x41])
                                   for letters in _letter_sets(lang) for a in "AP"}, key=len, reverse=True))
        rx = _ampm_before_cache[key] = re.compile(rf"(?:(?<![A-Za-z])[AaPp]\.?\s?[Mm]\.?|(?<![{_W}])(?:{spelled}))\s*\Z")
    return rx.search(text, max(0, end - 24), end) is not None


def _spelled_code_before(text: str, pos: int, lang: str) -> bool:
    """Two or more letter names right before ``pos`` (``MP3 am`` read as ``एम पी 3 ए एम``): a spelled code. One letter
    name is not enough (hi K = के, G = जी, E = ई are ordinary words: ``शाम के 6 pm``)."""
    names = {n for letters in _letter_sets(lang) for n in letters}
    count, end = 0, pos
    while count < 2:
        prv = _PREV_WORD_RE.search(text, max(0, end - 12), end)
        if not prv or prv.group(1) not in names:
            break
        count, end = count + 1, prv.start(1)
    return count >= 2


def _bare_hour_ampm(text: str, lang: str) -> str:
    """``6 pm`` / ``9 am`` / ``6PM`` / ``9 a.m.`` -> the hour with the o'clock word (``छह बजे``); the am/pm stays (read
    by the reader / dropped in drop mode, as after ``4:15 PM``). Not after a currency sign."""
    if lang == "en" or lang not in T.TIME:
        return text
    out, pos = [], 0
    for m in _BARE_HOUR_RE.finditer(text):
        h = _int(m.group(1))
        a = _ampm_after(text, m.end(), lang) if 1 <= h <= 12 else None
        if a is None or _currency_before(text, m.start()):
            continue
        stem = T.TIME[lang].get("stem")
        nxt = _next_word(text, a.end()) if stem else None
        if nxt and text.startswith(stem, nxt[0]):
            continue  # "6 pm बजे": the o'clock word is typed after the am/pm
        if m.start() > 0 and text[m.start() - 1] == "-" and not _ampm_before(text, m.start() - 1, lang):
            continue  # "5-6 pm" (a range of hours); "9am-5pm" gets both
        if _spelled_code_before(text, m.start(), lang):
            continue  # "MP3 am" read as "एम पी 3 ए एम": a spelled code, not a time
        out.append(text[pos:m.start()])
        out.append(_pad(_time_words(h, 0, lang), text, m.start(), m.end(), lang))
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def _hyphen_dates(text: str, lang: str) -> str:
    def repl(m: re.Match) -> str:
        words = _date_words(_int(m.group(1)), _int(m.group(2)), m.group(3), lang)
        return m.group(0) if words is None else _pad(words, m.string, m.start(), m.end(), lang)

    return _HYPHEN_DATE_RE.sub(repl, text)


def _latin_scales(text: str, lang: str) -> str:
    def repl(m: re.Match) -> str:
        word = _scale_word(_scale_key(m.group(1) or m.group(2)), lang)
        return " " + word if word else m.group(0)

    return _LATIN_SCALE_RE.sub(repl, text)


def _scale_words(lang: str) -> tuple:
    if lang == "en":
        return ("thousand", "lakh", "lakhs", "crore", "crores", "million", "millions", "billion", "billions")
    words = [_scale_word(k, lang) for k in ("thousand", "lakh", "crore", "million", "billion")]
    words += [w for v in N._SCALES[lang].values() for w in v]
    return tuple(sorted({w for w in words if w}, key=len, reverse=True))


def _currency_word(cur: str, amount: str, lang: str, scaled: bool):
    """``scaled``: a scale word follows the amount (``₹1 lakh``): always the plural."""
    one = not scaled and all(ch in _DIGIT_SET for ch in amount) and _int(amount) == 1
    if cur.endswith("$") or cur == "USD":
        return (_w("dollar_one", lang) if one and lang == "en" else None) or _w("dollar", lang)
    if cur == _TAKA_SIGN:
        return _w("taka", lang)
    if cur == _GU_RUPEE_SIGN and lang == "gu" or cur == _TA_RUPEE_SIGN and lang == "ta":
        return T.NATIVE_RUPEE_SIGN_WORD[lang]
    return (_w("rupee_one", lang) if one else None) or _w("rupee", lang)


_TWO_DECIMALS_RE = re.compile(rf"((?:[{_D}]|,(?=[{_D}]))+)\.([{_D}]{{2}})")


def _two_decimals(num: str, cur: str, dollar: bool, lang: str, lead: bool = False):
    """``45.75`` (exactly two decimals after a currency amount) -> ``45 <major> 75 <minor>`` with the digits left
    for the number pass: ``₹45.75`` -> पैंतालीस रुपये पचहत्तर पैसे, ``$5.25`` -> five dollars twenty five cents.
    ``.00`` drops the minor part, ``0.50`` is the minor part alone; major / minor are singular for 1 (रुपया,
    पैसा); a rupee word typed before the amount (gu) puts "and" between the two numbers. None (today's reading) when the language has no minor word or the number is not ``digits[.dd]``."""
    m = _TWO_DECIMALS_RE.fullmatch(num)
    minor = (T.CENT if dollar else T.PAISE).get(lang)
    if m is None or minor is None:
        return None
    whole, frac = m.group(1), _int(m.group(2))
    if "," in whole and N._grouped(whole) is None:
        return None  # "₹12,34.56": not a valid grouping, today's reading
    major = _currency_word(cur, whole.replace(",", ""), lang, scaled=False)
    if not major:
        return None
    big = _big_number(whole, lang)  # 10-13 digit whole: cardinal words, as for an amount without paise
    if big:
        whole = big
    minor_word = minor[0] if frac == 1 else minor[1]
    zero = not big and _int(m.group(1).replace(",", "")) == 0
    if lead:  # gu: the rupee word first, for a sign typed before the amount: "રૂપિયા 1250 અને 50 પૈસા"
        if frac == 0:
            return f"{major} {whole}"
        if zero:
            return f"{frac} {minor_word}"
        and_w = T.FRACTION_AND.get(lang)
        return f"{major} {whole} {and_w} {frac} {minor_word}" if and_w else f"{major} {whole} {frac} {minor_word}"
    if frac == 0:
        return f"{whole} {major}"
    if zero:
        return f"{frac} {minor_word}"
    return f"{whole} {major} {frac} {minor_word}"


def _currency(text: str, lang: str) -> str:
    scales = _scale_words(lang)
    before = lang in T.RUPEE_BEFORE

    def amount(m: re.Match, prefix: bool):
        num, end = m.group("num"), m.end()
        nxt = _NEXT_WORD_RE.match(m.string, end)
        sc = None
        if nxt and m.group("dash") is None:
            w = nxt.group(1)
            sc = next((s for s in scales if w.startswith(s) and not w[len(s):len(s) + 1].isalpha()
                       and unicodedata.category(w[len(s):len(s) + 1] or " ")[0] != "M"), None)
        cur_s = m.group("cur").strip()
        word = _currency_word(cur_s, m.group("num"), lang, scaled=sc is not None)
        if not word:
            return None, m.end()
        dollar = cur_s.endswith("$") or cur_s == "USD"
        rupee = not dollar and cur_s != _TAKA_SIGN
        if sc:
            num, end = f"{num} {sc}", nxt.start(1) + len(sc)
        elif dollar or rupee:  # 6.2: exactly two decimals -> major + minor unit (₹45.75, $5.25)
            minor = _two_decimals(num, cur_s, dollar, lang, lead=before and rupee and prefix)
            if minor is not None:
                return minor, end
        big = None if sc else _big_number(num, lang)  # 6.2: >= 10 digits in a currency amount: cardinal words
        if big:
            num = big
        # gu says the rupee word first only for a sign typed BEFORE the amount (250₹ -> 250 રૂપિયા)
        return (f"{word} {num}" if before and rupee and prefix else f"{num} {word}"), end

    for rx in (_CUR_PREFIX_RE, _CUR_SUFFIX_RE):
        out, pos = [], 0
        for m in rx.finditer(text):
            words, end = amount(m, rx is _CUR_PREFIX_RE)
            if words is None:
                continue
            out.append(text[pos:m.start()])
            out.append(_pad(words, text, m.start(), end, lang))
            pos = end
        out.append(text[pos:])
        text = "".join(out)
    return text



_unit_words_cache: dict = {}


def _unit_words(lang: str) -> dict:
    """``T.UNIT_WORDS`` with the 6.3 words (``T.UNIT_WORDS_63``) added; {} for a language without unit words."""
    got = _unit_words_cache.get(lang)
    if got is None:
        got = _unit_words_cache[lang] = {**T.UNIT_WORDS.get(lang, {}), **T.UNIT_WORDS_63.get(lang, {}),
                                         **T.UNIT_WORDS_65.get(lang, {})}
    return got


def _unit_per(lang: str):
    return T.UNIT_PER.get(lang) or T.UNIT_PER_63.get(lang)


def _unit_concept(sym: str):
    """The ``T.UNIT_WORDS`` concept of a unit symbol (numerator or denominator) or None."""
    if _UNIT_SQ_RE.fullmatch(sym.rstrip(".")):  # (the final dot of "sq. ft." is matched only before more text)
        return "sqm" if sym.rstrip(".")[-1] in "mM" else "sqft"
    return _UNIT_SYMBOLS.get(sym) or _UNIT_SYMBOLS_63.get(sym) or _UNIT_SYMBOLS_65.get(sym) or _UNIT_DEN_ALL.get(sym)


def _rupee_cue_before(before: str, lang: str) -> bool:
    """A rupee cue ends ``before`` (``CTC``, ``Rs``, a native rupee word, the reader's spelling of CTC): a single letter
    after that amount is a scale (``_currency_letters``) or nothing, never a unit."""
    before = re.sub(r"\s*[:\-]?\s*\Z", "", before)
    if re.search(r"(?<![A-Za-z])(?:CTC|Rs\.?|INR|USD)\Z", before):
        return True
    cues = [w for tab in (T.RUPEE, T.RUPEE_ONE, T.NATIVE_RUPEE_SIGN_WORD) for w in (tab.get(lang),) if w]
    cues += [" ".join(letters[ord(ch) - 65] for ch in "CTC") for letters in _letter_sets(lang)]
    ov = _CW.TTS_LETTER_NAMES.get(lang) or {}  # te: the project TTS names, also in native text
    if ov and T.LETTERS.get(lang):
        cues.append(" ".join(ov.get(ch.lower(), T.LETTERS[lang][ord(ch) - 65]) for ch in "CTC"))
    return any(before.endswith(c) and not re.match(rf"[{_W}]", before[-len(c) - 1:-len(c)] or " ") for c in cues)


def _unit_letter_ok(m: re.Match, lang: str) -> bool:
    """Guards of the single letters (6.3): a single letter after a number (``5 g`` ``2 L`` ``10 m`` ``60 W``) is a unit unless
    (1) a currency sign / code is before the number (``$5 L``, ``₹5m``: ``_currency_letters`` already read lakh /
    million), (2) it is written without a space as ``m`` (``10m``: minutes / million) or as ``g`` after a lone 2-6
    (``4g`` / ``5g``: mobile network), (3) more Latin follows it as one token or as initials (``2 L.K. Advani``,
    ``5 L-शेप``, ``2 L K Advani``), (4) a capital ``L`` / ``W`` follows a label word (``Plot 5 W``, ``Class 10 L``,
    hi native labels), (4b) ``2W`` / ``3W`` / ``4W`` (vehicles) glued, a capital ``L`` next to a salary / audience
    word or before ``+`` is a lakh (``salary 10L``, ``10L+``, ``5L views``), (5) ``m`` stands for minutes (``2 h 30 m``, ``5 m 30 s``)."""
    s, start, end = m.string, m.start(), m.end()
    sym, num = m.group("unit"), m.group("num")
    before = s[max(0, start - 8):start].rstrip()
    if (_currency_before(s, start) or (before and unicodedata.category(before[-1]) == "Sc")
            or _rupee_cue_before(s[max(0, start - 40):start], lang)):
        return False
    prev = s[start - 1] if start > 0 else " "
    if not (prev.isspace() or prev in _UNIT_LETTER_PREV_OK or (prev == "/" and start > 1 and s[start - 2] in _DIGIT_SET)):
        return False  # glued to a word or a symbol ("<letter>5W", "=/0L"); "1/2 L" (a fraction) stays a unit
    lone = len(num) == 1 and num in _DIGIT_SET
    if not m.group("sp") and (sym == "m" or (sym == "g" and lone and 2 <= _int(num) <= 6)
                              or (sym == "W" and lone and 2 <= _int(num) <= 4 and prev != "/")):  # 4g / 5g networks, 2W / 4W vehicles (1/2W: a half watt)
        return False
    if _UNIT_LETTER_AFTER_RE.match(s, end):
        return False
    if sym in ("L", "W"):
        prev = _UNIT_PREV_WORD_RE.search(s, max(0, start - 40), start)
        if prev and (prev.group(1).lower() in _UNIT_LABELS_LATIN
                     or prev.group(1) in _UNIT_LABELS_NATIVE.get(lang, ())):
            return False
        if sym == "L":  # a lakh (a salary, an audience), not a litre: ``salary 10L``, ``10L+``, ``5L views``
            nxt = _UNIT_NEXT_WORD_RE.match(s, end)
            words = (prev.group(1) if prev else "", nxt.group(1) if nxt else "")
            if (s.startswith("+", end) or any(w.lower() in _LAKH_WORDS_LATIN or w in _LAKH_WORDS_NATIVE.get(lang, ())
                                              for w in words)):
                return False
    if sym == "m" and (_UNIT_HOURS_BEFORE_RE.search(s, max(0, start - 8), start)
                       or _UNIT_SECONDS_AFTER_RE.match(s, end)):
        return False
    return True


def _unit_rewrite(m: re.Match, lang: str):
    """Replacement of a ``_UNIT_RE`` match (number included) or None (language has no word: unchanged).
    Digits stay (the number pass reads them); the unit word is the singular for exactly 1, else the plural form
    (``T.UNIT_WORDS[lang][concept] = (one, other)``). 6.3: ``<unit>/<unit>`` for any two known units, price rates
    (``25 ₹/kg``, ``₹60/kg``: the currency pass then reads the amount), rate symbols (``Mbps``, ``bpm``), single
    letters after a number (``_unit_letter_ok``)."""
    words = _unit_words(lang)
    if not words:
        return None
    num, sp = m.group("num"), m.group("sp")
    one = all(ch in _DIGIT_SET for ch in num) and _int(num) == 1
    if m.group("cden") or m.group("pden"):  # 6.3 price rate
        den, per = words.get(_unit_concept(m.group("cden") or m.group("pden")) or ""), _unit_per(lang)
        if not (den and per):
            return None
        if m.group("cden"):
            return f"{num}{sp}{m.group('cur')} {per} {den[0]}"
        if not _currency_before(m.string, m.start()):
            return None
        return f"{num} {per} {den[0]}"
    if m.group("temp"):
        t = m.group("temp")
        concept = "fahrenheit" if t[-1] in ("F", _UNIT_FAHRENHEIT) else "celsius"
    else:
        sym = m.group("unit")
        if sym in _LETTER_UNIT_SYMBOLS and not m.group("den"):  # a bare storage unit: letters (0.3.0)
            return None
        if m.group("den") and sym not in _UNIT_SPEED_SYMBOLS:
            if sym in _UNIT_RATE_63:  # "Mbps/..."
                return None
            den, per = words.get(_unit_concept(m.group("den")) or ""), _unit_per(lang)
            if sym in _UNIT_NUMERATOR_63 and _UNIT_NUMERATOR_63[sym] is None:  # cc/min: letter names
                letters = T.LETTERS.get(lang)
                top = (" ".join(letters[ord(ch) - 97] for ch in sym),) * 2 if letters else None
            elif sym in _UNIT_NUMERATOR_63:
                top = words.get(_UNIT_NUMERATOR_63[sym])
            else:
                top = words.get(sym if sym in _LETTER_UNIT_SYMBOLS else _unit_concept(sym) or "")
            if not (den and per and top):
                return None
            return f"{num} {top[0] if one else top[1]} {per} {den[0]}"
        if m.group("den"):  # "km/h/..." not possible: a speed symbol already holds its slash
            return None
        if sym in _UNIT_SPEED_SYMBOLS:
            pattern = (T.UNIT_SPEED.get(lang, {}).get(_UNIT_SPEED_SYMBOLS[sym])
                       or T.UNIT_SPEED_65.get(lang, {}).get(_UNIT_SPEED_SYMBOLS[sym]))
            if not pattern:
                return None
            return pattern.replace("{n}", num)
        if sym in _UNIT_RATE_63:
            a, b = _UNIT_RATE_63[sym]
            top, den, per = words.get(a), words.get(b), _unit_per(lang)
            if not (top and den and per):
                return None
            return f"{num} {top[0] if one else top[1]} {per} {den[0]}"
        if sym in _UNIT_NUMERATOR_63:  # "55 words", "100 cc": only in a rate
            return None
        if sym in _UNIT_LETTERS_63 and not _unit_letter_ok(m, lang):
            return None
        concept = _unit_concept(sym)
    forms = words.get(concept)
    if forms is None:
        return None
    return f"{num} {forms[0] if one else forms[1]}"

# 6.2 single letters after a currency amount: after a rupee amount ``L`` is lakh (``₹5L``, ``Rs 5 L``, ``CTC 12L``), after
# a dollar amount ``m`` / ``M`` is million (``$5m``); 6.5: ``K`` / ``k`` is thousand after any currency amount (``₹5K``,
# ``$5K``) and ``B`` is billion after a dollar amount (``$1B``). Any other single letter after a number (``5L`` water, ``5m``, ``₹5m``,
# ``$5L``) is no unit and keeps its pre-6.2 letter reading.
# ``CTC`` (salary) is a rupee cue; in read mode the reader has spelled it, so its letter names count too.
_CUR_LETTER_RUPEE = (rf"(?:{_RUPEE_SIGN}|{_TAKA_SIGN}|{_GU_RUPEE_SIGN}|{_TA_RUPEE_SIGN}|(?<![A-Za-z])(?:Rs\.?|INR|CTC)(?![A-Za-z])"
                     rf"(?:\s*[:\-](?=\s*[{_D}]))?)")
_CUR_LETTER_DOLLAR = rf"(?:(?:(?<![A-Za-z])[A-Z]{{1,2}})?\$|(?<![A-Za-z])USD(?![A-Za-z]))"
_cur_letter_cache: dict = {}


def _cur_letter_regexes(lang):
    """``(amount + letter regex,)`` for ``lang`` (None: Latin cues only, for the reader)."""
    key = _letter_key(lang) if lang is not None else None
    got = _cur_letter_cache.get(key)
    if got is None:
        rupee = _CUR_LETTER_RUPEE
        extra = []
        if lang is not None:
            extra += [w for tab in (T.RUPEE, T.RUPEE_ONE, T.NATIVE_RUPEE_SIGN_WORD) for w in (tab.get(lang),) if w]
            for letters in _letter_sets(lang):  # the reader's spelling of CTC
                extra.append(" ".join(letters[ord(ch) - 65] for ch in "CTC"))
        if extra:
            alt = "|".join(re.escape(w) for w in sorted(extra, key=len, reverse=True))
            rupee = (rf"(?:{rupee}|(?<![{_W}])(?:{alt})(?![{_W}])"
                     rf"(?:\s*[:\-](?=\s*[{_D}]))?)")
        cur = rf"(?:{rupee}|{_CUR_LETTER_DOLLAR})"
        got = _cur_letter_cache[key] = (
            re.compile(rf"(?P<cur>{cur})(?P<sp>\s?)(?P<num>{_NUM})(?P<sp2>\s?)(?P<letter>[LlMmKkB])(?![A-Za-z{_D}])"),)
    return got


def _currency_letter_word(cur: str, letter: str):
    """The scale word a letter after a currency amount stands for, or None (not a scale there)."""
    if letter in "Kk":  # 6.5: ₹5K / $5K / Rs 5k: thousand after any currency sign (a bare 5K keeps its reading)
        return "thousand"
    if cur.endswith("$") or cur.endswith("USD"):
        return "million" if letter in "mM" else "billion" if letter == "B" else None  # 6.5: $1B
    return "lakh" if letter in "Ll" else None


def _currency_letters(text: str, lang: str) -> str:
    """``₹5L`` -> ``₹5 lakh``, ``$5m`` -> ``$5 million`` (the scale word pass and the currency pass read them)."""
    def repl(m: re.Match) -> str:
        word = _currency_letter_word(m.group("cur"), m.group("letter"))
        return m.group(0) if word is None else f"{m.group('cur')}{m.group('sp')}{m.group('num')} {word}"

    return _cur_letter_regexes(lang)[0].sub(repl, text)


def _units(text: str, lang: str) -> str:
    """6.2 unit table: ``5 kg`` -> ``5 <kilogram word>``, ``40 km/h``, ``37°C`` -> ``37 <degree Celsius word>``
    (the number pass then reads the digits). Only directly after a number."""
    def repl(m: re.Match) -> str:
        new = _unit_rewrite(m, lang)
        if new is None:
            return m.group(0)
        end = m.end()
        if end < len(m.string) and m.string[end].isalpha():
            new += " "
        if m.start() > 0 and not m.string[m.start() - 1].isspace() and not new[0].isdigit():
            new = " " + new  # a pattern that starts with a word (te "గంటకు 40 కిలోమీటర్లు")
        return new

    return _UNIT_RE.sub(repl, text)


# ---- 6.2 B2 (design 2.4-2.6): fractions, English ordinals, grouped / currency amounts >= 10 digits, digits after a cue
#: vulgar fraction characters (NFKD ``1<U+2044>2``): ``½`` -> ``1/2``, ``1½`` -> ``1 1/2`` before the unit pass
_VULGAR = {}
for _cp in (*range(0x00BC, 0x00BF), *range(0x2150, 0x215F)):
    _nf = unicodedata.normalize("NFKD", chr(_cp))
    if re.fullmatch(r"\d" + _c(0x2044) + r"\d+", _nf):
        _VULGAR[chr(_cp)] = _nf.replace(_c(0x2044), "/")
_VULGAR_RE = re.compile(rf"(?:(?<![{_D}.,])(?P<whole>[{_D}]{{1,3}})\s?)?(?P<vf>[" + "".join(_VULGAR) + "])")
#: ``a/b`` (digits only, one slash, not part of a date / longer slash chain / decimal): proper, 1 <= a < b <= 100
_FRAC_RE = re.compile(
    rf"(?<![{_D}/.,:])(?:(?P<whole>[{_D}]{{1,3}})\s)?(?P<n>[{_D}]{{1,3}})/(?P<d>[{_D}]{{1,3}})"
    rf"(?![{_D}]|/[{_D}]|[.,][{_D}])")
#: 6.3: to 9999; 6.5: also a western-grouped number (``1,000th``, ``2,500th``; at most 4 groups)
_ORD_SUFFIX_RE = re.compile(rf"(?<![{_D}.,])(?P<n>[{_D}]{{1,3}}(?:,[{_D}]{{3}}){{1,4}}|[{_D}]{{1,4}})(?P<suf>st|nd|rd|th)(?![A-Za-z])", re.I)
_BIG_MIN_DIGITS, _BIG_MAX_DIGITS = 10, 13  # 13 digits = up to 99,999 thousand crore
_PREV_WORD_RE = re.compile(r"(\S+)\s+\Z")
_MONTHS_EN = frozenset("january february march april may june july august september october november december "
                       "jan feb mar apr jun jul aug sep sept oct nov dec".split())


_ORD_MAX_DIGITS = 7


def _ordinal_word(digits: str, lang: str, fem: bool = False):
    """Native ordinal (masculine default) of 1..99, or None (no word: the suffix is dropped as before). ``fem``: the
    feminine form (``T.ORDINAL_FEM``) where the language has one, else the masculine word."""
    words = T.ORDINAL.get(lang)
    if not words or not digits or len(digits) > _ORD_MAX_DIGITS or unicodedata.digit(digits[0]) == 0:
        return None  # (no word for a long number: it keeps its reading, and int() never sees a huge string)
    n = _int(digits)
    if n > len(words):
        return _ordinal_big(n, lang, fem)
    if not 1 <= n <= len(words):
        return None
    if fem:
        fwords = T.ORDINAL_FEM.get(lang)
        if fwords and fwords[n - 1]:
            return fwords[n - 1]
    return words[n - 1] or None


def _ordinal_big(n: int, lang: str, fem: bool = False):
    """6.3: the ordinal of 100..9999 (``100th`` -> एक सौवाँ): the cardinal with its last word changed by the language's
    regular rule (``T.ORDINAL_REG``); feminine by the ``T._FEM_ENDINGS`` of the language. None without a rule."""
    rules = T.ORDINAL_REG.get(lang)
    if not rules or n > 9999:
        return None
    card = _card(n, lang)
    for drop, add in rules:
        if card.endswith(drop):
            word = card[:len(card) - len(drop)] + add
            break
    else:
        return None
    ends = T._FEM_ENDINGS.get(lang) if fem else None
    return (T._fem_ordinal(word, ends) or word) if ends else word


#: the next word after an ordinal, behind spaces / tabs but not across a newline (nfc_whitespace has already collapsed
#: runs of blanks); a word cut by the window end is no match
_FEM_NEXT_RE = re.compile(rf"[^\S\n]+([{_W}]+)")
_FEM_WINDOW = 48
_WORD_CHAR_RE = re.compile(rf"[{_W}]")


def _fem_noun_next(text: str, end: int, lang: str, table=None) -> bool:
    """A listed feminine noun (``T.FEM_NOUNS``, or ``table``) is the next word after ``text[:end]`` (6.2)."""
    nouns = (T.FEM_NOUNS if table is None else table).get(lang)
    if not nouns:
        return False
    m = _FEM_NEXT_RE.match(text, end, end + _FEM_WINDOW)
    if not m or m.end() < len(text) and _WORD_CHAR_RE.match(text, m.end()):
        return False
    return m.group(1).rstrip(_DANDAS) in nouns  # 6.5: a sentence-final noun (कक्षा।) is the noun


_DANDAS = _c(0x0964, 0x0965)


#: the word right before an ordinal (same line), for the preceding-word gender cue (6.5)
_FEM_PREV_RE = re.compile(rf"(?<![{_W}])([{_W}]+)[^\S\n]+\Z")


def _fem_prev_cue(text: str, start: int, lang: str) -> bool:
    """6.5: the word before ``text[start:]`` is a feminine agreement cue (``T.FEM_PREV_CUES``: a whole word such as hi
    की, or a word ending such as mr -ची): the head noun of the ordinal is then feminine (भारत की 5th -> पाँचवीं)."""
    cues = T.FEM_PREV_CUES.get(lang)
    if not cues:
        return False
    lo = max(0, start - _FEM_WINDOW)
    m = _FEM_PREV_RE.search(text, lo, start)
    if not m or m.start() == lo and lo and _WORD_CHAR_RE.match(text, lo - 1):
        return False  # no word, or a word cut by the window start
    word = m.group(1)
    return word in cues[0] or bool(cues[1]) and word.endswith(cues[1])


def _month_adjacent(text: str, start: int, end: int, lang: str) -> bool:
    """A month name (English, or the language's own) right before / after ``text[start:end]``: ``1st January`` is a day of
    the month, which keeps today's cardinal reading (the gender of an ordinal day is not known)."""
    months = _months(lang)
    lo = max(0, start - _MONTH_WINDOW)  # bounded look-back (a search from 0 was quadratic in long text)
    nxt, prv = _NEXT_WORD_RE.match(text, end, end + _MONTH_WINDOW), _PREV_WORD_RE.search(text, lo, start)
    if prv and prv.start() == lo and lo and not text[lo - 1].isspace():
        prv = None  # a word longer than the window is no month name
    return bool((nxt and nxt.group(1).lower().strip(".,") in months) or (prv and prv.group(1).lower().strip(".,") in months))


_MONTH_WINDOW = 48
_months_cache: dict = {}


def _months(lang: str) -> frozenset:
    got = _months_cache.get(lang)
    if got is None:
        got = _months_cache[lang] = frozenset({m.lower() for m in T.MONTHS.get(lang, ())} | _MONTHS_EN)
    return got


def _ordinals(text: str, lang: str) -> str:
    """``1st`` / ``2nd`` / ``21st`` / ``5th`` (English suffix glued to 1-2 digits) -> the native ordinal word
    (``पहला``, ``दूसरा``, ``इक्कीसवाँ``). The suffix is read as the ordinal it is; a language without the word
    keeps today's reading (suffix dropped, cardinal read)."""
    def repl(m: re.Match) -> str:
        fem = (_fem_noun_next(m.string, m.end(), lang) or _fem_noun_next(m.string, m.end(), lang, T.FEM_NEXT_WORDS)
               or _fem_prev_cue(m.string, m.start(), lang))
        # 6.5: corpus-mined next words for the unwritten gender; western-grouped 1,000th .. 9,999th
        word = _ordinal_word(m.group("n").replace(",", ""), lang, fem)
        if word is None or _month_adjacent(m.string, m.start(), m.end(), lang):
            return m.group(0)
        return _apart(word, m.string, m.start(), m.end())

    return _ORD_SUFFIX_RE.sub(repl, text) if T.ORDINAL.get(lang) else text


_native_ord_cache: dict = {}


def _native_ordinals(text: str, lang: str) -> str:
    """``1ला`` (hi), ``2રા`` / ``1લો`` (gu), ``১ম`` (bn), ``1வது`` (ta), ``5వ`` (te), ``2ನೇ`` (kn), ``1-ാം`` (ml): the native
    ordinal suffix glued to 1-2 digits (CLDR digits-ordinal direct forms, ``T.ORDINAL_SUFFIX``) is read as the ordinal word;
    today the number is read as a cardinal with the suffix after it (``एकला``, ``ஒன்றுவது``)."""
    sufs = T.ORDINAL_SUFFIX.get(lang, ())
    fsufs, osufs = T.ORDINAL_SUFFIX_FEM.get(lang, ()), T.ORDINAL_SUFFIX_OTHER.get(lang, ())
    ofsufs, oosufs = T.ORDINAL_SUFFIX_OTHER_FEM.get(lang, ()), T.ORDINAL_SUFFIX_OTHER_OBL.get(lang, ())  # 6.3
    if not (sufs or fsufs) or not T.ORDINAL.get(lang):
        return text
    rx = _native_ord_cache.get(lang)
    if rx is None:
        alt = "|".join(re.escape(x) for x in sorted({*sufs, *fsufs, *osufs, *ofsufs, *oosufs}, key=len, reverse=True))
        rx = _native_ord_cache[lang] = re.compile(rf"(?<![{_D}.,])(?P<n>[{_D}]{{1,2}})-?(?P<s>{alt})(?![{_W}])")

    tied = lang in _ORD_SUFFIX_TIED

    def repl(m: re.Match) -> str:
        n, s, text_, end = m.group("n"), m.group("s"), m.string, m.end()
        if osufs and (s in osufs or s in ofsufs or s in oosufs):  # 6.3: 1वां / 1वीं / 1वें (irregular numbers)
            masc = _ordinal_word(n, lang)
            if masc is not None and len(n) <= 2 and not masc.endswith(osufs[0]):
                if s in ofsufs:
                    word = _ordinal_word(n, lang, True)
                elif s in oosufs:
                    word = _oblique_ordinal(masc, lang)
                else:
                    word = _ordinal_word(n, lang, _fem_noun_next(text_, end, lang))
                return _apart(word, text_, m.start(), end) if word else m.group(0)
            if s not in osufs:
                return m.group(0)  # 5वीं / 21वें: cardinal + suffix, as before
        if s in sufs:  # masculine direct suffix (1ला): feminine word before a listed feminine noun (6.2)
            word = _ordinal_word(n, lang)
            if word is None or tied and not word.endswith(s):
                return m.group(0)  # mr "3ला" is "to three" (तीनला), not "third"
            if _fem_noun_next(text_, end, lang):
                word = _ordinal_word(n, lang, True)
        else:  # 6.2: feminine suffix (1ली 4थी) -> feminine word; "other" masculine (5वाँ) only before a fem noun
            fem = s in fsufs
            if not fem and not _fem_noun_next(text_, end, lang) or not fem and _month_adjacent(text_, m.start(), end, lang):
                return m.group(0)  # (an explicitly feminine suffix skips the month guard: 1ली जनवरी -> पहली जनवरी)
            masc, word = _ordinal_word(n, lang), _ordinal_word(n, lang, True)
            if masc is None or word is None or word == masc:
                return m.group(0)
            if not (word.endswith(s) if fem else masc.endswith(osufs[0])):
                return m.group(0)  # 7ली is no ordinal; 1वाँ is no "first"
        return _apart(word, text_, m.start(), end)

    return rx.sub(repl, text)


def _oblique_ordinal(masc: str, lang: str):
    """6.3: the oblique masculine ordinal (hi पहला -> पहले) or None (no ending table / no match)."""
    for direct, obl in T.ORDINAL_OBL_ENDINGS.get(lang, ()):
        if masc.endswith(direct):
            return masc[: -len(direct)] + obl
    return None


#: languages whose ordinal suffix belongs to some numbers only (hi/mr ला 1, रा 2-3, था 4, ठा 6; gu લો જો થો ઠો; pa; bn / or
#: ম য় র্থ ষ্ঠ): the suffix must be the ending of that number's ordinal word, else it is a case ending (mr दुपारी 3ला)
_ORD_SUFFIX_TIED = frozenset(("hi", "mr", "gu", "pa", "bn", "or"))


def _vulgar(text: str, lang: str) -> str:
    """``½`` -> ``1/2``, ``1½`` -> ``1 1/2`` (so that the unit pass sees ``1/2 kg`` and the fraction pass reads it)."""
    def repl(m: re.Match) -> str:
        frac = _VULGAR[m.group("vf")]
        words = f"{m.group('whole')} {frac}" if m.group("whole") else frac
        after = m.string[m.end():m.end() + 1]
        before = m.string[m.start() - 1:m.start()] if m.start() else ""
        if before and before in _DIGIT_SET:  # 12345½: the whole is longer than 3 digits, so it is not a mixed number
            words = " " + words
        return words + " " if after and (after in _DIGIT_SET) else words  # ½9 is not 1/29

    return _VULGAR_RE.sub(repl, text)


def _apart(words: str, text: str, start: int, end: int) -> str:
    """A fraction / ordinal reading is its own word: separated from a letter on either side (``½किलो`` -> ``आधा किलो``)."""
    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""
    return (" " if before.isalpha() else "") + words + (" " if after.isalpha() else "")


_FRAC_MAX_DEN = 100  # generic "<a> <by> <b>": d <= 10, or 13 <= d <= 100 (d = 11, 12 may be a d/m date)


def _frac_words(n: int, d: int, lang: str, cue: bool = False):
    """Words of the proper or improper fraction ``n/d`` or None (no table for the language). ``cue`` (6.4): a fraction
    cue noun follows (``T.FRACTION_CUE``), so ``d`` = 11 / 12 is a fraction too (hi ``11/12 bhaag``), not a date."""
    special = T.FRACTION.get(lang, {}).get(f"{n}/{d}") or T.FRACTION_65.get(lang, {}).get(f"{n}/{d}")  # 6.5: mr gu as
    if special:
        return special
    by = T.FRACTION_BY.get(lang) or T.BY_WORD.get(lang)  # hi बटा; else the "by" word of 8x10
    if not by or not (1 <= n < d <= _FRAC_MAX_DEN) or (d in (11, 12) and not cue):
        return None
    return f"{_card(n, lang)} {by} {_card(d, lang)}"


def _mixed_words(whole: int, n: int, d: int, lang: str, cue: bool = False):
    """``1 1/2`` -> डेढ़, ``2 1/2`` -> ढाई, ``3 1/2`` -> साढ़े तीन (hi: the standard words for a half); else
    ``<whole> <and> <fraction>``."""
    half = T.HALF_MIXED.get(lang) or T.HALF_MIXED_65.get(lang)
    if half and (n, d) == (1, 2) and whole >= 1:
        if whole in half:
            return half[whole]
        if 3 <= whole < 100 and "n" in half and 1 in half and 2 in half:  # (the table must hold the whole family;
            # साढ़े N for N < 100 only, "100 1/2" is "एक सौ और आधा")
            return f"{half['n']} {_card(whole, lang)}"
    frac, conj = _frac_words(n, d, lang, cue), T.FRACTION_AND.get(lang)
    if frac and conj and whole < 10**6:
        return f"{_card(whole, lang)} {conj} {frac}"
    return None


#: a currency sign / code directly before an amount (``₹2½ lakh``, ``₹1/2``, ``₹3.30 pm`` keep the currency)
_CUR_BEFORE_RE = re.compile(rf"(?P<cur>{_RUPEE_SIGN}|{_TAKA_SIGN}|{_GU_RUPEE_SIGN}|{_TA_RUPEE_SIGN}"
                            rf"|(?:(?<![A-Za-z])[A-Z]{{1,2}})?\$|(?<![A-Za-z])(?:Rs\.?|INR|USD))\s?\Z")
_LATIN_SCALE_WORDS = frozenset("thousand thousands lakh lakhs lac lacs crore crores cr crs million millions billion "
                               "billions".split())


def _currency_before(text: str, start: int):
    return _CUR_BEFORE_RE.search(text, max(0, start - 6), start)


def _fraction_amount(text: str, cm: re.Match, words: str, end: int, lang: str, below_one: bool):
    """``₹2½ lakh`` -> ढाई लाख रुपये: a fraction typed as a currency amount keeps the currency word (and a scale word
    after it; singular for a bare fraction below one: ``₹1/2`` -> आधा रुपया). Returns (words, end) or None (no currency
    word in the language)."""
    cur, sc = cm.group("cur"), None
    nxt = _NEXT_WORD_RE.match(text, end)
    if nxt:
        w = nxt.group(1)
        sc = _scale_word(_scale_key(w), lang) if w.lower().rstrip(".") in _LATIN_SCALE_WORDS else next(
            (x for x in _scale_words(lang) if w == x), None)
        if sc:
            words, end = f"{words} {sc}", nxt.end()
    word = _currency_word(cur, "1" if below_one and not sc else "2", lang, scaled=False)
    if not word:
        return None
    rupee = not (cur.endswith("$") or cur == "USD" or cur == _TAKA_SIGN)
    return (f"{word} {words}" if lang in T.RUPEE_BEFORE and rupee else f"{words} {word}"), end


def _fraction_cue(text: str, start: int, end: int, lang: str) -> bool:
    """6.4: the word after ``end`` (after whitespace) is a fraction cue noun of ``lang`` (``T.FRACTION_CUE``), not
    joined to a ``-`` (hi ``bhaag-daud``) or followed by a verb form (``T.FRACTION_CUE_VERB``: hi ``bhaag gayaa``, the
    verb "run"), and no currency sign / code is right before the number (``Rs11/12`` keeps its earlier reading)."""
    cues = T.FRACTION_CUE.get(lang)
    nxt = _next_word(text, end) if cues else None
    if nxt is None or text[nxt[0]:nxt[1]] not in cues or _currency_before(text, start) is not None:
        return False
    if nxt[1] < len(text) and text[nxt[1]] == "-":
        return False
    after = _next_word(text, nxt[1])
    return after is None or text[after[0]:after[1]] not in T.FRACTION_CUE_VERB.get(lang, ())


def _fractions(text: str, lang: str) -> str:
    """``1/2 1/4 3/4 1/3 2/3`` -> the language's fraction words, any other small ``a/b`` -> ``<a> <by> <b>``
    (hi ``तीन बटा सात``; denominator <= 10 only, ``1/12`` may be a date); ``2 1/2`` / ``1½`` mixed
    numbers. Dates (two slashes), decimals and chains are left to the other passes; a native word may follow
    (``1/2 किलोग्राम``). After a currency sign the currency word stays (``₹2½ lakh``)."""
    if lang not in T.BY_WORD:
        return text
    out, pos = [], 0
    for m in _FRAC_RE.finditer(text):
        n, d = _int(m.group("n")), _int(m.group("d"))
        if not (1 <= n < d <= 100) or m.group("n")[0] in "0" or m.group("d")[0] in "0":
            continue  # proper fractions only: 157/3 is a cricket score, 5/2 stays as before
        if (n, d) in ((24, 7), (9, 11)):  # fixed phrases: twenty-four seven, nine eleven
            continue
        whole = m.group("whole")
        start, end = m.start(), m.end()
        cue = d in (11, 12) and _fraction_cue(text, m.start(), end, lang)
        words = None
        if whole and n < d:
            words = _mixed_words(_int(whole), n, d, lang, cue)
        if words is None:
            words = _frac_words(n, d, lang, cue)
            if words is None:
                continue
            if whole:  # "5 7/3": the number before stays its own number
                start = m.start("n")
        cm = _currency_before(text, start) if start == m.start() else None
        if cm is not None:
            got = _fraction_amount(text, cm, words, end, lang, below_one=not whole)
            if got is None:
                continue
            words, end = got
            start = cm.start()
        out.append(text[pos:start])
        out.append(_pad(words, text, start, end, lang))  # a case suffix typed after it stays glued, as for numbers
        pos = end
    out.append(text[pos:])
    return "".join(out)


def _big_words(digits: str, lang: str):
    """Cardinal words of 10-13 digits in the Indian system (``N crore`` + rest): ``1,00,00,00,000`` -> सौ करोड़.
    ``numbers.cardinal`` stops at 9 digits and is left alone; this helper composes the crore count itself. None for
    other lengths / languages without the table."""
    if not _BIG_MIN_DIGITS <= len(digits) <= _BIG_MAX_DIGITS or lang not in N._SCALES:
        return None
    crore, rest = divmod(int(digits), 10**7)
    if crore >= 10**N.MAX_CARDINAL_DIGITS:
        return None
    scale = N._SCALES[lang]["crore"][0 if not rest else 1]
    words = f"{_card(crore, lang)} {scale}"
    return f"{words} {_card(rest, lang)}" if rest else words


def _big_number(num: str, lang: str):
    """Words of a grouped (valid Western / Indian grouping) or plain digit string of 10-13 digits, else None."""
    body = num.replace(",", "")
    if len(body) < _BIG_MIN_DIGITS or not all(ch in _DIGIT_SET for ch in body):
        return None
    if "," in num and N._grouped(num) is None:
        return None
    return _big_words(N._ascii(body), lang)


_BIG_GROUPED_RE = re.compile(rf"(?<![{_D}.,])[{_D}]{{1,3}}(?:,[{_D}]{{2,3}}){{3,}}(?![{_D}]|[.,][{_D}])")


def _big_grouped(text: str, lang: str) -> str:
    """A grouped number of >= 10 digits outside a currency amount (``1,00,00,00,000``, ``10,000,000,000``)."""
    def repl(m: re.Match) -> str:
        words = _big_number(m.group(0), lang)
        return _pad(words, m.string, m.start(), m.end(), lang) if words else m.group(0)

    return _BIG_GROUPED_RE.sub(repl, text) if "," in text else text


# digits after a cue word: PIN / phone / dial / helpline ... (6.2 design 2.6). Cue words are the native words and
# translit readings (``T.CUE_WORDS``, derived from the vendored translit) plus the English words themselves (drop /
# keep mode see the raw Latin). Only a cue within 1-3 tokens before the number makes it a digit-by-digit string.
_CUE_EN = ("pin", "pincode", "pin code", "phone", "mobile", "mob", "call", "dial", "helpline",
           "tel", "telephone", "contact", "whatsapp", "toll free", "tollfree", "otp", "aadhaar", "aadhar")
_CUE_FILL_EN = ("number", "no", "code", "pin")
#: soft cues: a phone-like word (phone / mobile / call / contact ...; native + translit forms in ``T.CUE_SOFT``) makes digits a
#: code only from ``_CUE_SOFT_MIN_DIGITS`` digits on (all groups summed), so ``call 2024 में`` / ``phone 15000`` stay numbers;
#: the other cues (PIN, pincode, dial, helpline, tel, toll free) keep the 3-digit rule
_CUE_SOFT_EN = ("phone", "mobile", "mob", "call", "contact", "whatsapp", "telephone")
_CUE_SOFT_MIN_DIGITS = 6
#: Indian service numbers (police, fire, ambulance, 108, emergency, Childline, women helpline, cyber crime): digit by digit
#: after any cue word, even a soft one without a filler (``call 112``); a single group only
_SERVICE_NUMBERS = frozenset(("100", "101", "102", "108", "112", "1098", "181", "1930"))
_CUE_NUM_RE = re.compile(rf"\+?[{_D}]+(?:[ \-][{_D}]{{2,}})*")
#: a quantity / price word after the digits means they are an amount, not a code (``phone 128 GB``, ``mobile 15000 रुपये``)
_QTY_EN = frozenset("gb mb kb tb mah kg km cm mm ml mg gm hz khz mhz ghz kw w v times time people persons years year days "
                    "day hours hour minutes minute mins hrs seconds months month weeks week rupees rs inr dollars usd "
                    "percent lakh lakhs crore crores thousand million billion pm am items units pieces pcs".split())
_cue_cache: dict = {}
_qty_cache: dict = {}
_soft_cache: dict = {}


def _quantity_words(lang: str) -> frozenset:
    key = _letter_key(lang)
    got = _qty_cache.get(key)
    if got is None:
        words = {w for forms in T.UNIT_WORDS.get(lang, {}).values() for w in forms}
        words |= {x for tab in (T.RUPEE, T.RUPEE_ONE, T.DOLLAR, T.TAKA, T.PERCENT) for x in (tab.get(lang),) if x}
        words |= set(_scale_words(lang)) | set(T.CUE_QTY.get(lang, ())) | {n for tab in _letter_sets(lang) for n in tab}  # letter names: a spelled unit (GB)
        words |= set(T.CUE_QTY_NATIVE.get(lang, ())) | _unit_readings(lang)  # people / postposition words; native unit readings
        got = _qty_cache[key] = frozenset(w.lower() for w in words)
    return got


def _unit_readings(lang: str) -> set:
    """The native readings of the unit symbols (``GB`` -> hi जीबी): the letter names of an all-caps symbol written as one
    word and the translit reading of every symbol (``mAh``, ``kg``), derived from ``_UNIT_SYMBOLS`` and the storage units
    read as letters (``_LETTER_UNIT_SYMBOLS``)."""
    try:
        from . import _translit as tc  # lazy: the translit lexicons load only when a cue word is seen
    except ImportError:  # a runtime without the reader: the letter names only
        tc = None
    sets = _letter_sets(lang)
    if not sets:
        return set()
    out = set()
    for sym in (*_UNIT_SYMBOLS, *_UNIT_SPEED_SYMBOLS, *_LETTER_UNIT_SYMBOLS):
        if sym.isascii() and sym.isalpha():
            if sym.isupper():
                out.update("".join(letters[ord(ch) - 65] for ch in sym) for letters in sets)
            if tc is not None:
                out.add(tc.translit(sym, lang))
    return {w for w in out if len(w) >= 2 and " " not in w}


def _is_quantity(text: str, end: int, lang: str) -> bool:
    nxt = re.match(rf"\s?([{_W}]+)", text[end:end + 40])
    if text[end:end + 1] in ("%", _RUPEE_SIGN, "$"):
        return True
    if not nxt:
        return False
    w = nxt.group(1).lower()
    return w in _QTY_EN or w in _quantity_words(lang)


def _soft_cues(lang: str) -> frozenset:
    got = _soft_cache.get(lang)
    if got is None:
        got = _soft_cache[lang] = frozenset(_cue_key(w) for w in (*_CUE_SOFT_EN, *T.CUE_SOFT.get(lang, ())))
    return got


#: 6.3 cue-word fold: a nukta is optional, Devanagari ए/ऐ and े/ै are alike (व्हाट्सऐप = व्हाट्सएप), and the words of a cue
#: may be joined by spaces, a hyphen or nothing (टोल-फ़्री = टोल फ्री = टोलफ्री)
_NUKTAS = _c(0x093C, 0x09BC, 0x0A3C, 0x0ABC, 0x0B3C, 0x0CBC)
_CUE_FOLD = {_c(0x0910): _c(0x090F), _c(0x0948): _c(0x0947)}
_CUE_FOLD_CLASS = {_c(0x090F): "[" + _c(0x090F, 0x0910) + "]", _c(0x0947): "[" + _c(0x0947, 0x0948) + "]"}
_CUE_JOIN = r"[ ]*-?[ ]*"


def _cue_key(word: str) -> str:
    """The folded form of a cue word (soft / ambiguous look-ups)."""
    w = "".join(_CUE_FOLD.get(ch, ch) for ch in word.lower() if ch not in _NUKTAS)
    return re.sub(r"[ \-]+", "", w)


def _cue_pattern(word: str) -> str:
    out = []
    for part in re.split(r"[ \-]+", word.lower()):
        chars = [ch for ch in part if ch not in _NUKTAS]
        out.append("".join(_CUE_FOLD_CLASS.get(_CUE_FOLD.get(ch, ch), re.escape(ch))
                           + (f"[{_NUKTAS}]?" if ord(ch) >= 0x0900 else "") for ch in chars))
    return _CUE_JOIN.join(p for p in out if p)


def _otp_cues(lang: str) -> set:
    """OTP in native script: the letter names joined (= the translit reading) or spaced (the Latin reader's spelling)."""
    out = set()
    for letters in _letter_sets(lang):
        names = [letters[ord(ch) - 0x41] for ch in "OTP"]
        out.update(("".join(names), " ".join(names)))
    return out


def _cue_regexes(lang: str):
    key = _letter_key(lang)
    got = _cue_cache.get(key)
    if got is None:
        cues = sorted({*_CUE_EN, *T.CUE_WORDS.get(lang, ()), *_otp_cues(lang)}, key=len, reverse=True)
        fills = sorted({*_CUE_FILL_EN, *T.CUE_FILLERS.get(lang, ())}, key=len, reverse=True)
        word = rf"(?<![{_W}])(?:{'|'.join(_cue_pattern(w) for w in cues)})(?![{_W}])"
        fill = rf"(?<![{_W}])(?:{'|'.join(re.escape(w) for w in fills)})(?![{_W}])\.?"
        got = _cue_cache[key] = (re.compile(word, re.I), re.compile(fill, re.I),
                                 re.compile(rf"(?:(?![{_D}_])[{_W}])+"))
    return got


_CUE_SEP_RE = re.compile(r"\s*[:\-" + _c(0x2013, 0x2014) + r"]?\s*")


#: a date / year range is no code: ``12-05-2024``, ``2024-05-12``, ``2024-25``, ``2024-2025``
_CUE_DATE_RE = re.compile(rf"[{_D}]{{1,2}}-[{_D}]{{1,2}}-[{_D}]{{4}}|[{_D}]{{4}}-[{_D}]{{1,2}}-[{_D}]{{1,2}}"
                          rf"|[{_D}]{{4}}-(?:[{_D}]{{2}}|[{_D}]{{4}})")
_CUE_FULL_DIGITS = 10  # a full phone number: the chain ends after it (``98765 43210 500 लोग``)
_CUE_GROUP_RE = re.compile(rf"[{_D}]+")


def _is_date_run(run: str) -> bool:
    if not _CUE_DATE_RE.fullmatch(run):
        return False
    parts = [_int(p) for p in run.split("-")]
    if len(parts) == 2:  # year range: 1900-2099 then a later year / its last two digits
        return 1900 <= parts[0] <= 2099
    d, mo = (parts[0], parts[1]) if parts[2] >= 1000 else (parts[2], parts[1])
    return 1 <= d <= 31 and 1 <= mo <= 12


def _cue_chain(text: str, nm: re.Match, lang: str):
    """End offset of the code part of the digit chain ``nm`` (groups after a full phone number, or a trailing group
    followed by a quantity word, are left to the number pass), or None (no code at all)."""
    groups = list(_CUE_GROUP_RE.finditer(text, nm.start(), nm.end()))
    end, total = None, 0
    for k, g in enumerate(groups):
        if total >= _CUE_FULL_DIGITS:
            break
        if k and _is_quantity(text, g.end(), lang):  # "PIN 110001 25 लोग": the last group is a count
            break
        total += len(g.group(0))
        end = g.end()
    return end


def _cued_digits(text: str, lang: str) -> str:
    """digits within 1-3 tokens after a cue word (PIN, pincode, phone, mobile, call, dial, helpline, tel, native
    पिन / फ़ोन / ... and their readings) -> digit by digit per group (``1800 123 4567``, ``98765-43210``). A number
    without a cue (``कमरा नंबर 12``, ``112``) is read as a number. At least 3 digits; a decimal / grouped / % / date is
    not a code. A soft cue (phone / call ...) needs >= 6 digits unless a filler / ``:`` follows it or the number is a
    service number (``112``). A cue word that is also a common word (``T.CUE_AMBIGUOUS``: ta பின் "after") needs >= 6 digits after a
    filler (number word or ``:``), or a 6-digit PIN code / a >= 10-digit number (read mode writes Latin ``PIN`` /
    ``call`` as these words)."""
    cue_re, fill_re, word_re = _cue_regexes(lang)
    ambiguous = frozenset(_cue_key(w) for w in T.CUE_AMBIGUOUS.get(lang, ()))
    out, pos = [], 0
    for cm in cue_re.finditer(text):
        if cm.start() < pos:
            continue
        i, skipped, filled = cm.end(), 0, False
        while True:
            sep = _CUE_SEP_RE.match(text, i)
            filled = filled or ":" in sep.group(0)
            j = sep.end()
            nm = _CUE_NUM_RE.match(text, j)
            if nm:
                break
            fm = fill_re.match(text, j)
            if fm:
                i, filled = fm.end(), True
                continue
            wm = word_re.match(text, j)
            if wm and skipped < 2 and not cue_re.match(text, j):
                skipped += 1
                i = wm.end()
                continue
            nm = None
            break
        if nm is None or _is_date_run(nm.group(0)):
            continue
        end = _cue_chain(text, nm, lang)
        run = text[nm.start():end]
        digits = re.sub(rf"[^{_D}]", "", run)
        cue = _cue_key(cm.group(0))
        soft = cue in _soft_cues(lang)
        groups = [g for g in re.split(r"[ \-]", run.lstrip("+")) if g]
        if cue in ambiguous and not (len(digits) >= _CUE_SOFT_MIN_DIGITS and (
                filled or len(digits) >= _CUE_FULL_DIGITS or (len(groups) == 1 and len(digits) == 6))):
            continue  # ta "அதற்கு பின் 500 பேர்" ("after that, 500 people")
        service = len(groups) == 1 and groups[0] in _SERVICE_NUMBERS and cue not in ambiguous
        floor = _CUE_SOFT_MIN_DIGITS if soft and not (filled or service) else 3  # a filler / ":" -> the normal floor
        if (len(digits) < floor or re.match(rf"[.,/][{_D}]", text[end:end + 2])
                or _is_quantity(text, end, lang)):
            continue
        if skipped and len(groups[0]) in (4, 5) and not service and not (len(groups) >= 2 and len(digits) >= _CUE_FULL_DIGITS):
            continue  # "mobile price 15000": a 4-5 digit number after other words is an amount, not a helpline code
        words = ", ".join(N.read_digits(g, lang) for g in groups)
        out.append(text[pos:nm.start()])
        out.append(("+" if run.startswith("+") else "") + _pad(words, text, nm.start(), end, lang))
        pos = end
    out.append(text[pos:])
    return "".join(out)


#: 6.3 postfix cue: a single group of 3-5 digits right before a dial word, or before "on" + a dial / call word
#: (``112 डायल करें``, ``100 पर कॉल करें``); a call word right after the number is a count (``100 कॉल आईं``)
_POST_DIAL_EN, _POST_CALL_EN = ("dial",), ("call",)
_post_cache: dict = {}


def _post_regex(lang: str):
    got = _post_cache.get(lang)
    if got is None:
        alt = lambda ws: "|".join(_cue_pattern(w) for w in sorted(set(ws), key=len, reverse=True))  # noqa: E731
        dial = alt((*_POST_DIAL_EN, *T.CUE_POST_DIAL.get(lang, ())))
        call = alt((*_POST_CALL_EN, *T.CUE_POST_CALL.get(lang, ())))
        on = T.CUE_POST_ON.get(lang)
        after = rf"\s(?:{dial})" + (rf"|\s(?:{alt(on)})\s(?:{dial}|{call})" if on else "")
        got = _post_cache[lang] = re.compile(
            rf"(?<![{_D}.,:/\-+])(?<![{_D}] )(?P<n>[{_D}]{{3,5}})(?=(?:{after})(?![{_W}]))", re.I)
    return got


#: 6.3: a toll-free number without a cue word (1800 / 1860 + 2-3 groups, 10-11 digits: ``1800 123 4567``, ``1800-11-4000``)
_TOLLFREE_RE = re.compile(rf"(?<![{_D}.,:/\-+])(?P<run>[{_D}]{{4}}(?:[ \-][{_D}]{{2,4}}){{2,3}})(?![{_D}]|[.,/\-][{_D}])")
#: 6.3: a mobile number of 5 + 5 digits (first digit 6-9) right after a number word (``नंबर 98765 43210``)
_MOBILE_55_RE = re.compile(rf"(?P<run>[{_D}]{{5}}[ \-][{_D}]{{5}})(?![{_D}]|[.,/\-][{_D}])")


def _more_cued_digits(text: str, lang: str) -> str:
    """6.3 additions to ``_cued_digits`` (which runs first): a service number before dial / "on" + call, a toll-free
    number without a cue, a 5 + 5 mobile number after a number word. Read digit by digit per group."""
    def read(run: str) -> str:
        return ", ".join(N.read_digits(g, lang) for g in re.split(r"[ \-]", run) if g)

    def post(m: re.Match) -> str:
        if _currency_before(m.string, m.start()):
            return m.group(0)
        return _pad(read(m.group("n")), m.string, m.start(), m.end(), lang)

    def tollfree(m: re.Match) -> str:
        run = m.group("run")
        digits = re.sub(rf"[^{_D}]", "", run)
        if _int(run[:4]) not in (1800, 1860) or len(digits) not in (10, 11) or _currency_before(m.string, m.start()):
            return m.group(0)
        return _pad(read(run), m.string, m.start(), m.end(), lang)

    if not T.CUE_POST_DIAL.get(lang):
        return text
    text = _TOLLFREE_RE.sub(tollfree, text)
    text = _post_regex(lang).sub(post, text)
    _, fill_re, _ = _cue_regexes(lang)
    out, pos = [], 0
    for fm in fill_re.finditer(text):
        sep = _CUE_SEP_RE.match(text, fm.end())
        mm = _MOBILE_55_RE.match(text, sep.end())
        if fm.start() < pos or not mm or unicodedata.digit(mm.group("run")[0]) < 6:
            continue
        out.append(text[pos:mm.start()])
        out.append(_pad(read(mm.group("run")), text, mm.start(), mm.end(), lang))
        pos = mm.end()
    out.append(text[pos:])
    return "".join(out)


#: 6.4 (latin-read-1.3b): English-style alphanumerics. One token of the class: a digit 1-9 glued to one capital letter
#: (``5G`` ``3D`` ``4K``; not L M V W, which are units / scale letters after a number: litre, lakh, million, metre,
#: volt, watt, ``2W/4W`` wheelers; not A I, which are also English words), or capital + digit 1-9 + capital
#: (``B2B`` ``B2C`` ``P2P``). Tokens of the class may be joined by ``/`` (``2G/3G/4G``). The run must stand alone:
#: start of text, a space, an em / en dash or an opening bracket / quote before it, no Latin letter or digit after it,
#: no apostrophe + letter (``5G's``) and no ``-.,:/`` + digit (``H1N1``, ``15G``, ``1.5G``, ``5G-2``, ``MP3``, ``COVID-19``, ``2 BHK``, ``10K``, lower case
#: ``5g`` are not in the class), and no currency sign / code before it (``Rs 5K``, ``$5B``). The digit is read as the
#: English number word in native script (``T.EN_DIGIT_WORDS``: ``5G`` -> hi ``five jee``, ``B2B`` -> ``bee two bee``
#: in Devanagari); the letters stay letter names. Runs on the text as typed (before every number rule).
_EN_ALNUM_TOK = r"(?:[1-9][B-HJKN-UX-Z]|[A-Z][1-9][A-Z])"
_EN_ALNUM_RE = re.compile(rf"(?<![^\s(\[{{\"'{_c(0x201C, 0x2018, 0x2014, 0x2013)}])"
                          rf"{_EN_ALNUM_TOK}(?:/{_EN_ALNUM_TOK})*"
                          rf"(?![A-Za-z{_D}]|[-.,:/][{_D}]|['{_c(0x2019)}][A-Za-z])")
_EN_ALNUM_DIGIT_RE = re.compile(r"(?<=[A-Z])([1-9])(?=[A-Z])|([1-9])(?=[A-Z])")


def _en_alnum_spans(text: str, lang: str) -> list:
    """``(start, end)`` of the English-style alphanumeric runs of ``text`` (``_EN_ALNUM_RE``), or [] when ``lang``
    has no English number words."""
    if lang not in T.EN_DIGIT_WORDS or not any("1" <= ch <= "9" for ch in text):
        return []
    return [m.span() for m in _EN_ALNUM_RE.finditer(text) if _currency_before(text, m.start()) is None]


def _en_digit_word(digit: str, lang: str) -> str:
    """English number word of the digit 1-9 in ``lang``'s script (``T.EN_DIGIT_WORDS``)."""
    return T.EN_DIGIT_WORDS[lang][int(digit) - 1]


def _en_alnum(text: str, lang: str) -> str:
    """6.4, ``drop`` / ``keep``: ``5G`` -> ``<five> G``, ``B2B`` -> ``B <two> B`` (the letters are then spelled in
    ``drop`` and left for the Latin voice in ``keep``, as before); ``textnorm.latin`` does the same in ``read``."""
    spans = _en_alnum_spans(text, lang)
    if not spans:
        return text
    out, pos = [], 0
    for s, e in spans:
        out.append(text[pos:s])
        out.append(_EN_ALNUM_DIGIT_RE.sub(
            lambda m: (" " + _en_digit_word(m.group(1), lang) + " ") if m.group(1)
            else (_en_digit_word(m.group(2), lang) + " "), text[s:e]))
        pos = e
    out.append(text[pos:])
    return "".join(out)


def _alnum_split(text: str) -> str:
    """``4G`` -> ``4 G``, ``MP3`` -> ``MP 3``, ``COVID-19`` -> ``COVID 19``; a single letter next to a digit is
    capitalized so that it is spelled (``4g`` -> ``4 G``)."""
    out, pos = [], 0
    for m in _ALNUM_RE.finditer(text):
        s, e = m.span()
        left = s > 0 and text[s - 1] in _DIGIT_SET
        right = e < len(text) and (text[e] in _DIGIT_SET or (text[e] == "-" and e + 1 < len(text)
                                                               and text[e + 1] in _DIGIT_SET))
        if not (left or right):
            continue
        word = m.group(0).upper() if len(m.group(0)) == 1 else m.group(0)
        out.append(text[pos:s])
        out.append((" " if left else "") + word + (" " if right else ""))
        pos = e + (1 if right and text[e] == "-" else 0)
    out.append(text[pos:])
    return "".join(out)


def _pre_pass(text: str, lang: str, latin: str, flags: set, applied: list, dropped: list) -> str:
    def step(name: str, new: str) -> str:
        if new != current:
            applied.append(name)
        return new

    current = nfc_whitespace(text)  # one space, so that "$  20" keeps its currency
    current = step("inf_fullwidth", current.translate(_FULLWIDTH))
    current = step("inf_compat_fold", _COMPAT_FOLD_RE.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)),
                                                          current))
    if "<" in current:
        current = step("inf_tags_stripped", _HTML_TAG_RE.sub(" ", current))
    if lang != "en" and latin == "drop":  # before any digit inside them is split off or read
        n_dropped = len(dropped)
        current = _cut_urls_emails(current, dropped)
        if len(dropped) > n_dropped:
            applied.append("inf_url_email_dropped")
            flags.add("latin_dropped")
    if lang != "en":  # 6.4: 5G, B2B (English number words), on the text as typed: before any number rule
        current = step("inf_en_alnum", _en_alnum(current, lang))
    has_digits = lang != "en" and any(ch in _DIGIT_SET or ch in _VULGAR for ch in current)
    if has_digits:
        # 6.2: PIN / phone / dial + digits; 6.3: 112 डायल, 1800 ..., नंबर 98765 43210
        current = step("inf_cued_digits", _more_cued_digits(_cued_digits(current, lang), lang))
        current = step("inf_vulgar", _vulgar(current, lang))  # ½ -> 1/2 (before the unit pass: "½ kg")
    if has_digits:
        current = step("inf_currency_letters", _currency_letters(current, lang))  # 6.2: ₹5L -> ₹5 lakh, $5m -> $5 million
    if has_digits and T.UNIT_WORDS.get(lang):
        current = step("inf_units", _units(current, lang))  # before the degree word: 37°C
    if has_digits:
        current = step("inf_ordinals", _native_ordinals(_ordinals(current, lang), lang))  # 6.2: 1st / 1ला / 1வது -> ordinals
        current = step("inf_fractions", _fractions(current, lang))  # 6.2: 1/2, 3/4, a/b, 1 1/2
    if _DEGREE in current:
        deg = _w("degree", lang)
        current = step("inf_degree", re.sub(r"\s*" + _DEGREE, (" " + deg + " ") if deg else " ", current))
    current = step("inf_symbols_stripped", _strip_symbols(current, lang))
    if applied and applied[-1] == "inf_symbols_stripped":
        flags.add("symbol_dropped")
    if lang == "mr":  # bn/as ত্‍ -> ৎ: dataset mode since v6 (core step khanda_ta, stage B; the ZWJ survives to it)
        current = step("inf_zwj_sequences", current.replace(_EYELASH_RA_OLD, _EYELASH_RA))
    new = current
    om = _w("om", lang)
    if om and any(ch in new for ch in _OM_SIGNS):
        new = re.sub("[" + _OM_SIGNS + "]", om, new)
    if lang == "bn":
        new = _BN_GANDA_END_RE.sub(_DANDA, new)
    current = step("inf_om_ganda", new)
    if _DOUBLE_DANDA in current:
        new = current
        if lang == "as":
            half = N._HALF_PAST_1_2["as"]
            new = _AS_HALF_RE.sub(lambda m: half.get(_int(m.group(1))) or f"{N._AS_HALF_PAST} {_card(_int(m.group(1)), lang)}"
                                  if len(m.group(1)) <= N.MAX_CARDINAL_DIGITS else m.group(0), new)
        if lang in _DOUBLE_DANDA_MAP:
            new = new.replace(_DOUBLE_DANDA, _DOUBLE_DANDA_MAP[lang])
        current = step("inf_double_danda", new)
    if lang == "ta":
        current = step("inf_ta_number_signs", _TA_SIGN_RUN_RE.sub(lambda m: str(_ta_sign_value(m.group(0))), current))
    if ":" in current or "." in current or has_digits:  # 6.3: + a bare hour before am / pm
        current = step("inf_time", _bare_hour_ampm(_times(current, lang), lang))
    if "-" in current:
        current = step("inf_date", _hyphen_dates(current, lang))
    current = step("inf_by_sign", _BY_SIGN_RE.sub(" " + _c(0x00D7) + " ", current))  # before the split: 8x10
    if lang == "en":
        current = step("inf_en_caps_ampersand", _CAPS_AMP_RE.sub(
            lambda m: " ".join(m.group(1)) + " and " + " ".join(m.group(2)), current))
    else:
        current = step("inf_alnum_split", _alnum_split(current))  # before scales/currency: 5lakh, Rs250
        current = step("inf_latin_scale", _latin_scales(current, lang))
    current = step("inf_currency", _currency(current, lang))
    if lang != "en":
        current = step("inf_big_numbers", _big_grouped(current, lang))  # 6.2: 1,00,00,00,000 (not a currency amount)
    return current


# ------------------------------------------------------------------ (C) post-pass


def _numbers(text: str, lang: str, flags: set, applied: list) -> str:
    out, pos = [], 0
    generic = fallback = False
    for m in N._NUM_TOKEN_RE.finditer(text):
        start, end = m.span()
        body, cur, pct = m.group("body"), m.group("cur"), m.group("pct")
        words = None
        seps = N._ascii_seps(body)
        dm = N._DATE_RE.fullmatch(seps) if body.count("/") == 2 or body.count(".") == 2 else None
        if dm and not pct:
            words = _date_words(int(dm.group(1)), int(dm.group(3)), dm.group(4), lang)
        if words is None and not pct and not cur and body.count("/") == 1:
            words = None if _score_context(text, start, end, lang) else _day_month_words(seps, lang)  # 6.3: 15/08
        if words is None:
            words = _number_words(body, lang)
            if words is not None and pct:
                pw = _w("percent", lang)
                words = f"{pw} {words}" if lang in T.PERCENT_BEFORE else f"{words} {pw}"
        if words is None:
            words = _fallback_words(body, lang) + (" " + _w("percent", lang) if pct else "")
            fallback = True
        else:
            generic = True
        if cur:  # € £ (no word): the number is read, the sign is left to the punctuation policy
            words = cur.strip() + " " + words
        out.append(text[pos:start])
        out.append(_pad(N._clean(words, lang) if lang != "en" else words, text, start, end, lang))
        pos = end
    out.append(text[pos:])
    if generic:
        applied.append("inf_numbers")
    if fallback:
        applied.append("inf_numeric_fallback")
        flags.add("numeric_fallback")
    return "".join(out)


def _sub_step(rx, repl, text: str, name: str, applied: list) -> str:
    new = rx.sub(repl, text)
    if new != text:
        applied.append(name)
    return new


def _url_spans(text: str) -> list:
    """``(start, end)`` of each URL in ``text`` (trailing sentence punctuation excluded). Shared with
    ``textnorm.latin``, which reads what drop mode cuts."""
    spans = []
    for m in _URL_RE.finditer(text):
        s, e = m.span()
        while e > s + 1 and text[e - 1] in _URL_TRAIL:  # "(see www.x.org)." keeps its ")."
            e -= 1
        spans.append((s, e))
    return spans


def _email_spans(text: str) -> list:
    """``(start, end)`` of each e-mail / UPI handle in ``text`` (``_is_handle``). Shared with ``textnorm.latin``."""
    return [m.span() for m in _EMAIL_RE.finditer(text) if _is_handle(m.group(0))]


def _url_email_spans(text: str) -> list:
    """``(start, end, kind)`` of the URLs (``"url"``) and then the e-mails / handles (``"email"``) of ``text``, as
    ``_cut_urls_emails`` finds them: e-mails are searched with the URLs blanked out. Sorted by start."""
    if "@" not in text and "www" not in text.lower() and "://" not in text:
        return []
    urls = _url_spans(text)
    found = [(s, e, "url") for s, e in urls]
    if "@" in text:
        masked = text
        for s, e in urls:
            masked = masked[:s] + " " * (e - s) + masked[e:]
        found += [(s, e, "email") for s, e in _email_spans(masked)]
    return sorted(found)


def _cut_urls_emails(text: str, dropped: list) -> str:
    """Remove URLs, then e-mails / UPI handles, each as one span (``dropped_spans``)."""
    if "@" not in text and "www" not in text.lower() and "://" not in text:
        return text
    text = _cut(text, _url_spans(text), dropped)
    if "@" in text:
        text = _cut(text, _email_spans(text), dropped)
    return text


def _is_handle(match: str) -> bool:
    """An e-mail / UPI handle (dropped whole), not ``@`` = "at the rate of": the last domain label
    has a letter (``@Rs.40``, ``5kg@40`` are not handles) and the local part is empty, has a Latin letter or
    holds at least 7 digits, ASCII or native (``9876543210@ybl``, ``৯৮৭৬৫৪৩২১০@ybl``; ``20@kg`` is a price)."""
    local, _, domain = match.rpartition("@")
    if not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in domain.rsplit(".", 1)[-1]):
        return False
    return (not local or any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in local)
            or sum(ch in _DIGIT_SET for ch in local) >= _HANDLE_MIN_DIGITS)


def _drop_latin(text: str, dropped: list) -> str:
    text = _cut_urls_emails(text, dropped)  # normally already done by the pre-pass
    spans = []
    for m in _LATIN_DROP_RE.finditer(text):
        s, e = m.span()
        while s > 0 and (text[s - 1] in _APOSTROPHES or text[s - 1] == "-"):
            s -= 1
        while e < len(text) and (text[e] in _APOSTROPHES or text[e] == "-"):
            e += 1
        spans.append((s, e))
    return _cut(text, spans, dropped)


def _cut(text: str, spans: list, dropped: list) -> str:
    if not spans:
        return text
    out, pos = [], 0
    for s, e in sorted(spans):
        if s < pos:
            s = pos
        if s >= e:
            continue
        out.append(text[pos:s])
        dropped.append(text[s:e].strip("'-" + _c(0x2019, 0x2018, 0x02BC)))
        out.append(" ")
        pos = e
    out.append(text[pos:])
    return "".join(out)


#: per language: characters already known to pass _punct unchanged (memo; letters, marks, spaces, PUNCT_OK)
_PUNCT_SAFE = {lang: set() for lang in T.PUNCT_OK}


#: Indic letters/marks newer than Unicode 13 (Python 3.9): te U+0C3C U+0C5D, kn U+0CDD U+0CF3 (only
#: these, not every unassigned Indic-block code point)
_NEW_INDIC_LETTERS = frozenset(chr(cp) for cp in (0x0C3C, 0x0C5D, 0x0CDD, 0x0CF3))


def _is_text_char(ch: str) -> bool:
    """A letter or mark. The Indic letters/marks that this Python's Unicode may not know yet
    (``_NEW_INDIC_LETTERS``, category Cn on Python 3.9) count as letters, so the output does not depend on the
    Python version (on 3.9 the P6 te U+0C5D was dropped as a symbol before the te script fix)."""
    return unicodedata.category(ch)[0] in "LM" or ch in _NEW_INDIC_LETTERS


def _punct(text: str, lang: str, flags: set) -> str:
    ok = T.PUNCT_OK[lang]
    safe = _PUNCT_SAFE[lang]
    new_chars = set(text) - safe
    if not new_chars:
        return text
    for ch in new_chars:
        if ch not in _ALWAYS_MAP and (ch.isspace() or _is_text_char(ch) or ch in ok):
            safe.add(ch)
    if not set(text) - safe:
        return text
    out = []
    n = len(text)
    for i, ch in enumerate(text):
        if ch in _ALWAYS_MAP:
            ch = _ALWAYS_MAP[ch]
            if ch == " " or ch in ok:
                out.append(ch)
                continue
        if ch.isspace() or _is_text_char(ch) or ch in ok:
            out.append(ch)
            continue
        target = next((t for t in _PUNCT_FALLBACK.get(ch, ()) if t in ok), None)
        if target is not None:
            out.append(target)
            continue
        flags.add("symbol_dropped")
        between = 0 < i < n - 1 and text[i - 1].isalpha() and _is_text_char(text[i + 1])
        out.append("" if ch in _APOSTROPHES and between else " ")
    return "".join(out)


def _script_fixes(text: str, lang: str) -> str:
    """te nakaara pollu. (v5 also ran the ml AU sign / dot reph here; since v6 they are dataset-mode steps
    ``ml_au_sign`` / ``ml_dot_reph``, applied by stage B and, to whatever the post-pass changed, by stage D.)"""
    if lang == "te":
        text = text.replace(_TE_NAKAARA_POLLU, _TE_NA_VIRAMA)
    return text


def _post_pass(text: str, lang: str, latin: str, flags: set, applied: list, dropped: list) -> str:
    current = _numbers(text, lang, flags, applied) if any(ch in _DIGIT_SET for ch in text) else text
    indic_drop = lang != "en" and latin == "drop"
    if indic_drop and _HAS_LATIN_RE.search(current):
        and_word = _w("and", lang)
        current = _sub_step(_CAPS_AMP_RE, lambda m: f"{_letters(m.group(1), lang)} {and_word} "
                            f"{_letters(m.group(2), lang)}", current, "inf_caps_ampersand", applied)
        new = _DOTTED_RE.sub(lambda m: _letters(m.group(1).replace(".", ""), lang), current)
        new = _ACRONYM_RE.sub(lambda m: _letters(m.group(0), lang), new)
        new = _SINGLE_CAP_RE.sub(lambda m: _letters(m.group(0), lang), new)
        if new != current:
            applied.append("inf_acronyms")
        current = new
        n_dropped = len(dropped)
        current = _drop_latin(current, dropped)
        if len(dropped) > n_dropped:
            applied.append("inf_latin_dropped")
            flags.add("latin_dropped")
    elif lang != "en" and "&" in current:  # keep mode: "Johnson & Johnson" -> "Johnson and Johnson"
        current = _KEEP_AMP_RE.sub(" and ", current)
    new = _SLASH_DASH_RE.sub("", current)
    if "&" in new:
        new = re.sub(r"\s*&\s*", " " + _w("and", lang) + " ", new)
    if "/" in new:
        new = _SLASH_WORDS_RE.sub(" " + _w("or", lang) + " ", new)
        new = re.sub(r"\s*/\s*", ", ", new)
    for sym, key in (("@", "at"), ("+", "plus"), (_c(0x00D7), "by"), ("%", "percent")):
        if sym in new:
            new = new.replace(sym, " " + _w(key, lang) + " ")
    new = new.replace("=", " ")
    if new != current:
        applied.append("inf_symbols_read")
    current = new
    current = _sub_step(_MARKUP_RE, " ", current, "inf_markup_stripped", applied)
    new = _punct(current, lang, flags)
    if new != current:
        applied.append("inf_punct_mapped")
    current = new
    if "latin_dropped" in flags or "symbol_dropped" in flags or "inf_markup_stripped" in applied:
        new = _EMPTY_BRACKETS_RE.sub(" ", current)
        new = _PUNCT_RUN_RE.sub(lambda m: m.group(1), new)
        new = _SPACE_BEFORE_PUNCT_RE.sub("", new)
        new = _LEADING_PUNCT_RE.sub("", new)
        if new != current:
            applied.append("inf_orphans_removed")
        current = new
    if lang == "te":
        new = _script_fixes(current, lang)
        if new != current:
            applied.append("inf_script_fixes")
        current = new
    return current


# ------------------------------------------------------------------ API


def normalize_for_inference(text: str, lang: str, latin: str = "drop", reading: str = "translit",
                            romanised=None) -> NormalizationResult:
    """Inference-mode cleaner: ``text_char`` form with every number read, Latin spelled or dropped, symbols
    read or removed. ``latin``: ``"drop"`` (default; character models), ``"keep"`` (IPA consumers) or ``"read"``
    (Latin read in native script by ``textnorm.latin.spoken_form(text, lang, reading=reading, strict=False)``;
    ``text`` is its ``tts_text`` without a vocabulary fit; en: same as ``"keep"``). ``reading`` is used by
    ``"read"`` only (``"translit"`` or ``"latin-v1"``). This function does not alter dataset mode (``normalize_for_chars``).
    ``romanised``: ``None`` / ``"off"`` (default; off) or ``"native"`` (opt-in, ``latin="read"`` only: the romanised Indic words of
    lines that ``script_report`` flags ``romanised_input`` are first written in native script by
    ``textnorm.romanised.to_native``; en and languages without a table: unchanged). See the module docstring."""
    _check_lang(lang)
    if latin not in LATIN_MODES:
        raise ValueError(f"latin must be one of {LATIN_MODES}, got {latin!r}")
    if romanised == "off":  # the model-config spelling of the default
        romanised = None
    if romanised is not None:
        if romanised != "native":
            raise ValueError(f"romanised must be None, 'off' or 'native', got {romanised!r}")
        if latin != "read":
            raise ValueError("romanised='native' needs latin='read'")
    if latin == "read":
        if lang == "en":
            latin = "keep"
        else:
            from .latin import _read_for_inference  # lazy: ``import textnorm`` never loads the reader

            if romanised == "native":
                from .romanised import to_native  # lazy: only when the option is on

                text = to_native(text, lang)
            return _read_for_inference(text, lang, reading)
    applied: list = []
    flags: set = set()
    dropped: list = []
    pre = _pre_pass(text, lang, latin, flags, applied, dropped)
    core = normalize_for_chars(pre, lang)
    flags.update(core.flags)
    applied.extend(core.normalization_applied)
    core_text = core.text
    if "digits_verbalized" in core.normalization_applied:
        # core's context rules saw a raw digit as the neighbour (hi/pa ``हैI 2020``: the I-danda rule
        # skips an I before a digit; a Latin gloss after a number); with the number now a word, they may fire.
        # One more pass makes core_text a normalize_for_chars fixpoint (no digit is verbalized twice).
        again = normalize_for_chars(core_text, lang)
        flags.update(again.flags)
        applied.extend(s for s in again.normalization_applied if s != "nfc")
        core_text = again.text
    post = _post_pass(core_text, lang, latin, flags, applied, dropped)
    final_text = core_text
    if post != core_text:  # (D) canonical table spellings; core_text is already a normalize_for_chars fixpoint
        final = normalize_for_chars(post, lang)
        final_text = final.text
        flags.update(final.flags)
        applied.extend(s for s in final.normalization_applied if s not in ("nfc",))
    flags.discard("numeric_unsupported")  # every number is read by (C), the fallback included
    order = FLAGS + INFERENCE_FLAGS
    return NormalizationResult(
        text=final_text,
        lang=lang,
        normalization_applied=applied,
        latin_spans=[] if lang == "en" else _LATIN_SPAN_INF_RE.findall(final_text),
        flags=[f for f in order if f in flags],
        dropped_spans=[d for d in dropped if d],
    )


# ---------------------------------------------------------------- vocabulary fit
# Public as textnorm.latin.vocab_of / fit_vocab (and lazy textnorm.vocab_of / fit_vocab). Defined here because this
# module already ships in every released runtime, which calls fit_vocab from tts/frontend/textproc.py.
#: characters a model's vocabulary may lack, mapped to the nearest pause it knows (from the v4 runtime filter)
PAUSE_LIKE = {":": ",", ";": ",", "…": ".", "–": ",", "—": ","}
_WS = re.compile(r"\s+")


def vocab_of(model_folder) -> frozenset:
    """Character vocabulary of a released model (see the module docstring for the accepted inputs)."""
    src = model_folder
    if isinstance(src, (str, os.PathLike)):
        path = os.fspath(src)
        if os.path.isdir(path):
            path = os.path.join(path, "config.json")
        with open(path, encoding="utf-8") as f:
            src = json.load(f)
    if isinstance(src, Mapping):
        if "vocab" in src:
            src = src["vocab"]
        if "symbols" not in src:
            raise ValueError("vocab_of: no vocab.symbols in the given config")
        src = src["symbols"]
    if isinstance(src, (str, bytes)) or not isinstance(src, Iterable):
        raise TypeError(f"vocab_of: unsupported input {type(model_folder).__name__}")
    return frozenset(s[2:] for s in src if isinstance(s, str) and s.startswith("c:"))


def fit_vocab(text: str, vocab) -> tuple:
    """``(fitted_text, removed_chars)``: ``text`` mapped onto the characters in ``vocab`` (runtime filter)."""
    out, removed = [], set()
    for ch in text:
        if ch in vocab or ch == " ":
            out.append(ch)
        elif PAUSE_LIKE.get(ch) and PAUSE_LIKE[ch] in vocab:
            out.append(PAUSE_LIKE[ch])
        else:
            removed.add(ch)
            out.append(" ")
    return _WS.sub(" ", "".join(out)).strip(), tuple(sorted(removed))
