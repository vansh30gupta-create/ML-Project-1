"""textnorm: shared text normalization for the Indic TTS project (NORMALIZATION_VERSION "6").

Pure Python, standard library only. It never imports eSpeak, ``phonemes`` or
anything GPL (a test enforces this), so it can ship in the on-device runtime.
Users: ``phonemes/`` (eSpeak IPA pipeline) and ``tts/frontend/canon.py``
(character-input model).

Languages: ``SUPPORTED_LANGS`` = as bn en gu hi kn ml mr or pa ta te.

API
---
``normalize_for_chars(text, lang) -> NormalizationResult``
    The character-path canonical form ``text_char`` (stored, and the input of
    the character tokenizer).
``normalize_for_espeak(text, lang) -> NormalizationResult``
    ``normalize_for_chars`` + the eSpeak-only layer -> ``text_espeak``
    (internal: fed to eSpeak, never used as character input, never re-NFC'd).
``espeak_layer(text_char, lang) -> (text_espeak, steps)``
    The eSpeak-only layer alone, for callers that already hold ``text_char``.
``text_for_chars`` / ``text_for_espeak``
    String-only wrappers.
``cardinal(n, lang)``, ``read_digits(digits, lang)``, ``verbalize_digits(text, lang)``
    The digit verbalizer (see ``textnorm.numbers`` for the token rules).
``normalize_for_inference(text, lang, latin="drop") -> NormalizationResult`` (v5)
    INFERENCE mode, for text typed into a released model (never for dataset rows): the same ``text_char`` form,
    but every number is read (no digit is left; last resort digit by digit, flag ``numeric_fallback``),
    Latin acronyms become native letter names and other Latin text is dropped (flag ``latin_dropped``, text in
    ``dropped_spans``; ``latin="keep"`` leaves Latin for IPA/eSpeak consumers), symbols/emoji are read or
    removed, and punctuation the language's training vocabulary lacks is mapped or dropped (flag
    ``symbol_dropped``). Three stages around an unchanged ``normalize_for_chars`` (pre-pass, dataset rules,
    post-pass) and a final ``normalize_for_chars`` re-run; details in ``textnorm.inference``, tables in
    ``textnorm._inference_tables`` (generated, code points only). eSpeak users: ``espeak_layer(result.text, lang)``.
``CHAR_CONTRACT_COMPATIBLE_WITH``, ``char_contract_compatible(version)`` (v5)
    Versions that share this one's character contract: {"4", "5", "6"}. Their dataset-mode output
    (``text_char``) differs from this one's only in listed rows (v6: 190 as/bn/ml rows), and this one emits no
    character their vocabularies lack. A vocabulary or dataset stamped with one of them is valid under the
    running ``textnorm``; check with this function, not with ``== NORMALIZATION_VERSION``.

``script_report(text, lang) -> dict`` (lazy; ``textnorm.script``)
    Input-script status for a voice: ``ok`` / ``wrong_script`` (+ detected script) / ``romanised_input``; never
    raises, never changes any text. See ``textnorm.script``.
``romanised.to_native(text, lang) -> str`` (lazy; opt-in, also ``normalize_for_inference(..., romanised="native")``)
    Romanised Indic words of ``romanised_input`` lines written in native script (TTS side only). See
    ``textnorm.romanised``.

``NormalizationResult`` fields: ``text``, ``lang``, ``normalization_applied``
(ordered list of step names that changed the text), ``latin_spans`` (list of
Latin-script runs left in the text; always ``[]`` for ``en``), ``flags``
(subset of ``FLAGS``; inference mode adds ``INFERENCE_FLAGS``), ``dropped_spans`` (v5; Latin text removed by
``normalize_for_inference``, ``[]`` in dataset mode); properties ``latin_gloss_removed``,
``numeric_unsupported``, ``latin_gloss_kept``, ``nonspeech_tag_removed``,
``numeric_reading_convention`` (v4). ``str(result)`` is ``result.text``.

Character path (``normalize_for_chars``), steps in order (``CHAR_STEPS``)
-------------------------------------------------------------------------
1. ``nfc``: NFC + whitespace collapse, byte-identical to
   the dataset-preparation ``normalize_text`` (minus its input validation).
2. ``ml_chillu`` (ml): legacy ``ന്‍റ`` -> ``ന്റ``, then legacy chillu
   (consonant + virama + ZWJ) -> atomic U+0D7A-0D7F (``ML_LEGACY_CHILLU``).
   (v6) ``khanda_ta`` (bn, as): TA + virama + ZWJ (the pre-Unicode-4.1
   spelling) -> ``ৎ`` U+09CE, unconditionally (``BN_AS_KHANDA_TA``).
3. ``zwj_removed`` (all languages), then ``zwnj_removed``, then (v2)
   ``zwsp_bom_removed``: U+200B, U+FEFF, U+2060, U+00AD (``INVISIBLE_CHARS``).
4. ``as_ra`` (as): Bengali র U+09B0 -> Assamese ৰ U+09F0.
   (v2) ``bn_as_letters`` (bn): Assamese ৰ/ৱ -> র/ব (``BN_AS_LETTERS``).
   (v2) ``hi_nukta_matra`` (hi): a nukta is kept only right after क ख ग ज ड ढ फ;
   one typed after a vowel sign of such a consonant moves back (``बडे़`` ->
   ``बड़े``), any other (doubled, stray) is dropped; legacy ``ा+ॅ``/``ॅ+ा`` ->
   ``ॉ``, ``े+ा`` -> ``ो``, ``ा+ौ`` -> ``ौ`` (``HI_TWO_SIGN_VOWELS``); a repeated
   sign collapses; ``ीे`` -> ``ी`` and ``ेै`` -> ``े``; other sign pairs stay
   (ambiguous; the row stays blocked downstream).
   (v3) text-typo repairs (moved from the eSpeak-only layer of ``phonemes``):
   ``deva_vowel_signs`` (mr: the vowel-sign part of the hi rule, not its nukta
   part), ``gu_two_sign_vowels`` (``ા+ૅ`` -> ``ૉ``), ``kn_long_o_sign``
   (``ೂ+ೕ`` -> ``ೋ``), ``or_au_sign`` (``ୋ+ୖ`` -> ``ୌ``), ``ta_au_letter``
   (``ஓ+ௗ`` -> ``ஔ``), ``pa_dda_nukta_to_rra`` (``ਡ+਼`` -> ``ੜ``)
   (``TYPO_SIGN_PAIRS``), ``as_stray_nukta_dropped`` (as: a nukta not right after
   ড ঢ য), ``repeated_vowel_sign`` (gu te kn or pa as, ``REPEATED_SIGN_LANGS``:
   an exactly repeated vowel sign collapses). Voice-specific eSpeak workarounds
   (mr/gu/kn nukta drop, te arasunna, mr ॲ) stay in ``phonemes``.
5. (v2) ``nonspeech_tag_removed`` (all languages): bracketed event tags
   (``NONSPEECH_TAGS`` such as ``[noise]``, ``(laugh)``, and any
   ``[word_word]``) are removed wherever they are. Also a flag.
   ``latin_gloss_removed``: a bracketed Latin-only gloss directly after a
   native word is removed, repeated to a fixpoint (``শব্দ (a) (b)`` -> ``শব্দ``):
   ``স্মাৰ্টফোন [smart phone]`` -> ``স্মাৰ্টফোন``. Brackets with other content
   are kept. Also a flag. Per language (``GLOSS_KEEP_LANGS``): in pa and
   kn glosses are spoken, so they are KEPT (Latin span; flag
   ``latin_gloss_kept``); en never strips; every other language strips.
   (v3) ``as_latin_bracket_removed`` (as): any other bracketed span with a Latin
   letter (after punctuation, row-initial, with ``+`` or digits) is removed if it
   has no Bengali-script letter or digit as written in the source (it runs
   before the digits); flag ``latin_gloss_removed``. ``(৫ km)`` and
   ``(যাক BJP বুলি ...)`` are kept.
6. ``pa_latin_i_danda`` (pa) and (v2) ``hi_latin_i_danda`` (hi): a standalone
   Latin ``I`` after a Gurmukhi letter (hi: attached to a Devanagari letter,
   ``हैI``) and not followed by Latin text, ``.``, ``-``, an apostrophe or a
   digit -> ``।``. (v3) ``or_latin_i_danda`` (or): a text-final Latin ``I``
   after an Odia letter -> ``।``.
6b. (v4) ``en_ampersand`` (en): ``&`` -> ``and`` with single spaces (``J&K`` ->
   ``J and K``). Not in other languages (an ``&`` between native words may be
   read in either language; it stays a blocking symbol on the eSpeak side).
   HTML character references with a semicolon (``&amp;``, ``&nbsp;``) are
   decoded first, and fullwidth ``＆`` / small ``﹠`` count as ``&``. ``AT&T``
   becomes ``AT and T`` (0 corpus rows).
7. ``digits_verbalized``: ASCII and native digits -> words in ``lang`` (Indian
   lakh/crore system for Indic; years; decimals/percent/rupee for en hi bn ta).
   Forms it cannot read (times, dates, other languages' decimals ...) are left
   unchanged and flagged ``numeric_unsupported``. (v4) For as kn or pa ta, such a
   token is read by a per-language corpus convention where one exists (dates,
   clock times, decimals, percent, ``$`` / ``ଟ.`` amounts; ``textnorm.numbers``)
   and flagged ``numeric_reading_convention`` (INFORMATIONAL: not a blocking
   flag; the reading follows the corpus convention, not a check of the clip).
7b. (v6, ml, after the digits so a number word can supply the consonant)
   ``ml_au_sign``: AU sign ``ൌ`` U+0D4C (also decomposed U+0D46 U+0D57, and any
   E sign typed before it) -> ``ൗ`` U+0D57 (modern orthography; ``ML_AU_RE``);
   ``ml_dot_reph``: dot reph ``ൎ`` U+0D4E + consonant -> chillu ``ർ`` U+0D7C +
   consonant for every consonant except YA; ``ൎയ്യ`` / ``ൎയ`` -> ``ര്യ``
   (``കാൎയ്യം`` -> ``കാര്യം``). A dot reph before anything else is left.
8. Latin-span detection (no text change) -> ``latin_spans``.

After every step the text is re-NFC'd and whitespace-collapsed. Danda (।) is
kept. Invariant: ``unicodedata.normalize("NFC", text_char) == text_char``, and
``normalize_for_chars`` is idempotent.

Frozen canonical form (fixed 2026-10-15)
------------------------------------------------------------------------
Nukta letters are stored DECOMPOSED = plain NFC (consonant + U+093C / U+09BC /
U+0A3C / U+0B3C). The precomposed letters in ``COMPOSITION_EXCLUSION_CHARS``
are Unicode composition exclusions, so any NFC/NFKC call (tokenizers,
``datasets``, browsers, IMEs) would decompose them anyway.

eSpeak layer (``espeak_layer``), steps in order (``ESPEAK_STEPS``)
-------------------------------------------------------------------
1. ``nukta_recomposed``: every decomposed composition-exclusion sequence ->
   its precomposed codepoint (``NUKTA_RECOMPOSE``; Devanagari U+0958-095F,
   Bengali 09DC/09DD/09DF, Gurmukhi 0A33/0A36/0A59-0A5B/0A5E, Odia 0B5C/0B5D).
2. ``as_rra_to_ra`` (as): ড় / ঢ় -> ৰ (``AS_ESPEAK_RRA``).
3. ``or_wa_to_va`` (or): ୱ -> ଵ (``OR_ESPEAK_WA``).

Version history
---------------
"1" (2026-10-16, f3a8e915): initial contract.
"2" (2026-10-16): new char steps ``zwsp_bom_removed``,
``bn_as_letters``, ``hi_nukta_matra``, ``nonspeech_tag_removed``,
``hi_latin_i_danda``; gloss removal runs to a fixpoint (idempotent); pa/kn
keep glosses (``latin_gloss_kept``). New flags ``latin_gloss_kept``,
``nonspeech_tag_removed``. API otherwise unchanged; the canonical form is
unchanged.
"3" (2026-10-16): new char steps ``deva_vowel_signs`` (mr),
``gu_two_sign_vowels``, ``kn_long_o_sign``, ``or_au_sign``, ``ta_au_letter``,
``pa_dda_nukta_to_rra``, ``as_stray_nukta_dropped``, ``repeated_vowel_sign``
(text-typo repairs that ``phonemes`` applied eSpeak-side only up to its
ESPEAK_FIXES_VERSION 3), ``as_latin_bracket_removed``, ``or_latin_i_danda``.
New tables ``TYPO_SIGN_PAIRS``, ``AS_NUKTA_BASES``, ``INDIC_VOWEL_SIGNS``,
``REPEATED_SIGN_LANGS``. No new flag, no signature change. Digits unchanged:
leading zeros and Indic suffixes were already read; dates, times and as/or
decimals/percent stay ``numeric_unsupported`` (their reading is ambiguous).
"4" (2026-10-16): numeric reading conventions (``numbers.CONVENTION_LANGS``
= as kn or pa ta) for tokens that "3" left ``numeric_unsupported``; new
informational flag ``numeric_reading_convention`` (+ result property). Only
tokens that were unsupported change. Also (before the v4 release) the en
char step ``en_ampersand`` (``&`` -> ``and``); no other output changes. Also,
(still "4": no existing row changes): ``en_ampersand`` also decodes HTML
character references and reads fullwidth/small ampersands.

"5" (2026-10-19): new inference-only API ``normalize_for_inference`` (+ ``INFERENCE_FLAGS``
``numeric_fallback`` / ``latin_dropped`` / ``symbol_dropped``, ``NormalizationResult.dropped_spans``,
``CHAR_CONTRACT_COMPATIBLE_WITH`` / ``char_contract_compatible``). Dataset mode (``normalize_for_chars`` and
everything built on it) is byte-identical to "4": 0 diffs on all 396,013 rows of the training dataset, so
"4" and "5" are one character contract. Inference readings: decimals, percent, currency (₹ Rs. Rs INR $ ৳ ૱ ௹),
generic dates, FORMAL clock times in every language (hi दस बजकर तीस मिनट; en "ten thirty" / "seven oh
five" / "ten o'clock"; the v4 half-past conventions stay dataset-only), ta number signs ௰ ௱ ௲; acronyms and
letter names (P2); ``& / @ + × % ° …`` and emoji (P3; ``&`` -> the transliterated English "and",
``AT&T`` -> letters + "and"); P4 bn/as ত্‍ -> ৎ, mr र्‍ -> ऱ् (hi keeps the reph); P5 ml ൌ -> ൗ and dot
reph ൎ -> ർ (ൎയ്യ -> ര്യ); P6 te ౝ -> న్. P4/P5 move to dataset mode in "6" (bn/as/ml rebuild).
Code review fixes (still "5", inference only; dataset mode untouched): ``normalize_for_chars`` runs a
second time when it verbalized digits (keep-mode idempotence: hi/pa ``हैI 2020`` -> ``है। ...``); URLs
and e-mails / UPI handles are cut as one span in the pre-pass (``user123@gmail.com``, ``9876543210@ybl``);
Latin ligatures and mathematical letters are NFKC-folded and the drop-mode Latin class covers Latin Extended
Additional / C / D / E and the IPA blocks (``Việt``, ``ẞ``); a currency word after a scale word is plural;
a typed o'clock word after a time is not doubled; ``H.MM`` + an o'clock word, ``24:00`` and en ``am``/``pm``
are times; ``cr``/``cr.`` = crore; HTML-like tags are removed before ``/`` is read.
Code review fixes (still "5", inference only): ``@`` with a number is "at the rate of", not a handle
(``20@kg``, ``@Rs.40``, ``5kg@40``: the amount is read); a handle needs a letter in its last domain label and
an empty local part, a Latin letter, or >= 7 digits, native digits counting like ASCII
(``৯৮৭৬৫৪৩২১০@ybl`` is dropped whole); en ``am.`` / ``a.m.`` keep the sentence's full stop; only the
known post-Unicode-13 Indic letters (te U+0C3C U+0C5D, kn U+0CDD U+0CF3) count as letters when this Python
does not know them (other unassigned code points are dropped); only real HTML tags are removed
(``x<y and y>z`` keeps its words); letters of the Letterlike Symbols block are NFKC-folded (``ℹ️`` -> ``i``,
dropped as Latin).
Readings come from per-language research notes.

"6" (2026-10-19): three inference-only script fixes of "5" move into dataset mode:
new char steps ``khanda_ta`` (bn/as TA + virama + ZWJ -> ৎ), ``ml_au_sign`` (ൌ -> ൗ) and ``ml_dot_reph`` (ൎ+C ->
ർ+C, ൎയ്യ -> ര്യ); tables ``BN_AS_KHANDA_TA``, ``ML_AU_RE``, ``ML_DOT_REPH_YA_RE``, ``ML_DOT_REPH_C_RE``. On the
training-data rows ``text_char`` changes in 190 rows (as 1, bn 1, ml 188 = AU sign 98, dot reph 91 of which 38 have
``ൎയ്യ``, one row has both; 187 train_ok); every other language is byte-identical, and no language gains a character, so
``CHAR_CONTRACT_COMPATIBLE_WITH`` = {"4", "5", "6"}. ``normalize_for_inference`` output is unchanged (it ran
these fixes already; its pre-pass khanda-ta and its ml post-pass fixes are now the dataset steps). mr eyelash
ra and te ౝ -> న് stay inference-only. Other year styles are not in "6".

Inference "6.1" (``latin="read"``, Latin reader latin-read-1.0) and "6.2" (runtime 0.4.0, Latin reader
latin-read-1.2) keep the dataset contract "6". "6.2" adds, in every Latin mode of the Indic languages: units after
a number, two-decimal rupee/dollar amounts with paise/cents, ``US$``, ``H.MM`` + am/pm clock times, fractions,
English and native ordinals, grouped or currency amounts of 10-13 digits (crore words) and digits after a cue
word (PIN, phone, dial ...); ``drop`` / ``keep`` output differs from "6.1" only for those inputs. "6.3" (Latin
reader latin-read-1.3a) adds more cue words (OTP, WhatsApp / toll-free spellings, a service number before dial /
call), irregular ordinals after a written suffix (``1वां``), ordinals past 99, a bare hour + am/pm, hour 0 read as
12, ``dd/mm`` dates without a year, more units (``sq ft``, ``m²``, ``ha``, ``Mbps`` ...), ``<unit>/<unit>`` for any two
known units, price rates (``25 ₹/kg``) and single letters after a number (``5 g``, ``2 L``, ``60 W``); the Latin
reader also reads hi URL endings (``.com`` ...) and the keep-as-word words of ``caps-words-2026.12.03``
(UNO, TOEFL, MUDRA, NEFT, JPEG). "6.4" (Latin reader latin-read-1.3b) adds English-style alphanumerics, more
fraction forms and reads unlisted pronounceable ALL-CAPS runs as words. "6.5" (latin-read-1.4) adds more acronym
and English-word tables, context gender for English-style ordinals, bare domains, ``MM:SS`` durations, ``K`` / ``B``
after a currency, more fraction and unit words, and the opt-in ``romanised="native"`` option. Per-language coverage: ``CHANGELOG.md`` at the repository root.

Known limits (inference mode): an all-caps word is spelled letter by letter (``NASA``, ``FREE``); a lowercase
Latin word is dropped, not transliterated (``5 apples`` -> "five"); ``=``, ``©``, ``®``, ``™``, ``৺`` and currency
signs without a table word (``€``, ``£``) are dropped; every ``H:MM`` is read as a clock time (a score
``12:10`` too); ``/`` between words is read "or" (also in ``and/or``), elsewhere it is a pause; foreign-script
letters (Devanagari inside bn text ...) are left as they are; dates use plain cardinal days; an inflected
o'clock word after ``H:MM`` with MM > 0 (ta மணிக்கு, te గంటలకు, kn ಗಂಟೆಗೆ, ml മണിക്ക്) is kept and the
time is read "<H> <MM>" (as: the formal reading with the case suffix on মিনিট); ``latin="keep"`` reads a URL
or e-mail piece by piece (its digits as numbers). URLs are ASCII only and run to the next space: ``www.abc.com,2024``
loses the ``,2024`` with the URL, and a Unicode path tail (``.../wiki/भारत``) is left and spoken. ``H.MM`` before
a duration word (ta ``2.30 மணிநேரம்``, ml/kn/te too) is read as a clock time. ``cr.`` inside a sentence takes
its dot, even when the dot was a full stop. Junk input can be outside the fixpoint of the dataset rules (hi
``कि (abc)ि``: the dataset path is frozen). **Call per sentence**: the cost grows with length and with the
number of digit groups (corpus p95 <= 0.5 ms per sentence; a 330-character digit-heavy text takes ~1.7 ms).

Tests: ``python -m pytest tests/textnorm -q`` from the repo root.
Third-party data: Indic number words derive from AI4Bharat indic_numtowords
(MIT), see ``LICENSE-indic_numtowords``.
"""

from .core import (
    AS_ESPEAK_RRA,
    AS_NUKTA_BASES,
    AS_RA,
    BN_AS_LETTERS,
    CHAR_CONTRACT_COMPATIBLE_WITH,
    GLOSS_KEEP_LANGS,
    HI_NUKTA_BASES,
    INDIC_VOWEL_SIGNS,
    INVISIBLE_CHARS,
    NONSPEECH_TAGS,
    CHAR_STEPS,
    COMPOSITION_EXCLUSION_CHARS,
    ESPEAK_STEPS,
    FLAGS,
    ML_LEGACY_CHILLU,
    ML_NTA_LEGACY,
    NORMALIZATION_VERSION,
    NUKTA_RECOMPOSE,
    OR_ESPEAK_WA,
    REPEATED_SIGN_LANGS,
    SUPPORTED_LANGS,
    TYPO_SIGN_PAIRS,
    NormalizationResult,
    char_contract_compatible,
    espeak_layer,
    find_latin_spans,
    nfc_whitespace,
    normalize_for_chars,
    normalize_for_espeak,
    text_for_chars,
    text_for_espeak,
)
from .inference import INFERENCE_FLAGS, INFERENCE_STEPS, LATIN_MODES, normalize_for_inference
from .numbers import cardinal, read_digits, verbalize_digits

__all__ = [
    "AS_ESPEAK_RRA",
    "AS_NUKTA_BASES",
    "AS_RA",
    "BN_AS_LETTERS",
    "CHAR_CONTRACT_COMPATIBLE_WITH",
    "GLOSS_KEEP_LANGS",
    "HI_NUKTA_BASES",
    "INDIC_VOWEL_SIGNS",
    "INVISIBLE_CHARS",
    "NONSPEECH_TAGS",
    "CHAR_STEPS",
    "COMPOSITION_EXCLUSION_CHARS",
    "ESPEAK_STEPS",
    "FLAGS",
    "INFERENCE_FLAGS",
    "INFERENCE_STEPS",
    "LATIN_MODES",
    "ML_LEGACY_CHILLU",
    "ML_NTA_LEGACY",
    "NORMALIZATION_VERSION",
    "NUKTA_RECOMPOSE",
    "OR_ESPEAK_WA",
    "REPEATED_SIGN_LANGS",
    "SUPPORTED_LANGS",
    "TYPO_SIGN_PAIRS",
    "NormalizationResult",
    "cardinal",
    "char_contract_compatible",
    "espeak_layer",
    "find_latin_spans",
    "nfc_whitespace",
    "normalize_for_chars",
    "normalize_for_espeak",
    "normalize_for_inference",
    "read_digits",
    "text_for_chars",
    "text_for_espeak",
    "verbalize_digits",
]

# Lazy exports: ``import textnorm`` must not import ``latin``, ``latin_v1``, ``en`` or
# ``_translit`` (a test checks ``sys.modules``). Public names of ``textnorm.latin`` and those submodules load on
# first attribute access (``textnorm.fit_vocab``, ``textnorm.latin_v1``), which also keeps the release runtime's
# bare ``import textnorm`` line (the only form ``tts.release.build_hf.rewrite`` accepts) enough to reach them.
_LAZY_NAMES = {
    "fit_vocab": "inference", "vocab_of": "inference",  # = textnorm.latin.fit_vocab / vocab_of
    "INFERENCE_VERSION": "inference",
    "script_report": "script",  # input-script status (wrong_script / romanised_input), stdlib only
    **{name: "latin" for name in ("spoken_form", "SpokenForm", "SpokenFormError", "Span", "LATIN_READER_VERSION",
                                  "READ_LANGS", "READINGS")},
}
_LAZY_MODULES = ("latin", "latin_v1", "en", "script", "romanised")


def __getattr__(name):
    import importlib

    if name in _LAZY_NAMES:
        return getattr(importlib.import_module(f".{_LAZY_NAMES[name]}", __name__), name)
    if name in _LAZY_MODULES:
        try:
            return importlib.import_module(f".{name}", __name__)
        except ModuleNotFoundError as exc:
            if exc.name != f"{__name__}.{name}":
                raise
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
