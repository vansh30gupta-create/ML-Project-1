"""Input-script report: is this text in a script the chosen voice can read?  (stdlib only, never raises)

``script_report(text, lang) -> dict`` counts the letters of ``text`` per Unicode script and returns a status for the
voice ``lang`` (one of ``textnorm.SUPPORTED_LANGS``):

``"ok"``
    Nothing to warn about: the text is mostly in the voice's own script, or it is Latin text for an Indic voice
    that looks like English (the cleaner reads English words in the native script), or it has no letters at all.
``"wrong_script"``
    Letters this voice cannot read are at least half of all letters (``FOREIGN_SHARE_MIN``): Bengali text sent to
    the Hindi voice, Gujarati text sent to the English voice, Devanagari to Gujarati. "Readable" for an Indic voice
    = its own script + Latin; for the English voice = Latin only. ``detected`` names the majority unreadable script
    and ``detected_langs`` the voices that use it. A text with letters of which none is readable (for example
    Chinese) is the same status with ``detected`` ``"Other"``.
``"romanised_input"`` (a warning, not an error)
    Indic voice, Latin letters are at least half of all letters (``LATIN_SHARE_MIN``), and the Latin words look
    like romanised Indic ("mujhe kal ghar jaana hai", "Itha vittudalam bro, final calculation-la ..."), not
    English. The voice would read them as English sounds in its own script; the user should type the native script.

``dropped_letters``: the number of letters the voice cannot read (all letters outside its readable scripts); a
caller can warn on a partial survivor ("Bengali text sent to Hindi" with a few Latin words left).

Romanised-Indic heuristic (only runs for an Indic voice with Latin letters >= 50 % of all letters)
    Words = runs of ASCII letters of length >= 2 (an apostrophe word such as ``don't`` is English). Each word is
    classed:
      * ``indic_like``: it is on the romanised function-word list (``hai nahi kya mujhe ... irukku romba``), or
        it is a hyphen suffix on a Latin stem that is on the suffix list (``calculation-la``, ``folder-ku``), or it
        is NOT a hit and has a romanisation cue: ``aa ii uu bh dh kh gh jh chh zh``, a doubled consonant between
        vowels (``vittu``, ``onnum``), or a final a/i/o/u on a word of >= 4 letters (a final e is common in English);
      * ``hit``: otherwise, the lower-cased word (or its stem after ``-s -es -ed -d -ing -ly -er``) is a key of the
        vendored English -> native transliteration lexicon of ``lang`` (10k-13k keys, mostly English words);
      * everything else is a plain miss (an unknown word without cues: English rare word or name).
    ``hit_share`` = hits / words, ``indic_like_share`` = indic_like / words.
    Status ``romanised_input`` needs >= 3 words, ``hit_share <= HIT_SHARE_MAX`` (0.5) and
    ``indic_like_share >= INDIC_LIKE_MIN`` (0.4). Both shares are returned in ``romanised``.
    Tuned on the Tanglish sentence, synthetic romanised Hindi ("mujhe kal ghar jaana hai"), and a pool of English
    sentences so that plain English ("On one such occasion the meeting was cancelled.", "Please send the PDF by
    5 PM.") stays ``ok`` for hi / ta / ml. Short English text made mostly of names can still warn: this is a
    warning, never a block.

The dict is JSON-ready. Keys: ``lang``, ``expected`` (script of ``lang``), ``counts`` ({script: letters}),
``letters``, ``own_share`` (expected-script letters / letters), ``latin_share``, ``majority`` (script with the most
letters, ``None`` when no letters), ``status``, ``detected``, ``detected_langs``, ``dropped_letters``,
``romanised`` (``None`` or the words / shares above), ``message`` (a one-line English hint, ``""`` when ok).
Unknown ``lang`` or a non-string ``text``: status ``ok``, never an exception.
"""
from __future__ import annotations

import re
import unicodedata

STATUSES = ("ok", "wrong_script", "romanised_input")
FOREIGN_SHARE_MIN = 0.5  # unreadable letters >= this share of all letters -> wrong_script
LATIN_SHARE_MIN = 0.5  # Latin letters >= this share (Indic voice) -> romanisation check
HIT_SHARE_MAX = 0.5
INDIC_LIKE_MIN = 0.4
MIN_WORDS = 3

#: script name -> code point ranges
_BLOCKS = {
    "Devanagari": ((0x0900, 0x097F), (0xA8E0, 0xA8FF)),
    "Bengali": ((0x0980, 0x09FF),),
    "Gurmukhi": ((0x0A00, 0x0A7F),),
    "Gujarati": ((0x0A80, 0x0AFF),),
    "Oriya": ((0x0B00, 0x0B7F),),
    "Tamil": ((0x0B80, 0x0BFF), (0x11FC0, 0x11FFF)),
    "Telugu": ((0x0C00, 0x0C7F),),
    "Kannada": ((0x0C80, 0x0CFF),),
    "Malayalam": ((0x0D00, 0x0D7F),),
    "Latin": ((0x41, 0x5A), (0x61, 0x7A), (0xAA, 0xAA), (0xBA, 0xBA), (0xC0, 0x24F), (0x1E00, 0x1EFF),
              (0x2C60, 0x2C7F), (0xA720, 0xA7FF), (0xFF21, 0xFF3A), (0xFF41, 0xFF5A)),
}
SCRIPTS = tuple(_BLOCKS) + ("Other",)
#: the voices that write each script
SCRIPT_LANGS = {
    "Devanagari": ("hi", "mr"), "Bengali": ("bn", "as"), "Gurmukhi": ("pa",), "Gujarati": ("gu",),
    "Oriya": ("or",), "Tamil": ("ta",), "Telugu": ("te",), "Kannada": ("kn",), "Malayalam": ("ml",),
    "Latin": ("en",), "Other": (),
}
LANG_SCRIPT = {lang: script for script, langs in SCRIPT_LANGS.items() for lang in langs}
_RANGES = tuple((lo, hi, name) for name, rs in _BLOCKS.items() for lo, hi in rs)
_LATIN_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")

#: Romanised function words (a project-authored cue list, not a lexicon): Hindi/Urdu-style, then Dravidian-style.
#: Words that are also common English words (main, par, do, so, me, to, he, no, ...) are left out on purpose.
ROMAN_FUNCTION_WORDS = frozenset((
    "hai hain nahi nahin kya kyun kyu mein hoon kaise kaisa kaun kahan kab kitna abhi phir lekin aur mujhe tumhe tumhara "
    "hum tum aap ghar kal aaj karna karo karke kiya kiye hua hota hoti hote raha rahi rahe bhi bahut accha acha "
    "theek thik bilkul kuch koi mera meri mere apna apni tera teri tha thi jaana jana jaao chalo dekho "
    "bolo suno batao samajh pata matlab zaroor bhai yaar dost "
    "irukku iruku irukkum irukkunga illa illai vandhu vanthu vandha enna epdi eppadi romba seri sari nalla "
    "nalladhu perusa periya chinna onnum onnu athu adhu ithu idhu itha atha unga enga nenu meeru undi "
    "ledu cheppu cheppandi enti baagundi ekkada nanage nimage beku yaake hegide "
    "bahala namaskara ente njan ningal aanu undu nannayi enthu "
    # Short lines ("ungal peyar enna", "ami kal bazar theke fol kinechi") have few words, so each cue
    # counts; added Bengali / Tamil / other function words, none of them an English word.
    "ami tumi amra apni amar tomar apnar theke korbo korchi korechi korechhi achi hobe jabo jachchi kothay keno "
    "tomake amake ekhon ekhane okhane khub bhalo ekta kichu dhonnobad "
    "ungal ungalukku peyar neenga naangal enakku evvalavo evlo eppo inge pogiren varen varugiren "
    "nanri vanakkam sollu sollungal paarunga venum vendam theriyum theriyuma innikku naalai naalaikku indru migavum "
    "nuvvu meeru nenu mee ippudu enduku ledhu avunu telusu kavali vachanu veltanu "
    "nanu neevu nimma nanna hege yaava gottilla enikku ningalude evide enthanu valare "
    "aahe ahe khup tumhi amhi tumhala kasa kashi mhanje "
    "chhe nathi tamaru maru saras "
    "tusi tuhada kithe vadhiya tuhanu "
    "apuni kenekoi").split())
#: hyphen suffixes that glue a native case/particle ending onto a Latin stem in romanised Dravidian text
ROMAN_SUFFIXES = frozenset("la ku nu ah aa oda ula ukku kku ukkum lo ki ni ga lu il ile inte um yum".split())
_CUE_LONG = re.compile(r"aa|ii|uu|bh|dh|kh|gh|jh|chh|zh")
_CUE_DOUBLE = re.compile(r"[aeiou](?:tt|kk|nn|dd|pp|ll|mm|rr|cc|jj|bb|gg)[aeiou]")
_ENGLISH_SUFFIXES = ("s", "es", "ed", "d", "ing", "ly", "er")


def _script_of(cp: int) -> str:
    for lo, hi, name in _RANGES:
        if lo <= cp <= hi:
            return name
    return "Other"


def _letters(text: str) -> dict:
    counts: dict = {}
    for ch in text:
        if unicodedata.category(ch)[0] == "L":
            name = _script_of(ord(ch))
            counts[name] = counts.get(name, 0) + 1
    return counts


def _stems(word: str):
    yield word
    for suf in _ENGLISH_SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            stem = word[: -len(suf)]
            yield stem
            if suf in ("ed", "ing"):
                yield stem + "e"
                if len(stem) > 3 and stem[-1] == stem[-2]:
                    yield stem[:-1]


def romanised_shares(text: str, lang: str):
    """(words, hit_share, indic_like_share) of the Latin words of ``text`` for the Indic voice ``lang``, or
    ``None`` when the lexicon of ``lang`` is unavailable. Classes in the module docstring."""
    from ._translit import core as _tc

    lex = _tc.load_lexicon(lang)
    if not lex:
        return None
    n = hits = like = 0
    for m in _LATIN_WORD.finditer(text):
        word = m.group()
        if len(word) < 2:
            continue
        n += 1
        w = word.lower()
        if "'" in w:
            hits += 1
            continue
        glued = m.start() >= 2 and text[m.start() - 1] == "-" and text[m.start() - 2].isalpha()
        if (glued and w in ROMAN_SUFFIXES) or w in ROMAN_FUNCTION_WORDS:
            like += 1
        elif any(s in lex for s in _stems(w)):
            hits += 1
        elif _CUE_LONG.search(w) or _CUE_DOUBLE.search(w) or (len(w) >= 4 and w[-1] in "aiou"):
            like += 1
    return (n, hits / n, like / n) if n else (0, 0.0, 0.0)


def _message(status: str, expected, detected, detected_langs, lang: str) -> str:
    if status == "wrong_script":
        what = f"{detected} script" + (f" (voices: {'/'.join(detected_langs)})" if detected_langs else "")
        want = "Latin" if expected == "Latin" else expected
        return (f"This text is in {what}, which the selected voice cannot read; type it in {want} script "
                f"or choose a voice for that script.")
    if status == "romanised_input":
        return ("This text looks like Indian-language words typed in English letters; the voice will read them "
                f"as English sounds. For a natural reading type it in {expected} script.")
    return ""


def script_report(text, lang) -> dict:
    """Script report of ``text`` for the voice ``lang`` (see the module docstring). Never raises."""
    expected = LANG_SCRIPT.get(lang) if isinstance(lang, str) else None
    rep = {"lang": lang if isinstance(lang, str) else None, "expected": expected, "counts": {}, "letters": 0,
           "own_share": 0.0, "latin_share": 0.0, "majority": None, "status": "ok", "detected": None,
           "detected_langs": [], "dropped_letters": 0, "romanised": None, "message": ""}
    try:
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        counts = _letters(text)
        total = sum(counts.values())
        rep["counts"] = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
        rep["letters"] = total
        if not total or expected is None:
            return rep
        rep["own_share"] = round(counts.get(expected, 0) / total, 4)
        rep["latin_share"] = round(counts.get("Latin", 0) / total, 4)
        rep["majority"] = max(counts, key=lambda k: counts[k])
        readable = {"Latin"} if expected == "Latin" else {expected, "Latin"}
        foreign = {k: v for k, v in counts.items() if k not in readable}
        rep["dropped_letters"] = sum(foreign.values())
        if foreign and rep["dropped_letters"] / total >= FOREIGN_SHARE_MIN:
            top = max(foreign, key=lambda k: foreign[k])
            rep.update(status="wrong_script", detected=top, detected_langs=list(SCRIPT_LANGS[top]))
        elif expected != "Latin" and counts.get("Latin", 0) / total >= LATIN_SHARE_MIN:
            sh = romanised_shares(text, lang)
            if sh is not None:
                n, hit, like = sh
                rep["romanised"] = {"words": n, "hit_share": round(hit, 3), "indic_like_share": round(like, 3)}
                if n >= MIN_WORDS and hit <= HIT_SHARE_MAX and like >= INDIC_LIKE_MIN:
                    rep["status"] = "romanised_input"
        rep["message"] = _message(rep["status"], expected, rep["detected"], rep["detected_langs"], lang)
    except Exception as exc:  # the caller (the TTS front end) must never fail on a status check
        rep["status"] = "ok"
        rep["message"] = ""
        rep["error"] = f"{type(exc).__name__}: {exc}"
    return rep
