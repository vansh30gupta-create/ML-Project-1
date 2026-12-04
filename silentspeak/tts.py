"""Non-blocking offline speech using bundled Hindi TTS and Windows voice fallbacks."""

import logging
import os
import queue
import re
import sys
import threading
import time
from html import escape as _xml_escape
from typing import TYPE_CHECKING, Optional

from silentspeak.paths import resource_path
from silentspeak.tts_voices import AUTO_VOICE_NAME, model_voice_for_selection

if TYPE_CHECKING:
    from indic_tiny_tts.export.onnx_infer import TinyTTSOnnx

logger = logging.getLogger(__name__)

_HINDI_VOICE_TOKENS = ("hindi", "hi-in", "hi_in", "hemant", "kalpana", "swara", "madhur", "lekha")
_ENGLISH_VOICE_TOKENS = ("zira", "mark", "heera", "ravi", "english", "en-us", "en-in", "david")

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_WORD_SPLIT_RE = re.compile(r"([\u0900-\u097F]+)")

_IPA_VOWEL_SIGNS = {
    "\u093E": "ɑː",
    "\u093F": "ɪ",
    "\u0940": "iː",
    "\u0941": "ʊ",
    "\u0942": "uː",
    "\u0943": "rɪ",
    "\u0944": "riː",
    "\u0945": "ɛ",
    "\u0946": "eː",
    "\u0947": "eː",
    "\u0948": "æ",
    "\u0949": "ɔː",
    "\u094A": "oː",
    "\u094B": "oː",
    "\u094C": "ɔː",
}

_IPA_INDEP_VOWELS = {
    "\u0905": "ə",
    "\u0906": "ɑː",
    "\u0907": "ɪ",
    "\u0908": "iː",
    "\u0909": "ʊ",
    "\u090A": "uː",
    "\u090B": "rɪ",
    "\u090F": "eː",
    "\u0910": "æ",
    "\u0911": "ɔː",
    "\u0913": "oː",
    "\u0914": "ɔː",
    "\u090D": "ɛ",
    "\u090E": "eː",
    "\u0912": "oː",
}

_IPA_CONSONANTS = {
    "\u0915": "k", "\u0916": "kʰ", "\u0917": "g", "\u0918": "gʰ", "\u0919": "ŋ",
    "\u091A": "tʃ", "\u091B": "tʃʰ", "\u091C": "dʒ", "\u091D": "dʒʰ", "\u091E": "nj",
    "\u091F": "t", "\u0920": "tʰ", "\u0921": "d", "\u0922": "dʰ", "\u0923": "n",
    "\u0924": "t", "\u0925": "tʰ", "\u0926": "d", "\u0927": "dʰ", "\u0928": "n",
    "\u092A": "p", "\u092B": "pʰ", "\u092C": "b", "\u092D": "bʰ", "\u092E": "m",
    "\u092F": "j", "\u0930": "r", "\u0932": "l", "\u0935": "v",
    "\u0936": "ʃ", "\u0937": "ʃ", "\u0938": "s", "\u0939": "h",
    "\u0958": "k", "\u0959": "kʰ", "\u095A": "g", "\u095B": "z",
    "\u095C": "r", "\u095D": "rʰ", "\u095E": "f", "\u095F": "j",
}

_IPA_NUKTA_MAP = {
    "\u0915": "k", "\u0916": "kʰ", "\u0917": "g", "\u091C": "z",
    "\u0921": "r", "\u0922": "rʰ", "\u092B": "f", "\u092F": "j",
}

_HINDI_IPA_LEXICON = {
    "है": "hæ",
    "हैं": "hæn",
    "मैं": "mæn",
    "हूँ": "huːn",
    "हुई": "hʊˈiː",
    "नहीं": "nəˈhiːn",
    "हाँ": "hɑːn",
    "क्या": "kjɑː",
    "कहाँ": "kəˈhɑːn",
    "यहाँ": "jəˈhɑːn",
    "कैसे": "ˈkæseː",
    "कैसा": "ˈkæsɑː",
    "मुझे": "mʊˈdʒʰeː",
    "हमें": "həˈmeːn",
    "उन्हें": "ʊnˈheːn",
    "मेरा": "ˈmeːrɑː",
    "मेरी": "ˈmeːriː",
    "मेरे": "ˈmeːreː",
    "हमारा": "həˈmɑːrɑː",
    "हमारी": "həˈmɑːriː",
    "हमारे": "həˈmɑːreː",
    "आप": "ɑːp",
    "आपका": "ˈɑːpkɑː",
    "आपकी": "ˈɑːpkiː",
    "आपके": "ˈɑːpkeː",
    "आपसे": "ˈɑːpseː",
    "वह": "vəh",
    "वे": "veː",
    "यह": "jəh",
    "ये": "jeː",
    "इस": "ɪs",
    "किस": "kɪs",
    "कृपया": "krɪˈpəjɑː",
    "नमस्ते": "nəˈməsteː",
    "नमस्कार": "nəməsˈkɑːr",
    "धन्यवाद": "dʰənjəˈvɑːd",
    "सुप्रभात": "sʊprəˈbʰɑːt",
    "संध्या": "ˈsəndʰjɑː",
    "रात्रि": "ˈrɑːtrɪ",
    "शुभ": "ʃʊbʰ",
    "अच्छा": "ˈətʃtʃʰɑː",
    "लगा": "ləˈgɑː",
    "मिलकर": "ˈmɪlkər",
    "अस्पताल": "əspəˈtɑːl",
    "चिकित्सा": "tʃɪˈkɪtsɑː",
    "सहायता": "səˈhɑːjətɑː",
    "मदद": "ˈmədəd",
    "आवश्यकता": "ɑːvəʃˈjəktɑː",
    "चाहिए": "tʃɑːhɪˈjeː",
    "आपातकाल": "ɑːpɑːtˈkɑːl",
    "आपातकालीन": "ɑːpɑːtkɑːˈliːn",
    "तुरंत": "ˈtʊrənt",
    "प्रतीक्षा": "prəˈtiːkʃɑː",
    "इंतजार": "ɪntəˈzɑːr",
    "महसूस": "məhˈsuːs",
    "संतुष्ट": "sənˈtʊʃt",
    "निवासी": "nɪˈvɑːsiː",
    "नजदीकी": "nəzˈdiːkiː",
    "नज़दीकी": "nəzˈdiːkiː",
    "पुस्तकालय": "pʊstəˈkɑːləj",
    "विश्वविद्यालय": "vɪʃwəvɪdˈjɑːləj",
    "कार्यालय": "kɑːrˈjɑːləj",
    "प्रशासन": "prəˈʃɑːsən",
    "न्यायालय": "njɑːˈjɑːləj",
    "प्रतिनिधि": "prətɪˈnɪdʰɪ",
    "दस्तावेज़": "dəstɑːˈveːz",
    "अनुरोध": "ənʊˈroːdʰ",
    "आगे": "ˈɑːgeː",
    "बढ़ें": "ˈbərʰeːn",
    "बढ़ाएं": "bərˈhɑːjeːn",
    "बताएं": "bəˈtɑːjeːn",
    "करें": "ˈkəreːn",
    "सकते": "ˈsəkteː",
    "सकता": "ˈsəktɑː",
    "रास्ता": "ˈrɑːstɑː",
    "सड़क": "ˈsərək",
    "स्थान": "stʰɑːn",
    "सही": "səˈhiː",
    "शहर": "ˈʃəhər",
    "घर": "gʰər",
    "ठीक": "tʰiːk",
    "बहुत": "bəˈhʊt",
    "डॉक्टर": "ˈdɔːktər",
    "नर्स": "nɜːrs",
    "बैंक": "bæŋk",
    "काउंटर": "ˈkaʊntər",
    "रिसेप्शन": "rɪˈsɛpʃən",
    "अपॉइंटमेंट": "əˈpɔɪntmənt",
    "फार्मेसी": "ˈfɑːrməsiː",
    "मेडिकल": "ˈmɛdɪkəl",
    "स्टोर": "stɔːr",
    "स्टेशन": "ˈsteɪʃən",
    "रेलवे": "ˈreɪlweɪ",
    "रेस्तरां": "ˈrɛstərɑːn",
    "कैंटीन": "kænˈtiːn",
    "एटीएम": "eɪ tiː ɛm",
    "टेलर": "ˈteɪlər",
    "डेस्क": "dɛsk",
    "ट्रांसफर": "ˈtrɑːnsfər",
    "स्टेटमेंट": "ˈsteɪtmənt",
    "सर्टिफिकेट": "sərˈtɪfɪkət",
    "अपडेट": "ʌpˈdeɪt",
    "रिपोर्ट": "rɪˈpɔːrt",
    "ऑफलाइन": "ˈɔːflaɪn",
    "आवाज़": "ɑːˈvɑːz",
    "तैयार": "tæˈjɑːr",
    "साइलेंटस्पीक": "ˈsaɪlənt spiːk",
    "ख़ुशी": "ˈkʰʊʃiː",
    "खुशी": "ˈkʰʊʃiː",
    "पु": "ˈpʊrʊʃ",
    "स्त्री": "striː",
}

_VOWEL_SIGNS = {
    "\u093E": "aa",
    "\u093F": "i",
    "\u0940": "ee",
    "\u0941": "u",
    "\u0942": "oo",
    "\u0943": "ri",
    "\u0944": "ree",
    "\u0945": "e",
    "\u0946": "e",
    "\u0947": "e",
    "\u0948": "ai",
    "\u0949": "o",
    "\u094A": "o",
    "\u094B": "o",
    "\u094C": "au",
}

_INDEP_VOWELS = {
    "\u0905": "a",
    "\u0906": "aa",
    "\u0907": "i",
    "\u0908": "ee",
    "\u0909": "u",
    "\u090A": "oo",
    "\u090B": "ri",
    "\u090F": "e",
    "\u0910": "ai",
    "\u0911": "o",
    "\u0913": "o",
    "\u0914": "au",
    "\u090D": "e",
    "\u090E": "e",
    "\u0912": "o",
}

_CONSONANTS = {
    "\u0915": "k", "\u0916": "kh", "\u0917": "g", "\u0918": "gh", "\u0919": "ng",
    "\u091A": "ch", "\u091B": "chh", "\u091C": "j", "\u091D": "jh", "\u091E": "ny",
    "\u091F": "t", "\u0920": "th", "\u0921": "d", "\u0922": "dh", "\u0923": "n",
    "\u0924": "t", "\u0925": "th", "\u0926": "d", "\u0927": "dh", "\u0928": "n",
    "\u092A": "p", "\u092B": "ph", "\u092C": "b", "\u092D": "bh", "\u092E": "m",
    "\u092F": "y", "\u0930": "r", "\u0932": "l", "\u0935": "v",
    "\u0936": "sh", "\u0937": "sh", "\u0938": "s", "\u0939": "h",
    "\u0958": "k", "\u0959": "kh", "\u095A": "gh", "\u095B": "z",
    "\u095C": "d", "\u095D": "dh", "\u095E": "f", "\u095F": "y",
}

_NUKTA_MAP = {
    "\u0915": "k", "\u0916": "kh", "\u0917": "gh", "\u091C": "z",
    "\u0921": "d", "\u0922": "dh", "\u092B": "f", "\u092F": "y",
}

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# High-clarity phonetic overrides for common Hindi grammar words and Devanagari loanwords
_HINDI_PHONETIC_LEXICON = {
    "है": "hai",
    "हैं": "hain",
    "मैं": "main",
    "हूँ": "hoon",
    "हुई": "hui",
    "नहीं": "nahin",
    "हाँ": "haan",
    "क्या": "kya",
    "कहाँ": "kahaan",
    "यहाँ": "yahaan",
    "मुझे": "mujhe",
    "हमें": "hamein",
    "उन्हें": "unhein",
    "मेरा": "mera",
    "मेरी": "meri",
    "मेरे": "mere",
    "हमारा": "hamaara",
    "हमारी": "hamaari",
    "हमारे": "hamaare",
    "आप": "aap",
    "आपका": "aapka",
    "आपकी": "aapki",
    "आपके": "aapke",
    "आपसे": "aapse",
    "वह": "vah",
    "वे": "ve",
    "यह": "yah",
    "ये": "ye",
    "इस": "is",
    "किस": "kis",
    "कृपया": "kripaya",
    "नमस्ते": "namaste",
    "नमस्कार": "namaskaar",
    "धन्यवाद": "dhanyavaad",
    "सुप्रभात": "suprabhaat",
    "संध्या": "sandhya",
    "रात्रि": "raatri",
    "शुभ": "shubh",
    "अस्पताल": "aspataal",
    "चिकित्सा": "chikitsa",
    "सहायता": "sahayata",
    "मदद": "madad",
    "आवश्यकता": "aavashyakta",
    "चाहिए": "chaahiye",
    "आपातकाल": "aapaatkaal",
    "आपातकालीन": "aapaatkaaleen",
    "तुरंत": "turant",
    "प्रतीक्षा": "prateeksha",
    "इंतजार": "intazaar",
    "महसूस": "mehsoos",
    "संतुष्ट": "santusht",
    "निवासी": "nivaasi",
    "नजदीकी": "nazdeeki",
    "पुस्तकालय": "pustakaalaya",
    "विश्वविद्यालय": "vishwavidyalaya",
    "कार्यालय": "kaaryalaya",
    "प्रशासन": "prashaasan",
    "न्यायालय": "nyaayalaya",
    "प्रतिनिधि": "pratinidhi",
    "दस्तावेज़": "dastaavez",
    "अनुरोध": "anurodh",
    "आगे": "aage",
    "बढ़ें": "badhein",
    "बढ़ाएं": "badhaayein",
    "बताएं": "bataayein",
    "करें": "karein",
    "सकते": "sakte",
    "सकता": "sakta",
    "डॉक्टर": "doctor",
    "नर्स": "nurse",
    "बैंक": "bank",
    "काउंटर": "counter",
    "रिसेप्शन": "reception",
    "अपॉइंटमेंट": "appointment",
    "फार्मेसी": "pharmacy",
    "मेडिकल": "medical",
    "स्टोर": "store",
    "स्टेशन": "station",
    "रेलवे": "railway",
    "रेस्तरां": "restaurant",
    "कैंटीन": "canteen",
    "एटीएम": "A T M",
    "टेलर": "teller",
    "डेस्क": "desk",
    "ट्रांसफर": "transfer",
    "स्टेटमेंट": "statement",
    "सर्टिफिकेट": "certificate",
    "अपडेट": "update",
    "रिपोर्ट": "report",
    "ऑफलाइन": "offline",
    "आवाज़": "aavaaz",
    "तैयार": "taiyaar",
    "साइलेंटस्पीक": "silent speak",
    "ख़ुशी": "khushi",
    "खुशी": "khushi",
    "पु": "purush",
    "स्त्री": "stree",
}


def contains_devanagari(text: str) -> bool:
    """Return True if text contains any Devanagari Unicode characters."""
    return bool(text and _DEVANAGARI_RE.search(text))


def _transliterate_devanagari_word(word: str) -> str:
    """Transliterate a single Devanagari word into phonetic Hinglish syllables."""
    clean_digits = word.translate(_DEVANAGARI_DIGITS)
    if clean_digits in _HINDI_PHONETIC_LEXICON:
        return _HINDI_PHONETIC_LEXICON[clean_digits]

    units: list[tuple[str, bool, bool]] = []  # (phoneme, is_consonant_with_schwa, has_virama)
    n = len(clean_digits)
    i = 0
    while i < n:
        ch = clean_digits[i]
        # Conjuncts: क्ष, त्र, ज्ञ, श्र
        if i + 2 < n and clean_digits[i + 1] == "\u094D":
            pair = clean_digits[i : i + 3]
            if pair == "क्ष":
                c_phon = "ksh"
            elif pair == "त्र":
                c_phon = "tr"
            elif pair == "ज्ञ":
                c_phon = "gy"
            elif pair == "श्र":
                c_phon = "shr"
            else:
                c_phon = ""
            if c_phon:
                i += 3
                if i < n and clean_digits[i] in _VOWEL_SIGNS:
                    units.append((c_phon + _VOWEL_SIGNS[clean_digits[i]], False, False))
                    i += 1
                elif i < n and clean_digits[i] == "\u094D":
                    units.append((c_phon, False, True))
                    i += 1
                else:
                    units.append((c_phon, True, False))
                continue

        if ch in _INDEP_VOWELS:
            units.append((_INDEP_VOWELS[ch], False, False))
            i += 1
            continue

        if ch in _CONSONANTS:
            c_phon = _CONSONANTS[ch]
            if i + 1 < n and clean_digits[i + 1] == "\u093C":
                c_phon = _NUKTA_MAP.get(ch, c_phon)
                i += 1
            i += 1
            if i < n and clean_digits[i] in _VOWEL_SIGNS:
                units.append((c_phon + _VOWEL_SIGNS[clean_digits[i]], False, False))
                i += 1
            elif i < n and clean_digits[i] == "\u094D":
                units.append((c_phon, False, True))
                i += 1
            else:
                units.append((c_phon, True, False))
            continue

        if ch in ("\u0902", "\u0901"):  # Anusvara / Chandrabindu
            next_c = clean_digits[i + 1] if i + 1 < n else ""
            nasal = "m" if next_c in "पफबभम" else "n"
            units.append((nasal, False, False))
            i += 1
            continue

        if ch == "\u0903":  # Visarga
            units.append(("h", False, False))
            i += 1
            continue

        if ch in _VOWEL_SIGNS:
            units.append((_VOWEL_SIGNS[ch], False, False))
            i += 1
            continue

        units.append((ch, False, False))
        i += 1

    # Apply standard Hindi schwa-deletion rules
    out: list[str] = []
    u_len = len(units)
    for idx, (phon, has_schwa, has_virama) in enumerate(units):
        if not has_schwa:
            out.append(phon)
            continue
        is_last = idx == u_len - 1
        next_is_nasal = idx + 1 < u_len and units[idx + 1][0] in ("n", "m")
        prev_had_virama = idx > 0 and units[idx - 1][2]
        if is_last:
            # Keep final schwa after consonant clusters (e.g. 'priya', 'satya')
            out.append(phon + ("a" if prev_had_virama else ""))
        elif next_is_nasal:
            out.append(phon + "a")
        else:
            # Drop medial schwa in V C_schwa C V patterns (e.g. mil-a-kar -> milkar)
            prev_is_vowel_or_matra = idx > 0 and not units[idx - 1][1] and not units[idx - 1][2]
            next_has_explicit_vowel = idx + 1 < u_len and not units[idx + 1][1] and not units[idx + 1][2]
            next_is_c_with_vowel = (
                idx + 1 < u_len
                and units[idx + 1][0] not in ("n", "m")
                and (idx + 2 == u_len or next_has_explicit_vowel)
            )
            if idx >= 1 and u_len >= 3 and prev_is_vowel_or_matra and next_is_c_with_vowel:
                out.append(phon)
            else:
                out.append(phon + "a")
    return "".join(out)


def devanagari_to_phonetic(text: str) -> str:
    """Convert Devanagari Hindi text into natural phonetic Latin text for English TTS engines."""
    if not text:
        return ""
    normalized = text.translate(_DEVANAGARI_DIGITS).replace("॥", ". ").replace("।", ". ")
    parts = _WORD_SPLIT_RE.split(normalized)
    converted = [
        _transliterate_devanagari_word(p) if _DEVANAGARI_RE.search(p) else p
        for p in parts
    ]
    joined = "".join(converted)
    return re.sub(r"\s+([.,!?])", r"\1", re.sub(r"\s{2,}", " ", joined)).strip()


def _transliterate_devanagari_word_ipa(word: str) -> str:
    """Convert a single Devanagari word into accurate Hindi IPA for Windows SSML synthesis."""
    clean_digits = word.translate(_DEVANAGARI_DIGITS)
    if clean_digits in _HINDI_IPA_LEXICON:
        return _HINDI_IPA_LEXICON[clean_digits]

    units: list[tuple[str, bool, bool]] = []
    n = len(clean_digits)
    i = 0
    while i < n:
        ch = clean_digits[i]
        if i + 2 < n and clean_digits[i + 1] == "\u094D":
            pair = clean_digits[i : i + 3]
            if pair == "क्ष":
                c_phon = "kʃ"
            elif pair == "त्र":
                c_phon = "tr"
            elif pair == "ज्ञ":
                c_phon = "gj"
            elif pair == "श्र":
                c_phon = "ʃr"
            else:
                c_phon = ""
            if c_phon:
                i += 3
                if i < n and clean_digits[i] in _IPA_VOWEL_SIGNS:
                    units.append((c_phon + _IPA_VOWEL_SIGNS[clean_digits[i]], False, False))
                    i += 1
                elif i < n and clean_digits[i] == "\u094D":
                    units.append((c_phon, False, True))
                    i += 1
                else:
                    units.append((c_phon, True, False))
                continue

        if ch in _IPA_INDEP_VOWELS:
            units.append((_IPA_INDEP_VOWELS[ch], False, False))
            i += 1
            continue

        if ch in _IPA_CONSONANTS:
            c_phon = _IPA_CONSONANTS[ch]
            if i + 1 < n and clean_digits[i + 1] == "\u093C":
                c_phon = _IPA_NUKTA_MAP.get(ch, c_phon)
                i += 1
            i += 1
            if i < n and clean_digits[i] in _IPA_VOWEL_SIGNS:
                units.append((c_phon + _IPA_VOWEL_SIGNS[clean_digits[i]], False, False))
                i += 1
            elif i < n and clean_digits[i] == "\u094D":
                units.append((c_phon, False, True))
                i += 1
            else:
                units.append((c_phon, True, False))
            continue

        if ch in ("\u0902", "\u0901"):
            next_c = clean_digits[i + 1] if i + 1 < n else ""
            nasal = "m" if next_c in "पफबभम" else "n"
            units.append((nasal, False, False))
            i += 1
            continue

        if ch == "\u0903":
            units.append(("h", False, False))
            i += 1
            continue

        if ch in _IPA_VOWEL_SIGNS:
            units.append((_IPA_VOWEL_SIGNS[ch], False, False))
            i += 1
            continue

        units.append((ch, False, False))
        i += 1

    out: list[str] = []
    u_len = len(units)
    for idx, (phon, has_schwa, has_virama) in enumerate(units):
        if not has_schwa:
            out.append(phon)
            continue
        is_last = idx == u_len - 1
        next_is_nasal = idx + 1 < u_len and units[idx + 1][0] in ("n", "m")
        prev_had_virama = idx > 0 and units[idx - 1][2]
        if is_last:
            out.append(phon + ("ə" if prev_had_virama else ""))
        elif next_is_nasal:
            out.append(phon + "ə")
        else:
            prev_is_vowel_or_matra = idx > 0 and not units[idx - 1][1] and not units[idx - 1][2]
            next_has_explicit_vowel = idx + 1 < u_len and not units[idx + 1][1] and not units[idx + 1][2]
            next_is_c_with_vowel = (
                idx + 1 < u_len
                and units[idx + 1][0] not in ("n", "m")
                and (idx + 2 == u_len or next_has_explicit_vowel)
            )
            if idx >= 1 and u_len >= 3 and prev_is_vowel_or_matra and next_is_c_with_vowel:
                out.append(phon)
            else:
                out.append(phon + "ə")
    return "".join(out)


def build_hindi_ssml(text: str) -> str:
    """Wrap Devanagari Hindi phrases in W3C SSML with exact IPA phonemes for natural voice."""
    normalized = text.translate(_DEVANAGARI_DIGITS).replace("॥", ".").replace("।", ".")
    parts = _WORD_SPLIT_RE.split(normalized)
    chunks: list[str] = []
    for part in parts:
        if not part:
            continue
        if _DEVANAGARI_RE.search(part):
            ipa = _transliterate_devanagari_word_ipa(part)
            fallback = _transliterate_devanagari_word(part)
            chunks.append(
                f'<phoneme alphabet="ipa" ph="{_xml_escape(ipa, quote=True)}">'
                f'{_xml_escape(fallback)}</phoneme>'
            )
        else:
            escaped = _xml_escape(part)
            escaped = escaped.replace(",", ',<break time="110ms"/>')
            chunks.append(escaped)
    body = "".join(chunks)
    return (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US">'
        f'<prosody rate="-6%">{body}</prosody></speak>'
    )


class OfflineTTS:
    """Threaded offline speech synthesizer so UI and inference never block."""

    def __init__(self, enabled: bool = True, rate: int = 165, volume: float = 0.95) -> None:
        self.enabled = enabled
        self._rate = rate
        self._volume = volume
        self._language = "en"
        self._voice_name = AUTO_VOICE_NAME
        self._hindi_tts: Optional["TinyTTSOnnx"] = None
        self._queue: queue.Queue[Optional[tuple[str, bool]]] = queue.Queue(maxsize=8)
        self._stop_event = threading.Event()
        self._spoken_count = 0
        self._last_text: str = ""
        self._last_enqueue_time: float = 0.0
        self.dedup_window_sec: float = 2.5
        self._headless = bool(
            os.environ.get("CI")
            or os.environ.get("GITHUB_ACTIONS")
            or os.environ.get("OFFLINETTS_TEST_MODE")
        )
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled

    def set_rate(self, rate: int) -> None:
        self._rate = max(80, min(300, int(rate)))

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(1.0, float(volume)))

    def set_language(self, language: str) -> None:
        self._language = language if language in ("en", "hi") else "en"

    def set_voice(self, voice_name: str) -> None:
        self._voice_name = (voice_name or AUTO_VOICE_NAME).strip()

    def speak(self, text: str, force: bool = False) -> None:
        """Enqueue text for asynchronous offline speech, suppressing duplicate repeats."""
        clean = text.strip() if text else ""
        if not clean or (not force and not self.enabled):
            return
        now = time.monotonic()
        if not force and clean == self._last_text and (now - self._last_enqueue_time) < self.dedup_window_sec:
            return
        self._last_text = clean
        self._last_enqueue_time = now
        while self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait((clean, bool(force)))
        except queue.Full:
            pass

    @staticmethod
    def _wpm_to_sapi_rate(wpm: int) -> int:
        # Map 80..300 WPM roughly onto Windows SAPI5 -10..10 scale (170 WPM -> 0)
        return max(-10, min(10, int(round((wpm - 170) / 15.0))))

    @staticmethod
    def _is_hindi_voice_desc(desc: str) -> bool:
        low = desc.lower()
        return any(tok in low for tok in _HINDI_VOICE_TOKENS)

    @classmethod
    def _iter_sapi_voices(cls, sp_voice: object):
        # Prefer Windows 10/11 OneCore natural voices first, then legacy SAPI Desktop voices
        try:
            import win32com.client

            cat = win32com.client.Dispatch("SAPI.SpObjectTokenCategory")
            cat.SetId(r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices", False)
            tokens = cat.EnumerateTokens()
            for i in range(tokens.Count):
                t = tokens.Item(i)
                yield t, str(t.GetDescription())
        except Exception:
            pass
        try:
            voices = sp_voice.GetVoices()
            for i in range(voices.Count):
                v = voices.Item(i)
                yield v, str(v.GetDescription())
        except Exception:
            pass

    @classmethod
    def _select_sapi_voice(cls, sp_voice: object, language: str, voice_name: str = "") -> bool:
        """Select matching SAPI voice; returns True if native language voice was selected."""
        try:
            all_voices = list(cls._iter_sapi_voices(sp_voice))
            preferred = voice_name.strip().lower()
            if preferred and not preferred.startswith("auto"):
                for v, desc in all_voices:
                    if preferred in desc.lower():
                        sp_voice.Voice = v
                        return cls._is_hindi_voice_desc(desc) if language == "hi" else True

            target_tokens = _HINDI_VOICE_TOKENS if language == "hi" else _ENGLISH_VOICE_TOKENS
            for tok in target_tokens:
                for v, desc in all_voices:
                    if tok in desc.lower():
                        sp_voice.Voice = v
                        return cls._is_hindi_voice_desc(desc) if language == "hi" else True

            # No native Hindi voice installed: fall back to natural OneCore Zira/Mark voice
            if language == "hi":
                for tok in _ENGLISH_VOICE_TOKENS:
                    for v, desc in all_voices:
                        if tok in desc.lower():
                            sp_voice.Voice = v
                            return False
        except Exception:
            pass
        return False

    @classmethod
    def _select_pyttsx3_voice(cls, engine: object, language: str, voice_name: str = "") -> bool:
        """Select matching pyttsx3 voice; returns True if native language voice was selected."""
        try:
            voices = engine.getProperty("voices") or []
            preferred = voice_name.strip().lower()
            if preferred and not preferred.startswith("auto"):
                for v in voices:
                    desc = f"{getattr(v, 'name', '')} {getattr(v, 'id', '')}".lower()
                    if preferred in desc:
                        engine.setProperty("voice", v.id)
                        return cls._is_hindi_voice_desc(desc) if language == "hi" else True
            target_tokens = _HINDI_VOICE_TOKENS if language == "hi" else _ENGLISH_VOICE_TOKENS
            for tok in target_tokens:
                for v in voices:
                    desc = f"{getattr(v, 'name', '')} {getattr(v, 'id', '')}".lower()
                    if tok in desc:
                        engine.setProperty("voice", v.id)
                        return cls._is_hindi_voice_desc(desc) if language == "hi" else True
        except Exception:
            pass
        return False

    def _init_backend(self) -> tuple[str, object | None]:
        if self._headless:
            return "headless", None
        if sys.platform == "win32":
            try:
                import win32com.client

                return "sapi", win32com.client.Dispatch("SAPI.SpVoice")
            except Exception as exc:
                logger.warning("SAPI.SpVoice unavailable, falling back to pyttsx3: %s", exc)
        try:
            import pyttsx3

            return "pyttsx3", pyttsx3.init()
        except Exception as exc:
            logger.warning("pyttsx3 initialization failed: %s", exc)
            return "none", None

    @classmethod
    def _prepare_spoken_text(cls, text: str, language: str, has_native_hindi_voice: bool) -> str:
        if contains_devanagari(text) and not (language == "hi" and has_native_hindi_voice):
            return devanagari_to_phonetic(text)
        return text

    def _speak_hindi_model(self, text: str, voice: str) -> None:
        model = self._hindi_tts
        if model is None:
            model_dir = resource_path("artifacts/tts/hindi")
            if not (model_dir / "config.json").is_file():
                raise FileNotFoundError(f"Bundled Hindi TTS model is missing: {model_dir}")
            from indic_tiny_tts.export.onnx_infer import TinyTTSOnnx

            model = TinyTTSOnnx(model_dir, threads=1)
            self._hindi_tts = model

        audio = model.synthesize(
            text,
            voice=voice,
            speed=max(0.5, min(2.0, self._rate / 165.0)),
        )
        if audio.size == 0:
            raise RuntimeError(f"Bundled Hindi TTS returned empty audio for voice {voice!r}")

        import sounddevice as sd

        sd.play(audio * self._volume, samplerate=model.sample_rate)
        sd.wait()

    def _speak_once(self, backend: str, engine: object | None, text: str) -> None:
        if backend == "headless":
            return
        model_voice = model_voice_for_selection(self._voice_name, self._language)
        if model_voice is not None:
            try:
                self._speak_hindi_model(text, model_voice)
                return
            except Exception:
                logger.exception("Bundled Hindi TTS failed; falling back to the system voice")
                if engine is None:
                    raise

        if backend == "sapi":
            has_native_hindi = self._select_sapi_voice(engine, self._language, self._voice_name)
            engine.Rate = self._wpm_to_sapi_rate(self._rate)
            engine.Volume = max(0, min(100, int(round(self._volume * 100))))
            if contains_devanagari(text) and not (self._language == "hi" and has_native_hindi):
                ssml = build_hindi_ssml(text)
                try:
                    engine.Speak(ssml, 8)  # SVSFIsXML = 8
                    return
                except Exception as exc:
                    logger.debug("SSML Hindi synthesis fallback to plain phonetic: %s", exc)
            spoken = self._prepare_spoken_text(text, self._language, has_native_hindi)
            engine.Speak(spoken, 0)
        elif backend == "pyttsx3":
            has_native_hindi = self._select_pyttsx3_voice(engine, self._language, self._voice_name)
            spoken = self._prepare_spoken_text(text, self._language, has_native_hindi)
            engine.setProperty("rate", self._rate)
            engine.setProperty("volume", self._volume)
            engine.say(spoken)
            engine.runAndWait()
        else:
            raise RuntimeError(f"No offline speech engine is available (backend={backend!r})")

    def _worker(self) -> None:
        coinit = False
        if sys.platform == "win32" and not self._headless:
            try:
                import pythoncom

                pythoncom.CoInitialize()
                coinit = True
            except Exception:
                pass

        backend, engine = self._init_backend()

        try:
            while not self._stop_event.is_set():
                try:
                    item = self._queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                if item is None:
                    break

                text, forced = item

                bundled_voice = model_voice_for_selection(self._voice_name, self._language)
                if (
                    (engine is None and backend != "headless" and bundled_voice is None)
                    or (not forced and not self.enabled)
                ):
                    continue

                try:
                    self._speak_once(backend, engine, text)
                    self._spoken_count += 1
                except Exception as exc:
                    logger.warning("TTS speak error (%s), reinitializing: %s", backend, exc)
                    backend, engine = self._init_backend()
                    if engine is not None:
                        try:
                            self._speak_once(backend, engine, text)
                            self._spoken_count += 1
                        except Exception:
                            pass
        finally:
            if coinit:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def shutdown(self) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


_GLOBAL_TTS: Optional[OfflineTTS] = None


def speak(text: str, rate: int = 165, volume: float = 0.95) -> None:
    """Module-level convenience function matching Section 10.2 interface."""
    global _GLOBAL_TTS
    if _GLOBAL_TTS is None:
        _GLOBAL_TTS = OfflineTTS(enabled=True, rate=rate, volume=volume)
    _GLOBAL_TTS.set_rate(rate)
    _GLOBAL_TTS.set_volume(volume)
    _GLOBAL_TTS.speak(text)
