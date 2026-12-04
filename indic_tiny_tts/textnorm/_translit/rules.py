"""Rule-based Latin -> native fallback for words that are not in the frozen lexicon.

Deterministic, stdlib only. A Latin word (a-z) is parsed greedily into abstract consonant / vowel units
(romanised-Hindi conventions with a few English ones: c before e/i/y = s, x = ks, q = k, final y = ii, doubled
consonants collapsed), and the units are rendered per script. Every native character is built from a code point
(project rule: no typed escapes, no pasted combining marks). The output is approximate, not a dictionary: it is
only used for rare types the lexicon does not hold (see README).
"""

from __future__ import annotations

# ---------------------------------------------------------------- abstract units
#: consonant id -> Devanagari code point (the reference script)
_DEV_CONS = {
    "k": 0x0915, "kh": 0x0916, "g": 0x0917, "gh": 0x0918,
    "ch": 0x091A, "chh": 0x091B, "j": 0x091C, "jh": 0x091D,
    "t": 0x091F, "th": 0x0925, "d": 0x0921, "dh": 0x0927, "dd": 0x0926, "n": 0x0928,
    "p": 0x092A, "ph": 0x092B, "b": 0x092C, "bh": 0x092D, "m": 0x092E,
    "y": 0x092F, "r": 0x0930, "l": 0x0932, "v": 0x0935, "w": 0x0935,
    "sh": 0x0936, "s": 0x0938, "h": 0x0939, "f": 0x092B, "z": 0x091C,
}
#: vowel id -> (independent vowel, vowel sign) in Devanagari; None sign = inherent vowel
_DEV_VOW = {
    "a": (0x0905, None), "aa": (0x0906, 0x093E), "i": (0x0907, 0x093F), "ii": (0x0908, 0x0940),
    "u": (0x0909, 0x0941), "uu": (0x090A, 0x0942), "e": (0x090F, 0x0947), "ai": (0x0910, 0x0948),
    "o": (0x0913, 0x094B), "au": (0x0914, 0x094C),
    # build-time only (phonetic.py, English pronunciations): candra e / candra o exist in hi, mr, gu only
    "ae_c": (0x090D, 0x0945), "ao_c": (0x0911, 0x0949),
    # build-time only: short e (English eh) in the Dravidian scripts, which distinguish short/long e
    "e_s": (0x090E, 0x0946),
}
SHORT_E_LANGS = {"ta", "te", "kn", "ml"}
#: scripts that have the candra vowels
CANDRA_LANGS = {"hi", "mr", "gu"}
_DEV_VIRAMA, _DEV_ANUSVARA = 0x094D, 0x0902

#: Unicode offset of each script block from Devanagari (the blocks are laid out in parallel)
OFFSET = {"hi": 0, "mr": 0, "bn": 0x80, "as": 0x80, "pa": 0x100, "gu": 0x180, "or": 0x200,
          "ta": 0x280, "te": 0x300, "kn": 0x380, "ml": 0x400}
LANGS = tuple(OFFSET)


def _s(*cps):
    return "".join(map(chr, cps))


#: per-language consonant overrides (code point tuples), for letters a script lacks or writes differently
_CONS_OVERRIDE = {
    "hi": {"f": (0x092B, 0x093C), "z": (0x091C, 0x093C)},
    "mr": {},
    "bn": {"v": (0x09AD,), "w": (0x09AC,), "y": (0x09AF, 0x09BC)},
    "as": {"v": (0x09AD,), "w": (0x09F1,), "y": (0x09AF, 0x09BC), "r": (0x09F0,)},
    "pa": {"sh": (0x0A38, 0x0A3C), "f": (0x0A2B, 0x0A3C), "z": (0x0A1C, 0x0A3C)},
    "gu": {"z": (0x0A9D,)},
    "or": {"v": (0x0B2D,), "w": (0x0B71,), "y": (0x0B5F,)},
    "ta": {"k": (0x0B95,), "kh": (0x0B95,), "g": (0x0B95,), "gh": (0x0B95,),
           "ch": (0x0B9A,), "chh": (0x0B9A,), "j": (0x0B9C,), "jh": (0x0B9C,), "z": (0x0B9C,),
           "t": (0x0B9F,), "d": (0x0B9F,), "th": (0x0BA4,), "dh": (0x0BA4,), "dd": (0x0BA4,), "n": (0x0BA9,),
           "p": (0x0BAA,), "ph": (0x0BAA,), "b": (0x0BAA,), "bh": (0x0BAA,), "f": (0x0B83, 0x0BAA),
           "m": (0x0BAE,), "y": (0x0BAF,), "r": (0x0BB0,), "l": (0x0BB2,), "v": (0x0BB5,), "w": (0x0BB5,),
           "sh": (0x0BB7,), "s": (0x0BB8,), "h": (0x0BB9,)},
    "te": {}, "kn": {},
    "ml": {"z": (0x0D38,)},
}
#: Malayalam chillu letters used for a word-final consonant
_ML_CHILLU = {"n": 0x0D7B, "r": 0x0D7C, "l": 0x0D7D}
#: scripts that write a word-final consonant with a virama (others leave it bare: inherent vowel is silent)
_FINAL_VIRAMA = {"ta", "te", "kn", "ml"}
_GURMUKHI_TIPPI = 0x0A70


def _build_tables():
    tables = {}
    for lang, off in OFFSET.items():
        cons = {}
        for cid, cp in _DEV_CONS.items():
            ov = _CONS_OVERRIDE[lang].get(cid)
            cons[cid] = _s(*ov) if ov else chr(cp + off)
        vow = {vid: (chr(ind + off), chr(sign + off) if sign else "") for vid, (ind, sign) in _DEV_VOW.items()
               if (lang in CANDRA_LANGS or not vid.endswith("_c")) and (lang in SHORT_E_LANGS or vid != "e_s")}
        tables[lang] = (cons, vow, chr(_DEV_VIRAMA + off), chr(_DEV_ANUSVARA + off) if lang != "ta" else "")
    # Tamil word-initial n is na (U+0BA8); medial/final n is the alveolar nna (U+0BA9)
    tables["ta"][0]["n_initial"] = chr(0x0BA8)
    return tables


TABLES = _build_tables()

# ---------------------------------------------------------------- Latin parsing
_VOWEL_LETTERS = set("aeiou")
_CONS_GRAPHS = ("chh", "ch", "sh", "kh", "gh", "jh", "th", "dh", "ph", "bh", "ck")
_VOWEL_GRAPHS = (("aa", "aa"), ("ai", "ai"), ("au", "au"), ("ee", "ii"), ("ea", "ii"), ("ie", "ii"),
                 ("oo", "uu"), ("ou", "au"), ("oa", "o"), ("ei", "e"), ("ii", "ii"), ("uu", "uu"))
_SINGLE_CONS = {"k": "k", "g": "g", "j": "j", "t": "t", "d": "d", "n": "n", "p": "p", "b": "b", "m": "m",
                "r": "r", "l": "l", "v": "v", "w": "w", "s": "s", "h": "h", "f": "f", "z": "z", "q": "k"}


def _collapse_doubles(w: str) -> str:
    out = []
    for ch in w:
        if out and ch == out[-1] and ch not in _VOWEL_LETTERS:
            continue
        out.append(ch)
    return "".join(out)


def parse(word: str) -> list:
    """Latin a-z word -> list of ('C', id) / ('V', id) units."""
    w = _collapse_doubles(word).replace("tion", "shan")
    units = []
    i, n = 0, len(w)
    while i < n:
        ch = w[i]
        # vowels
        if ch in _VOWEL_LETTERS:
            for g, vid in _VOWEL_GRAPHS:
                if w.startswith(g, i):
                    units.append(("V", vid))
                    i += 2
                    break
            else:
                if ch == "a" and w.startswith("ay", i) and (i + 2 == n or w[i + 2] not in _VOWEL_LETTERS):
                    units.append(("V", "e"))
                    i += 2
                    continue
                units.append(("V", {"a": "a", "e": "e", "i": "i", "o": "o", "u": "u"}[ch]))
                i += 1
            continue
        if ch == "y":
            prev_c = bool(units) and units[-1][0] == "C"
            nxt_v = i + 1 < n and w[i + 1] in _VOWEL_LETTERS
            if not nxt_v and (prev_c or not units):
                units.append(("V", "ii" if i + 1 == n else "i"))
            else:
                units.append(("C", "y"))
            i += 1
            continue
        for g in _CONS_GRAPHS:
            if w.startswith(g, i):
                units.append(("C", "k" if g == "ck" else g))
                i += len(g)
                break
        else:
            if ch == "x":
                units += [("C", "k"), ("C", "s")]
            elif ch == "c":
                nxt = w[i + 1] if i + 1 < n else ""
                units.append(("C", "s" if nxt in ("e", "i", "y") else "k"))
            elif ch in _SINGLE_CONS:
                units.append(("C", _SINGLE_CONS[ch]))
            # anything else (should not happen for a-z) is skipped
            i += 1
    return units


def render(units: list, lang: str) -> str:
    cons, vow, virama, anusvara = TABLES[lang]
    out = []
    n = len(units)
    for idx, (kind, uid) in enumerate(units):
        nxt = units[idx + 1] if idx + 1 < n else None
        if kind == "V":
            prev_c = idx > 0 and units[idx - 1][0] == "C"
            if uid == "yaa":  # build-time only: ya-phala + aa (bn/as/or/te/kn English ae, e.g. bank)
                ya = chr(0x0B5F) if lang == "or" else chr(0x092F + OFFSET[lang])
                out.append((virama if prev_c else vow["a"][0] + virama) + ya + vow["aa"][1])
                continue
            if uid == "schwa":  # build-time only: unstressed vowel written as the inherent vowel
                out.append("" if prev_c else vow["a"][0])
                continue
            if uid == "aa_final":  # build-time only: final aa even after a vowel-less parse
                out.append(vow["aa"][1] if prev_c else vow["aa"][0])
                continue
            if prev_c:
                if uid == "a" and nxt is None:
                    out.append(vow["aa"][1])  # word-final a is long (kya, data)
                else:
                    out.append(vow[uid][1])
            else:
                out.append(vow[uid][0])
            continue
        # consonant
        nasal_before_cons = uid in ("n", "m") and nxt is not None and nxt[0] == "C" \
            and nxt[1] not in ("y", "r", "l", "v", "w", "h", "n", "m") and idx > 0
        if nasal_before_cons:
            if lang == "ta":
                out.append((chr(0x0B99) if nxt[1] in ("k", "g", "kh", "gh") else
                            cons["m"] if uid == "m" else chr(0x0BA9)) + virama)
            elif lang == "pa":
                prev = units[idx - 1]
                long_prev = prev[0] == "V" and prev[1] not in ("a", "i", "u", "schwa")
                out.append(chr(0x0A02) if long_prev else chr(_GURMUKHI_TIPPI))
            else:
                out.append(anusvara)
            continue
        if lang == "ta" and uid == "n" and idx == 0:
            c = cons["n_initial"]
        elif uid == "y" and lang in ("bn", "as") and idx > 0 and units[idx - 1][0] == "C":
            c = chr(0x092F + OFFSET[lang])  # ya-phala after a consonant uses the plain ya letter
        else:
            c = cons[uid]
        out.append(c)
        if nxt is None:
            if lang in _FINAL_VIRAMA:
                if lang == "ml" and uid in _ML_CHILLU:
                    out[-1] = chr(_ML_CHILLU[uid])
                elif lang == "ml" and uid == "m":
                    out[-1] = anusvara  # Malayalam writes a word-final m as anusvara
                else:
                    out.append(virama)
        elif nxt[0] == "C":
            if lang == "pa" and nxt[1] not in ("r", "v", "w", "h"):
                pass  # Gurmukhi writes most clusters without a visible virama
            else:
                out.append(virama)
    return "".join(out)


def rule_translit(word: str, lang: str) -> str:
    """Lower-case a-z word -> native script by rules. Returns '' for an empty parse."""
    return render(parse(word), lang)
