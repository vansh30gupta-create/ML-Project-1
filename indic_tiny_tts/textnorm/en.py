"""English inference text pre-pass. Release/runtime only: training never sees it.

``normalize_en(text)`` runs BEFORE ``textnorm.text_for_chars(text, "en")`` (v4) for an English character model. It
rewrites what v4 leaves unread into the LIMMITS-English corpus conventions, and leaves plain digits to textnorm
(numbers are re-shaped into digit forms that v4 reads, e.g. ``1,50,000`` -> ``1 lakh 50 thousand``, so every number
is spoken in the single v4 style). Pure stdlib. Rules, in order (each is idempotent; the whole pass is iterated to a
fixpoint, at most a few rounds):

Spelled letters go through ``LETTER_SPELL`` / ``spell()`` (spaced capitals, except W "doubleyou", U "you", Y "why",
Q "cue": the R1a letter study); a.m. / p.m. are "ay em" / "pee em".

0. A sentence that is mostly uppercase ("BREAKING NEWS ...") is lowercased (the acronym rule would otherwise spell it);
   pre-spaced letter runs ("U S A") stay capitals. Runs before the URL rule, so a shouted address counts.
1. URLs / e-mails (minimal): ``http(s)://`` dropped, an all-caps host lowercased, ``www`` -> "doubleyou doubleyou
   doubleyou", ``.`` -> dot, ``/`` -> slash, ``@`` -> at (also a bare ``@``, the corpus writes "at shilpitewari"),
   ``_`` -> underscore, ``-`` -> dash inside the span.
2. Abbreviations: Dr. Mr. Mrs. Ms. Prof. Sri./Shri. Smt. St. (Saint / Street by context) No.+digit, Sr. No.+digit
   (serial number), vs. v/s etc. Govt. e.g. i.e.; titles Lt. Col. Capt. Gen. Maj. Brig. Mt. Jr. Sr. and Pvt. Ltd.
3. Currency: ``Rs.``/``Rs``/``INR``/``₹``/``$``/``US$``/``USD`` + amount (also "50 USD", "500 INR"; + lakh/crore/...
   scale; "$5-10" ranges) -> "<amount> rupees|dollars" ("1 rupee"; two-digit paise/cents); a trailing ``/-`` dropped.
3b. Units after a number (km kg cm mm ft ml mg gm, "5 g"; lowercase or Km/Kg only) -> words.
4. Indian digit grouping ``d{1,2}(,dd)+,ddd`` -> "<c> crore <l> lakh <t> thousand <r>" (Western grouping stays v4).
5. Dates ``dd/mm/yyyy``, ``dd-mm-yyyy``, ``dd.mm.yyyy`` (day first) and ISO ``yyyy-mm-dd`` -> "12th May 2024" (v4 reads
   "twelfth May twenty twenty four"); decades "1990s" -> "19 nineties", "'80s" -> "eighties"; times ``H:MM`` (+ am/pm),
   ``H.MM am``, ``H am`` -> "10 30 ay em", "7 oh 5", "10 o'clock".
5b. Degrees PhD / Ph.D. / MSc / B.Tech ... -> "P H D", "B Tech".
6. Acronyms (skipped in lowercased sentences): dotted ``U.S.A.`` -> "you S A"; ALLCAPS of 2-6 letters (+ ``s`` /
   ``'s``) -> spelled "B J P", "M L As" (the corpus convention), except ``ACRONYM_WORDS`` (read as words, kept),
   ``CAPS_COMMON_WORDS`` (lowercased), ``CAPS_PLACE_NAMES`` (title-cased) and ``ROMAN_NUMERALS`` (kept). ALLCAPS of
   7+ letters is emphasis -> lowercased, unless it has no vowel or is in ``LONG_ACRONYMS`` (spelled). A "W" inside a
   pre-spaced letter run ("W H O") -> "doubleyou". ``SPELL_OVERRIDES``: whole-acronym letter names (HDFC).
6.2 (B2): 3c amounts of >= 10 digits (grouped, or after a currency sign) -> scale words ("10,000,000,000" -> "10 billion",
``Rs 1500000000`` -> "150 crore rupees", ``$1500000000`` -> "1 billion 500 million dollars"); fractions ``1/2`` ->
"1 half", ``3/4``, ``1/3``, ``2/3``, ``a/b`` (digits only, one slash, not a date), ``½ ¼ ¾``, mixed ``1½`` / ``2 1/2``
("1 and a half"); digits within 1-3 tokens after a cue (PIN, pincode, phone, mobile, call, dial, helpline, tel,
contact) are read digit by digit per group.
Leftover symbols are handled by the release frontend (unknown symbols dropped with a warning).
Unicode literals are built with chr() (repo rule).
"""
import calendar
import re
import unicodedata

RUPEE_SIGN = chr(0x20B9)

# --------------------------------------------------------------------------- exception lists
#: ALLCAPS tokens read as words, kept as written. Derived from the en_lim train transcripts: unspaced
#: ALLCAPS tokens whose spaced-letter form is (almost) absent from the corpus and that are pronounceable; the last
#: line holds well-known word acronyms not seen in the corpus. Only 2-6 letter tokens are affected by the rule.
ACRONYM_WORDS = frozenset("""
AIDS AIIMS OK SARS ISIS NABARD ISRO NASA UNESCO UNICEF FIFA OPEC SEBI NEET IKEA BHIM RERA NOTA POTA POCSO NITI LASIK
SWAT BAFTA OPPO JIPMER IGNOU CRISIL PIN SIM PAN VAT UDAN SWAYAM AYUSH AMRUT HRIDAY UJALA CIDCO CREDAI NACO MARPOL
RITES ISIL FEMA RAHAT SKIMS SAT FOBO LUX GIFT SAFTA JAXA FINRA SCOBY SNAP CAMS
NATO COVID ASEAN SAARC BRICS FICCI SAIL GAIL NALCO ULFA
""".split())
#: Common English words typed in capitals for emphasis inside a mixed-case sentence -> lowercased. Ambiguous ones
#: (US IT WHO CAN AM AS OR) are left out on purpose: they are spelled.
CAPS_COMMON_WORDS = frozenset("""
THE AND OF TO IN ON AT BY FOR FROM WITH INTO IS ARE WAS WERE BE BEEN HAS HAVE HAD WILL NOT NO YES YOU YOUR MY ME WE
OUR HE SHE HIS HER THEY THEM THIS THAT THESE WHAT WHY HOW WHEN WHERE ALL ANY SOME ONE TWO NEW NEWS LIVE WATCH READ
ALSO ALERT NOW TOP HOT BIG SALE FREE OFF LOVE HAPPY THANK THANKS PLEASE STOP HELP NOTE MUST NEXT LIST POST EACH CHECK
UPDATE VIDEO PHOTO PHOTOS OPEN CLOSED DAY TODAY WORLD STATE CITY GOOD BEST WIN WINS WON LOST DEATH SCHOOL LIFE TIME
POWER OPINION MORE MOST VERY JUST ONLY OVER AFTER BEFORE SAYS SAID
""".split())
#: City / country names typed in capitals (news datelines "MUMBAI- ...") -> title case.
CAPS_PLACE_NAMES = frozenset("""
INDIA DELHI MUMBAI PANAJI PUNE GOA PATNA AGRA JAIPUR BHOPAL KOCHI NAGPUR SURAT INDORE RANCHI SHIMLA MARGAO MAPUSA
KOHIMA IMPHAL ASSAM KERALA BIHAR PUNJAB NEPAL CHINA JAPAN LONDON PARIS DHAKA
""".split())
ROMAN_NUMERALS = frozenset("II III IV VI VII VIII IX XI XII XIII XIV XV XX".split())
#: 7+ letter ALLCAPS initialisms that have vowels but are spelled, not read (R1a review m7)
LONG_ACRONYMS = frozenset("MGNREGA MGNREGS APSPDCL".split())

#: How a spelled letter is written for the model (acronyms, initialisms, URLs). Default: the spaced capital, the
#: corpus convention ("B J P", 206x). Overrides were chosen empirically (letter study): each
#: letter's candidate spellings were read in 3 carriers x 2 voices at the release checkpoint (ms_00098387) and
#: transcribed by Whisper; a letter is overridden only where its name beat the capital by >= 2 of 6
#: (W 1/6 -> "double you" 6/6, a listener's "www" = "bey bey bey"; U 4 -> 6; Y 4 -> 6; Q 4 -> 6).
LETTER_SPELL = {chr(c): chr(c) for c in range(ord("A"), ord("Z") + 1)}
LETTER_SPELL.update({"W": "doubleyou", "U": "you", "Y": "why", "Q": "cue"})
#: W as ONE word: "double you" left a 66 ms pause between the halves (listener: "slight gap"); "doubleyou" 27 ms,
#: Whisper 16/16 either way. Whole-acronym letter names where the spaced capitals are misheard in
#: sequence although each letter alone is fine: HDFC as "H D F C" was heard "K D F C" / "T T S C" (Whisper 3/16; a listener heard
#: "K T S E"), "aitch dee eff see" 16/16. Naming only some letters did not fix it ("aitch D F C" 3/8), and HCL / FDI /
#: ICICI / SBI read fine as capitals, so this stays a short list.
SPELL_OVERRIDES = {"HDFC": "aitch dee eff see"}
#: a.m. / p.m.: a listener heard "a m" as "um" (lowercase "a" alone: 1/6 in the study; "ay" 6/6, "pee" 6/6)
AMPM_SPELL = {"a": "ay em", "p": "pee em"}


def spell(letters: str) -> str:
    """'BJP' -> 'B J P' (each letter through LETTER_SPELL, or a whole SPELL_OVERRIDES entry; case-insensitive input)."""
    return SPELL_OVERRIDES.get(letters.upper()) or " ".join(LETTER_SPELL[c] for c in letters.upper())


_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")

# --------------------------------------------------------------------------- 0. URLs / e-mails
_TLD = r"(?:com|org|net|in|gov|edu|co|io|info|ai|uk|us|me|tv|biz|nic|ac)"
_EMAIL_RE = re.compile(r"(?<![\w.@])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_URL_RE = re.compile(  # the scheme / www is case-insensitive; a bare TLD must be lowercase ("Delhi.In" is a typo)
    r"(?<![\w@])(?:(?i:https?://|www\.)[^\s]+"
    rf"|(?:[A-Za-z0-9-]+\.)+{_TLD}(?![A-Za-z0-9-])(?:/[^\s]*)?)")
_URL_TRAIL = ".,;:!?)]}'\"" + chr(0x2019) + chr(0x201D)
_URL_SEP_WORDS = {".": "dot", "/": "slash", "@": "at", "_": "underscore", "-": "dash"}


def _speak_url(span: str) -> str:
    span = re.sub(r"^https?://", "", span, flags=re.I)
    host, slash, path = span.partition("/")
    if span.isupper():  # a shouted address ("WWW.ISRO.GOV.IN"): read it as typed lowercase
        span = span.lower()
    elif host.isupper():  # "WWW.EXAMPLE.COM/News": hosts are case-insensitive
        span = host.lower() + slash + path
    words = []
    for tok in re.split(r"([./@_-])", span):
        if not tok:
            continue
        if tok in _URL_SEP_WORDS:
            words.append(_URL_SEP_WORDS[tok])
        elif tok.lower() == "www":
            words.append(spell("www"))
        else:
            words.extend(t for t in re.split(r"[^A-Za-z0-9]+", tok) if t)  # ? = & # % ~ + : -> a word break
    return " ".join(words)


def _urls(text: str) -> str:
    def repl(m):
        span = m.group(0)
        tail = ""
        while span and span[-1] in _URL_TRAIL:
            span, tail = span[:-1], span[-1] + tail
        return (_speak_url(span) if span else "") + tail

    text = _EMAIL_RE.sub(repl, text)
    text = _URL_RE.sub(repl, text)
    text = _HANDLE_RE.sub(lambda m: m.group(0).replace("_", " underscore "), text)  # "@pib_india"
    return re.sub(r"\s*@\s*", " at ", text)


_HANDLE_RE = re.compile(r"@\w+")


# --------------------------------------------------------------------------- 1. mostly-uppercase sentences
_SENT_SPLIT_RE = re.compile(r"((?<=[.?!])\s+|\n+)")
_WORD2_RE = re.compile(r"[A-Za-z]{2,}")
_LONE_I_RE = re.compile(r"(?<![A-Za-z.'" + chr(0x2019) + r"])i(?![A-Za-z.])")


def _mostly_upper(sentence: str) -> bool:
    words = _WORD2_RE.findall(sentence)
    caps = [w for w in words if w.isupper()]
    return len(caps) >= 2 and len(caps) >= 0.8 * len(words)


#: already-spelled letters ("B J P", "U S A" typed spaced) stay capitals in a lowercased sentence
#: (3+ letters, or 2 not starting with the words A / I: "IS THIS A U-TURN?" -> "is this a u-turn?")
_SPELLED_RE = re.compile(r"(?<![A-Za-z'" + chr(0x2019) + r"])(?:[A-Z](?: [A-Z]){2,}|(?![AI])[A-Z] [A-Z])"
                         r"(?![A-Za-z'" + chr(0x2019) + r"])")


def _lower_keep_spelled(sentence: str) -> str:
    out, pos = [], 0
    for m in _SPELLED_RE.finditer(sentence):
        out += [_LONE_I_RE.sub("I", sentence[pos:m.start()].lower()), m.group(0)]
        pos = m.end()
    return "".join(out + [_LONE_I_RE.sub("I", sentence[pos:].lower())])


def _lower_shouting(text: str) -> str:
    parts = _SENT_SPLIT_RE.split(text)
    for i in range(0, len(parts), 2):
        if _mostly_upper(parts[i]):
            parts[i] = _lower_keep_spelled(parts[i])
    return "".join(parts)


# --------------------------------------------------------------------------- 2. abbreviations
_SENT_START_RE = re.compile(r"(?:^|[.?!]\s+)$")
_NOT_AFTER = r"(?<![A-Za-z0-9.])(?<!\d )"  # not inside a word, not "5 ms."


def _keep_stop(text: str, end: int) -> bool:
    """The abbreviation dot is also a full stop: end of text or a capital after a space."""
    rest = text[end:]
    return not rest.strip() or bool(re.match(r"\s+[A-Z]", rest))


def _cap(word: str, text: str, start: int) -> str:
    return word[0].upper() + word[1:] if _SENT_START_RE.search(text[:start]) else word


_ABBR_DOTTED = {"dr": "Doctor", "mr": "Mister", "mrs": "Missus", "ms": "Miss", "prof": "Professor", "sri": "Shri",
                "shri": "Shri", "smt": "Shrimati"}
#: "MS. Dhoni" != Miss (case-sensitive Ms); "C Ms." (the spelled plural "CMs.") != Miss
_ABBR_DOTTED_RE = re.compile(_NOT_AFTER + r"(Dr|Mr|Mrs|(?-i:(?<![A-Z] )Ms)|Prof|Sri|Shri|Smt)\.", re.I)
_ABBR_NODOT_RE = re.compile(_NOT_AFTER + r"(Dr|Prof|Smt)(?=\s+[A-Z])")
#: R1a: more titles / company words, capitalised and dotted only (case-sensitive); Pvt/Ltd also without a dot (and
#: after a number: "Covid-19 Pvt Ltd"), "Pvt.Ltd." too. The full stop is kept for "Ltd." at the end of the text or
#: before a capital, and for "Jr." / "Sr." only at the end of the text or after a name before a capital ("King Jr. He");
#: a prefix "Sr. Advocate" / "Jr. NTR" drops it. "Sr. No. 5" -> "Serial number 5".
_ABBR_TITLES = {"Lt": "Lieutenant", "Col": "Colonel", "Capt": "Captain", "Gen": "General", "Maj": "Major",
                "Brig": "Brigadier", "Mt": "Mount", "Jr": "Junior", "Sr": "Senior", "Ltd": "Limited", "Pvt": "Private"}
_TITLE_NOT_AFTER = r"(?<![A-Za-z0-9.])"
_ABBR_TITLES_RE = re.compile(_TITLE_NOT_AFTER + r"(Lt|Col|Capt|Gen|Maj|Brig|Mt|Jr|Sr|Ltd|Pvt)\.(?![A-Za-z])"
                             r"|" + _TITLE_NOT_AFTER + r"(Ltd|Pvt)(?![A-Za-z.])"
                             r"|" + _TITLE_NOT_AFTER + r"(Pvt)\.(?=Ltd)")
_SERIAL_NO_RE = re.compile(_TITLE_NOT_AFTER + r"(?i:Sr)\.?\s?(?i:No)\.?\s?(?=\d)")
_NAME_BEFORE_RE = re.compile(r"[A-Z][a-z]+\s+$")


def _titles(m):
    if m.group(3):
        return "Private "
    word = m.group(1) or m.group(2)
    stop = False
    if m.group(1) == "Ltd":
        stop = _keep_stop(m.string, m.end())
    elif m.group(1) in ("Jr", "Sr"):
        rest = m.string[m.end():]
        stop = not rest.strip() or (bool(_NAME_BEFORE_RE.search(m.string[:m.start()])) and _keep_stop(m.string, m.end()))
    return _ABBR_TITLES[word] + ("." if stop else "")


_GOVT_RE = re.compile(_NOT_AFTER + r"Govt(\.)?(?![A-Za-z])", re.I)
_ETC_RE = re.compile(_NOT_AFTER + r"etc(\.)?(?![A-Za-z])", re.I)
_VS_RE = re.compile(_NOT_AFTER + r"(?:[vV]s\.?|VS\.|[vV]/[sS])(?![A-Za-z])")  # bare "VS" = initials (V S Achuthanandan)
_EG_RE = re.compile(_NOT_AFTER + r"(e\.g|i\.e)\.(?![A-Za-z])", re.I)
_NO_RE = re.compile(_NOT_AFTER + r"No\.\s?(?=\d)", re.I)
_ST_RE = re.compile(_NOT_AFTER + r"St(\.)?(?![A-Za-z])", re.I)


def _saint_street(text: str) -> str:
    def repl(m):
        start, end = m.span()
        nxt = re.match(r"\s+([A-Za-z])", text[end:])
        nxt_cap = bool(nxt and nxt.group(1).isupper())
        prev = re.search(r"([A-Za-z][A-Za-z'" + chr(0x2019) + r"]*)\s+$", text[:start])
        prev_cap = bool(prev and prev.group(1)[0].isupper() and not _SENT_START_RE.search(text[:prev.start(1)]))
        if not m.group(1):  # "St" without a dot: only "St Xavier's"
            return "Saint" if nxt_cap and not prev_cap else m.group(0)
        if prev and not nxt_cap:  # "Park St." / "MG Road St., Pune"
            return "Street" + ("." if _keep_stop(text, end) else "")
        return "Saint"  # "St. Xavier's" (also "Mount St. Mary's"; "Park St. He ..." is misread as Saint)

    return _ST_RE.sub(repl, text)


def _abbreviations(text: str) -> str:
    text = _ABBR_DOTTED_RE.sub(lambda m: _ABBR_DOTTED[m.group(1).lower()], text)
    text = _ABBR_NODOT_RE.sub(lambda m: _ABBR_DOTTED[m.group(1).lower()], text)
    text = _SERIAL_NO_RE.sub(lambda m: _cap("serial number", m.string, m.start()) + " ", text)
    text = _ABBR_TITLES_RE.sub(_titles, text)
    text = _EG_RE.sub(lambda m: "for example" if m.group(1).lower() == "e.g" else "that is", text)
    text = _GOVT_RE.sub(lambda m: "Government" + ("." if m.group(1) and _keep_stop(m.string, m.end()) else ""), text)
    text = _ETC_RE.sub(lambda m: "et cetera" + ("." if m.group(1) and _keep_stop(m.string, m.end()) else ""), text)
    text = _VS_RE.sub("versus", text)
    text = _NO_RE.sub(lambda m: _cap("number", m.string, m.start()) + " ", text)
    return _saint_street(text)


# --------------------------------------------------------------------------- 3. currency
_AMOUNT = r"\d[\d,]*(?:\.\d+)?"
_SCALES = {"lakh": "lakh", "lakhs": "lakh", "lac": "lakh", "lacs": "lakh", "crore": "crore", "crores": "crore",
           "cr": "crore", "crs": "crore", "thousand": "thousand", "million": "million", "millions": "million",
           "billion": "billion", "billions": "billion"}
_CURRENCY_RE = re.compile(
    rf"(?:(?<![A-Za-z])(?:Rs\.?|INR)(?![A-Za-z])|{RUPEE_SIGN}|(?P<usd>(?<![A-Za-z])US\$|\$|(?<![A-Za-z])USD(?![A-Za-z])))"
    rf"\s?(?P<amt>{_AMOUNT})(?<![.,])"
    r"(?:\s*(?P<scale>lakhs?|lacs?|crores?|crs?|thousand|millions?|billions?)\b"
    r"(?:\s+(?P<scale2>crores?|crs?)\b)?(?P<sdot>\.)?)?"  # compound "lakh crore" / "thousand crore"
    r"(?P<dash>\s*/-)?", re.I)


#: R1a: "50 USD" / "500 INR" (code after the amount; also shouted "usd") -> "USD 50", then read as a leading code
_CUR_AFTER_RE = re.compile(r"(?<![A-Za-z\d.,])(\d[\d,]*(?:\.\d+)?)\s?(USD|INR)(?![A-Za-z])", re.I)
#: "$5-10" / "Rs 5-10 lakh" / "Rs. 500 to 800" (whole numbers) -> "5 to 10 dollars", "5 to 10 lakh rupees"
_INT = r"\d+(?:,\d+)*"
_CUR_RANGE_RE = re.compile(rf"(?:(?P<usd>(?<![A-Za-z])US\$|\$)|(?<![A-Za-z])Rs\.?|{RUPEE_SIGN})\s?(?P<a>{_INT})"
                           rf"\s?(?:-|{chr(0x2013)}|to)\s?(?:\$|Rs\.?\s?|{RUPEE_SIGN})?(?P<b>{_INT})(?!\d|[.,]\d)"
                           r"(?:\s*(?P<scale>lakhs?|lacs?|crores?|crs?|thousand|millions?|billions?)\b(?P<sdot>\.)?)?"
                           r"(?:\s*/-)?", re.I)


def _currency(text: str) -> str:
    def repl(m):
        amt, scale = m.group("amt"), m.group("scale")
        one, many, sub = ("dollar", "dollars", "cents") if m.group("usd") else ("rupee", "rupees", "paise")
        if scale:  # a dot after the scale word: the full stop of a word, or the "cr." abbreviation dot
            scale2 = m.group("scale2")
            words = f"{amt} {_SCALES[scale.lower()]}{' crore' if scale2 else ''} {many}"
            last = (scale2 or scale).lower()
            if m.group("sdot") and (last not in ("cr", "crs") or _keep_stop(text, m.end())):
                words += "."
            return words
        if "." in amt:
            whole, frac = amt.split(".", 1)
            if len(frac) == 2:
                paise = int(frac)
                rupees = "" if whole.strip("0,") == "" else f"{whole} {one if whole == '1' else many}"
                if not paise:
                    return rupees or f"0 {many}"
                small = "cent" if sub == "cents" and paise == 1 else sub
                return f"{rupees} {paise} {small}".strip() if rupees else f"{paise} {small}"
        big = _big_amount(amt, bool(m.group("usd")))
        if big:
            return f"{big} {many}"
        return f"{amt} {one if amt == '1' else many}"

    text = _CUR_AFTER_RE.sub(lambda m: f"{m.group(2).upper()} {m.group(1)}", text)
    def rng(m):
        scale = m.group("scale")
        words = f"{m.group('a')} to {m.group('b')} " + (_SCALES[scale.lower()] + " " if scale else "")
        words += "dollars" if m.group("usd") else "rupees"
        if m.group("sdot") and (scale.lower() not in ("cr", "crs") or _keep_stop(m.string, m.end())):
            words += "."  # the full stop after "lakh." (an abbreviation dot after "cr." only at a sentence end)
        return words

    text = _CUR_RANGE_RE.sub(rng, text)
    return _CURRENCY_RE.sub(repl, text)


# --------------------------------------------------------------------------- 4. Indian digit grouping
_INDIAN_RE = re.compile(r"(?<![\d,.])(\d{1,2}(?:,\d{2})+,\d{3})(?:\.(\d+))?(?![\d]|[,.]\d)")


def _indian_words(n: int) -> str:
    """Digits + scale words in the Indian system; v4 then reads every digit group."""
    parts = []
    crore, rest = divmod(n, 10**7)
    if crore:
        parts.append(f"{_indian_words(crore) if crore >= 10**5 else crore} crore")
    lakh, rest = divmod(rest, 10**5)
    if lakh:
        parts.append(f"{lakh} lakh")
    thousand, rest = divmod(rest, 1000)
    if thousand:
        parts.append(f"{thousand} thousand")
    if rest or not parts:
        parts.append(str(rest))
    return " ".join(parts)


def _indian_grouping(text: str) -> str:
    def repl(m):
        words = _indian_words(int(m.group(1).replace(",", "")))
        if m.group(2):
            words += " point " + " ".join(m.group(2))
        return words

    return _INDIAN_RE.sub(repl, text)


# --------------------------------------------------------------------------- 6.2 B2: big amounts, fractions, cue digits
_WESTERN_BIG_RE = re.compile(r"(?<![\d,.])(\d{1,3}(?:,\d{3}){3,})(?![\d]|[,.]\d)")


def _scaled(n: int, system: str) -> str:
    """Digits + scale words for >= 10 digits: ``western`` billion / million / thousand (trillion above 10^12), ``indian``
    crore / lakh / thousand (v4 then reads every digit group)."""
    if system == "indian":
        return _indian_words(n)
    parts = []
    for value, name in ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (10**3, "thousand")):
        head, n = divmod(n, value)
        if head:
            parts.append(f"{head} {name}")
    if n:
        parts.append(str(n))
    return " ".join(parts)


def _big_amount(amt: str, usd: bool):
    """Words (digits + scale words) of a currency amount of 10-13 digits (plain or grouped), else None."""
    digits = amt.replace(",", "")
    if not digits.isdigit() or not 10 <= len(digits) <= 13:
        return None
    return _scaled(int(digits), "western" if usd else "indian")


def _western_grouping(text: str) -> str:
    """``10,000,000,000`` (Western grouping, >= 10 digits) -> "10 billion". Shorter numbers stay v4's."""
    def repl(m):
        n = m.group(1).replace(",", "")
        return _scaled(int(n), "western") if 10 <= len(n) <= 13 else m.group(0)

    return _WESTERN_BIG_RE.sub(repl, text)


_VULGAR_EN = {}
for _cp in (*range(0x00BC, 0x00BF), *range(0x2150, 0x215F)):
    _m = re.fullmatch(r"(\d)" + chr(0x2044) + r"(\d+)", unicodedata.normalize("NFKD", chr(_cp)))
    if _m:
        _VULGAR_EN[chr(_cp)] = f"{_m.group(1)}/{_m.group(2)}"
_VULGAR_EN_RE = re.compile(r"(?:(?P<whole>\d{1,3})\s?)?(?P<vf>[" + "".join(_VULGAR_EN) + "])")
_FRAC_EN_RE = re.compile(r"(?<![\d/.,:])(?:(?P<whole>\d{1,3})\s)?(?P<n>\d{1,3})/(?P<d>\d{1,3})(?![\d]|/\d|[.,]\d)")
_ORD_PLURAL = {2: "halves", 3: "thirds", 4: "quarters", 5: "fifths", 6: "sixths", 7: "sevenths", 8: "eighths",
               9: "ninths", 10: "tenths"}
_ORD_SINGULAR = {2: "half", 3: "third", 4: "quarter", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth",
                 10: "tenth"}


def _frac_en(n: int, d: int):
    """``1/2`` -> "1 half", ``3/4`` -> "3 quarters", ``2/3`` -> "2 thirds", ``3/7`` -> "3 sevenths" (digits left for v4);
    a denominator above 10: "3 over 20". None when not a fraction (zero, > 999 / 100)."""
    if not (1 <= n < d <= 100):  # proper fractions only: 157/3 is a cricket score
        return None
    if d in _ORD_PLURAL:
        return f"{n} {(_ORD_SINGULAR if n == 1 else _ORD_PLURAL)[d]}"
    return f"{n} over {d}"


def _fractions(text: str) -> str:
    """Vulgar fractions and ``a/b`` (see the module docstring, 6.2); runs after the date rule so that a date is gone."""
    text = _VULGAR_EN_RE.sub(lambda m: (f"{m.group('whole')} " if m.group("whole") else "") + _VULGAR_EN[m.group("vf")],
                             text)

    def repl(m):
        n, d = int(m.group("n")), int(m.group("d"))
        if m.group("n")[0] == "0" or m.group("d")[0] == "0" or (n, d) in ((24, 7), (9, 11)):
            return m.group(0)
        whole = m.group("whole")
        if whole and n < d:
            if (n, d) == (1, 2):
                return f"{whole} and a half"
            if (n, d) == (1, 4):
                return f"{whole} and a quarter"
            words = _frac_en(n, d)
            return f"{whole} and {words}" if words else m.group(0)
        words = _frac_en(n, d)
        if words is None:
            return m.group(0)
        return (m.group(0)[: m.start("n") - m.start()] if whole else "") + words

    return _FRAC_EN_RE.sub(repl, text)


_CUE_WORDS = ("pin code", "pincode", "pin", "phone", "mobile", "mob", "call", "dial",
              "helpline", "tel", "telephone", "contact", "whatsapp", "toll free", "tollfree",
              "toll-free", "otp", "aadhaar", "aadhar")  # 6.3: toll-free, OTP, Aadhaar
_CUE_FILLERS = ("number", "no", "code", "pin")
#: soft cues need >= 6 digits (all groups summed): "call 2024" / "phone 15000" stay numbers; PIN, dial, helpline, tel keep 3
_CUE_SOFT = frozenset(("phone", "mobile", "mob", "call", "contact", "whatsapp", "telephone"))
_CUE_SOFT_MIN_DIGITS = 6
#: Indian service numbers: digit by digit after any cue word, even a soft one without a filler ("call 112")
_SERVICE_NUMBERS = frozenset(("100", "101", "102", "108", "112", "1098", "181", "1930"))
_CUE_RE = re.compile(r"(?<![A-Za-z])(?:" + "|".join(r"[ ]+".join(w.split(" ")) for w in _CUE_WORDS) + r")(?![A-Za-z])", re.I)
_CUE_FILL_RE = re.compile(r"(?:" + "|".join(_CUE_FILLERS) + r")(?![A-Za-z])\.?", re.I)
_CUE_NUM_RE = re.compile(r"\+?\d+(?:[ -]\d{2,})*")
_CUE_SEP_RE = re.compile(r"\s*[:" + chr(0x2013) + chr(0x2014) + r"-]?\s*")
_DIGIT_NAMES = "zero one two three four five six seven eight nine".split()
#: a quantity / price word after the digits means they are an amount, not a code ("phone 128 GB", "call 100 times")
_QTY = frozenset("gb mb kb tb mah kg km cm mm ml mg gm hz khz mhz ghz kw w v times time people persons years year days day "
                 "hours hour minutes minute mins hrs seconds months month weeks week rupees rs inr dollars usd percent lakh "
                 "lakhs crore crores thousand million billion pm am items units pieces pcs".split())


#: a date / year range is no code: ``12-05-2024``, ``2024-05-12``, ``2024-25``
_CUE_DATE_RE = re.compile(r"\d{1,2}-\d{1,2}-\d{4}|\d{4}-\d{1,2}-\d{1,2}|\d{4}-(?:\d{2}|\d{4})")
_CUE_FULL_DIGITS = 10  # a full phone number: the chain ends after it


def _is_date_run(run: str) -> bool:
    if not _CUE_DATE_RE.fullmatch(run):
        return False
    parts = [int(p) for p in run.split("-")]
    if len(parts) == 2:
        return 1900 <= parts[0] <= 2099
    d, mo = (parts[0], parts[1]) if parts[2] >= 1000 else (parts[2], parts[1])
    return 1 <= d <= 31 and 1 <= mo <= 12


def _cue_chain(text: str, nm) -> int:
    """End of the code part of the digit chain: no group after a full phone number, no trailing group that a quantity
    word follows ("PIN 110001 25 people")."""
    end, total = nm.start(), 0
    for k, g in enumerate(re.finditer(r"\d+", text[nm.start():nm.end()])):
        if total >= _CUE_FULL_DIGITS:
            break
        e = nm.start() + g.end()
        nxt = re.match(r"\s?([A-Za-z]+)", text[e:e + 40])
        if k and (text[e:e + 1] in ("%", "$", RUPEE_SIGN) or (nxt and nxt.group(1).lower() in _QTY)):
            break
        total += len(g.group(0))
        end = e
    return end


def _cue_digits(text: str) -> str:
    """Digits within 1-3 tokens after a cue word (PIN, phone, mobile, call, dial, helpline ...) are read digit by digit,
    per group (``1800 123 4567`` -> "one eight zero zero, one two three, four five six seven"). At least 3 digits
    (6 after phone / mobile / call / contact, unless a filler / ":" follows or it is a service number such as 112); a
    decimal / grouped number / percentage is not a code; ``room number 12`` has no cue."""
    out, pos = [], 0
    for cm in _CUE_RE.finditer(text):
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
            fm = _CUE_FILL_RE.match(text, j)
            if fm:
                i, filled = fm.end(), True
                continue
            wm = re.compile(r"[A-Za-z]+(?![A-Za-z])").match(text, j)
            if wm and skipped < 2 and not _CUE_RE.match(text, j):
                skipped += 1
                i = wm.end()
                continue
            break
        if not nm or _is_date_run(nm.group(0)):
            continue
        end = _cue_chain(text, nm)
        run = text[nm.start():end]
        nxt = re.match(r"\s?([A-Za-z]+)", text[end:end + 40])
        soft = " ".join(cm.group(0).lower().split()) in _CUE_SOFT
        n_digits = len(re.sub(r"\D", "", run))
        groups = [g for g in re.split(r"[ -]", run.lstrip("+")) if g]
        service = len(groups) == 1 and groups[0] in _SERVICE_NUMBERS
        floor = _CUE_SOFT_MIN_DIGITS if soft and not (filled or service) else 3  # a filler / ":" -> the normal floor
        if (n_digits < floor or text[end:end + 1] in ("%", "$", RUPEE_SIGN) or re.match(r"[.,/]\d", text[end:end + 2])
                or (nxt and nxt.group(1).lower() in _QTY)):
            continue
        if skipped and len(groups[0]) in (4, 5) and not service and not (len(groups) >= 2 and n_digits >= _CUE_FULL_DIGITS):
            continue  # "mobile price 15000": an amount, not a helpline code
        words = ", ".join(" ".join(_DIGIT_NAMES[int(d)] for d in g) for g in groups)
        out.append(text[pos:nm.start()])
        out.append(("plus " if run.startswith("+") else "") + words)
        pos = end
    out.append(text[pos:])
    return "".join(out)



# --------------------------------------------------------------------------- 5. dates and times
_DATE_RE = re.compile(r"(?<![\d/.:-])(\d{1,2})([/.-])(\d{1,2})\2(\d{4})(?![\d]|[/.-]\d)")
_ISO_DATE_RE = re.compile(r"(?<![\d/.:-])(\d{4})-(\d{1,2})-(\d{1,2})(?![\d]|[/.-]\d)")  # R1a: 2024-05-12
#: R1a: decades "1990s" / "1990's" -> "19 nineties", "the '80s" / "80s" -> "eighties" (v4 read "nineteen ninety s")
_DECADE_WORDS = {"1": "tens", "2": "twenties", "3": "thirties", "4": "forties", "5": "fifties", "6": "sixties",
                 "7": "seventies", "8": "eighties", "9": "nineties"}
_Q = "'" + chr(0x2019) + chr(0x2018)  # ' ’ ‘ (an opening ‘ is often typed for the elided "19" of ‘80s)
_DECADE_RE = re.compile(r"(?<![A-Za-z\d.," + _Q + r"])(1\d|20)(\d)0[" + _Q + r"]?s(?![A-Za-z])")
_SHORT_DECADE_RE = re.compile(r"(?<![A-Za-z\d.,])[" + _Q + r"]?([2-9])0[" + _Q + r"]?s(?![A-Za-z])")  # not "T20s"
_AMPM = r"(?P<ap>[AaPp])(?P<dot>\.)?\s?[Mm](?P<dot2>\.)?(?![A-Za-z])"
_TIME_RE = re.compile(rf"(?<![\d:.,/])(?P<h>\d{{1,2}}):(?P<m>\d{{2}})(?![\d]|:\d)(?:\s?{_AMPM})?")
_DOT_TIME_RE = re.compile(rf"(?<![\d:.,/])(?P<h>\d{{1,2}})\.(?P<m>\d{{2}})\s?{_AMPM}")
_HOUR_AMPM_RE = re.compile(rf"(?<![\d:.,/])(?P<h>\d{{1,2}})\s?{_AMPM}")


def _ordinal(d: int) -> str:
    suf = "th" if 11 <= d % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
    return f"{d}{suf}"


def _dates(text: str) -> str:
    def say(m, d, mo, y):
        if not (1 <= mo <= 12 and 1000 <= y <= 2999 and 1 <= d <= calendar.monthrange(y, mo)[1]):
            return m.group(0)
        return f"{_ordinal(d)} {_MONTHS[mo - 1]} {y}"

    def repl(m):
        return say(m, int(m.group(1)), int(m.group(3)), int(m.group(4)))

    def iso(m):
        return say(m, int(m.group(3)), int(m.group(2)), int(m.group(1)))

    def decade(m):
        cent, dec = m.group(1), m.group(2)
        if dec == "0":  # 1900s -> 19 hundreds, 2000s -> 2 thousands, 1000s -> thousands
            return {"20": "2 thousands", "10": "thousands"}.get(cent, f"{cent} hundreds")
        return f"{cent} {_DECADE_WORDS[dec]}"

    text = _ISO_DATE_RE.sub(iso, _DATE_RE.sub(repl, text))
    text = _DECADE_RE.sub(decade, text)
    return _SHORT_DECADE_RE.sub(lambda m: _DECADE_WORDS[m.group(1)], text)


def _clock(h: int, mi: int, ampm: bool) -> str:
    if mi == 0:
        return str(h) if ampm else f"{h} o'clock"
    return f"{h} {'oh ' if mi < 10 else ''}{mi}"


def _times(text: str) -> str:
    def repl(m):
        h = int(m.group("h"))
        mi = int(m.group("m")) if m.groupdict().get("m") else 0
        ap = m.group("ap")
        if not (h <= 23 and mi <= 59 or h == 24 and mi == 0) or (ap and not 1 <= h <= 12):
            return m.group(0)
        if h in (0, 24) and not ap:  # 24:00 / 00:00 -> midnight, 00:mm -> 12 mm a m
            if mi == 0:
                return "midnight"
            return f"{_clock(12, mi, True)} {AMPM_SPELL['a']}"
        words = _clock(h, mi, bool(ap))
        if ap:
            words += " " + AMPM_SPELL[ap.lower()]
            if m.group("dot2") and _keep_stop(m.string, m.end()):  # "10 a.m." at a sentence end
                words += "."
        return words

    text = _TIME_RE.sub(repl, text)
    text = _DOT_TIME_RE.sub(repl, text)
    return _HOUR_AMPM_RE.sub(repl, text)


# --------------------------------------------------------------------------- 5b. units, degrees (R1a)
#: unit after a number -> word (singular after exactly 1). Lowercase only (+ "Km" / "Kg"): all-caps CM / MM / FT are
#: people and titles ("2024 CM Yogi"); bare "g" needs a space ("5g" / "5G" = the network). "m", "l", "in" are left alone.
_UNITS = {"km/h": ("kilometre per hour", "kilometres per hour"), "kmph": ("kilometre per hour", "kilometres per hour"),
          "km": ("kilometre", "kilometres"), "kms": ("kilometre", "kilometres"), "kg": ("kilogram", "kilograms"),
          "kgs": ("kilogram", "kilograms"), "cm": ("centimetre", "centimetres"), "mm": ("millimetre", "millimetres"),
          "ft": ("foot", "feet"), "ml": ("millilitre", "millilitres"), "mg": ("milligram", "milligrams"),
          "gm": ("gram", "grams"), "gms": ("gram", "grams"), "g": ("gram", "grams")}
_UNIT_RE = re.compile(r"(?<![A-Za-z\d.,])(\d[\d,]*(?:\.\d+)?)(?:\s?(km/h|kmph|kms|km|Kms|Km|kgs|kg|Kgs|Kg|cm|mm|ft|ml|mg"
                      r"|gms|gm)|\s(g))(?![A-Za-z\d/])")
#: degrees with a mixed-case letter part -> spelled letters ("PhD", "Ph.D." -> P H D; "B.Tech." -> B Tech)
_DEGREES = {"PhD": ("PHD", ""), "MSc": ("MSC", ""), "BSc": ("BSC", ""), "BTech": ("B", "Tech"), "MTech": ("M", "Tech"),
            "BCom": ("B", "Com"), "MCom": ("M", "Com"), "MPhil": ("M", "Phil")}
_DEGREE_RE = re.compile(r"(?<![A-Za-z.])(Ph|M|B)\.?(D|Sc|Tech|Com|Phil)(\.)?(?![A-Za-z])")


def _units(text: str) -> str:
    def repl(m):
        one, many = _UNITS[(m.group(2) or m.group(3)).lower()]
        return f"{m.group(1)} {one if m.group(1) == '1' else many}"

    return _UNIT_RE.sub(repl, text)


#: 6.2 (design 2.2): more units after a number: mAh, power / energy / voltage / frequency, hr / min / sec (singular
#: after exactly 1). Case-sensitive; a bare unit without a number is left alone. Storage units (KB MB GB TB) are not
#: here: ``128 GB`` keeps the 0.3.0 reading "G B" (the acronym pass spells it), as in the Indic voices.
_UNITS2 = {"mAh": ("milliampere hour", "milliampere hours"),
           "kWh": ("kilowatt hour", "kilowatt hours"), "kW": ("kilowatt", "kilowatts"),
           "MW": ("megawatt", "megawatts"), "W": ("watt", "watts"), "V": ("volt", "volts"),
           "Hz": ("hertz", "hertz"), "kHz": ("kilohertz", "kilohertz"), "MHz": ("megahertz", "megahertz"),
           "GHz": ("gigahertz", "gigahertz"), "hr": ("hour", "hours"), "hrs": ("hour", "hours"),
           "min": ("minute", "minutes"), "mins": ("minute", "minutes"), "sec": ("second", "seconds"),
           "secs": ("second", "seconds")}
_UNIT2_RE = re.compile(r"(?<![A-Za-z\d.,])(\d[\d,]*(?:\.\d+)?)\s?("
                       + "|".join(sorted(_UNITS2, key=len, reverse=True)) + r")(?![A-Za-z\d/])")
#: ``37°C`` / ``98.6 °F`` / ``37℃`` -> "37 degrees Celsius" ("1 degree"); a degree sign without C / F is left alone
_TEMP_RE = re.compile(r"(?<![A-Za-z\d.,])(\d[\d,]*(?:\.\d+)?)\s?(?:[" + chr(0x00B0) + chr(0x00BA) + chr(0x02DA)
                      + r"]\s?([CF])|([" + chr(0x2103) + chr(0x2109) + "]))(?![A-Za-z])")


def _units2(text: str) -> str:
    def temp(m):
        kind = (m.group(2) or {chr(0x2103): "C", chr(0x2109): "F"}[m.group(3)])
        name = "Celsius" if kind == "C" else "Fahrenheit"
        return f"{m.group(1)} {'degree' if m.group(1) == '1' else 'degrees'} {name}"

    def unit(m):
        one, many = _UNITS2[m.group(2)]
        return f"{m.group(1)} {one if m.group(1) == '1' else many}"

    return _UNIT2_RE.sub(unit, _TEMP_RE.sub(temp, text))


def _degrees(text: str) -> str:
    def repl(m):
        key = m.group(1) + m.group(2)
        if key not in _DEGREES:
            return m.group(0)
        letters, word = _DEGREES[key]
        out = " ".join(x for x in (spell(letters), word) if x)
        return out + ("." if m.group(3) and _keep_stop(m.string, m.end()) else "")

    return _DEGREE_RE.sub(repl, text)


# --------------------------------------------------------------------------- 6. acronyms
_DOTTED_RE = re.compile(r"(?<![A-Za-z.])([A-Z](?:\.\s?[A-Z])+)(\.)?(?![A-Za-z])")
_CAPS_RE = re.compile(r"(?<![A-Za-z'" + chr(0x2019) + r"])([A-Z]{2,6})(['" + chr(0x2019) + r"]s|s)?(?![A-Za-z])")
_LETTER_RUN_RE = re.compile(r"(?<![A-Za-z'" + chr(0x2019) + r"])[A-Z](?: [A-Z])+(?![A-Za-z'" + chr(0x2019) + r"])")
_LONG_CAPS_RE = re.compile(r"(?<![A-Za-z'" + chr(0x2019) + r"])([A-Z]{7,})(['" + chr(0x2019) + r"]s)?(?![A-Za-z])")


def _acronyms(text: str) -> str:
    def dotted(m):
        letters = spell("".join(re.findall(r"[A-Z]", m.group(1))))
        return letters + ("." if m.group(2) and not m.string[m.end():].strip() else "")

    def caps(m):
        word, suffix = m.group(1), m.group(2) or ""
        if word in ACRONYM_WORDS or word in ROMAN_NUMERALS:
            return m.group(0)
        if word in CAPS_COMMON_WORDS:
            return word.lower() + suffix
        if word in CAPS_PLACE_NAMES:
            return word.title() + suffix
        out = spell(word) + suffix
        start, end = m.span()
        if start and m.string[start - 1].isdigit():
            out = " " + out
        if end < len(m.string) and m.string[end].isdigit():
            out += " "
        return out

    def long_caps(m):  # E9: 7+ letter ALLCAPS (emphasis, "BREAKING") -> lowercase; known places -> Title case
        word = m.group(1)
        if word in ACRONYM_WORDS:
            return m.group(0)
        if word in LONG_ACRONYMS or not set(word) & set("AEIOUY"):  # MGNREGA, TSSPDCL: initialisms -> spelled
            return spell(word) + (m.group(2) or "")
        return (word.title() if word in CAPS_PLACE_NAMES else word.lower()) + (m.group(2) or "")

    def w_in_run(m):  # pre-spaced "W H O": W alone read badly (1/6 in the letter study)
        return " ".join(LETTER_SPELL["W"] if t == "W" else t for t in m.group(0).split(" "))

    text = _CAPS_RE.sub(caps, _DOTTED_RE.sub(dotted, text))
    text = _LONG_CAPS_RE.sub(long_caps, text)
    return _LETTER_RUN_RE.sub(w_in_run, text)


# --------------------------------------------------------------------------- driver
_SPACES_RE = re.compile(r"[ \t]+")


def _one_pass(text: str) -> str:
    text = _lower_shouting(text)  # R1a: before _urls, so a shouted address counts as shouting ("MAIL INFO@PIB.GOV.IN")
    text = _urls(text)
    text = _abbreviations(text)
    text = _cue_digits(text)  # 6.2: PIN / phone / dial + digits, digit by digit (before the currency / grouping rules)
    text = _currency(text)
    text = _VULGAR_EN_RE.sub(lambda m: (f"{m.group('whole')} " if m.group("whole") else "") + _VULGAR_EN[m.group("vf")],
                             text)  # 6.2: ½ -> 1/2 before the unit rule ("½ kg")
    text = _units(text)  # before the grouping: "1,50,000 km"
    text = _units2(text)
    text = _indian_grouping(text)
    text = _western_grouping(text)
    text = _dates(text)
    text = _times(text)
    text = _fractions(text)
    text = _degrees(text)
    text = _acronyms(text)
    return _SPACES_RE.sub(" ", text).strip()


def normalize_en(text: str) -> str:
    """English release pre-pass; apply before ``textnorm.text_for_chars(text, "en")``. Idempotent."""
    for _ in range(4):
        new = _one_pass(text)
        if new == text:
            break
        text = new
    return text
