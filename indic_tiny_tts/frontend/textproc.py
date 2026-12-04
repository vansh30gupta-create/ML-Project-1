"""Torch-free text side of the release runtimes: raw text -> chunks -> token ids, and 16-bit WAV writing.

Shared by the PyTorch runtime (`tts.infer.TinyTTS`) and the ONNX runtime (`tts.export.onnx_infer.TinyTTSOnnx`) so
both read exactly the same characters. Needs only the stdlib, numpy and `textnorm`. English models first run the
stdlib-only English pre-pass `tts.frontend.en_infer.normalize_en` (abbreviations, letters, URLs, currency, dates). A class using
`TextFrontendMixin` must set `self.lang`, `self.tokenizer` (tts.frontend.tokenizer.Tokenizer) and `self.sample_rate`.
"""
from __future__ import annotations

import re
import unicodedata
import warnings
import wave
from pathlib import Path

import numpy as np

from indic_tiny_tts import textnorm
from indic_tiny_tts.frontend.en_infer import normalize_en

# config.json "frontend": which cleaner and Latin reading this model's text goes through.
# No key (every folder released before 0.3.0) = the dataset cleaner, byte for byte as before.
FRONTEND_CLEANERS = ("dataset", "inference", "en-prepass+dataset")
FRONTEND_LATIN_READINGS = ("translit", "latin-v1", "drop")
_LATIN_MODE = {"translit": "read", "latin-v1": "read", "drop": "drop"}  # -> normalize_for_inference(latin=...)
LEGACY_LATIN_READING = {"hi-latin-v1": ("latin-v1", ("hi",))}  # staged hi 0.2.0 config value
_warned: set = set()


class InputStatusWarning(UserWarning):
    """The text is not in a script this voice reads (`wrong_script`) or looks like romanised Indic
    (`romanised_input`). Only a warning: the audio is produced as before. Details: `last_input_status`."""


def _warn_once(msg: str) -> None:
    if msg not in _warned:
        _warned.add(msg)
        warnings.warn(msg, stacklevel=4)


def validate_frontend(fe, lang: str):
    """A config "frontend" value -> None (no key: the dataset cleaner, as before 0.3.0) or a whitelisted dict with
    "cleaner" and "latin_reading" set (idempotent). Unknown cleaner -> warn once, "dataset"; unknown latin_reading
    -> warn once, "drop"; a missing latin_reading is "drop" (with the inference cleaner: warn once); "hi-latin-v1" (the staged hi 0.2.0 value) is
    "latin-v1" with cleaner "dataset" unless set (hi only; elsewhere warn once, "drop"); "latin-v1" on en is
    ignored with a warning. inference_version / latin_reader_version are informational (a mismatch with this
    runtime warns once, never fails). "romanised": absent or "off" (default) = as before; "native" (opt-in, Indic +
    "inference" + a Latin reading) writes romanised Indic words of romanised_input lines in native script first
    (textnorm.romanised); any other value or combination warns once and is "off". Not a dict -> warn once, None."""
    if fe is None:
        return None
    if not isinstance(fe, dict):
        _warn_once(f"config 'frontend' must be a JSON object, got {type(fe).__name__}; using the dataset cleaner")
        return None
    out = dict(fe)
    reading = out.get("latin_reading")
    if reading in LEGACY_LATIN_READING:
        new, langs = LEGACY_LATIN_READING[reading]
        if lang in langs:
            reading = new
        else:
            _warn_once(f"frontend latin_reading {reading!r} is for {'/'.join(langs)} only; {lang!r} uses 'drop'")
            reading = "drop"
    cleaner = out.get("cleaner", "dataset")
    if cleaner not in FRONTEND_CLEANERS:
        _warn_once(f"unknown frontend cleaner {cleaner!r} (known: {FRONTEND_CLEANERS}); using 'dataset'")
        cleaner = "dataset"
    if lang != "en" and cleaner == "en-prepass+dataset":
        _warn_once(f"frontend cleaner 'en-prepass+dataset' is for English models; {lang!r} uses 'dataset'")
        cleaner = "dataset"
    if reading is None:
        if lang != "en" and cleaner == "inference":
            _warn_once("frontend cleaner 'inference' without latin_reading: Latin is dropped (set latin_reading "
                       "'translit' or 'latin-v1' to read it)")
        reading = "drop"
    elif reading not in FRONTEND_LATIN_READINGS:
        _warn_once(f"unknown frontend latin_reading {reading!r} (known: {FRONTEND_LATIN_READINGS}); using 'drop'")
        reading = "drop"
    if lang == "en" and reading == "latin-v1":
        _warn_once("frontend latin_reading 'latin-v1' is for Indic models; ignored for en")
    if lang != "en" and cleaner == "dataset" and reading == "translit":
        _warn_once(f"frontend latin_reading {reading!r} needs cleaner 'inference'; the dataset cleaner drops Latin")
    out["cleaner"], out["latin_reading"] = cleaner, reading
    rom = out.get("romanised")
    if rom is not None and rom != "off":  # opt-in romanised Indic -> native (textnorm.romanised); absent = off
        if rom != "native":
            _warn_once(f"unknown frontend romanised {rom!r} (known: 'native', 'off'); using 'off'")
            out["romanised"] = "off"
        elif lang == "en" or cleaner != "inference" or reading == "drop":
            _warn_once("frontend romanised 'native' needs an Indic model with cleaner 'inference' and a Latin "
                       "reading ('translit' / 'latin-v1'); using 'off'")
            out["romanised"] = "off"
    if lang != "en" and cleaner == "inference":
        want = out.get("inference_version")
        if want is not None and want != textnorm.INFERENCE_VERSION:
            _warn_once(f"frontend inference_version {want!r} != this runtime's {textnorm.INFERENCE_VERSION!r}")
        want = out.get("latin_reader_version")
        if want is not None and reading == "translit" and want != textnorm.LATIN_READER_VERSION:
            _warn_once(f"frontend latin_reader_version {want!r} != this runtime's {textnorm.LATIN_READER_VERSION!r}")
    return out


_SENTENCE_END = re.compile(r"(?<=[।?!.])\s+")
_ENDS_SENTENCE = re.compile(r"[।॥?!.…,;:\-–—][\s\"'”’»)\]}]*$")  # a line that already ends in a stop or a pause
_LIST_MARKER = re.compile(r"^\s*[-*•‣◦▪●·–—+]\s+(?=\S)")  # bullet glyph at the start of a line (multi-line text only)
_LIST_NUMBER = re.compile(r"^\s*\(?(\d{1,3})[.)]\s+(?=\S)")  # "1. a" / "2) b": the number stays, as "1, a"
_FINAL_STOP = re.compile("[" + chr(0x0964) + chr(0x0965) + "?!." + chr(0x2026) + "][\\s\"'" + chr(0x201D) + chr(0x2019)
                         + chr(0x00BB) + ")\\]}]*$")  # a line that ends a sentence (not `,` `;` `:` or a dash)
_ZW = (chr(0x200C), chr(0x200D))  # ZWNJ, ZWJ
_DANDA_LANGS = ("as", "bn", "hi", "mr", "or", "pa")
_MAX_CHUNK = 250  # characters; longer sentences are split at commas
MIN_FRAMES = 2  # a chunk shorter than this many mel frames is skipped (the vocoder's ISTFT needs >= 2)
SPEED_RANGE = (0.25, 4.0)


def _text_lines(text: str):
    """Smart join of the line breaks of a text with at least two non-empty lines, else None (= one piece: the text
    goes through the cleaner whole, byte for byte as before). Returns the BLOCKS to clean one by one; the caller
    puts a sentence break after every block but the last. Between two non-empty lines:
      - break (new block) when the first line ends in sentence-final punctuation (`_FINAL_STOP`), or the second line
        is a list item (bullet glyph or `1.` / `2)`), or a blank line sits between them (paragraph); a line holding
        no letter or digit (`---`, `***`) counts as a blank line;
      - otherwise the two lines are joined with one space (hard-wrapped prose is one sentence; a list item followed by
        a plain line is a wrapped item). A line ending in `,` `;` `:` or a dash does not break.
    List markers are removed (`- a` -> `a`) and numbers kept (`1. a` -> `1, a`)."""
    raw = [ln.strip() for ln in text.splitlines()]
    if sum(1 for ln in raw if ln) < 2:
        return None
    blocks, last, gap = [], "", True  # last: the previous kept line (raw); gap: blank line(s) since it
    for ln in raw:
        if not any(ch.isalnum() for ch in ln):  # blank or symbols only: a paragraph break
            gap = True
            continue
        item = bool(_LIST_MARKER.match(ln) or _LIST_NUMBER.match(ln))
        body = _LIST_NUMBER.sub(lambda m: m.group(1) + ", ", _LIST_MARKER.sub("", ln))
        if not blocks or gap or item or _FINAL_STOP.search(last):
            blocks.append(body)
        else:
            blocks[-1] += " " + body
        last, gap = ln, False
    return blocks


def check_speed(speed) -> float:
    """speed (> 1 talks faster) as a float, or ValueError outside SPEED_RANGE."""
    s = float(speed)
    if not SPEED_RANGE[0] <= s <= SPEED_RANGE[1]:
        raise ValueError(f"speed must be between {SPEED_RANGE[0]} and {SPEED_RANGE[1]}, got {speed!r}")
    return s


class TextFrontendMixin:
    last_input_status = None  # set by normalize(): the dict of input_status(text) of the last call

    # ------------------------------------------------------------------ text
    def _frontend(self):
        """The "frontend" in use: set_frontend() override > config.json "frontend" > None."""
        fe = getattr(self, "_frontend_override", None)
        return fe if fe is not None else (getattr(self, "config", None) or {}).get("frontend")

    def set_frontend(self, fe: dict | None) -> None:
        """Override config.json "frontend" for this instance (A/B tests, QA); None goes back to the config."""
        if fe is not None and not isinstance(fe, dict):
            raise TypeError(f"frontend must be a dict or None, got {type(fe).__name__}")
        self._frontend_override = validate_frontend(fe, self.lang)

    def input_status(self, text: str) -> dict:
        """`textnorm.script_report(text, self.lang)`: letter counts per script and a `status` of "ok",
        "wrong_script" (+ `detected`) or "romanised_input". Never raises, never changes any text or audio."""
        try:
            return textnorm.script_report(text, self.lang)
        except Exception as exc:  # a status check must not break synthesis
            return {"lang": getattr(self, "lang", None), "status": "ok", "detected": None, "detected_langs": [],
                    "dropped_letters": 0, "message": "", "error": f"{type(exc).__name__}: {exc}"}

    def normalize(self, text: str) -> str:
        """Raw text -> the exact character string the model reads (numbers spelled out, unknown symbols handled).
        Also sets `self.last_input_status` (see `input_status`) and warns (`InputStatusWarning`) when it is not "ok"."""
        st = self.input_status(text)
        self.last_input_status = st
        if st.get("status") != "ok":
            warnings.warn(st.get("message") or st["status"], InputStatusWarning, stacklevel=2)
        fe = validate_frontend(self._frontend(), self.lang)
        # 2.9 smart join of line breaks applies to the inference cleaner and en only; the dataset cleaner (no frontend key, or
        # "dataset" + latin-v1) stays byte for byte as before 0.3.0
        multi = self.lang == "en" or (fe is not None and fe["cleaner"] == "inference")
        lines = _text_lines(text) if multi else None
        if lines is None:
            norm = self._clean(text, fe)
        else:  # smart join of line breaks (2.9): each block (lines joined by `_text_lines`) is cleaned once; a block
            # without a final stop gets one, the last block is left as is
            sep = self._sentence_end()
            parts = [p for p in (self._clean(ln, fe) for ln in lines) if any(ch.isalnum() for ch in p)]
            norm = " ".join(p if _ENDS_SENTENCE.search(p) or i == len(parts) - 1 else p + sep
                            for i, p in enumerate(parts))
        # vocabulary fit (textnorm.latin.fit_vocab): known chars kept, `PAUSE_LIKE` chars -> a pause the model knows,
        # anything else -> space; the same function the Latin reader uses, so its output is a fixpoint here (A7)
        out, dropped = textnorm.fit_vocab(norm, textnorm.vocab_of(self.tokenizer.symbols))
        if dropped:
            warnings.warn(f"unsupported characters skipped: {''.join(dropped)!r} "
                          f"(this model reads {'Latin' if self.lang == 'en' else self.lang} script only)", stacklevel=3)
        return out

    def _sentence_end(self) -> str:
        """The stop written after a line that has none: the danda for the danda-writing languages, else a full stop
        (the one the model's vocabulary is sure to have)."""
        if self.lang in _DANDA_LANGS and "।" in textnorm.vocab_of(self.tokenizer.symbols):
            return "।"
        return "."

    def _clean(self, text: str, fe) -> str:
        """One piece of raw text -> normalized text before the vocabulary fit (the cleaner chosen by `fe`)."""
        if self.lang == "en":  # the English character model: corpus conventions first ("Dr." -> "Doctor", "B J P")
            return textnorm.text_for_chars(normalize_en(text), self.lang)
        if fe is None or fe["cleaner"] == "dataset":
            if fe is not None and fe["latin_reading"] == "latin-v1":  # = the staged hi 0.2.0 order, byte for byte
                lv1 = textnorm.latin_v1
                return lv1.read_latin(textnorm.text_for_chars(lv1.strip_ordinal_suffixes(text), self.lang), self.lang)
            return textnorm.text_for_chars(text, self.lang)  # the dataset cleaner: Latin dropped (pre-0.3.0)
        # "inference": every number read; Latin read in native script ("translit" / "latin-v1") or dropped
        reading = fe["latin_reading"]
        rom = {"romanised": "native"} if fe.get("romanised") == "native" else {}  # opt-in; absent / "off" = as before
        return textnorm.normalize_for_inference(text, self.lang, latin=_LATIN_MODE[reading],
                                                reading=reading if reading != "drop" else "translit", **rom).text

    def _chunks(self, norm: str) -> list[str]:
        chunks = []
        for sent in _SENTENCE_END.split(norm):
            while len(sent) > _MAX_CHUNK:
                cut = sent.rfind(",", 0, _MAX_CHUNK)
                cut = cut + 1 if cut > 0 else sent.rfind(" ", 0, _MAX_CHUNK)
                if cut <= 0:  # no comma, no space: a hard cut, never inside a letter (sign / ZWJ next, virama before)
                    cut = _MAX_CHUNK
                    while cut > 1 and (unicodedata.category(sent[cut]).startswith("M") or sent[cut] in _ZW
                                       or unicodedata.combining(sent[cut - 1]) == 9):
                        cut -= 1
                chunks.append(sent[:cut].strip())
                sent = sent[cut:].strip()
            chunks.append(sent.strip())
        return [c for c in chunks if any(ch.isalpha() for ch in c)]

    def _ids(self, chunk: str) -> list[int]:
        ids = [self.tokenizer.id["c:" + ch] for ch in chunk]
        if self.tokenizer.add_blank:  # Matcha convention: blank (id 0) between and around every symbol
            out = [0] * (2 * len(ids) + 1)
            out[1::2] = ids
            ids = out
        return ids

    # ------------------------------------------------------------------ audio files
    def save_wav(self, wav: np.ndarray, path: str | Path) -> None:
        """16-bit PCM WAV via the standard library (no soundfile needed)."""
        pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as fh:
            fh.setnchannels(1)
            fh.setsampwidth(2)
            fh.setframerate(self.sample_rate)
            fh.writeframes(pcm.tobytes())

    def tts_to_file(self, text: str, path: str | Path, **kw) -> Path:
        self.save_wav(self.synthesize(text, **kw), path)
        return Path(path)
