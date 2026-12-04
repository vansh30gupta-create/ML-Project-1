"""Hybrid tokenizer: native-script characters (Indic) and/or eSpeak IPA tokens, one vocabulary.

Modes (U9 / plan §3.3):
  chr: Indic rows -> characters of textnorm.text_for_chars(text, lang); English rows -> IPA phone_tokens
       (en_mode "ipa", the default) or characters of text_for_chars(text, "en"), case kept (en_mode "chr").
  ipa: every row -> IPA phone_tokens (from the eligibility sidecar, e.g. ipa/all_ipa.parquet).
en_mode is saved in the vocabulary dict and salts its hash ONLY when it is "chr": every vocabulary
built before it existed (no key) loads as "ipa" with a byte-identical dict and hash.
Token strings are namespaced ("c:" chars, "p:" IPA) so a Latin char never collides with an IPA symbol.
Id 0 = pad AND the interspersed blank (Matcha convention); id 1 = <unk>.
The vocabulary is built deterministically from the training rows and saved in every checkpoint, together with the
normaliser name + NORMALIZATION_VERSION; loading refuses a running normaliser whose character contract differs
(strict; `textnorm.char_contract_compatible`: a "4" vocabulary is valid under "6", which adds no character).
There is exactly ONE normaliser: the repo-root `textnorm` package (no fallback; a missing package is an ImportError).
"""
import collections
import hashlib
import json
import unicodedata

from indic_tiny_tts import textnorm
NORMALIZER = "textnorm"
NORMALIZATION_VERSION = textnorm.NORMALIZATION_VERSION

PAD, UNK = "<blank>", "<unk>"
MODES = ("chr", "ipa")
EN_MODES = ("ipa", "chr")
MIN_COUNT_NONLETTER = 3  # F7: rare punctuation/symbols would get under-trained embeddings


def is_letter_symbol(sym):
    """A namespaced symbol is a 'letter' if every char of its payload is Unicode category L* or M*."""
    payload = sym.split(":", 1)[1] if ":" in sym else sym
    return bool(payload) and all(unicodedata.category(ch)[0] in "LM" for ch in payload)


def row_symbols(mode, lang, text, phone_tokens, en_mode="ipa"):
    """Namespaced symbol list for one utterance, or None if the row cannot be tokenised in this mode."""
    if mode not in MODES:
        raise ValueError(mode)
    if en_mode not in EN_MODES:
        raise ValueError(en_mode)
    if mode == "ipa" or (lang == "en" and en_mode == "ipa"):
        if phone_tokens is None or len(phone_tokens) == 0:
            return None
        return ["p:" + t for t in phone_tokens]
    norm = textnorm.text_for_chars(text, lang)  # str (normalize_for_chars returns a NormalizationResult)
    if not norm:
        return None
    return ["c:" + ch for ch in norm]


class Tokenizer:
    def __init__(self, mode, symbols, add_blank=True, en_mode="ipa"):
        if en_mode not in EN_MODES:
            raise ValueError(en_mode)
        self.mode = mode
        self.add_blank = add_blank
        self.en_mode = en_mode
        self.symbols = list(symbols)
        assert self.symbols[:2] == [PAD, UNK]
        self.id = {s: i for i, s in enumerate(self.symbols)}
        self.rare = {}

    @classmethod
    def build(cls, mode, rows, add_blank=True, min_count_nonletter=MIN_COUNT_NONLETTER, en_mode="ipa"):
        """rows: iterable of (lang, text, phone_tokens). Sorted symbol order -> deterministic ids.
        A non-letter symbol (category not L*/M*) needs >= min_count_nonletter occurrences in the rows, else it is
        left out (its rows then hold <unk> and are dropped by attach_tokens(drop_unk=True)). The left-out symbols
        and their counts are kept in `self.rare` (not part of the vocabulary or its hash)."""
        counts = collections.Counter()
        for lang, text, phones in rows:
            syms = row_symbols(mode, lang, text, phones, en_mode)
            if syms:
                counts.update(syms)
        rare = {s: n for s, n in counts.items() if n < min_count_nonletter and not is_letter_symbol(s)}
        tok = cls(mode, [PAD, UNK] + sorted(s for s in counts if s not in rare), add_blank, en_mode)
        tok.rare = dict(sorted(rare.items()))
        return tok

    def __len__(self):
        return len(self.symbols)

    def encode(self, lang, text, phone_tokens=None):
        """-> (ids list (blank-interspersed if add_blank), n_unk) or (None, 0) if untokenisable."""
        syms = row_symbols(self.mode, lang, text, phone_tokens, self.en_mode)
        if syms is None:
            return None, 0
        ids = [self.id.get(s, 1) for s in syms]
        n_unk = sum(1 for i in ids if i == 1)
        if self.add_blank:
            out = [0] * (2 * len(ids) + 1)
            out[1::2] = ids
            ids = out
        return ids, n_unk

    def to_dict(self):
        d = {"mode": self.mode, "add_blank": self.add_blank, "symbols": self.symbols,
             "normalizer": NORMALIZER, "normalization_version": NORMALIZATION_VERSION, "hash": self.hash()}
        if self.en_mode == "chr":  # only then: older (IPA-English) vocab dicts stay byte-identical
            d["en_mode"] = "chr"
        return d

    @classmethod
    def from_dict(cls, d, strict=True):
        """strict: the running normaliser must share the character contract of the one the vocabulary was built
        with (review B12; textnorm.char_contract_compatible, e.g. "4"/"5"/"6") — otherwise text maps to different
        symbols / <unk> silently. Use strict=False only for analysis."""
        if d.get("normalizer") != NORMALIZER or not textnorm.char_contract_compatible(d.get("normalization_version")):
            msg = (f"vocab built with normaliser {d.get('normalizer')}@{d.get('normalization_version')}, "
                   f"running {NORMALIZER}@{NORMALIZATION_VERSION}")
            if strict:
                raise RuntimeError("tokenizer: " + msg)
            print("WARNING: " + msg, flush=True)
        tok = cls(d["mode"], d["symbols"], d.get("add_blank", True), d.get("en_mode", "ipa"))
        if d.get("hash") not in (None, tok.hash()):
            raise RuntimeError("tokenizer: vocabulary hash mismatch")
        return tok

    def hash(self):
        parts = [self.mode, self.add_blank, self.symbols] + (["en:chr"] if self.en_mode == "chr" else [])
        blob = json.dumps(parts, ensure_ascii=False).encode()
        return hashlib.sha256(blob).hexdigest()[:16]
