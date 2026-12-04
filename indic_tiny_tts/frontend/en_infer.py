"""Compatibility shim: the English inference pre-pass moved to ``textnorm.en``.

``from tts.frontend.en_infer import normalize_en`` (and every other name of the module, ``_``-prefixed ones
included) keeps working and returns the very same objects as ``textnorm.en``. The import goes through
``import textnorm`` + ``importlib`` on purpose: ``tts.release.build_hf`` rewrites only a bare ``import textnorm``
line for the HF package (``from indic_tiny_tts import textnorm``) and refuses any ``from textnorm ...`` line, so
this one file works both in the repo and inside the copied ``indic_tiny_tts`` runtime.
"""
import importlib

from indic_tiny_tts import textnorm
_en = importlib.import_module(textnorm.__name__ + ".en")  # "textnorm.en" here, "indic_tiny_tts.textnorm.en" on the hub
globals().update({k: v for k, v in vars(_en).items() if not (k.startswith("__") and k.endswith("__"))})
normalize_en = _en.normalize_en  # the public entry point, bound explicitly (readers / linters see it)
