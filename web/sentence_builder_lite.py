"""Standalone domain phrase and bilingual (English/Hindi) translator for Vercel."""

import json
from pathlib import Path
from typing import Any, Dict, List


class SentenceBuilderLite:
    """Maps recognized gesture tokens into domain-aware EN/HI spoken phrases."""

    SUPPORTED_DOMAINS = ("General", "Hospital", "Bank")

    def __init__(self, vocabulary_path: Path | str) -> None:
        self.vocabulary_path = Path(vocabulary_path)
        self._gestures: Dict[str, Dict[str, Any]] = {}
        self._compositions: Dict[str, Dict[str, Any]] = {}
        if self.vocabulary_path.exists():
            data = json.loads(self.vocabulary_path.read_text(encoding="utf-8"))
            self._gestures = data.get("gestures", {})
            self._compositions = data.get("compositions", {})

    def translate(self, tokens: List[str], domain: str = "General", language: str = "en") -> str:
        dom = domain if domain in self.SUPPORTED_DOMAINS else "General"
        lang = language if language in ("en", "hi") else "en"
        clean = [str(t).strip() for t in tokens if str(t).strip()]
        if not clean:
            return ""
        if len(clean) >= 2:
            pair_key = f"{clean[-2]}+{clean[-1]}"
            comp = self._compositions.get(pair_key)
            if comp:
                if lang == "hi" and comp.get("hindi"):
                    return str(comp["hindi"])
                return str(comp.get(dom) or comp.get("General") or "")

        last = clean[-1]
        entry = self._gestures.get(last)
        if not entry:
            return last
        if lang == "hi":
            hi_map = entry.get("hindi", {})
            if isinstance(hi_map, dict):
                return str(hi_map.get(dom) or hi_map.get("General") or last)
            if isinstance(hi_map, str):
                return hi_map
        phrases = entry.get("phrases", {})
        return str(phrases.get(dom) or phrases.get("General") or last)
