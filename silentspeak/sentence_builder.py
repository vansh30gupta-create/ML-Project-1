"""Domain phrase mapping and sentence builder for SilentSpeak."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


class SentenceBuilder:
    """Maps recognized gesture tokens into domain-aware English/Hindi phrases."""

    SUPPORTED_DOMAINS = ("General", "Hospital", "Bank")

    def __init__(
        self,
        vocabulary_path: Path | str,
        domain: str = "General",
        language: str = "en",
        max_tokens: int = 8,
        custom_vocabulary_path: Optional[Path | str] = None,
    ) -> None:
        self.vocabulary_path = Path(vocabulary_path)
        self.custom_vocabulary_path = (
            Path(custom_vocabulary_path) if custom_vocabulary_path else None
        )
        self.domain = domain if domain in self.SUPPORTED_DOMAINS else "General"
        self.language = language if language in ("en", "hi") else "en"
        self.max_tokens = max_tokens

        self._gestures: Dict[str, Dict[str, Any]] = {}
        self._compositions: Dict[str, Dict[str, Any]] = {}
        self._tokens: List[str] = []
        self._last_phrase: str = ""
        self.load_vocabulary()

    def load_vocabulary(self) -> None:
        self._gestures = {}
        self._compositions = {}
        if self.vocabulary_path.exists():
            with open(self.vocabulary_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._gestures.update(data.get("gestures", {}))
            self._compositions.update(data.get("compositions", {}))
        if self.custom_vocabulary_path and self.custom_vocabulary_path.exists():
            try:
                with open(self.custom_vocabulary_path, "r", encoding="utf-8") as f:
                    custom = json.load(f)
                self._gestures.update(custom.get("gestures", {}))
                self._compositions.update(custom.get("compositions", {}))
            except Exception:
                pass

    def set_domain(self, domain: str) -> None:
        if domain in self.SUPPORTED_DOMAINS:
            self.domain = domain

    def set_language(self, language: str) -> None:
        if language in ("en", "hi"):
            self.language = language

    def clear(self) -> None:
        self._tokens.clear()
        self._last_phrase = ""

    @property
    def tokens(self) -> List[str]:
        return list(self._tokens)

    @property
    def current_phrase(self) -> str:
        return self._last_phrase

    def get_phrase_for_gesture(self, label: str) -> str:
        """Return single-gesture phrase for the active domain and language."""
        entry = self._gestures.get(label)
        if not entry:
            return label

        if self.language == "hi":
            hindi_map = entry.get("hindi", {})
            if isinstance(hindi_map, dict):
                return hindi_map.get(self.domain) or hindi_map.get("General") or label
            if isinstance(hindi_map, str):
                return hindi_map

        phrases = entry.get("phrases", {})
        return phrases.get(self.domain) or phrases.get("General") or label

    def add_gesture(self, label: str) -> str:
        """Append a recognized gesture and build the updated contextual phrase."""
        if not label or label.startswith("__"):
            return self._last_phrase

        if not self._tokens or self._tokens[-1] != label:
            self._tokens.append(label)
            if len(self._tokens) > self.max_tokens:
                self._tokens = self._tokens[-self.max_tokens :]

        # Check multi-sign compositions using the last 2 tokens
        if len(self._tokens) >= 2:
            pair_key = f"{self._tokens[-2]}+{self._tokens[-1]}"
            comp = self._compositions.get(pair_key)
            if comp:
                if self.language == "hi" and comp.get("hindi"):
                    self._last_phrase = comp["hindi"]
                else:
                    self._last_phrase = (
                        comp.get(self.domain) or comp.get("General") or self._last_phrase
                    )
                return self._last_phrase

        self._last_phrase = self.get_phrase_for_gesture(label)
        return self._last_phrase

    def get_token_stream_text(self) -> str:
        return " → ".join(self._tokens) if self._tokens else "—"

    def list_vocabulary(self) -> List[str]:
        return sorted(self._gestures.keys())

    def register_custom_gesture(
        self,
        label: str,
        phrase: Optional[str] = None,
        domain: str = "General",
        hindi_phrase: Optional[str] = None,
    ) -> None:
        """Add or update a custom gesture in memory and persist to custom/vocabulary JSON."""
        spoken = phrase or label
        entry = {
            "category": "Custom",
            "domains": [domain, "General"] if domain != "General" else ["General"],
            "phrases": {
                "General": spoken,
                "Hospital": spoken,
                "Bank": spoken,
            },
            "hindi": {
                "General": hindi_phrase or spoken,
                "Hospital": hindi_phrase or spoken,
                "Bank": hindi_phrase or spoken,
            },
        }
        self._gestures[label] = entry

        if self.custom_vocabulary_path is not None:
            target_path = self.custom_vocabulary_path
            if target_path.exists():
                with open(target_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = {"gestures": {}, "compositions": {}}
            data.setdefault("gestures", {})[label] = entry
        else:
            target_path = self.vocabulary_path
            if target_path.exists():
                with open(target_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = {
                    "domains": list(self.SUPPORTED_DOMAINS),
                    "gestures": {},
                    "compositions": {},
                }
            data["gestures"] = self._gestures

        target_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
