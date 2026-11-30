"""Non-blocking offline Text-to-Speech engine (Windows SAPI5 + pyttsx3 fallback)."""

import logging
import os
import queue
import sys
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)


class OfflineTTS:
    """Threaded offline speech synthesizer so UI and inference never block."""

    def __init__(self, enabled: bool = True, rate: int = 165, volume: float = 0.95) -> None:
        self.enabled = enabled
        self._rate = rate
        self._volume = volume
        self._language = "en"
        self._voice_name = "Auto (Match Active Language)"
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
        self._voice_name = (voice_name or "Auto (Match Active Language)").strip()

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
    def _select_sapi_voice(sp_voice: object, language: str, voice_name: str = "") -> None:
        try:
            voices = sp_voice.GetVoices()
            preferred = voice_name.strip().lower()
            if preferred and not preferred.startswith("auto"):
                for i in range(voices.Count):
                    v = voices.Item(i)
                    if preferred in str(v.GetDescription()).lower():
                        sp_voice.Voice = v
                        return
            target_tokens = (
                ("hindi", "hi-in", "hi_in", "hemant", "kalpana")
                if language == "hi"
                else ("english", "en-us", "en-in", "zira", "david")
            )
            for i in range(voices.Count):
                v = voices.Item(i)
                desc = str(v.GetDescription()).lower()
                if any(tok in desc for tok in target_tokens):
                    sp_voice.Voice = v
                    return
        except Exception:
            pass

    @staticmethod
    def _select_pyttsx3_voice(engine: object, language: str, voice_name: str = "") -> None:
        try:
            voices = engine.getProperty("voices") or []
            preferred = voice_name.strip().lower()
            if preferred and not preferred.startswith("auto"):
                for v in voices:
                    desc = f"{getattr(v, 'name', '')} {getattr(v, 'id', '')}".lower()
                    if preferred in desc:
                        engine.setProperty("voice", v.id)
                        return
            target_tokens = (
                ("hindi", "hi-in", "hi_in", "hemant", "kalpana")
                if language == "hi"
                else ("english", "en-us", "en-in", "zira", "david")
            )
            for v in voices:
                desc = f"{getattr(v, 'name', '')} {getattr(v, 'id', '')}".lower()
                if any(tok in desc for tok in target_tokens):
                    engine.setProperty("voice", v.id)
                    return
        except Exception:
            pass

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

    def _speak_once(self, backend: str, engine: object, text: str) -> None:
        if backend == "headless":
            return
        if backend == "sapi":
            self._select_sapi_voice(engine, self._language, self._voice_name)
            engine.Rate = self._wpm_to_sapi_rate(self._rate)
            engine.Volume = max(0, min(100, int(round(self._volume * 100))))
            engine.Speak(text, 0)
        elif backend == "pyttsx3":
            self._select_pyttsx3_voice(engine, self._language, self._voice_name)
            engine.setProperty("rate", self._rate)
            engine.setProperty("volume", self._volume)
            engine.say(text)
            engine.runAndWait()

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

                if (engine is None and backend != "headless") or (not forced and not self.enabled):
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
