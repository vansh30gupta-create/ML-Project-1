"""Persistent user UI settings stored locally in %APPDATA%/SilentSpeak."""

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path

from silentspeak.config import SilentSpeakConfig


def get_user_settings_path() -> Path:
    """Return local user settings JSON path inside %APPDATA%/SilentSpeak."""
    base = Path(os.environ.get("APPDATA", str(Path.home())))
    return base / "SilentSpeak" / "settings.json"


@dataclass
class UserSettings:
    """User-editable preferences persisted offline between sessions."""

    text_scale_pct: int = 100
    theme: str = "Dark"
    tts_rate: int = 165
    tts_volume: int = 95
    tts_voice: str = "Auto (Match Active Language)"
    translation_mode: str = "Hybrid"
    camera_index: int = 0
    mirror_camera: bool = True
    onboarding_done: bool = False

    @classmethod
    def from_config(cls, cfg: SilentSpeakConfig) -> "UserSettings":
        return cls(
            text_scale_pct=100,
            theme="Dark",
            tts_rate=max(100, min(240, int(cfg.tts.rate))),
            tts_volume=max(0, min(100, int(round(cfg.tts.volume * 100)))),
            tts_voice="Auto (Match Active Language)",
            translation_mode=(
                cfg.app.default_mode
                if cfg.app.default_mode in ("Hybrid", "Words", "Alphabet")
                else "Hybrid"
            ),
            camera_index=max(0, int(cfg.camera.index)),
            mirror_camera=bool(cfg.camera.flip_horizontal),
            onboarding_done=False,
        )

    def clamp(self) -> "UserSettings":
        self.text_scale_pct = max(80, min(200, int(self.text_scale_pct)))
        if self.theme not in ("Dark", "Light", "System"):
            self.theme = "Dark"
        self.tts_rate = max(100, min(240, int(self.tts_rate)))
        self.tts_volume = max(0, min(100, int(self.tts_volume)))
        if self.translation_mode not in ("Hybrid", "Words", "Alphabet"):
            self.translation_mode = "Hybrid"
        self.camera_index = max(0, int(self.camera_index))
        self.mirror_camera = bool(self.mirror_camera)
        self.onboarding_done = bool(self.onboarding_done)
        return self


def load_user_settings(
    cfg: SilentSpeakConfig,
    settings_path: Path | None = None,
) -> UserSettings:
    """Load persisted settings from user folder, falling back safely to defaults."""
    defaults = UserSettings.from_config(cfg)
    path = settings_path or get_user_settings_path()
    if not path.exists():
        return defaults
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return defaults
        merged = asdict(defaults)
        for key in merged:
            if key in raw:
                merged[key] = raw[key]
        return UserSettings(**merged).clamp()
    except Exception:
        return defaults


def save_user_settings(
    settings: UserSettings,
    settings_path: Path | None = None,
) -> Path:
    """Persist user settings locally in %APPDATA%/SilentSpeak/settings.json."""
    path = settings_path or get_user_settings_path()
    settings.clamp()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(settings), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path
