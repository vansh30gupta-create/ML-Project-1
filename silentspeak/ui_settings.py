"""Persistent user UI settings stored locally in %APPDATA%/SilentSpeak."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any, Dict

from silentspeak.config import SilentSpeakConfig
from silentspeak.paths import user_data_dir

SETTINGS_SCHEMA_VERSION = 1


def get_user_settings_path() -> Path:
    """Return local user settings JSON path inside %APPDATA%/SilentSpeak."""
    return user_data_dir() / "settings.json"


@dataclass
class UserSettings:
    """User-editable preferences persisted offline between sessions."""

    settings_version: int = SETTINGS_SCHEMA_VERSION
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
            settings_version=SETTINGS_SCHEMA_VERSION,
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
        self.settings_version = SETTINGS_SCHEMA_VERSION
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


def _backup_corrupt_settings(path: Path) -> None:
    """Preserve a corrupt settings.json beside itself before resetting to defaults."""
    try:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        bak = path.with_name(f"{path.stem}.corrupt.{stamp}.bak")
        if bak.exists():
            bak = path.with_name(f"{path.stem}.corrupt.bak")
        shutil.copy2(path, bak)
    except Exception:
        pass


def _migrate_settings_dict(raw: Dict[str, Any], defaults: UserSettings) -> UserSettings:
    """Migrate raw dict safely: ignore unknown keys, fill missing keys, sanitize types."""
    merged = asdict(defaults)
    _ = raw.get("settings_version", 0)  # Future v1->v2 transforms hook here

    int_keys = {"text_scale_pct", "tts_rate", "tts_volume", "camera_index"}
    bool_keys = {"mirror_camera", "onboarding_done"}
    str_keys = {"theme", "tts_voice", "translation_mode"}

    for key in list(merged.keys()):
        if key == "settings_version" or key not in raw:
            continue
        val = raw[key]
        try:
            if key in int_keys and not isinstance(val, bool):
                merged[key] = int(val)
            elif key in bool_keys:
                merged[key] = bool(val)
            elif key in str_keys and isinstance(val, str):
                merged[key] = val
        except (TypeError, ValueError):
            pass

    merged["settings_version"] = SETTINGS_SCHEMA_VERSION
    return UserSettings(**merged).clamp()


def load_user_settings(
    cfg: SilentSpeakConfig,
    settings_path: Path | None = None,
) -> UserSettings:
    """Load persisted settings safely with schema migration and corrupt-file recovery."""
    defaults = UserSettings.from_config(cfg)
    path = settings_path or get_user_settings_path()
    if not path.exists():
        return defaults
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Settings root must be a JSON object")
        return _migrate_settings_dict(raw, defaults)
    except Exception:
        _backup_corrupt_settings(path)
        try:
            save_user_settings(defaults, path)
        except Exception:
            pass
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
