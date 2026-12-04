"""Path resolution helpers for source execution and PyInstaller frozen builds."""

import os
import sys
from pathlib import Path

APP_DIR_NAME = "SilentSpeak"


def is_frozen() -> bool:
    """Return True when running from a packaged PyInstaller executable."""
    return bool(getattr(sys, "frozen", False))


def bundle_root() -> Path:
    """Return read-only application root (sys._MEIPASS when frozen, repo root from source)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def resource_path(rel_or_abs: Path | str) -> Path:
    """Resolve a bundled read-only resource path for both source and frozen runs."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (bundle_root() / p)


def user_data_dir() -> Path:
    """Return the writable per-user data directory (%APPDATA%\\SilentSpeak)."""
    override = os.environ.get("SILENTSPEAK_USER_DATA_DIR", "").strip()
    if override:
        return Path(override)
    base = Path(os.environ.get("APPDATA", str(Path.home())))
    return base / APP_DIR_NAME


def logs_dir() -> Path:
    """Return writable per-user logs directory (%APPDATA%\\SilentSpeak\\logs)."""
    return user_data_dir() / "logs"


def custom_vocabulary_path() -> Path:
    """Return user-custom gesture vocabulary overlay JSON path."""
    return user_data_dir() / "data" / "vocabulary_custom.json"


def custom_manifest_path() -> Path:
    """Return user-custom Sign Directory manifest overlay JSON path."""
    return user_data_dir() / "data" / "sign_directory" / "manifest_custom.json"
