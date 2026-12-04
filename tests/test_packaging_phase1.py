"""Phase 1 packaging preparation tests: versioning, frozen paths, merge rules, and selftest."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import main as app_main
from silentspeak import __version__ as pkg_version
from silentspeak.__version__ import __version__
from silentspeak.admin_auth import ensure_admin_auth_initialized, verify_admin_pin
from silentspeak.config import AppConfig, load_config
from silentspeak.paths import (
    bundle_root,
    is_frozen,
    resource_path,
    user_data_dir,
)
from silentspeak.sentence_builder import SentenceBuilder
from silentspeak.settings_page import SettingsPage
from silentspeak.sign_directory import attach_reference_clip, load_sign_manifest
from silentspeak.ui_settings import UserSettings


def test_single_version_source_of_truth() -> None:
    cfg = load_config()
    assert pkg_version == __version__
    assert AppConfig().version == __version__
    assert cfg.app.version == __version__

    project_root = Path(__file__).resolve().parent.parent
    version_parts = tuple(int(part) for part in __version__.split("."))
    version_info = (project_root / "packaging" / "version_info.txt").read_text(encoding="utf-8")
    assert f"filevers={version_parts + (0,)}" in version_info
    assert f"prodvers={version_parts + (0,)}" in version_info
    assert f"StringStruct(u'FileVersion', u'{__version__}.0')" in version_info
    assert f"StringStruct(u'ProductVersion', u'{__version__}')" in version_info

    installer_script = (project_root / "packaging" / "SilentSpeak.iss").read_text(
        encoding="utf-8"
    )
    assert f'#define MyAppVersion "{__version__}"' in installer_script


def test_paths_source_and_simulated_frozen(tmp_path: Path, monkeypatch) -> None:
    assert is_frozen() is False
    assert bundle_root() == Path(__file__).resolve().parent.parent
    assert resource_path("config.yaml").is_file()

    monkeypatch.setenv("SILENTSPEAK_USER_DATA_DIR", str(tmp_path / "user_appdata"))
    assert user_data_dir() == tmp_path / "user_appdata"

    # Simulate PyInstaller frozen bundle
    meipass = tmp_path / "meipass_bundle"
    meipass.mkdir()
    (meipass / "config.yaml").write_text("app:\n  name: SilentSpeak\n", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass), raising=False)

    assert is_frozen() is True
    assert bundle_root() == meipass.resolve()
    assert resource_path("config.yaml") == meipass.resolve() / "config.yaml"

    cfg = load_config(meipass / "config.yaml")
    cfg.ensure_dirs()
    # Writable dirs must go to user_data_dir, NOT meipass
    assert cfg.resolve_writable("data/silentspeak.db") == (
        tmp_path / "user_appdata" / "data" / "silentspeak.db"
    )
    assert (tmp_path / "user_appdata" / "logs").is_dir()
    assert not (meipass / "data").exists()


def test_upgrade_safe_vocabulary_and_manifest_merge(tmp_path: Path) -> None:
    # 1. Vocabulary merge: base v1 + user custom -> base v2 upgrade keeps user custom + adds new signs
    base_vocab = tmp_path / "bundle" / "data" / "vocabulary.json"
    base_vocab.parent.mkdir(parents=True)
    base_vocab.write_text(
        json.dumps(
            {
                "domains": ["General", "Hospital", "Bank"],
                "gestures": {
                    "Hello": {"phrases": {"General": "Hello v1."}},
                },
                "compositions": {},
            }
        ),
        encoding="utf-8",
    )
    custom_vocab = tmp_path / "user" / "data" / "vocabulary_custom.json"

    sb = SentenceBuilder(base_vocab, custom_vocabulary_path=custom_vocab)
    sb.register_custom_gesture("CustomPain", phrase="I have pain.", domain="Hospital")
    assert custom_vocab.is_file()
    # Base read-only file must remain untouched
    assert "CustomPain" not in json.loads(base_vocab.read_text(encoding="utf-8"))["gestures"]

    # Simulate app upgrade shipping a brand-new bundled sign ("Pharmacy")
    base_vocab.write_text(
        json.dumps(
            {
                "domains": ["General", "Hospital", "Bank"],
                "gestures": {
                    "Hello": {"phrases": {"General": "Hello v2."}},
                    "Pharmacy": {"phrases": {"Hospital": "Where is the pharmacy?"}},
                },
                "compositions": {},
            }
        ),
        encoding="utf-8",
    )
    sb2 = SentenceBuilder(base_vocab, custom_vocabulary_path=custom_vocab)
    vocab_keys = set(sb2.list_vocabulary())
    assert {"Hello", "Pharmacy", "CustomPain"}.issubset(vocab_keys)
    assert sb2.get_phrase_for_gesture("Hello") == "Hello v2."
    assert sb2.get_phrase_for_gesture("CustomPain") == "I have pain."

    # 2. Sign directory merge: user attaches clip -> written only to user overlay, base upgrade adds new sign
    base_manifest = tmp_path / "bundle" / "data" / "sign_directory" / "manifest.json"
    base_manifest.parent.mkdir(parents=True)
    base_manifest.write_text(
        json.dumps(
            {
                "categories": ["All", "Hospital"],
                "entries": [
                    {"word": "Hello", "category": "Greetings", "situations": ["General"]}
                ],
            }
        ),
        encoding="utf-8",
    )
    custom_manifest = tmp_path / "user" / "data" / "sign_directory" / "manifest_custom.json"
    clip_src = tmp_path / "sample.npy"
    np.save(clip_src, np.zeros((30, 153), dtype=np.float32))

    assert attach_reference_clip(
        "CustomPain", clip_src, base_manifest, custom_manifest_path=custom_manifest
    )
    assert custom_manifest.is_file()
    assert (custom_manifest.parent / "media" / "custompain.npy").is_file()
    assert not (base_manifest.parent / "media").exists()

    # Simulate upgrade adding "Pharmacy" to bundled manifest
    base_manifest.write_text(
        json.dumps(
            {
                "categories": ["All", "Hospital"],
                "entries": [
                    {"word": "Hello", "category": "Greetings", "situations": ["General"]},
                    {"word": "Pharmacy", "category": "Hospital", "situations": ["Hospital"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    _, merged_entries = load_sign_manifest(base_manifest, custom_manifest_path=custom_manifest)
    merged_words = {e.word for e in merged_entries}
    assert {"Hello", "Pharmacy", "CustomPain"}.issubset(merged_words)


def test_upgrade_safe_model_override_resolution(tmp_path: Path, monkeypatch) -> None:
    bundle = tmp_path / "bundle"
    user_dir = tmp_path / "user"
    (bundle / "artifacts" / "models").mkdir(parents=True)
    (user_dir / "artifacts" / "models").mkdir(parents=True)
    (bundle / "config.yaml").write_text("app:\n  name: SilentSpeak\n", encoding="utf-8")

    b_onnx = bundle / "artifacts" / "models" / "silentspeak_v2.onnx"
    b_meta = bundle / "artifacts" / "models" / "silentspeak_v2.meta.json"
    u_onnx = user_dir / "artifacts" / "models" / "silentspeak_v2.onnx"
    u_meta = user_dir / "artifacts" / "models" / "silentspeak_v2.meta.json"

    b_onnx.write_bytes(b"bundle")
    u_onnx.write_bytes(b"user")
    b_meta.write_text(json.dumps({"trained_at": "20261204T000000Z"}), encoding="utf-8")
    u_meta.write_text(json.dumps({"trained_at": "20261101T000000Z"}), encoding="utf-8")

    monkeypatch.setenv("SILENTSPEAK_USER_DATA_DIR", str(user_dir))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)

    cfg = load_config()
    # Newer bundled model must beat stale user override
    assert cfg.resolve_read("artifacts/models/silentspeak_v2.onnx") == b_onnx.resolve()

    # Newer user override beats older bundled model
    u_meta.write_text(json.dumps({"trained_at": "20261210T000000Z"}), encoding="utf-8")
    assert cfg.resolve_read("artifacts/models/silentspeak_v2.onnx") == u_onnx


def test_admin_pin_first_unlock_requires_change(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SILENTSPEAK_USER_DATA_DIR", str(tmp_path / "appdata"))
    auth_file = ensure_admin_auth_initialized("0000")
    assert auth_file.parent == tmp_path / "appdata"
    ok, must_change = verify_admin_pin("0000", "0000")
    assert ok is True
    assert must_change is True


def test_frozen_retrain_button_disabled_and_selftest_passes(tmp_path: Path, monkeypatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from silentspeak import ui as ui_mod
    from silentspeak.ui import SilentSpeakWindow

    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("OFFLINETTS_TEST_MODE", "1")
    monkeypatch.setenv("SILENTSPEAK_USER_DATA_DIR", str(tmp_path / "appdata"))

    # Verify SettingsPage defaults to __version__
    sp = SettingsPage(UserSettings())
    assert f"v{__version__}" in sp._about_head.text()
    sp.close()

    # Verify --selftest succeeds cleanly
    assert app_main.main(["--selftest"]) == 0

    # Verify Retrain is disabled when frozen
    monkeypatch.setattr(ui_mod, "is_frozen", lambda: True)
    cfg = load_config()
    cfg.paths.database_path = str(tmp_path / "db.sqlite")
    win = SilentSpeakWindow(cfg=cfg)
    try:
        assert win.retrain_btn.isEnabled() is False
        assert "Developer Source Only" in win.retrain_btn.text()
        win._set_training_busy(False)
        assert win.retrain_btn.isEnabled() is False
    finally:
        win.close()
    _ = SimpleNamespace(app=app)


def test_missing_configured_model_fails_without_legacy_fallback(tmp_path: Path, monkeypatch) -> None:
    import pytest
    from silentspeak import model as model_mod
    from silentspeak.ui import _validate_required_models

    # Even if legacy silentspeak.onnx exists, predict() must NOT fall back to it
    fake_bundle = tmp_path / "bundle"
    models_dir = fake_bundle / "artifacts" / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "silentspeak.onnx").write_bytes(b"legacy")
    (models_dir / "classes.json").write_text(json.dumps(["Hello"]), encoding="utf-8")

    monkeypatch.setattr(
        model_mod,
        "resource_path",
        lambda rel: (fake_bundle / rel).resolve(),
    )
    with pytest.raises(FileNotFoundError, match="silentspeak_v2\\.onnx"):
        model_mod.predict(np.zeros((30, 454), dtype=np.float32))

    # Window validation must fail clearly when configured word model is missing
    cfg = load_config()
    cfg.inference.model_path = str(tmp_path / "missing_v2.onnx")
    with pytest.raises(FileNotFoundError, match="word recognition model"):
        _validate_required_models(cfg)


def test_settings_migration_corrupt_backup_and_about_model_info(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from silentspeak.ui_settings import (
        SETTINGS_SCHEMA_VERSION,
        load_user_settings,
        save_user_settings,
    )

    cfg = load_config()
    settings_file = tmp_path / "settings.json"

    # Legacy file without settings_version + unknown key + missing keys
    settings_file.write_text(
        json.dumps({"theme": "Light", "unknown_future_key": 999, "text_scale_pct": "bad"}),
        encoding="utf-8",
    )
    migrated = load_user_settings(cfg, settings_file)
    assert migrated.settings_version == SETTINGS_SCHEMA_VERSION
    assert migrated.theme == "Light"
    assert migrated.text_scale_pct == 100
    assert not hasattr(migrated, "unknown_future_key")

    saved_path = save_user_settings(migrated, settings_file)
    saved_json = json.loads(saved_path.read_text(encoding="utf-8"))
    assert saved_json["settings_version"] == SETTINGS_SCHEMA_VERSION

    # Corrupt file must be backed up and cleanly reset without crashing
    settings_file.write_text("{corrupt json!!!", encoding="utf-8")
    recovered = load_user_settings(cfg, settings_file)
    assert recovered.settings_version == SETTINGS_SCHEMA_VERSION
    backups = list(tmp_path.glob("settings.corrupt.*.bak"))
    assert len(backups) == 1
    reset_json = json.loads(settings_file.read_text(encoding="utf-8"))
    assert reset_json["settings_version"] == SETTINGS_SCHEMA_VERSION

    # About displays "App <version> · Model <model_version>"
    _ = QApplication.instance() or QApplication([])
    sp = SettingsPage(UserSettings())
    try:
        assert f"App {__version__} · Model v2" in sp._about_version_lbl.text()
    finally:
        sp.close()
