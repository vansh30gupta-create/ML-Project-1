"""Comprehensive UI & connection tests covering Live, Sign Directory, Settings, and Admin pages."""

import json
import os
import shutil
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QFocusEvent, QKeyEvent, QPalette
from PyQt6.QtWidgets import QApplication, QMessageBox, QScrollArea

from silentspeak.admin_auth import verify_admin_pin
from silentspeak.config import load_config
from silentspeak.features import RAW_FEATURE_DIM, SEQ_LEN
from silentspeak.settings_page import SettingsPage
from silentspeak.sign_directory import SignDetailDialog
from silentspeak.ui import SilentSpeakWindow
import silentspeak.ui_settings as ui_settings_mod
from silentspeak.ui_theme import DARK_TOKENS, LIGHT_TOKENS, resolve_theme_tokens


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


@pytest.fixture()
def isolated_window(qapp, tmp_path: Path, monkeypatch):
    """Create a SilentSpeakWindow backed by isolated tmp_path config/db/settings/manifest."""
    monkeypatch.setenv("OFFLINETTS_TEST_MODE", "1")
    cfg = load_config()
    cfg.paths.database_path = str(tmp_path / "test_silentspeak.db")
    cfg.paths.raw_data_dir = str(tmp_path / "raw")
    cfg.paths.processed_data_dir = str(tmp_path / "processed")
    vocab_dst = tmp_path / "vocabulary.json"
    shutil.copy2(cfg.resolve(cfg.paths.vocabulary_path), vocab_dst)
    cfg.paths.vocabulary_path = str(vocab_dst)
    cfg.app.enable_logging = False

    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(ui_settings_mod, "get_user_settings_path", lambda: settings_file)

    manifest_dir = tmp_path / "sign_directory"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        cfg.root_dir / "data" / "sign_directory" / "manifest.json",
        manifest_dir / "manifest.json",
    )

    win = SilentSpeakWindow(cfg=cfg)
    # Redirect SignDirectoryPage to isolated manifest
    win.directory_tab.manifest_path = manifest_dir / "manifest.json"
    win.directory_tab.reload_manifest()
    # Skip onboarding overlay for direct UI testing unless explicitly tested
    win.onboarding_overlay._finish()
    win.show()
    qapp.processEvents()
    # Keep test speech silent even if the TTS backend changes.
    win.tts.set_volume(0.0)
    try:
        yield win, tmp_path
    finally:
        win.close()


def _wait_tts_count(tts, expected_min: int, timeout: float = 4.0) -> int:
    deadline = time.perf_counter() + timeout
    while tts._spoken_count < expected_min and time.perf_counter() < deadline:
        QApplication.processEvents()
        time.sleep(0.05)
    return tts._spoken_count


def test_live_page_all_buttons_and_connections(isolated_window) -> None:
    win, _ = isolated_window

    # Language & Situation wiring
    assert win.lang_combo.count() >= 1
    if win.lang_combo.count() > 1:
        win.lang_combo.setCurrentIndex(1)
        assert win.sentence_builder.language == "hi"
        assert win.tts._language == "hi"
        win.lang_combo.setCurrentIndex(0)
        assert win.sentence_builder.language == "en"

    win.domain_combo.setCurrentText("Hospital")
    assert win.sentence_builder.domain == "Hospital"
    assert win.directory_tab._current_situation == "Hospital"

    # Mode buttons: Words | Alphabet | Auto
    win._live_mode_buttons["Words"].click()
    assert win._active_mode == "Words"
    win._live_mode_buttons["Alphabet"].click()
    assert win._active_mode == "Alphabet"
    win._live_mode_buttons["Auto"].click()
    assert win._active_mode == win._user_settings.translation_mode

    # Sensitivity buttons
    win._sens_buttons["Low"].click()
    assert win._confidence_threshold == pytest.approx(0.72)
    win._sens_buttons["High"].click()
    assert win._confidence_threshold == pytest.approx(0.35)
    win._sens_buttons["Medium"].click()
    assert win._confidence_threshold == pytest.approx(0.55)

    # Auto-Speak toggle OFF -> Speak button & Recent chip still speak when explicitly clicked
    win.speak_chk.setChecked(False)
    assert not win.tts.enabled
    base_spoken = win.tts._spoken_count

    win._on_gesture_emitted("Hospital", 0.92, "Hospital")
    assert "hospital" in win.caption_label.text().lower()
    assert "HOSPITAL" in win.detected_sign_lbl.text()

    win.speak_now_btn.click()
    assert _wait_tts_count(win.tts, base_spoken + 1) >= base_spoken + 1

    # Copy button copies current sentence to clipboard
    win.copy_btn.click()
    assert QApplication.clipboard().text() == win.caption_label.text()

    # Recent history chip recall + speak
    prev_spoken = win.tts._spoken_count
    win._recall_history_sentence(win.caption_label.text())
    assert win.detected_sign_lbl.text() == "RECALLED FROM HISTORY"
    assert _wait_tts_count(win.tts, prev_spoken + 1) >= prev_spoken + 1

    # Alphabet fingerspelling: Letter -> Space -> Backspace -> Clear
    win._on_letter_emitted("H", 0.95)
    win._on_letter_emitted("I", 0.96)
    assert win.caption_label.text() == "HI"
    win.space_btn.click()
    assert win.caption_label.text() == "HI "
    win.bksp_btn.click()
    assert win.caption_label.text() == "HI"
    win.clear_btn.click()
    assert win.caption_label.text() == "Your translated sentence will appear here"

    # Help button opens onboarding overlay
    win.help_btn.click()
    assert win.onboarding_overlay.isVisible()
    win.onboarding_overlay.next_btn.click()
    win.onboarding_overlay.back_btn.click()
    win.onboarding_overlay.skip_btn.click()
    assert not win.onboarding_overlay.isVisible()

    # How to sign? jumps to Sign Directory focused on detected sign
    win._on_gesture_emitted("Hello", 0.95, "Hello")
    win.how_to_sign_btn.click()
    assert win.tabs.currentWidget() is win.directory_tab
    assert "hello" in win.directory_tab.search_edit.text().lower()


def test_sign_directory_buttons_and_hear_word(isolated_window) -> None:
    win, _ = isolated_window
    dir_page = win.directory_tab
    win.tabs.setCurrentWidget(dir_page)

    dir_page.reset_filters()
    assert len(dir_page._cards) > 0

    # Category pill filter
    if "A-Z" in dir_page._cat_buttons:
        dir_page._cat_buttons["A-Z"].click()
        assert all(c.entry.category == "A-Z" for c in dir_page._cards)

    # Situation filter toggle
    dir_page._cat_buttons["All"].click()
    win.domain_combo.setCurrentText("Hospital")
    dir_page.situation_filter_btn.setChecked(True)
    assert len(dir_page._cards) > 0

    # Empty search -> Show All Signs reset button
    dir_page.search_edit.setText("zzznonexistentzzz")
    assert dir_page.empty_box.isVisible()
    dir_page.reset_filters()
    assert not dir_page.empty_box.isVisible()

    # Detail dialog + Hear Word button (verifies TypeError fix & forced speech)
    entry = dir_page._cards[0].entry
    win.speak_chk.setChecked(False)
    before_spoken = win.tts._spoken_count
    dlg = SignDetailDialog(
        entry=entry,
        entry_lookup=dir_page._entry_lookup,
        speak_callback=dir_page.speak_callback,
        practice_callback=dir_page.trigger_practice_hook,
        parent=dir_page,
    )
    for btn in dlg.findChildren(type(dir_page.back_btn)):
        if "Hear Word" in btn.text():
            btn.click()
            break
    dlg.close()
    assert _wait_tts_count(win.tts, before_spoken + 1) >= before_spoken + 1

    # Back to Live button
    dir_page.back_btn.click()
    assert win.tabs.currentWidget() is win.live_tab


def test_settings_page_connections_and_navigation(isolated_window, monkeypatch) -> None:
    win, _ = isolated_window
    page = win.settings_tab
    assert isinstance(page, SettingsPage)

    # Open Settings from Live page via gear button (full page, not popup)
    win.open_settings_btn.click()
    assert win.tabs.currentWidget() is page

    # Text scale & Theme (Dark / Light / System)
    assert win._theme_choice == "Dark"
    page._preset_buttons["Large"].click()
    assert win._text_scale == 125
    assert "(125%)" in page.preview_lbl.text()

    page.scale_spin.setValue(175)
    assert win._text_scale == 175
    assert "(175%)" in page.preview_lbl.text()

    page._theme_buttons["Light"].click()
    assert win._theme_choice == "Light"
    assert LIGHT_TOKENS.video_bg.lower() in win.admin_video_label.styleSheet().lower()
    assert win.camera_surface.empty_start_btn.objectName() == "PrimaryBtn"
    assert LIGHT_TOKENS.primary.lower() in win.styleSheet().lower()

    # Empty-state Start Camera button & top-bar gear button use crisp Light colors
    win.tabs.setCurrentWidget(win.live_tab)
    QApplication.processEvents()
    cs = win.camera_surface
    cs_img = cs.grab().toImage()
    pt = cs.empty_start_btn.mapTo(cs, cs.empty_start_btn.rect().topLeft())
    assert cs_img.pixelColor(pt.x() + 6, pt.y() + 6).name() == LIGHT_TOKENS.primary.lower()
    assert (
        cs.empty_start_btn.palette().color(QPalette.ColorRole.ButtonText).name()
        == LIGHT_TOKENS.primary_text.lower()
    )
    assert (
        win.open_settings_btn.palette().color(QPalette.ColorRole.ButtonText).name()
        == LIGHT_TOKENS.text_primary.lower()
    )
    win.tabs.setCurrentWidget(page)

    page._theme_buttons["System"].click()
    assert win._theme_choice == "System"
    assert resolve_theme_tokens("System") in (DARK_TOKENS, LIGHT_TOKENS)

    # 1280x720 at 100% fits without vertical scrolling in 2-column grid with equal row heights
    page._preset_buttons["Normal"].click()
    win.resize(1280, 720)
    QApplication.processEvents()
    page._relayout_cards(force=True)
    QApplication.processEvents()
    scroll = page.findChild(QScrollArea)
    assert scroll is not None
    assert page._is_two_col is True
    assert not scroll.verticalScrollBar().isVisible()
    assert page.app_card.height() == page.voice_card.height()
    assert page.trans_card.height() == page.cam_card.height()

    # Usable at 1120x680 with large (200%) text size without horizontal clipping
    page._preset_buttons["Custom"].click()
    page.scale_spin.setValue(200)
    win.resize(1120, 680)
    QApplication.processEvents()
    page._relayout_cards(force=True)
    QApplication.processEvents()
    assert scroll.widget().minimumSizeHint().width() <= scroll.viewport().width()
    assert page.width() <= 1120

    # Voice controls + Test Voice with Auto-Speak OFF
    win.speak_chk.setChecked(False)
    page.rate_slider.setValue(190)
    assert win.tts._rate == 190
    page.vol_slider.setValue(0)
    assert win.tts._volume == pytest.approx(0.0)
    page._on_voice_changed("Microsoft Zira Desktop")
    assert win.tts._voice_name == "Microsoft Zira Desktop"

    before_spoken = win.tts._spoken_count
    page.test_voice_btn.click()
    assert _wait_tts_count(win.tts, before_spoken + 1) >= before_spoken + 1

    # Mode & Mirror
    page.mode_combo.setCurrentIndex(1)  # Hands only -> Words
    assert win._user_settings.translation_mode == "Words"
    page.mirror_btn.setChecked(False)
    assert win.cfg.camera.flip_horizontal is False

    # Reset to defaults (with confirmation)
    with patch(
        "silentspeak.settings_page.QMessageBox.question",
        return_value=QMessageBox.StandardButton.Yes,
    ):
        page.reset_btn.click()
    assert win._text_scale == 100
    assert win._theme_choice == "Dark"
    assert win._user_settings.theme == "Dark"
    assert win._user_settings.translation_mode == "Hybrid"

    # Global shortcuts (Space, Enter, Backspace, Esc) must NOT fire while typing in a field
    monkeypatch.setattr(win, "isActiveWindow", lambda: True)
    page.scale_spin.setFocus()
    QApplication.processEvents()
    for key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Backspace, Qt.Key.Key_Escape):
        evt = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
        win.eventFilter(page.scale_spin, evt)
    assert win.tabs.currentWidget() is page

    # Esc leaves Settings when NOT typing in a field
    page.back_btn.setFocus()
    QApplication.processEvents()
    esc_evt = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    assert win.eventFilter(page.back_btn, esc_evt) is True
    assert win.tabs.currentWidget() is win.live_tab

    # Back button returns to the page the user came from (e.g., Sign Directory)
    win.tabs.setCurrentWidget(win.directory_tab)
    win._open_settings_page()
    assert win.tabs.currentWidget() is page
    page.back_btn.click()
    assert win.tabs.currentWidget() is win.directory_tab


def _contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    def _lum(hex_col: str) -> float:
        h = hex_col.lstrip("#")
        vals = []
        for idx in (0, 2, 4):
            c = int(h[idx:idx + 2], 16) / 255.0
            vals.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
        return 0.2126 * vals[0] + 0.7152 * vals[1] + 0.0722 * vals[2]

    l1, l2 = _lum(fg_hex), _lum(bg_hex)
    if l1 < l2:
        l1, l2 = l2, l1
    return (l1 + 0.05) / (l2 + 0.05)


def test_themes_contrast_migration_and_keyboard_focus(isolated_window, tmp_path: Path) -> None:
    win, _ = isolated_window
    cfg = load_config()

    # 1. Legacy high_contrast migration: ignores high_contrast=True, uses Dark, keeps other keys
    legacy_path = tmp_path / "legacy_settings.json"
    legacy_path.write_text(
        json.dumps(
            {
                "text_scale_pct": 125,
                "high_contrast": True,
                "tts_rate": 195,
                "tts_volume": 80,
                "translation_mode": "Words",
                "camera_index": 1,
                "mirror_camera": False,
                "onboarding_done": True,
            }
        ),
        encoding="utf-8",
    )
    migrated = ui_settings_mod.load_user_settings(cfg, settings_path=legacy_path)
    assert migrated.theme == "Dark"
    assert not hasattr(migrated, "high_contrast")
    assert migrated.text_scale_pct == 125
    assert migrated.tts_rate == 195
    assert migrated.tts_volume == 80
    assert migrated.translation_mode == "Words"
    assert migrated.camera_index == 1
    assert migrated.mirror_camera is False
    assert migrated.onboarding_done is True

    # 2. All text & button state pairs meet WCAG >= 4.5:1 in both Dark and Light themes
    for tokens in (DARK_TOKENS, LIGHT_TOKENS):
        pairs = [
            (tokens.text_primary, tokens.background),
            (tokens.text_primary, tokens.surface),
            (tokens.text_primary, tokens.surface_elevated),
            (tokens.text_primary, tokens.surface_interactive),
            (tokens.text_primary, tokens.surface_pressed),
            (tokens.text_secondary, tokens.background),
            (tokens.text_secondary, tokens.surface),
            (tokens.text_secondary, tokens.surface_elevated),
            (tokens.text_muted, tokens.background),
            (tokens.text_muted, tokens.surface),
            (tokens.text_muted, tokens.surface_elevated),
            (tokens.text_muted, tokens.video_bg),
            (tokens.primary_text, tokens.primary),
            (tokens.primary_text, tokens.primary_hover),
            (tokens.primary_text, tokens.primary_pressed),
            (tokens.primary_text, tokens.danger),
            (tokens.primary_text, tokens.danger_hover),
            (tokens.primary_text, tokens.danger_pressed),
            (tokens.success_text, tokens.success_bg),
            (tokens.warning_text, tokens.warning_bg),
            (tokens.danger_text, tokens.danger_bg),
            (tokens.disabled_text, tokens.disabled_bg),
        ]
        for fg, bg in pairs:
            assert _contrast_ratio(fg, bg) >= 4.5, f"{tokens.name}: {fg} on {bg}"

    # 3. Keyboard-only focus outline dynamic property
    btn = win.start_btn
    win.eventFilter(btn, QFocusEvent(QFocusEvent.Type.FocusIn, Qt.FocusReason.MouseFocusReason))
    assert btn.property("kbFocus") is False
    win.eventFilter(btn, QFocusEvent(QFocusEvent.Type.FocusIn, Qt.FocusReason.TabFocusReason))
    assert btn.property("kbFocus") is True
    win.eventFilter(btn, QFocusEvent(QFocusEvent.Type.FocusOut, Qt.FocusReason.TabFocusReason))
    assert btn.property("kbFocus") is False


def test_admin_ui_clean_and_all_connections_work(isolated_window, monkeypatch) -> None:
    win, tmp_path = isolated_window

    # 1. Admin starts locked; clutter (Kaggle/HF importer) is removed
    assert not win._admin_unlocked
    assert not win.admin_panel.isEnabled()
    assert not win.change_pin_btn.isEnabled()
    assert not hasattr(win, "kaggle_slug_edit")
    assert not hasattr(win, "hf_repo_edit")
    assert not hasattr(win, "ds_status_lbl")

    # 2. Wrong PIN is rejected
    auth_file = tmp_path / "admin_auth.json"
    monkeypatch.setattr("silentspeak.admin_auth.get_admin_auth_path", lambda: auth_file)

    with (
        patch("silentspeak.ui.QInputDialog.getText", return_value=("0000", True)),
        patch("silentspeak.ui.QMessageBox.warning") as warn_mock,
    ):
        win._on_lock_icon_clicked()
        assert not win._admin_unlocked
        warn_mock.assert_called_once()

    # 3. Valid default PIN unlocks Admin (dismiss first-run ChangePinDialog)
    with (
        patch("silentspeak.ui.QInputDialog.getText", return_value=("1234", True)),
        patch("silentspeak.ui.ChangePinDialog.exec", return_value=0),
    ):
        win._on_lock_icon_clicked()

    assert win._admin_unlocked
    assert win.admin_panel.isEnabled()
    assert win.change_pin_btn.isEnabled()
    assert win.tabs.currentWidget() is win.admin_tab

    # 4. Recording validation & dynamic sample count
    with patch("silentspeak.ui.QMessageBox.warning") as warn_mock:
        win.rec_label_edit.setText("")
        win.rec_btn.click()
        warn_mock.assert_called_once()

    # Pre-seed 2 samples on disk and check dynamic sample counter
    sample_dir = tmp_path / "raw" / "Water"
    sample_dir.mkdir(parents=True, exist_ok=True)
    fake_seq = np.zeros((SEQ_LEN, RAW_FEATURE_DIM), dtype=np.float32)
    sample_path = sample_dir / "S01_sample1.npy"
    np.save(sample_path, fake_seq)
    np.save(sample_dir / "S01_sample2.npy", fake_seq)

    win.rec_label_edit.setText("Water")
    assert "2 saved" in win.rec_count_lbl.text()

    # 5. Simulated recording completion + Attach Clip to Sign Directory
    win._rec_burst_total = 1
    win._rec_burst_done = 0
    win._on_sample_recorded("Water", 2, str(sample_path), 0)
    assert win._last_recorded_clip == ("Water", str(sample_path))

    win.attach_dir_btn.click()
    manifest_data = json.loads(
        (tmp_path / "sign_directory" / "manifest.json").read_text(encoding="utf-8")
    )
    water_entries = [e for e in manifest_data["entries"] if e["word"] == "Water"]
    assert len(water_entries) == 1
    assert (tmp_path / "sign_directory" / water_entries[0]["media"]).exists()

    # Also test fallback when _last_recorded_clip is None
    win._last_recorded_clip = None
    win.attach_dir_btn.click()
    assert "Attached" in win.rec_status_lbl.text()

    # 6. Cancel recording resets countdown & state
    win._rec_pending = {"label": "Water"}
    win._rec_countdown_timer.start(1000)
    win.cancel_rec_btn.setVisible(True)
    win.cancel_rec_btn.click()
    assert not win._rec_countdown_timer.isActive()
    assert not win.cancel_rec_btn.isVisible()
    assert "cancelled" in win.rec_status_lbl.text().lower()

    # 7. Retrain button triggers BackgroundTaskWorker & disables buttons while busy
    with patch("silentspeak.ui.BackgroundTaskWorker.start") as bg_start:
        win.retrain_btn.click()
        bg_start.assert_called_once()
        assert not win.retrain_btn.isEnabled()
        assert not win.rec_btn.isEnabled()
        win._on_bg_finished(True, "Model retrained & hot-reloaded!", win.rec_status_lbl)
        assert win.retrain_btn.isEnabled()
        assert win.rec_btn.isEnabled()

    # 8. Local Session Logging checkbox + Refresh + Delete All Logs
    win.logging_chk.setChecked(True)
    assert win.cfg.app.enable_logging is True
    win._maybe_log("Water", 0.91)
    win.refresh_logs_btn.click()
    assert win.logs_list.count() == 1
    assert "Water" in win.logs_list.item(0).text()

    with (
        patch("silentspeak.ui.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes),
        patch("silentspeak.ui.QMessageBox.information"),
    ):
        win.del_logs_btn.click()
    assert win.logs_list.count() == 0

    # 9. Lock button locks Admin & returns to Live Translation
    win.unlock_btn.click()
    assert not win._admin_unlocked
    assert not win.admin_panel.isEnabled()
    assert not win.change_pin_btn.isEnabled()
    assert win.tabs.currentWidget() is win.live_tab

    # 10. PIN verification sanity
    ok, _ = verify_admin_pin("1234", initial_pin="1234", auth_path=auth_file)
    assert ok


def test_settings_opens_in_two_column_layout_immediately(isolated_window) -> None:
    """Opening Settings on wide windows must show the 2-column grid right away, before any click."""
    win, _ = isolated_window
    win.resize(1280, 720)
    QApplication.processEvents()

    win.open_settings_btn.click()
    QApplication.processEvents()

    sp = win.settings_tab
    assert win.tabs.currentWidget() is sp
    assert sp._is_two_col is True
    assert sp.app_card.y() == sp.voice_card.y()
    assert sp.voice_card.x() > sp.app_card.x()
    assert sp.scroll.verticalScrollBar().maximum() == 0

    sp.back_btn.click()
    win.resize(1120, 680)
    QApplication.processEvents()
    win.open_settings_btn.click()
    QApplication.processEvents()
    assert sp._is_two_col is True

    narrow = SettingsPage(win._user_settings)
    narrow.resize(900, 720)
    narrow.show()
    QApplication.processEvents()
    assert narrow._is_two_col is False
    narrow.close()


def test_real_sign_directory_model_coverage_caching_and_highlighting(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    """Verify Sign Directory loads all 62 trained classes, caches media, and highlights matches."""
    cfg = load_config()
    cfg.paths.database_path = str(tmp_path / "dir_test.db")
    cfg.app.enable_logging = False
    monkeypatch.setattr(ui_settings_mod, "get_user_settings_path", lambda: tmp_path / "settings.json")

    win = SilentSpeakWindow(cfg=cfg)
    win.onboarding_overlay._finish()
    win.tts.set_volume(0.0)
    win.resize(1280, 720)
    win.show()
    qapp.processEvents()

    try:
        entries = win.directory_tab._entries
        word_classes = json.loads(
            (cfg.root_dir / "artifacts" / "models" / "classes.json").read_text(encoding="utf-8")
        )
        alpha_classes = json.loads(
            (cfg.root_dir / "artifacts" / "models" / "alphabet_classes.json").read_text(
                encoding="utf-8"
            )
        )

        assert len(entries) == len(word_classes) + len(alpha_classes) == 62
        assert {e.class_name for e in entries if e.model_type == "dynamic"} == set(word_classes)
        assert {e.class_name for e in entries if e.model_type == "static"} == set(alpha_classes)
        assert not any(e.class_name in {"Bye", "handsUp"} for e in entries)
        assert len(win.directory_tab._thumb_cache) == 62
        assert len(win.live_directory_panel._tiles) == 62

        # Upper-right panel switches cleanly to Directory view and debounces active prediction highlights
        win._right_dir_btn.click()
        qapp.processEvents()
        assert win._right_stack.currentWidget() is win.live_directory_panel

        # Test ambiguous 'I' resolves cleanly per model_type
        win._on_gesture_emitted("I", 0.91, "I")
        deadline = time.perf_counter() + 0.35
        while time.perf_counter() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        assert win.live_directory_panel._highlighted_id == "word:13:I"
        assert win.directory_tab._active_match_id == "word:13:I"

        win._on_letter_emitted("I", 0.97)
        deadline = time.perf_counter() + 0.35
        while time.perf_counter() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        assert win.live_directory_panel._highlighted_id == "alpha:08:I"
        assert win.directory_tab._active_match_id == "alpha:08:I"
    finally:
        win.close()
