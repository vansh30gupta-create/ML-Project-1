"""Accessible modal Settings dialog for SilentSpeak (Appearance, Voice, Mode, Camera, About)."""

from typing import List, Optional, Tuple
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont, QGuiApplication
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from silentspeak.ui_settings import UserSettings

# Plain-language mode labels mapped to existing backend InferenceWorker modes
MODE_OPTIONS: List[Tuple[str, str]] = [
    ("Hands + lips (Recommended)", "Hybrid"),
    ("Hands only", "Words"),
]


def _enumerate_local_cameras() -> List[Tuple[str, int]]:
    """Safely list local camera devices without blocking or opening OpenCV."""
    try:
        from PyQt6.QtMultimedia import QMediaDevices

        devices = QMediaDevices.videoInputs()
        if devices:
            return [(f"{dev.description()} (Camera {i})", i) for i, dev in enumerate(devices)]
    except Exception:
        pass
    return [(f"Camera {i}" + (" (Default)" if i == 0 else ""), i) for i in range(4)]


def _enumerate_local_voices() -> List[str]:
    """Safely list offline Windows SAPI5 voices installed on this machine."""
    voices = ["Auto (Match Active Language)"]
    try:
        import win32com.client

        sp = win32com.client.Dispatch("SAPI.SpVoice")
        coll = sp.GetVoices()
        for i in range(coll.Count):
            desc = str(coll.Item(i).GetDescription()).strip()
            if desc and desc not in voices:
                voices.append(desc)
    except Exception:
        pass
    return voices


class SettingsDialog(QDialog):
    """Modal Settings dialog with live preview, global font scaling, and persistent storage."""

    text_scale_changed = pyqtSignal(int)
    high_contrast_changed = pyqtSignal(bool)
    voice_rate_changed = pyqtSignal(int)
    voice_volume_changed = pyqtSignal(int)
    voice_name_changed = pyqtSignal(str)
    test_voice_requested = pyqtSignal()
    translation_mode_changed = pyqtSignal(str)
    camera_index_changed = pyqtSignal(int)
    mirror_camera_changed = pyqtSignal(bool)
    reset_defaults_requested = pyqtSignal()
    open_admin_requested = pyqtSignal()

    PRESETS: List[Tuple[str, int]] = [
        ("Small (85%)", 85),
        ("Normal (100%)", 100),
        ("Large (125%)", 125),
    ]

    def __init__(
        self,
        settings: UserSettings,
        app_name: str = "SilentSpeak",
        app_version: str = "1.1.0",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{app_name} — Settings")
        self.setModal(True)
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setMinimumSize(760, 540)
        target_w, target_h = 1032, 768
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            if avail.width() > 0 and avail.height() > 0:
                target_w = min(target_w, max(760, avail.width() - 48))
                target_h = min(target_h, max(540, avail.height() - 48))
        self.resize(target_w, target_h)
        self._app_name = app_name
        self._app_version = app_version
        self._syncing = False
        self._build_ui()
        self.load_from_settings(settings)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)

        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        page_title = QLabel("Settings")
        page_title.setObjectName("SectionTitle")
        page_sub = QLabel(
            "Changes apply right away and are saved automatically for your next session."
        )
        page_sub.setObjectName("SecondaryText")
        title_col.addWidget(page_title)
        title_col.addWidget(page_sub)
        header.addLayout(title_col, 1)

        self.max_btn = QPushButton("⛶  Maximize")
        self.max_btn.setObjectName("GhostBtn")
        self.max_btn.setMinimumHeight(44)
        self.max_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.max_btn.setToolTip("Maximize or restore the Settings window")
        self.max_btn.clicked.connect(self._toggle_maximize)
        header.addWidget(self.max_btn)

        self.reset_btn = QPushButton("↺  Reset to Defaults")
        self.reset_btn.setMinimumHeight(44)
        self.reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_btn.setToolTip("Restore all settings to their recommended defaults")
        self.reset_btn.clicked.connect(self._confirm_reset)
        header.addWidget(self.reset_btn)
        outer.addLayout(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        host = QWidget()
        root = QVBoxLayout(host)
        root.setContentsMargins(2, 2, 8, 2)
        root.setSpacing(14)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(14)

        # 1. Appearance Card
        app_card = QFrame()
        app_card.setObjectName("Card")
        app_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        app_layout = QVBoxLayout(app_card)
        app_layout.setContentsMargins(16, 16, 16, 16)
        app_layout.setSpacing(12)

        app_head = QLabel("Appearance")
        app_head.setObjectName("SectionTitle")
        app_layout.addWidget(app_head)

        ts_lbl = QLabel("Text Size (applies across the whole app)")
        ts_lbl.setObjectName("SecondaryText")
        app_layout.addWidget(ts_lbl)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(8)
        self._preset_buttons: dict[str, QPushButton] = {}
        for label, pct in self.PRESETS:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setMinimumHeight(44)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, p=pct: self._apply_preset(p))
            self._preset_buttons[label] = btn
            preset_row.addWidget(btn)

        self.custom_preset_btn = QPushButton("Custom")
        self.custom_preset_btn.setCheckable(True)
        self.custom_preset_btn.setMinimumHeight(44)
        self.custom_preset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.custom_preset_btn.clicked.connect(self._focus_custom_scale)
        self._preset_buttons["Custom"] = self.custom_preset_btn
        preset_row.addWidget(self.custom_preset_btn)
        app_layout.addLayout(preset_row)

        custom_row = QHBoxLayout()
        custom_row.setSpacing(10)
        custom_lbl = QLabel("Custom size (80–200%):")
        custom_lbl.setObjectName("SecondaryText")
        self.scale_slider = QSlider(Qt.Orientation.Horizontal)
        self.scale_slider.setRange(80, 200)
        self.scale_slider.setToolTip("Adjust global text size from 80% to 200%")
        self.scale_slider.valueChanged.connect(self._on_scale_slider_changed)

        self.scale_spin = QSpinBox()
        self.scale_spin.setRange(80, 200)
        self.scale_spin.setSuffix("%")
        self.scale_spin.setMinimumWidth(96)
        self.scale_spin.setKeyboardTracking(False)
        self.scale_spin.setToolTip("Enter a text size between 80% and 200%, then press Enter")
        self.scale_spin.valueChanged.connect(self._on_scale_spin_changed)

        custom_row.addWidget(custom_lbl)
        custom_row.addWidget(self.scale_slider, 1)
        custom_row.addWidget(self.scale_spin)
        app_layout.addLayout(custom_row)

        self.preview_lbl = QLabel("Preview: Hello, nice to meet you. (100%)")
        self.preview_lbl.setWordWrap(True)
        self.preview_lbl.setMinimumHeight(40)
        app_layout.addWidget(self.preview_lbl)

        self.hc_btn = QPushButton("◑  High Contrast Theme: OFF")
        self.hc_btn.setObjectName("AutoSpeakToggle")
        self.hc_btn.setCheckable(True)
        self.hc_btn.setMinimumHeight(44)
        self.hc_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hc_btn.setToolTip(
            "Switch to pure black background, white text, and yellow focus highlights"
        )
        self.hc_btn.toggled.connect(self._on_hc_toggled)
        app_layout.addWidget(self.hc_btn)
        grid.addWidget(app_card, 0, 0)

        # 2. Voice Card
        voice_card = QFrame()
        voice_card.setObjectName("Card")
        voice_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        voice_layout = QVBoxLayout(voice_card)
        voice_layout.setContentsMargins(16, 16, 16, 16)
        voice_layout.setSpacing(12)

        voice_head = QLabel("Voice (Offline Speech)")
        voice_head.setObjectName("SectionTitle")
        voice_layout.addWidget(voice_head)

        rate_head = QHBoxLayout()
        rate_lbl = QLabel("Voice Speed")
        rate_lbl.setObjectName("SecondaryText")
        self.rate_val_lbl = QLabel("Normal (165 wpm)")
        self.rate_val_lbl.setObjectName("MutedText")
        rate_head.addWidget(rate_lbl)
        rate_head.addStretch(1)
        rate_head.addWidget(self.rate_val_lbl)
        voice_layout.addLayout(rate_head)

        self.rate_slider = QSlider(Qt.Orientation.Horizontal)
        self.rate_slider.setRange(100, 240)
        self.rate_slider.setToolTip("Adjust how fast the offline voice speaks")
        self.rate_slider.valueChanged.connect(self._on_rate_changed)
        voice_layout.addWidget(self.rate_slider)

        vol_head = QHBoxLayout()
        vol_lbl = QLabel("Volume")
        vol_lbl.setObjectName("SecondaryText")
        self.vol_val_lbl = QLabel("95%")
        self.vol_val_lbl.setObjectName("MutedText")
        vol_head.addWidget(vol_lbl)
        vol_head.addStretch(1)
        vol_head.addWidget(self.vol_val_lbl)
        voice_layout.addLayout(vol_head)

        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setRange(0, 100)
        self.vol_slider.setToolTip("Adjust offline speech volume")
        self.vol_slider.valueChanged.connect(self._on_volume_changed)
        voice_layout.addWidget(self.vol_slider)

        vsel_lbl = QLabel("Voice Selection")
        vsel_lbl.setObjectName("SecondaryText")
        voice_layout.addWidget(vsel_lbl)

        voice_row = QHBoxLayout()
        voice_row.setSpacing(8)
        self.voice_combo = QComboBox()
        self.voice_combo.addItems(_enumerate_local_voices())
        self.voice_combo.setToolTip("Local offline speech voice preference")
        self.voice_combo.currentTextChanged.connect(self._on_voice_changed)

        self.test_voice_btn = QPushButton("🔊  Test Voice")
        self.test_voice_btn.setMinimumHeight(44)
        self.test_voice_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.test_voice_btn.clicked.connect(self.test_voice_requested.emit)
        voice_row.addWidget(self.voice_combo, 1)
        voice_row.addWidget(self.test_voice_btn)
        voice_layout.addLayout(voice_row)
        grid.addWidget(voice_card, 0, 1)

        # 3. Translation Mode Card
        trans_card = QFrame()
        trans_card.setObjectName("Card")
        trans_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        trans_layout = QVBoxLayout(trans_card)
        trans_layout.setContentsMargins(16, 16, 16, 16)
        trans_layout.setSpacing(10)

        trans_head = QLabel("Translation Mode")
        trans_head.setObjectName("SectionTitle")
        trans_layout.addWidget(trans_head)

        mode_lbl = QLabel("When set to Auto on the Live screen, use:")
        mode_lbl.setObjectName("SecondaryText")
        trans_layout.addWidget(mode_lbl)

        self.mode_combo = QComboBox()
        for display_name, backend_mode in MODE_OPTIONS:
            self.mode_combo.addItem(display_name, backend_mode)
        self.mode_combo.setToolTip(
            "Hands + lips: combines hand signs, quick gestures, and lip cues.\n"
            "Hands only: uses hand sign gestures only."
        )
        self.mode_combo.currentIndexChanged.connect(self._on_mode_index_changed)
        trans_layout.addWidget(self.mode_combo)

        mode_note = QLabel(
            "Hands + lips uses both hand signs and mouth cues for stronger accuracy."
        )
        mode_note.setObjectName("MutedText")
        mode_note.setWordWrap(True)
        trans_layout.addWidget(mode_note)
        grid.addWidget(trans_card, 1, 0)

        # 4. Camera Card
        cam_card = QFrame()
        cam_card.setObjectName("Card")
        cam_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        cam_layout = QVBoxLayout(cam_card)
        cam_layout.setContentsMargins(16, 16, 16, 16)
        cam_layout.setSpacing(10)

        cam_head = QLabel("Camera")
        cam_head.setObjectName("SectionTitle")
        cam_layout.addWidget(cam_head)

        cam_lbl = QLabel("Choose Camera")
        cam_lbl.setObjectName("SecondaryText")
        cam_layout.addWidget(cam_lbl)

        self.camera_combo = QComboBox()
        for dev_name, dev_idx in _enumerate_local_cameras():
            self.camera_combo.addItem(dev_name, dev_idx)
        self.camera_combo.setToolTip("Select which webcam SilentSpeak uses")
        self.camera_combo.currentIndexChanged.connect(self._on_camera_index_changed)
        cam_layout.addWidget(self.camera_combo)

        self.mirror_btn = QPushButton("🪞  Mirror Camera: ON")
        self.mirror_btn.setObjectName("AutoSpeakToggle")
        self.mirror_btn.setCheckable(True)
        self.mirror_btn.setMinimumHeight(44)
        self.mirror_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mirror_btn.setToolTip("Flip video horizontally like a mirror while signing")
        self.mirror_btn.toggled.connect(self._on_mirror_toggled)
        cam_layout.addWidget(self.mirror_btn)
        grid.addWidget(cam_card, 1, 1)

        root.addLayout(grid)

        # 5. About Card
        about_card = QFrame()
        about_card.setObjectName("Card")
        about_layout = QVBoxLayout(about_card)
        about_layout.setContentsMargins(16, 14, 16, 14)
        about_layout.setSpacing(6)

        about_head = QLabel(f"About {self._app_name} v{self._app_version}")
        about_head.setObjectName("SectionTitle")
        about_body = QLabel(
            "100% offline, on-device sign language translation — zero network calls.\n"
            "All webcam frames are processed in memory and are never uploaded or saved."
        )
        about_body.setObjectName("SecondaryText")
        about_body.setWordWrap(True)
        about_layout.addWidget(about_head)
        about_layout.addWidget(about_body)
        root.addWidget(about_card)
        root.addStretch(1)

        scroll.setWidget(host)
        outer.addWidget(scroll, 1)

        footer = QHBoxLayout()
        self.admin_link_btn = QPushButton("🔒  Admin && Developer Tools")
        self.admin_link_btn.setObjectName("GhostBtn")
        self.admin_link_btn.setMinimumHeight(44)
        self.admin_link_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.admin_link_btn.setToolTip("Open PIN-protected Admin, Collector, and Developer Info")
        self.admin_link_btn.clicked.connect(self._request_admin)
        footer.addWidget(self.admin_link_btn)
        footer.addStretch(1)
        self.close_btn = QPushButton("Done")
        self.close_btn.setObjectName("PrimaryBtn")
        self.close_btn.setMinimumSize(120, 44)
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.clicked.connect(self.accept)
        footer.addWidget(self.close_btn)
        outer.addLayout(footer)

    def load_from_settings(self, s: UserSettings) -> None:
        self._syncing = True
        try:
            self.scale_slider.setValue(s.text_scale_pct)
            self.scale_spin.setValue(s.text_scale_pct)
            self._update_scale_ui(s.text_scale_pct)

            self.hc_btn.setChecked(s.high_contrast)
            self.hc_btn.setText(
                "◑  High Contrast Theme: ON" if s.high_contrast else "◑  High Contrast Theme: OFF"
            )

            self.rate_slider.setValue(s.tts_rate)
            self.rate_val_lbl.setText(self._format_speed(s.tts_rate))

            self.vol_slider.setValue(s.tts_volume)
            self.vol_val_lbl.setText(f"{s.tts_volume}%")

            v_idx = self.voice_combo.findText(s.tts_voice)
            self.voice_combo.setCurrentIndex(max(0, v_idx))

            m_idx = self.mode_combo.findData(s.translation_mode)
            self.mode_combo.setCurrentIndex(max(0, m_idx))

            c_idx = self.camera_combo.findData(s.camera_index)
            if c_idx < 0:
                self.camera_combo.addItem(f"Camera {s.camera_index}", s.camera_index)
                c_idx = self.camera_combo.count() - 1
            self.camera_combo.setCurrentIndex(c_idx)

            self.mirror_btn.setChecked(s.mirror_camera)
            self.mirror_btn.setText(
                "🪞  Mirror Camera: ON" if s.mirror_camera else "🪞  Mirror Camera: OFF"
            )
        finally:
            self._syncing = False

    @staticmethod
    def _format_speed(wpm: int) -> str:
        if wpm < 140:
            return f"Slow ({wpm} wpm)"
        if wpm > 195:
            return f"Fast ({wpm} wpm)"
        return f"Normal ({wpm} wpm)"

    def _update_scale_ui(self, pct: int) -> None:
        matched_label = None
        for label, preset_pct in self.PRESETS:
            if pct == preset_pct:
                matched_label = label
        for label, btn in self._preset_buttons.items():
            if matched_label is not None:
                btn.setChecked(label == matched_label)
            else:
                btn.setChecked(label == "Custom")

        px = max(12, int(round(14 * (pct / 100.0))))
        self.preview_lbl.setFont(QFont("Segoe UI", px))
        self.preview_lbl.setText(f"Preview: Hello, nice to meet you. ({pct}%)")

    def _apply_preset(self, pct: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        self.scale_slider.setValue(pct)
        self.scale_spin.setValue(pct)
        self._syncing = False
        self._update_scale_ui(pct)
        self.text_scale_changed.emit(pct)

    def _focus_custom_scale(self) -> None:
        for label, btn in self._preset_buttons.items():
            btn.setChecked(label == "Custom")
        self.scale_spin.setFocus()

    def _on_scale_slider_changed(self, value: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        self.scale_spin.setValue(value)
        self._syncing = False
        self._update_scale_ui(value)
        self.text_scale_changed.emit(value)

    def _on_scale_spin_changed(self, value: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        self.scale_slider.setValue(value)
        self._syncing = False
        self._update_scale_ui(value)
        self.text_scale_changed.emit(value)

    def _on_hc_toggled(self, checked: bool) -> None:
        self.hc_btn.setText(
            "◑  High Contrast Theme: ON" if checked else "◑  High Contrast Theme: OFF"
        )
        if not self._syncing:
            self.high_contrast_changed.emit(checked)

    def _on_rate_changed(self, wpm: int) -> None:
        self.rate_val_lbl.setText(self._format_speed(wpm))
        if not self._syncing:
            self.voice_rate_changed.emit(wpm)

    def _on_volume_changed(self, val: int) -> None:
        self.vol_val_lbl.setText(f"{val}%")
        if not self._syncing:
            self.voice_volume_changed.emit(val)

    def _on_voice_changed(self, voice_name: str) -> None:
        if not self._syncing:
            self.voice_name_changed.emit(voice_name)

    def _on_mode_index_changed(self, idx: int) -> None:
        if self._syncing or idx < 0:
            return
        backend_mode = str(self.mode_combo.itemData(idx) or "Hybrid")
        self.translation_mode_changed.emit(backend_mode)

    def _on_camera_index_changed(self, idx: int) -> None:
        if self._syncing or idx < 0:
            return
        cam_idx = int(self.camera_combo.itemData(idx) or 0)
        self.camera_index_changed.emit(cam_idx)

    def _on_mirror_toggled(self, checked: bool) -> None:
        self.mirror_btn.setText(
            "🪞  Mirror Camera: ON" if checked else "🪞  Mirror Camera: OFF"
        )
        if not self._syncing:
            self.mirror_camera_changed.emit(checked)

    def _confirm_reset(self) -> None:
        ans = QMessageBox.question(
            self,
            "Reset Settings",
            "Reset appearance, voice, translation mode, and camera settings to defaults?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.reset_defaults_requested.emit()

    def _toggle_maximize(self) -> None:
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def changeEvent(self, event) -> None:  # type: ignore[override]
        super().changeEvent(event)
        if hasattr(self, "max_btn"):
            self.max_btn.setText("❐  Restore" if self.isMaximized() else "⛶  Maximize")

    def _request_admin(self) -> None:
        self.accept()
        self.open_admin_requested.emit()
