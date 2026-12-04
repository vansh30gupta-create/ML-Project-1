"""Full-page accessible Settings view for SilentSpeak (Appearance, Voice, Mode, Camera, About)."""

import json
from typing import Dict, List, Optional, Tuple
from PyQt6.QtCore import QEvent, Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QBoxLayout,
    QComboBox,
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

from silentspeak.__version__ import __version__
from silentspeak.paths import resource_path
from silentspeak.tts_voices import AUTO_VOICE_NAME, HINDI_MODEL_VOICE_NAMES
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
    """List bundled offline voices and compatible Windows OneCore & SAPI5 voices."""
    voices = [AUTO_VOICE_NAME, *HINDI_MODEL_VOICE_NAMES]
    try:
        import win32com.client

        try:
            cat = win32com.client.Dispatch("SAPI.SpObjectTokenCategory")
            cat.SetId(r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices", False)
            onecore = cat.EnumerateTokens()
            for i in range(onecore.Count):
                desc = str(onecore.Item(i).GetDescription()).strip()
                if desc and desc not in voices:
                    voices.append(desc)
        except Exception:
            pass

        sp = win32com.client.Dispatch("SAPI.SpVoice")
        coll = sp.GetVoices()
        for i in range(coll.Count):
            desc = str(coll.Item(i).GetDescription()).strip()
            if desc and desc not in voices:
                voices.append(desc)
    except Exception:
        pass
    return voices


def _load_model_info() -> Dict[str, object]:
    """Load bundled model metadata cleanly without failing if missing."""
    info_path = resource_path("artifacts/model_info.json")
    try:
        if info_path.is_file():
            data = json.loads(info_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {
        "model_version": "v2",
        "architecture": "Compact CNN-BiGRU",
        "classes_count": 36,
    }


class SettingsPage(QWidget):
    """Full-page responsive Settings view with live preview and persistent storage."""

    back_requested = pyqtSignal()
    text_scale_changed = pyqtSignal(int)
    theme_changed = pyqtSignal(str)
    voice_rate_changed = pyqtSignal(int)
    voice_volume_changed = pyqtSignal(int)
    voice_name_changed = pyqtSignal(str)
    test_voice_requested = pyqtSignal()
    translation_mode_changed = pyqtSignal(str)
    camera_index_changed = pyqtSignal(int)
    mirror_camera_changed = pyqtSignal(bool)
    reset_defaults_requested = pyqtSignal()
    open_admin_requested = pyqtSignal()

    THEME_OPTIONS: List[Tuple[str, str]] = [
        ("🌙 Dark", "Dark"),
        ("☀ Light", "Light"),
        ("🖥 System", "System"),
    ]

    PRESETS: List[Tuple[str, int]] = [
        ("Small", 85),
        ("Normal", 100),
        ("Large", 125),
    ]

    def __init__(
        self,
        settings: UserSettings,
        app_name: str = "SilentSpeak",
        app_version: str = __version__,
        parent: Optional[QWidget] = None,
        cached_cameras: Optional[List[Tuple[str, int]]] = None,
        cached_voices: Optional[List[str]] = None,
    ) -> None:
        super().__init__(parent)
        self._app_name = app_name
        self._app_version = app_version
        self._cached_cameras = cached_cameras if cached_cameras is not None else [
            ("Camera 0 (Default)", 0)
        ]
        self._cached_voices = (
            cached_voices if cached_voices is not None else ["Auto (Match Active Language)"]
        )
        self._text_scale: int = settings.text_scale_pct
        self._is_two_col: Optional[bool] = None
        self._syncing = False
        self._build_ui()
        self.load_from_settings(settings)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 10, 16, 12)
        outer.setSpacing(10)

        # Header Row (aligned with Sign Directory & Admin pages)
        header = QHBoxLayout()
        header.setSpacing(10)

        self.back_btn = QPushButton("←  Back")
        self.back_btn.setObjectName("GhostBtn")
        self.back_btn.setMinimumHeight(40)
        self.back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.back_btn.setToolTip("Return to previous page (Shortcut: Esc)")
        self.back_btn.clicked.connect(self.back_requested.emit)
        header.addWidget(self.back_btn)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        page_title = QLabel("Settings")
        page_title.setObjectName("SectionTitle")
        page_sub = QLabel(
            "Changes apply right away and are saved automatically for your next session."
        )
        page_sub.setObjectName("SecondaryText")
        page_sub.setWordWrap(True)
        title_col.addWidget(page_title)
        title_col.addWidget(page_sub)
        header.addLayout(title_col, 1)
        outer.addLayout(header)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._host = QWidget()
        self._host_layout = QVBoxLayout(self._host)
        self._host_layout.setContentsMargins(2, 2, 2, 6)
        self._host_layout.setSpacing(10)

        self._grid = QGridLayout()
        self._grid.setHorizontalSpacing(12)
        self._grid.setVerticalSpacing(10)

        # 1. Appearance Card (Left Column, Row 0)
        self.app_card = QFrame()
        self.app_card.setObjectName("Card")
        self.app_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        app_layout = QVBoxLayout(self.app_card)
        app_layout.setContentsMargins(14, 12, 14, 12)
        app_layout.setSpacing(8)

        app_head = QLabel("Appearance")
        app_head.setObjectName("SectionTitle")
        app_layout.addWidget(app_head)

        theme_lbl = QLabel("Theme")
        theme_lbl.setObjectName("SecondaryText")
        app_layout.addWidget(theme_lbl)

        theme_row = QHBoxLayout()
        theme_row.setSpacing(6)
        self._theme_buttons: dict[str, QPushButton] = {}
        for display_text, theme_key in self.THEME_OPTIONS:
            btn = QPushButton(display_text)
            btn.setObjectName("CompactBtn")
            btn.setCheckable(True)
            btn.setMinimumHeight(34)
            btn.setMaximumWidth(220)
            btn.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(
                "System follows your Windows Dark/Light app theme automatically"
                if theme_key == "System"
                else f"Use {theme_key} theme"
            )
            btn.clicked.connect(lambda _=False, k=theme_key: self._on_theme_selected(k))
            self._theme_buttons[theme_key] = btn
            theme_row.addWidget(btn)
        theme_row.addStretch(1)
        app_layout.addLayout(theme_row)

        ts_lbl = QLabel("Text Size")
        ts_lbl.setObjectName("SecondaryText")
        app_layout.addWidget(ts_lbl)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        self._preset_buttons: dict[str, QPushButton] = {}
        for label, pct in self.PRESETS:
            btn = QPushButton(label)
            btn.setObjectName("CompactBtn")
            btn.setCheckable(True)
            btn.setMinimumHeight(34)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"{label} text size ({pct}%)")
            btn.clicked.connect(lambda _=False, p=pct: self._apply_preset(p))
            self._preset_buttons[label] = btn
            preset_row.addWidget(btn)

        self.custom_preset_btn = QPushButton("Custom")
        self.custom_preset_btn.setObjectName("CompactBtn")
        self.custom_preset_btn.setCheckable(True)
        self.custom_preset_btn.setMinimumHeight(34)
        self.custom_preset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.custom_preset_btn.setToolTip("Set a custom text scale between 80% and 200%")
        self.custom_preset_btn.clicked.connect(self._focus_custom_scale)
        self._preset_buttons["Custom"] = self.custom_preset_btn
        preset_row.addWidget(self.custom_preset_btn)
        app_layout.addLayout(preset_row)

        custom_row = QHBoxLayout()
        custom_row.setSpacing(8)
        self.scale_slider = QSlider(Qt.Orientation.Horizontal)
        self.scale_slider.setRange(80, 200)
        self.scale_slider.setToolTip("Adjust global text size from 80% to 200%")
        self.scale_slider.valueChanged.connect(self._on_scale_slider_changed)

        self.scale_spin = QSpinBox()
        self.scale_spin.setRange(80, 200)
        self.scale_spin.setSuffix("%")
        self.scale_spin.setMinimumWidth(104)
        self.scale_spin.setKeyboardTracking(False)
        self.scale_spin.setToolTip("Enter a text size between 80% and 200%, then press Enter")
        self.scale_spin.valueChanged.connect(self._on_scale_spin_changed)

        self.scale_pct_lbl = QLabel("100%")
        self.scale_pct_lbl.setObjectName("MutedText")

        custom_row.addWidget(self.scale_slider, 1)
        custom_row.addWidget(self.scale_spin)
        custom_row.addWidget(self.scale_pct_lbl)
        app_layout.addLayout(custom_row)

        self.preview_lbl = QLabel("Preview: Hello, nice to meet you. (100%)")
        self.preview_lbl.setWordWrap(True)
        self.preview_lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum
        )
        app_layout.addWidget(self.preview_lbl)

        # 2. Voice Card (Right Column, Row 0)
        self.voice_card = QFrame()
        self.voice_card.setObjectName("Card")
        self.voice_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        voice_layout = QVBoxLayout(self.voice_card)
        voice_layout.setContentsMargins(14, 12, 14, 12)
        voice_layout.setSpacing(8)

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
        self.voice_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.voice_combo.setMinimumContentsLength(14)
        self.voice_combo.addItems(self._cached_voices)
        self.voice_combo.setToolTip("Local offline speech voice preference")
        self.voice_combo.currentTextChanged.connect(self._on_voice_changed)

        self.test_voice_btn = QPushButton("🔊  Test Voice")
        self.test_voice_btn.setObjectName("CompactBtn")
        self.test_voice_btn.setMinimumHeight(36)
        self.test_voice_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.test_voice_btn.clicked.connect(self.test_voice_requested.emit)
        voice_row.addWidget(self.voice_combo, 1)
        voice_row.addWidget(self.test_voice_btn)
        voice_layout.addLayout(voice_row)
        voice_layout.addStretch(1)

        # 3. Translation Mode Card (Left Column, Row 1)
        self.trans_card = QFrame()
        self.trans_card.setObjectName("Card")
        self.trans_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        trans_layout = QVBoxLayout(self.trans_card)
        trans_layout.setContentsMargins(14, 12, 14, 12)
        trans_layout.setSpacing(8)

        trans_head = QLabel("Translation Mode")
        trans_head.setObjectName("SectionTitle")
        trans_layout.addWidget(trans_head)

        mode_lbl = QLabel("When set to Auto on the Live screen, use:")
        mode_lbl.setObjectName("SecondaryText")
        mode_lbl.setWordWrap(True)
        trans_layout.addWidget(mode_lbl)

        self.mode_combo = QComboBox()
        self.mode_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.mode_combo.setMinimumContentsLength(14)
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
        trans_layout.addStretch(1)

        # 4. Camera Card (Right Column, Row 1)
        self.cam_card = QFrame()
        self.cam_card.setObjectName("Card")
        self.cam_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        cam_layout = QVBoxLayout(self.cam_card)
        cam_layout.setContentsMargins(14, 12, 14, 12)
        cam_layout.setSpacing(8)

        cam_head = QLabel("Camera")
        cam_head.setObjectName("SectionTitle")
        cam_layout.addWidget(cam_head)

        cam_lbl = QLabel("Choose Camera")
        cam_lbl.setObjectName("SecondaryText")
        cam_layout.addWidget(cam_lbl)

        self.camera_combo = QComboBox()
        self.camera_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.camera_combo.setMinimumContentsLength(14)
        for dev_name, dev_idx in self._cached_cameras:
            self.camera_combo.addItem(dev_name, dev_idx)
        self.camera_combo.setToolTip("Select which webcam SilentSpeak uses")
        self.camera_combo.currentIndexChanged.connect(self._on_camera_index_changed)
        cam_layout.addWidget(self.camera_combo)

        self.mirror_btn = QPushButton("🪞  Mirror Camera: ON")
        self.mirror_btn.setObjectName("AutoSpeakToggle")
        self.mirror_btn.setCheckable(True)
        self.mirror_btn.setMinimumHeight(38)
        self.mirror_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mirror_btn.setToolTip("Flip video horizontally like a mirror while signing")
        self.mirror_btn.toggled.connect(self._on_mirror_toggled)
        cam_layout.addWidget(self.mirror_btn)
        cam_layout.addStretch(1)

        # 5. Bottom Row Card: About (left) + Admin & Reset (right)
        self.bottom_card = QFrame()
        self.bottom_card.setObjectName("Card")
        self.bottom_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self._bottom_layout = QBoxLayout(
            QBoxLayout.Direction.LeftToRight, self.bottom_card
        )
        self._bottom_layout.setContentsMargins(14, 12, 14, 12)
        self._bottom_layout.setSpacing(12)

        about_col = QVBoxLayout()
        about_col.setSpacing(3)
        model_info = _load_model_info()
        model_ver = str(model_info.get("model_version", "v2"))
        model_arch = str(model_info.get("architecture", "Compact CNN-BiGRU"))
        model_cls = int(model_info.get("classes_count", 36))
        self._about_head = QLabel(f"About {self._app_name} v{self._app_version}")
        self._about_head.setObjectName("SectionTitle")
        self._about_version_lbl = QLabel(
            f"App {self._app_version} · Model {model_ver} ({model_arch}, {model_cls} classes)"
        )
        self._about_version_lbl.setObjectName("SecondaryText")
        self._about_version_lbl.setWordWrap(True)
        self._about_body = QLabel(
            "100% offline, on-device sign language translation — zero network calls. "
            "Webcam frames stay in memory and are never uploaded or saved."
        )
        self._about_body.setObjectName("SecondaryText")
        self._about_body.setWordWrap(True)
        about_col.addWidget(self._about_head)
        about_col.addWidget(self._about_version_lbl)
        about_col.addWidget(self._about_body)

        self._bottom_btns_layout = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self._bottom_btns_layout.setSpacing(8)
        self.admin_link_btn = QPushButton("🔒 Admin && Developer Tools")
        self.admin_link_btn.setObjectName("GhostBtn")
        self.admin_link_btn.setMinimumHeight(36)
        self.admin_link_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.admin_link_btn.setToolTip("Open PIN-protected Admin, Collector, and Developer Info")
        self.admin_link_btn.clicked.connect(self.open_admin_requested.emit)

        self.reset_btn = QPushButton("↺ Reset to Defaults")
        self.reset_btn.setObjectName("CompactBtn")
        self.reset_btn.setMinimumHeight(36)
        self.reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_btn.setToolTip("Restore all settings to their recommended defaults")
        self.reset_btn.clicked.connect(self._confirm_reset)

        self._bottom_btns_layout.addWidget(self.admin_link_btn)
        self._bottom_btns_layout.addWidget(self.reset_btn)

        self._bottom_layout.addLayout(about_col, 1)
        self._bottom_layout.addLayout(self._bottom_btns_layout)

        self._host_layout.addLayout(self._grid)
        self._host_layout.addStretch(1)

        self.scroll.setWidget(self._host)
        self.scroll.viewport().installEventFilter(self)
        outer.addWidget(self.scroll, 1)
        self._relayout_cards(force=True)

    def _should_use_two_columns(self) -> bool:
        avail_w = max(self.width(), 0)
        if avail_w < 1000:
            return False
        vp_w = (
            self.scroll.viewport().width()
            if self.scroll.viewport().width() > 0
            else (avail_w - 36)
        )
        grid_avail = min(vp_w - 12, 1400)
        col_avail = (grid_avail - 12) // 2
        left_min = max(
            self.app_card.minimumSizeHint().width(),
            self.trans_card.minimumSizeHint().width(),
        )
        right_min = max(
            self.voice_card.minimumSizeHint().width(),
            self.cam_card.minimumSizeHint().width(),
        )
        return max(left_min, right_min) <= col_avail

    def _relayout_cards(self, force: bool = False) -> None:
        two_col = self._should_use_two_columns()
        vp_w = (
            self.scroll.viewport().width()
            if self.scroll.viewport().width() > 0
            else max(0, self.width() - 36)
        )
        side_pad = max(0, (vp_w - 1400) // 2)
        self._host_layout.setContentsMargins(side_pad + 2, 2, side_pad + 6, 6)

        # Keep bottom row horizontal when it fits, stack cleanly if tight
        inner_w = min(vp_w, 1400) - 36
        btns_min_w = (
            self.admin_link_btn.minimumSizeHint().width()
            + self.reset_btn.minimumSizeHint().width()
            + 16
        )
        about_min_w = max(
            self._about_head.minimumSizeHint().width(),
            self._about_version_lbl.minimumSizeHint().width(),
            self._about_body.minimumSizeHint().width(),
        )
        if btns_min_w > inner_w:
            self._bottom_btns_layout.setDirection(QBoxLayout.Direction.TopToBottom)
            self._bottom_layout.setDirection(QBoxLayout.Direction.TopToBottom)
        elif (btns_min_w + about_min_w + 16) > inner_w:
            self._bottom_btns_layout.setDirection(QBoxLayout.Direction.LeftToRight)
            self._bottom_layout.setDirection(QBoxLayout.Direction.TopToBottom)
        else:
            self._bottom_btns_layout.setDirection(QBoxLayout.Direction.LeftToRight)
            self._bottom_layout.setDirection(QBoxLayout.Direction.LeftToRight)

        if two_col == self._is_two_col and not force:
            return
        self._is_two_col = two_col

        for card in (
            self.app_card,
            self.voice_card,
            self.trans_card,
            self.cam_card,
            self.bottom_card,
        ):
            self._grid.removeWidget(card)

        if two_col:
            self._grid.setColumnStretch(0, 1)
            self._grid.setColumnStretch(1, 1)
            self._grid.addWidget(self.app_card, 0, 0)
            self._grid.addWidget(self.voice_card, 0, 1)
            self._grid.addWidget(self.trans_card, 1, 0)
            self._grid.addWidget(self.cam_card, 1, 1)
            self._grid.addWidget(self.bottom_card, 2, 0, 1, 2)
        else:
            self._grid.setColumnStretch(0, 1)
            self._grid.setColumnStretch(1, 0)
            self._grid.addWidget(self.app_card, 0, 0)
            self._grid.addWidget(self.voice_card, 1, 0)
            self._grid.addWidget(self.trans_card, 2, 0)
            self._grid.addWidget(self.cam_card, 3, 0)
            self._grid.addWidget(self.bottom_card, 4, 0)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._relayout_cards()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._relayout_cards(force=True)

    def eventFilter(self, obj, event) -> bool:  # type: ignore[override]
        if obj is self.scroll.viewport() and event.type() == QEvent.Type.Resize:
            self._relayout_cards()
        return super().eventFilter(obj, event)

    def changeEvent(self, event) -> None:  # type: ignore[override]
        super().changeEvent(event)
        if event.type() in (QEvent.Type.StyleChange, QEvent.Type.FontChange):
            self._relayout_cards(force=True)

    def set_devices(
        self,
        cameras: List[Tuple[str, int]],
        voices: List[str],
        current_camera_index: int = 0,
        current_voice: str = "Auto (Match Active Language)",
    ) -> None:
        """Populate camera & voice combos from startup background cache without blocking."""
        self._cached_cameras = list(cameras)
        self._cached_voices = list(voices)
        self._syncing = True
        try:
            self.voice_combo.clear()
            self.voice_combo.addItems(self._cached_voices)
            v_idx = self.voice_combo.findText(current_voice)
            self.voice_combo.setCurrentIndex(max(0, v_idx))

            self.camera_combo.clear()
            for dev_name, dev_idx in self._cached_cameras:
                self.camera_combo.addItem(dev_name, dev_idx)
            c_idx = self.camera_combo.findData(current_camera_index)
            if c_idx < 0:
                self.camera_combo.addItem(f"Camera {current_camera_index}", current_camera_index)
                c_idx = self.camera_combo.count() - 1
            self.camera_combo.setCurrentIndex(c_idx)
        finally:
            self._syncing = False

    def load_from_settings(self, s: UserSettings) -> None:
        self._syncing = True
        try:
            self._text_scale = s.text_scale_pct
            self.scale_slider.setValue(s.text_scale_pct)
            self.scale_spin.setValue(s.text_scale_pct)
            self._update_scale_ui(s.text_scale_pct)

            for key, btn in self._theme_buttons.items():
                btn.setChecked(key == s.theme)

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
        self._relayout_cards(force=True)

    @staticmethod
    def _format_speed(wpm: int) -> str:
        if wpm < 140:
            return f"Slow ({wpm} wpm)"
        if wpm > 195:
            return f"Fast ({wpm} wpm)"
        return f"Normal ({wpm} wpm)"

    def _update_scale_ui(self, pct: int) -> None:
        self._text_scale = int(pct)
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
        self.scale_pct_lbl.setText(f"{pct}%")

    def _apply_preset(self, pct: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        self.scale_slider.setValue(pct)
        self.scale_spin.setValue(pct)
        self._syncing = False
        self._update_scale_ui(pct)
        self.text_scale_changed.emit(pct)
        self._relayout_cards(force=True)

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
        self._relayout_cards(force=True)

    def _on_scale_spin_changed(self, value: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        self.scale_slider.setValue(value)
        self._syncing = False
        self._update_scale_ui(value)
        self.text_scale_changed.emit(value)
        self._relayout_cards(force=True)

    def _on_theme_selected(self, theme_choice: str) -> None:
        for key, btn in self._theme_buttons.items():
            btn.setChecked(key == theme_choice)
        if not self._syncing:
            self.theme_changed.emit(theme_choice)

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
