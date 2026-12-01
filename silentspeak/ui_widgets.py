"""Reusable accessible PyQt6 widgets for SilentSpeak Live Translation UI."""

from typing import Callable, List, Optional
from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from silentspeak.ui_theme import DARK_TOKENS, ThemeTokens, get_sign_tip


def draw_camera_icon(size: int = 64, color: str = "#60A5FA") -> QPixmap:
    """Render a crisp offline vector camera icon using QPainter."""
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    pen = QPen(QColor(color))
    pen.setWidth(max(2, size // 16))
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)

    body_rect = QRectF(size * 0.12, size * 0.25, size * 0.56, size * 0.50)
    painter.drawRoundedRect(body_rect, size * 0.09, size * 0.09)

    lens_rect = QRectF(size * 0.28, size * 0.37, size * 0.24, size * 0.26)
    painter.drawEllipse(lens_rect)

    # Camera side lens cone
    p1 = (int(size * 0.68), int(size * 0.42))
    p2 = (int(size * 0.88), int(size * 0.30))
    p3 = (int(size * 0.88), int(size * 0.70))
    p4 = (int(size * 0.68), int(size * 0.58))
    painter.drawLine(*p1, *p2)
    painter.drawLine(*p2, *p3)
    painter.drawLine(*p3, *p4)
    painter.end()
    return pix


def draw_gesture_emblem(label: str, size: int = 84, accent: str = "#3B82F6") -> QPixmap:
    """Render a clean offline gesture badge thumbnail for the vocabulary guide."""
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    painter.setBrush(QColor("#141414"))
    painter.setPen(QPen(QColor(accent), 2))
    painter.drawRoundedRect(QRectF(2, 2, size - 4, size - 4), 14, 14)

    # Draw stylized palm/fingers silhouette using simple geometric strokes
    pen = QPen(QColor(accent), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    cx = size * 0.5
    base_y = size * 0.70
    for dx, dy in [(-14, -22), (-6, -30), (3, -31), (12, -26)]:
        painter.drawLine(int(cx + dx * 0.5), int(base_y - 12), int(cx + dx), int(base_y + dy))
    painter.drawLine(int(cx - 10), int(base_y - 6), int(cx - 22), int(base_y - 16))
    painter.drawRoundedRect(QRectF(cx - 12, base_y - 14, 24, 18), 6, 6)

    painter.setPen(QColor("#FFFFFF"))
    font = painter.font()
    font.setPointSize(9)
    font.setBold(True)
    painter.setFont(font)
    short = label[:8].upper()
    painter.drawText(QRectF(4, size - 22, size - 8, 18), Qt.AlignmentFlag.AlignCenter, short)
    painter.end()
    return pix


class CollapsibleSection(QFrame):
    """Accessible collapsible card section (collapsed by default)."""

    def __init__(
        self,
        title: str,
        expanded: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("CollapsibleCard")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self._title = title
        self._expanded = expanded

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        self.toggle_btn = QPushButton()
        self.toggle_btn.setObjectName("CollapseHeader")
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(expanded)
        self.toggle_btn.setMinimumHeight(38)
        self.toggle_btn.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_btn.clicked.connect(self._on_toggled)
        root.addWidget(self.toggle_btn)

        self.content = QWidget()
        self.content.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum
        )
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(10, 4, 10, 8)
        self.content_layout.setSpacing(8)
        root.addWidget(self.content)

        self.setExpanded(expanded)

    def _on_toggled(self, checked: bool) -> None:
        self.setExpanded(checked)

    def setExpanded(self, expanded: bool) -> None:
        self._expanded = expanded
        self.toggle_btn.setChecked(expanded)
        arrow = "▼" if expanded else "▶"
        self.toggle_btn.setText(f"{arrow}  {self._title}")
        self.content.setVisible(expanded)
        self.updateGeometry()


class CameraSurface(QFrame):
    """Camera viewport with friendly empty state, status chips, live tips, and semantic border."""

    start_requested = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("CameraSurface")
        self._tokens: ThemeTokens = DARK_TOKENS
        self._border_state: str = "idle"
        self._is_running: bool = False
        self._starting_dots: int = 0
        self._starting_timer = QTimer(self)
        self._starting_timer.setInterval(350)
        self._starting_timer.timeout.connect(self._tick_starting_animation)

        self.setMinimumSize(560, 380)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._stack = QStackedLayout(self)
        self._stack.setStackingMode(QStackedLayout.StackingMode.StackAll)
        self._stack.setContentsMargins(3, 3, 3, 3)

        # Layer 0: Live Video QLabel
        self.video_label = QLabel()
        self.video_label.setObjectName("CameraVideoLabel")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet(
            "QLabel#CameraVideoLabel { background-color: transparent; border: none; }"
        )
        self.video_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._stack.addWidget(self.video_label)

        # Layer 1: Friendly Empty State inside a themed semi-transparent rounded card
        self.empty_state = QWidget()
        self.empty_state.setObjectName("CameraEmptyState")
        self.empty_state.setStyleSheet(
            "QWidget#CameraEmptyState { background-color: transparent; }"
        )
        empty_outer = QVBoxLayout(self.empty_state)
        empty_outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.empty_card = QFrame()
        self.empty_card.setObjectName("CameraEmptyCard")
        self.empty_card.setMaximumWidth(460)
        self.empty_card.setStyleSheet(
            "QFrame#CameraEmptyCard { background-color: rgba(0, 0, 0, 178); "
            "border: none; border-radius: 16px; }"
        )
        empty_layout = QVBoxLayout(self.empty_card)
        empty_layout.setContentsMargins(28, 24, 28, 24)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.setSpacing(14)

        self.empty_icon = QLabel()
        self.empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_icon.setPixmap(draw_camera_icon(72, DARK_TOKENS.focus_ring))

        self.empty_title = QLabel("Ready to translate your signs")
        self.empty_title.setObjectName("SectionTitle")
        self.empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.empty_subtitle = QLabel(
            "Sit in good light, keep your hands inside the frame, and press Start Camera."
        )
        self.empty_subtitle.setObjectName("SecondaryText")
        self.empty_subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_subtitle.setWordWrap(True)
        self.empty_subtitle.setMaximumWidth(400)

        self.empty_start_btn = QPushButton("▶  Start Camera")
        self.empty_start_btn.setObjectName("PrimaryBtn")
        self.empty_start_btn.setMinimumSize(210, 48)
        self.empty_start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.empty_start_btn.setToolTip("Start webcam sign translation (Shortcut: Space)")
        self.empty_start_btn.clicked.connect(self.start_requested.emit)

        empty_layout.addWidget(self.empty_icon)
        empty_layout.addWidget(self.empty_title)
        empty_layout.addWidget(self.empty_subtitle)
        empty_layout.addWidget(self.empty_start_btn, alignment=Qt.AlignmentFlag.AlignCenter)
        empty_outer.addWidget(self.empty_card, alignment=Qt.AlignmentFlag.AlignCenter)
        self._stack.addWidget(self.empty_state)

        # Layer 2: Floating HUD Overlay
        self.hud_layer = QWidget()
        self.hud_layer.setObjectName("CameraHudLayer")
        self.hud_layer.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.hud_layer.setStyleSheet(
            "QWidget#CameraHudLayer { background-color: transparent; }"
        )
        hud_vbox = QVBoxLayout(self.hud_layer)
        hud_vbox.setContentsMargins(14, 14, 14, 14)
        hud_vbox.setSpacing(8)

        self.top_hud_card = QFrame()
        self.top_hud_card.setObjectName("CameraHudCard")
        self.top_hud_card.setStyleSheet(
            "QFrame#CameraHudCard { background-color: rgba(0, 0, 0, 178); "
            "border: none; border-radius: 12px; }"
        )
        top_chips = QHBoxLayout(self.top_hud_card)
        top_chips.setContentsMargins(10, 8, 10, 8)
        top_chips.setSpacing(8)

        self.hand_chip = QLabel("✋ Show hand")
        self.lip_chip = QLabel("👄 Lip-cue idle")
        self.state_badge = QLabel("● Camera idle")

        top_chips.addWidget(self.hand_chip)
        top_chips.addWidget(self.lip_chip)
        top_chips.addStretch(1)
        top_chips.addWidget(self.state_badge)
        hud_vbox.addWidget(self.top_hud_card)

        hud_vbox.addStretch(1)

        bottom_row = QHBoxLayout()
        bottom_row.addStretch(1)
        self.tip_pill = QLabel("")
        self.tip_pill.setVisible(False)
        self.tip_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bottom_row.addWidget(self.tip_pill)
        bottom_row.addStretch(1)
        hud_vbox.addLayout(bottom_row)

        self._stack.addWidget(self.hud_layer)
        self.hud_layer.raise_()
        self.empty_state.raise_()

        self.set_idle()

    def apply_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.empty_icon.setPixmap(draw_camera_icon(72, tokens.focus_ring))
        is_light = tokens.name == "light"
        empty_bg = "rgba(255, 255, 255, 240)" if is_light else "rgba(19, 28, 49, 232)"
        hud_bg = "rgba(255, 255, 255, 224)" if is_light else "rgba(11, 17, 32, 200)"
        self.empty_card.setStyleSheet(
            f"QFrame#CameraEmptyCard {{ background-color: {empty_bg}; "
            f"border: 1px solid {tokens.border}; border-radius: 16px; }}"
        )
        self.top_hud_card.setStyleSheet(
            f"QFrame#CameraHudCard {{ background-color: {hud_bg}; "
            f"border: 1px solid {tokens.border}; border-radius: 12px; }}"
        )
        self._apply_border_state(self._border_state, force=True)

    def _tick_starting_animation(self) -> None:
        self._starting_dots = (self._starting_dots % 3) + 1
        self.empty_title.setText(f"Starting camera{'.' * self._starting_dots}")

    def set_starting(self) -> None:
        self._is_running = False
        self._starting_dots = 3
        self.video_label.setPixmap(QPixmap())
        self.video_label.clear()
        self.video_label.setVisible(False)
        self.hud_layer.setVisible(False)
        self.tip_pill.setVisible(False)
        self.empty_title.setText("Starting camera…")
        self.empty_subtitle.setText(
            "Opening your local webcam and preparing sign recognition. Please wait…"
        )
        self.empty_start_btn.setText("⏳  Starting camera…")
        self.empty_start_btn.setEnabled(False)
        self.empty_start_btn.setObjectName("PrimaryBtn")
        self.empty_start_btn.style().unpolish(self.empty_start_btn)
        self.empty_start_btn.style().polish(self.empty_start_btn)
        self.empty_state.setVisible(True)
        self.empty_state.raise_()
        self._apply_border_state("idle", force=True)
        self._starting_timer.start()

    def set_idle(self, message: Optional[str] = None) -> None:
        self._starting_timer.stop()
        self._is_running = False
        self.video_label.setPixmap(QPixmap())
        self.video_label.clear()
        self.video_label.setVisible(False)
        self.hud_layer.setVisible(False)
        self.tip_pill.setVisible(False)
        self.hand_chip.setText("✋ Show hand")
        self.lip_chip.setText("👄 Lip-cue idle")
        self.empty_title.setText("Ready to translate your signs")
        if message:
            self.empty_subtitle.setText(message)
        else:
            self.empty_subtitle.setText(
                "Sit in good light, keep your hands inside the frame, and press Start Camera."
            )
        self.empty_start_btn.setText("▶  Start Camera")
        self.empty_start_btn.setEnabled(True)
        self.empty_start_btn.setObjectName("PrimaryBtn")
        self.empty_start_btn.style().unpolish(self.empty_start_btn)
        self.empty_start_btn.style().polish(self.empty_start_btn)
        self.empty_state.setVisible(True)
        self.empty_state.raise_()
        self._apply_border_state("idle", force=True)

    def set_running(self) -> None:
        self._starting_timer.stop()
        self._is_running = True
        self.empty_start_btn.setEnabled(True)
        self.video_label.setPixmap(QPixmap())
        self.video_label.setVisible(True)
        self.empty_state.setVisible(False)
        self.hud_layer.setVisible(True)
        self.hud_layer.raise_()
        self._apply_border_state("warn", force=True)
        self.update_live_status(
            hand_detected=False,
            lip_cue="Neutral",
            tip="Keep hand inside the frame",
            state="warn",
        )

    def set_error_state(self, message: str) -> None:
        self._starting_timer.stop()
        self._is_running = False
        self.empty_start_btn.setText("▶  Start Camera")
        self.empty_start_btn.setEnabled(True)
        self.video_label.setPixmap(QPixmap())
        self.video_label.clear()
        self.video_label.setVisible(False)
        self.empty_state.setVisible(True)
        self.empty_state.raise_()
        self.hud_layer.setVisible(True)
        self.hud_layer.raise_()
        self.empty_title.setText("Camera needs attention")
        self.empty_subtitle.setText(message)
        self.state_badge.setText("✕ Camera error")
        self.tip_pill.setVisible(False)
        self._apply_border_state("error", force=True)

    def update_live_status(
        self,
        hand_detected: bool,
        lip_cue: str,
        tip: str = "",
        state: str = "warn",
    ) -> None:
        """Update overlay status chips & semantic border efficiently (called from _on_frame)."""
        if not self._is_running:
            return

        t = self._tokens
        if hand_detected:
            self.hand_chip.setText("✋ Hand detected")
            self.hand_chip.setStyleSheet(
                f"background-color: {t.success_bg}; color: {t.success_text}; "
                f"border: 1px solid {t.success}; border-radius: 10px; "
                "padding: 5px 10px; font-weight: 700;"
            )
        else:
            self.hand_chip.setText("✋ Show hand")
            self.hand_chip.setStyleSheet(
                f"background-color: {t.surface_elevated}; color: {t.text_secondary}; "
                f"border: 1px solid {t.border}; border-radius: 10px; padding: 5px 10px; font-weight: 600;"
            )

        lip_active = bool(lip_cue and lip_cue not in ("Neutral", "—", "Idle", "None"))
        if lip_active:
            self.lip_chip.setText(f"👄 Lip-cue: {lip_cue}")
            self.lip_chip.setStyleSheet(
                f"background-color: {t.surface_elevated}; color: {t.text_primary}; "
                f"border: 1px solid {t.focus_ring}; border-radius: 10px; "
                "padding: 5px 10px; font-weight: 700;"
            )
        else:
            self.lip_chip.setText("👄 Lip-cue active" if lip_cue else "👄 Lip-cue idle")
            self.lip_chip.setStyleSheet(
                f"background-color: {t.surface_elevated}; color: {t.text_secondary}; "
                f"border: 1px solid {t.border}; border-radius: 10px; padding: 5px 10px; font-weight: 600;"
            )

        if tip:
            self.tip_pill.setText(f"💡 {tip}")
            tip_bg = "rgba(255, 255, 255, 235)" if t.name == "light" else "rgba(11, 17, 32, 215)"
            tip_border = f"1px solid {t.border_strong}"
            self.tip_pill.setStyleSheet(
                f"background-color: {tip_bg}; color: {t.text_primary}; "
                f"border: {tip_border}; border-radius: 12px; "
                "padding: 7px 14px; font-weight: 600;"
            )
            self.tip_pill.setVisible(True)
        else:
            self.tip_pill.setVisible(False)

        self._apply_border_state(state)

    def _apply_border_state(self, state: str, force: bool = False) -> None:
        if state == self._border_state and not force:
            return
        self._border_state = state
        t = self._tokens

        if state == "ready":
            border_color = t.success
            border_css = f"3px solid {border_color}"
            self.state_badge.setText("✓ Hand ready")
            badge_bg, badge_fg = t.success_bg, t.success_text
        elif state == "warn":
            border_color = t.warning
            border_css = f"3px solid {border_color}"
            self.state_badge.setText("⚠ Adjust framing")
            badge_bg, badge_fg = t.warning_bg, t.warning_text
        elif state == "error":
            border_color = t.danger
            border_css = f"3px solid {border_color}"
            self.state_badge.setText("✕ Camera error")
            badge_bg, badge_fg = t.danger_bg, t.danger_text
        else:
            border_color = t.border
            border_css = f"1px solid {t.border}"
            self.state_badge.setText("● Camera idle")
            badge_bg, badge_fg = t.surface_elevated, t.text_secondary

        self.setStyleSheet(
            f"QFrame#CameraSurface {{ background-color: {t.video_bg}; "
            f"border: {border_css}; border-radius: 12px; }}"
        )
        badge_border = border_color if state != "idle" else t.border
        self.state_badge.setStyleSheet(
            f"background-color: {badge_bg}; color: {badge_fg}; "
            f"border: 1px solid {badge_border}; "
            "border-radius: 10px; padding: 5px 10px; font-weight: 700;"
        )


class SignGuideDialog(QDialog):
    """Offline learning-aid popup showing how to sign a selected word or A-Z letter."""

    def __init__(
        self,
        label: str,
        english_phrase: str,
        hindi_phrase: str,
        on_practice: Optional[Callable[[str], None]] = None,
        accent: str = "#3B82F6",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"How to Sign: {label}")
        self.setMinimumWidth(420)
        self._label = label
        self._on_practice = on_practice

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(14)

        top = QHBoxLayout()
        top.setSpacing(16)
        emblem = QLabel()
        emblem.setPixmap(draw_gesture_emblem(label, 84, accent=accent))
        top.addWidget(emblem)

        title_col = QVBoxLayout()
        title_col.setSpacing(4)
        kind = "A-Z Fingerspelling Letter" if len(label) == 1 else "ISL Vocabulary Sign"
        kind_lbl = QLabel(kind)
        kind_lbl.setObjectName("MutedText")
        name_lbl = QLabel(label)
        name_lbl.setObjectName("SectionTitle")
        title_col.addWidget(kind_lbl)
        title_col.addWidget(name_lbl)
        top.addLayout(title_col, 1)
        layout.addLayout(top)

        tip_box = QFrame()
        tip_box.setObjectName("Card")
        tip_layout = QVBoxLayout(tip_box)
        tip_layout.setContentsMargins(12, 12, 12, 12)
        tip_head = QLabel("How to perform this sign")
        tip_head.setObjectName("SecondaryText")
        tip_body = QLabel(get_sign_tip(label))
        tip_body.setWordWrap(True)
        tip_layout.addWidget(tip_head)
        tip_layout.addWidget(tip_body)
        layout.addWidget(tip_box)

        phrase_box = QFrame()
        phrase_box.setObjectName("Card")
        phrase_layout = QVBoxLayout(phrase_box)
        phrase_layout.setContentsMargins(12, 12, 12, 12)
        phrase_layout.setSpacing(4)
        phrase_head = QLabel("Spoken output")
        phrase_head.setObjectName("SecondaryText")
        en_lbl = QLabel(f"English: {english_phrase}")
        en_lbl.setWordWrap(True)
        phrase_layout.addWidget(phrase_head)
        phrase_layout.addWidget(en_lbl)
        if hindi_phrase and hindi_phrase != english_phrase:
            hi_lbl = QLabel(f"Hindi: {hindi_phrase}")
            hi_lbl.setWordWrap(True)
            phrase_layout.addWidget(hi_lbl)
        layout.addWidget(phrase_box)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        if on_practice is not None and len(label) > 1:
            try_btn = QPushButton("🔊  Test Phrase & Speak")
            try_btn.setObjectName("PrimaryBtn")
            try_btn.clicked.connect(self._handle_practice)
            btn_row.addWidget(try_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

    def _handle_practice(self) -> None:
        if self._on_practice is not None:
            self._on_practice(self._label)
        self.accept()


class OnboardingOverlay(QFrame):
    """3-step first-run onboarding overlay for non-technical users."""

    completed = pyqtSignal()

    STEPS = [
        (
            "Step 1 of 3 · Sit in good light",
            "💡",
            "Face a window or room light so your hands and face are bright and clear. "
            "Everything runs 100% offline on your computer — no video is ever uploaded.",
        ),
        (
            "Step 2 of 3 · Keep hands in the frame",
            "✋",
            "Sit about an arm's length from your webcam. When the camera border turns green, "
            "SilentSpeak can see your hands clearly.",
        ),
        (
            "Step 3 of 3 · Press Start and sign",
            "🔊",
            "Click Start Camera (or press Space). Your signs appear in large text below "
            "and can be spoken aloud automatically.",
        ),
    ]

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._step = 0
        self.setObjectName("OnboardingBackdrop")
        self.setStyleSheet("QFrame#OnboardingBackdrop { background-color: rgba(7, 11, 20, 210); }")

        outer = QVBoxLayout(self)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        card = QFrame()
        card.setObjectName("OverlayDialogCard")
        card.setMaximumWidth(520)
        card.setMinimumWidth(420)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(24, 24, 24, 24)
        card_layout.setSpacing(16)

        self.icon_lbl = QLabel()
        self.icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.icon_lbl.setStyleSheet("font-size: 40px;")

        self.step_lbl = QLabel()
        self.step_lbl.setObjectName("SectionTitle")
        self.step_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.body_lbl = QLabel()
        self.body_lbl.setWordWrap(True)
        self.body_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.dots_lbl = QLabel()
        self.dots_lbl.setObjectName("SecondaryText")
        self.dots_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.skip_btn = QPushButton("Skip Guide")
        self.skip_btn.setObjectName("GhostBtn")
        self.skip_btn.setMinimumHeight(44)
        self.skip_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.skip_btn.setToolTip("Close guide (Shortcut: Esc)")
        self.skip_btn.clicked.connect(self._finish)

        self.back_btn = QPushButton("←  Back")
        self.back_btn.setMinimumHeight(44)
        self.back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.back_btn.setToolTip("Previous step (Shortcut: Left Arrow)")
        self.back_btn.clicked.connect(self._prev_step)

        self.next_btn = QPushButton("Next  →")
        self.next_btn.setObjectName("PrimaryBtn")
        self.next_btn.setMinimumHeight(44)
        self.next_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.next_btn.setToolTip("Next step (Shortcut: Right Arrow or Enter)")
        self.next_btn.clicked.connect(self._next_step)

        btn_row.addWidget(self.skip_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.back_btn)
        btn_row.addWidget(self.next_btn)

        card_layout.addWidget(self.icon_lbl)
        card_layout.addWidget(self.step_lbl)
        card_layout.addWidget(self.body_lbl)
        card_layout.addWidget(self.dots_lbl)
        card_layout.addLayout(btn_row)
        outer.addWidget(card)

        self.setTabOrder(self.skip_btn, self.back_btn)
        self.setTabOrder(self.back_btn, self.next_btn)

        self.reset_and_show()

    def apply_tokens(self, tokens: ThemeTokens) -> None:
        scrim = "rgba(15, 23, 42, 165)" if tokens.name == "light" else "rgba(7, 11, 20, 210)"
        self.setStyleSheet(f"QFrame#OnboardingBackdrop {{ background-color: {scrim}; }}")

    def reset_and_show(self) -> None:
        self._step = 0
        self._render_step()
        self.setVisible(True)
        self.raise_()
        self.next_btn.setFocus()

    def _render_step(self) -> None:
        title, icon, body = self.STEPS[self._step]
        self.icon_lbl.setText(icon)
        self.step_lbl.setText(title)
        self.body_lbl.setText(body)
        dots = "   ".join("●" if i == self._step else "○" for i in range(len(self.STEPS)))
        self.dots_lbl.setText(dots)
        self.back_btn.setVisible(self._step > 0)
        self.next_btn.setText("Get Started  ✓" if self._step == len(self.STEPS) - 1 else "Next  →")

    def _prev_step(self) -> None:
        if self._step > 0:
            self._step -= 1
            self._render_step()

    def _next_step(self) -> None:
        if self._step < len(self.STEPS) - 1:
            self._step += 1
            self._render_step()
        else:
            self._finish()

    def _finish(self) -> None:
        self.setVisible(False)
        self.completed.emit()

    def keyPressEvent(self, evt) -> None:  # type: ignore[override]
        key = evt.key()
        if key == Qt.Key.Key_Escape:
            self._finish()
            return
        if key in (Qt.Key.Key_Right, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._next_step()
            return
        if key == Qt.Key.Key_Left:
            self._prev_step()
            return
        super().keyPressEvent(evt)


class QuickSignLookupDialog(QDialog):
    """Phase 1 quick sign lookup modal opened by 'How to sign?' until Page 2 arrives."""

    def __init__(
        self,
        words: List[str],
        on_select_sign: Callable[[str], None],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("How to Sign — Quick Guide (40+ Words + A-Z)")
        self.setMinimumSize(560, 480)
        self._words = words
        self._on_select = on_select_sign
        self._buttons: list[tuple[str, QPushButton]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        title = QLabel("Choose any word or letter to see how to sign it")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("🔍  Search words (e.g. thank, hospital, hello)...")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._filter)
        layout.addWidget(self.search_edit)

        az_scroll = QScrollArea()
        az_scroll.setWidgetResizable(True)
        az_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        az_scroll.setFixedHeight(48)
        az_host = QWidget()
        az_row = QHBoxLayout(az_host)
        az_row.setContentsMargins(0, 2, 0, 2)
        az_row.setSpacing(6)
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            btn = QPushButton(ch)
            btn.setObjectName("LetterChip")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, c=ch: self._pick(c))
            az_row.addWidget(btn)
        az_scroll.setWidget(az_host)
        layout.addWidget(az_scroll)

        grid_scroll = QScrollArea()
        grid_scroll.setWidgetResizable(True)
        grid_host = QWidget()
        self.grid = QGridLayout(grid_host)
        self.grid.setContentsMargins(0, 0, 4, 0)
        self.grid.setSpacing(8)
        for w in words:
            btn = QPushButton(w)
            btn.setObjectName("VocabChip")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, word=w: self._pick(word))
            self._buttons.append((w, btn))
        grid_scroll.setWidget(grid_host)
        layout.addWidget(grid_scroll, 1)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)
        layout.addLayout(close_row)

        self._filter("")

    def _filter(self, query: str) -> None:
        q = query.strip().lower()
        while self.grid.count() > 0:
            self.grid.takeAt(0)
        idx = 0
        for w, btn in self._buttons:
            vis = (not q) or (q in w.lower())
            btn.setVisible(vis)
            if vis:
                self.grid.addWidget(btn, idx // 3, idx % 3)
                idx += 1

    def _pick(self, label: str) -> None:
        self._on_select(label)
