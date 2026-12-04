"""Design tokens, WCAG AA stylesheets, and offline ISL sign guides for SilentSpeak."""

from dataclasses import dataclass
import sys
from typing import Dict

from silentspeak.paths import resource_path

_ASSETS_DIR = resource_path("silentspeak/assets")
_CHEVRON_SVG_PATH = (_ASSETS_DIR / "chevron_down.svg").as_posix()
_CHEVRON_DARK_SVG_PATH = (_ASSETS_DIR / "chevron_down_dark.svg").as_posix()
_CHEVRON_UP_SVG_PATH = (_ASSETS_DIR / "chevron_up.svg").as_posix()
_CHEVRON_UP_DARK_SVG_PATH = (_ASSETS_DIR / "chevron_up_dark.svg").as_posix()
_CHECK_WHITE_SVG_PATH = (_ASSETS_DIR / "check_white.svg").as_posix()


@dataclass(frozen=True)
class ThemeTokens:
    """Semantic color and spacing tokens for SilentSpeak UI themes."""

    name: str
    background: str
    surface: str
    surface_elevated: str
    surface_interactive: str
    surface_pressed: str
    border: str
    border_strong: str
    primary: str
    primary_hover: str
    primary_pressed: str
    primary_text: str
    success: str
    success_bg: str
    success_text: str
    warning: str
    warning_bg: str
    warning_text: str
    danger: str
    danger_hover: str
    danger_pressed: str
    danger_bg: str
    danger_text: str
    text_primary: str
    text_secondary: str
    text_muted: str
    disabled_bg: str
    disabled_text: str
    focus_ring: str
    video_bg: str


DARK_TOKENS = ThemeTokens(
    name="dark",
    background="#0B1120",
    surface="#131C31",
    surface_elevated="#1A2540",
    surface_interactive="#223052",
    surface_pressed="#2B3B5E",
    border="#334469",
    border_strong="#4B6294",
    primary="#2563EB",
    primary_hover="#1D4ED8",
    primary_pressed="#1E40AF",
    primary_text="#FFFFFF",
    success="#22C55E",
    success_bg="#123524",
    success_text="#BBF7D0",
    warning="#F59E0B",
    warning_bg="#3B2506",
    warning_text="#FDE68A",
    danger="#DC2626",
    danger_hover="#B91C1C",
    danger_pressed="#991B1B",
    danger_bg="#3F1219",
    danger_text="#FECACA",
    text_primary="#F8FAFC",
    text_secondary="#CBD5E1",
    text_muted="#94A3B8",
    disabled_bg="#151F34",
    disabled_text="#8B9BB4",
    focus_ring="#60A5FA",
    video_bg="#070B14",
)

LIGHT_TOKENS = ThemeTokens(
    name="light",
    background="#F1F5F9",
    surface="#FFFFFF",
    surface_elevated="#E2E8F0",
    surface_interactive="#CBD5E1",
    surface_pressed="#B8C5D6",
    border="#94A3B8",
    border_strong="#64748B",
    primary="#1D4ED8",
    primary_hover="#1E40AF",
    primary_pressed="#1E3A8A",
    primary_text="#FFFFFF",
    success="#15803D",
    success_bg="#DCFCE7",
    success_text="#14532D",
    warning="#B45309",
    warning_bg="#FEF3C7",
    warning_text="#78350F",
    danger="#B91C1C",
    danger_hover="#991B1B",
    danger_pressed="#7F1D1D",
    danger_bg="#FEE2E2",
    danger_text="#7F1D1D",
    text_primary="#0F172A",
    text_secondary="#334155",
    text_muted="#475569",
    disabled_bg="#E2E8F0",
    disabled_text="#475569",
    focus_ring="#1D4ED8",
    video_bg="#E2E8F0",
)


def detect_system_theme() -> str:
    """Detect OS light/dark preference offline (Windows Qt styleHints + winreg fallback)."""
    try:
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QGuiApplication

        app = QGuiApplication.instance()
        if app is not None:
            scheme = app.styleHints().colorScheme()
            if scheme == Qt.ColorScheme.Light:
                return "light"
            if scheme == Qt.ColorScheme.Dark:
                return "dark"
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            import winreg

            key_path = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as key:
                val, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
                return "light" if int(val) == 1 else "dark"
        except Exception:
            pass
    return "dark"


def resolve_theme_tokens(theme_choice: str) -> ThemeTokens:
    """Resolve 'Dark', 'Light', or 'System' into concrete ThemeTokens (default Dark)."""
    choice = (theme_choice or "Dark").strip()
    if choice == "Light":
        return LIGHT_TOKENS
    if choice == "System":
        return LIGHT_TOKENS if detect_system_theme() == "light" else DARK_TOKENS
    return DARK_TOKENS


# Typography scale: 12 / 14 / 16 / 20 / 28 / 36
TEXT_SCALES: Dict[str, Dict[str, int]] = {
    "Small": {"caption": 11, "body": 12, "subhead": 14, "title": 17, "hero": 24},
    "Normal": {"caption": 12, "body": 14, "subhead": 16, "title": 20, "hero": 28},
    "Large": {"caption": 15, "body": 18, "subhead": 20, "title": 25, "hero": 35},
    "Extra Large": {"caption": 14, "body": 16, "subhead": 20, "title": 24, "hero": 36},
}

_PRESET_NAME_TO_PCT = {"Small": 85, "Normal": 100, "Large": 125, "Extra Large": 130}


def compute_scaled_typography(text_scale: int | str = 100) -> Dict[str, int]:
    """Scale base typography (12/14/16/20/28) by 80-200% with readable minimum floors."""
    if isinstance(text_scale, str):
        pct = _PRESET_NAME_TO_PCT.get(text_scale, 100)
    else:
        pct = int(text_scale)
    pct = max(80, min(200, pct))
    factor = pct / 100.0
    return {
        "caption": max(11, int(round(12 * factor))),
        "body": max(12, int(round(14 * factor))),
        "subhead": max(14, int(round(16 * factor))),
        "title": max(17, int(round(20 * factor))),
        "hero": max(24, int(round(28 * factor))),
    }


def build_stylesheet(tokens: ThemeTokens, text_scale: int | str = 100) -> str:
    """Build complete offline QSS stylesheet from design tokens and global scale factor."""
    scale = compute_scaled_typography(text_scale)
    card_border = f"1px solid {tokens.border}"
    output_border = f"1px solid {tokens.border_strong}"
    sb_handle = tokens.border_strong
    sb_handle_hover = tokens.text_muted
    chevron_path = _CHEVRON_DARK_SVG_PATH if tokens.name == "light" else _CHEVRON_SVG_PATH
    chevron_up_path = (
        _CHEVRON_UP_DARK_SVG_PATH if tokens.name == "light" else _CHEVRON_UP_SVG_PATH
    )

    return f"""
    QMainWindow, QWidget {{
        background-color: {tokens.background};
        color: {tokens.text_primary};
        font-family: "Segoe UI", "Inter", sans-serif;
        font-size: {scale['body']}px;
    }}

    /* Cards and Containers (12px radius, subtle filled surface) */
    QFrame#Card, QGroupBox {{
        background-color: {tokens.surface};
        border: {card_border};
        border-radius: 12px;
    }}
    QGroupBox {{
        margin-top: 12px;
        padding: 16px 12px 12px 12px;
        font-weight: 600;
        color: {tokens.text_secondary};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 14px;
        padding: 0 8px;
        background-color: {tokens.surface};
    }}

    QFrame#OutputCard {{
        background-color: {tokens.surface};
        border: {output_border};
        border-radius: 12px;
    }}

    QFrame#CollapsibleCard {{
        background-color: {tokens.surface};
        border: {card_border};
        border-radius: 12px;
    }}

    QFrame#OverlayDialogCard {{
        background-color: {tokens.surface_elevated};
        border: {card_border};
        border-radius: 12px;
    }}
    QFrame#SignCard {{
        background-color: {tokens.surface};
        border: 1px solid {tokens.border};
        border-radius: 12px;
    }}
    QFrame#SignCard:hover, QFrame#SignCard[kbFocus="true"]:focus {{
        background-color: {tokens.surface_elevated};
        border: 2px solid {tokens.focus_ring};
    }}
    QFrame#SignCard[activeMatch="true"] {{
        background-color: {tokens.surface_elevated};
        border: 2px solid {tokens.primary};
    }}
    QFrame#LiveSignTile {{
        background-color: {tokens.surface_elevated};
        border: 1px solid {tokens.border};
        border-radius: 10px;
    }}
    QFrame#LiveSignTile:hover {{
        border: 1px solid {tokens.focus_ring};
    }}
    QFrame#LiveSignTile[activeMatch="true"] {{
        background-color: {tokens.surface_interactive};
        border: 2px solid {tokens.primary};
    }}
    QFrame#SignMediaBox {{
        background-color: {tokens.surface_elevated};
        border: {card_border};
        border-radius: 10px;
    }}
    QFrame#MetricTile {{
        background-color: {tokens.surface_elevated};
        border: {card_border};
        border-radius: 10px;
    }}
    QLabel#SignCardTitle {{
        font-size: {scale['subhead']}px;
        font-weight: 700;
        color: {tokens.text_primary};
    }}
    QPushButton#CategoryPill {{
        background-color: {tokens.surface_elevated};
        color: {tokens.text_secondary};
        border: 1px solid {tokens.border};
        border-radius: 10px;
        padding: 6px 14px;
        min-height: 32px;
        font-size: {scale['caption']}px;
        font-weight: 600;
    }}
    QPushButton#CategoryPill:hover {{
        background-color: {tokens.surface_interactive};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border_strong};
    }}
    QPushButton#CategoryPill:pressed {{
        background-color: {tokens.surface_pressed};
        color: {tokens.text_primary};
    }}
    QPushButton#CategoryPill[kbFocus="true"]:focus {{
        color: {tokens.text_primary};
        border: 2px solid {tokens.focus_ring};
        padding: 5px 13px;
    }}
    QPushButton#CategoryPill:checked {{
        background-color: {tokens.primary};
        color: {tokens.primary_text};
        border: 1px solid {tokens.primary};
        font-weight: 700;
    }}
    QPushButton#CategoryPill:checked:hover {{
        background-color: {tokens.primary_hover};
        color: {tokens.primary_text};
    }}
    QPushButton#CategoryPill:checked:pressed {{
        background-color: {tokens.primary_pressed};
        color: {tokens.primary_text};
    }}

    /* Typography Helpers */
    QLabel {{
        background-color: transparent;
        color: {tokens.text_primary};
    }}
    QLabel#SectionTitle {{
        font-size: {scale['subhead']}px;
        font-weight: 700;
        color: {tokens.text_primary};
    }}
    QLabel#MetricValue {{
        font-size: {scale['title']}px;
        font-weight: 700;
        color: {tokens.text_primary};
    }}
    QLabel#SecondaryText {{
        font-size: {scale['caption']}px;
        color: {tokens.text_secondary};
    }}
    QLabel#MutedText {{
        font-size: {scale['caption']}px;
        color: {tokens.text_muted};
    }}
    QLabel#HeroSentence {{
        font-size: {scale['hero']}px;
        font-weight: 700;
        color: {tokens.text_primary};
        padding: 4px 0px;
    }}
    QLabel#DetectedSignLine {{
        font-size: {scale['subhead']}px;
        font-weight: 600;
        color: {tokens.text_secondary};
    }}
    QLabel:disabled,
    QLabel#SectionTitle:disabled,
    QLabel#MetricValue:disabled,
    QLabel#SecondaryText:disabled,
    QLabel#MutedText:disabled {{
        color: {tokens.disabled_text};
    }}

    /* Top Status Badges (icon + text always) */
    QLabel#OfflineBadgeIdle {{
        background-color: {tokens.surface};
        color: {tokens.text_secondary};
        border: {card_border};
        border-radius: 12px;
        padding: 6px 12px;
        font-size: {scale['caption']}px;
        font-weight: 600;
    }}
    QLabel#OfflineBadgeActive {{
        background-color: {tokens.success_bg};
        color: {tokens.success_text};
        border: 1px solid {tokens.success};
        border-radius: 12px;
        padding: 6px 12px;
        font-size: {scale['caption']}px;
        font-weight: 700;
    }}
    QLabel#AlertBanner {{
        background-color: {tokens.warning_bg};
        color: {tokens.warning_text};
        border: 1px solid {tokens.warning};
        border-radius: 12px;
        padding: 6px 12px;
        font-size: {scale['caption']}px;
        font-weight: 600;
    }}
    QLabel#TipBanner {{
        background-color: {tokens.surface_elevated};
        color: {tokens.text_secondary};
        border: {card_border};
        border-radius: 12px;
        padding: 6px 12px;
        font-size: {scale['caption']}px;
        font-weight: 600;
    }}
    QPushButton#AutoSpeakToggle {{
        background-color: {tokens.surface_elevated};
        color: {tokens.text_secondary};
        border: 1px solid {tokens.border};
        border-radius: 10px;
        padding: 8px 14px;
        min-height: 28px;
        font-weight: 700;
        text-align: left;
    }}
    QPushButton#AutoSpeakToggle:hover {{
        background-color: {tokens.surface_interactive};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border_strong};
    }}
    QPushButton#AutoSpeakToggle:pressed {{
        background-color: {tokens.surface_pressed};
        color: {tokens.text_primary};
    }}
    QPushButton#AutoSpeakToggle:checked {{
        background-color: {tokens.success_bg};
        color: {tokens.success_text};
        border: 1px solid {tokens.success};
    }}
    QPushButton#AutoSpeakToggle:checked:hover {{
        background-color: {tokens.success_bg};
        color: {tokens.success_text};
        border: 2px solid {tokens.success};
        padding: 7px 13px;
    }}
    QPushButton#AutoSpeakToggle[kbFocus="true"]:focus {{
        border: 2px solid {tokens.focus_ring};
        padding: 7px 13px;
    }}

    /* Interactive Buttons: normal, hover, pressed, checked, disabled, keyboard-focus */
    QPushButton {{
        background-color: {tokens.surface_elevated};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border};
        border-radius: 10px;
        padding: 8px 16px;
        min-height: 28px;
        font-size: {scale['body']}px;
        font-weight: 600;
        outline: none;
    }}
    QPushButton:hover {{
        background-color: {tokens.surface_interactive};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border_strong};
    }}
    QPushButton:pressed {{
        background-color: {tokens.surface_pressed};
        color: {tokens.text_primary};
    }}
    QPushButton:checked {{
        background-color: {tokens.primary};
        color: {tokens.primary_text};
        border: 1px solid {tokens.primary};
    }}
    QPushButton:checked:hover {{
        background-color: {tokens.primary_hover};
        color: {tokens.primary_text};
        border: 1px solid {tokens.primary_hover};
    }}
    QPushButton:checked:pressed {{
        background-color: {tokens.primary_pressed};
        color: {tokens.primary_text};
    }}
    QPushButton[kbFocus="true"]:focus {{
        border: 2px solid {tokens.focus_ring};
        padding: 7px 15px;
    }}
    QPushButton:disabled {{
        background-color: {tokens.disabled_bg};
        color: {tokens.disabled_text};
        border: 1px solid {tokens.border};
    }}

    QPushButton#PrimaryBtn {{
        background-color: {tokens.primary};
        color: {tokens.primary_text};
        border: 1px solid {tokens.primary};
        min-height: 28px;
        padding: 8px 16px;
        font-weight: 700;
    }}
    QPushButton#PrimaryBtn:hover {{
        background-color: {tokens.primary_hover};
        color: {tokens.primary_text};
        border: 1px solid {tokens.primary_hover};
    }}
    QPushButton#PrimaryBtn:pressed {{
        background-color: {tokens.primary_pressed};
        color: {tokens.primary_text};
    }}
    QPushButton#PrimaryBtn[kbFocus="true"]:focus {{
        border: 2px solid {tokens.text_primary};
        padding: 7px 15px;
    }}
    QPushButton#PrimaryBtn:disabled {{
        background-color: {tokens.disabled_bg};
        color: {tokens.disabled_text};
        border: 1px solid {tokens.border};
    }}

    QPushButton#DangerBtn {{
        background-color: {tokens.danger};
        color: {tokens.primary_text};
        border: 1px solid {tokens.danger};
        min-height: 28px;
        padding: 8px 16px;
        font-weight: 700;
    }}
    QPushButton#DangerBtn:hover {{
        background-color: {tokens.danger_hover};
        color: {tokens.primary_text};
        border: 1px solid {tokens.danger_hover};
    }}
    QPushButton#DangerBtn:pressed {{
        background-color: {tokens.danger_pressed};
        color: {tokens.primary_text};
    }}
    QPushButton#DangerBtn[kbFocus="true"]:focus {{
        border: 2px solid {tokens.text_primary};
        padding: 7px 15px;
    }}
    QPushButton#DangerBtn:disabled {{
        background-color: {tokens.disabled_bg};
        color: {tokens.disabled_text};
        border: 1px solid {tokens.border};
    }}

    QPushButton#GhostBtn, QPushButton#IconGhostBtn {{
        background-color: {tokens.surface};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border_strong};
        border-radius: 8px;
        padding: 6px 12px;
        min-height: 32px;
    }}
    QPushButton#IconGhostBtn {{
        font-size: {scale['title']}px;
        font-weight: 700;
        padding: 4px 10px;
    }}
    QPushButton#GhostBtn:hover, QPushButton#IconGhostBtn:hover {{
        background-color: {tokens.surface_interactive};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border_strong};
    }}
    QPushButton#GhostBtn:pressed, QPushButton#IconGhostBtn:pressed {{
        background-color: {tokens.surface_pressed};
        color: {tokens.text_primary};
    }}
    QPushButton#GhostBtn[kbFocus="true"]:focus {{
        border: 2px solid {tokens.focus_ring};
        padding: 5px 11px;
    }}
    QPushButton#IconGhostBtn[kbFocus="true"]:focus {{
        border: 2px solid {tokens.focus_ring};
        padding: 3px 9px;
    }}
    QPushButton#GhostBtn:checked, QPushButton#IconGhostBtn:checked {{
        background-color: {tokens.primary};
        color: {tokens.primary_text};
        border: 1px solid {tokens.primary};
    }}
    QPushButton#GhostBtn:disabled, QPushButton#IconGhostBtn:disabled {{
        background-color: {tokens.disabled_bg};
        color: {tokens.disabled_text};
        border: 1px solid {tokens.border};
    }}

    QPushButton#CompactBtn {{
        background-color: {tokens.surface_elevated};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border};
        border-radius: 8px;
        padding: 5px 10px;
        min-height: 24px;
        font-size: {scale['body']}px;
        font-weight: 600;
        outline: none;
    }}
    QPushButton#CompactBtn:hover {{
        background-color: {tokens.surface_interactive};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border_strong};
    }}
    QPushButton#CompactBtn:pressed {{
        background-color: {tokens.surface_pressed};
        color: {tokens.text_primary};
    }}
    QPushButton#CompactBtn:checked {{
        background-color: {tokens.primary};
        color: {tokens.primary_text};
        border: 1px solid {tokens.primary};
        font-weight: 700;
    }}
    QPushButton#CompactBtn:checked:hover {{
        background-color: {tokens.primary_hover};
        color: {tokens.primary_text};
    }}
    QPushButton#CompactBtn:checked:pressed {{
        background-color: {tokens.primary_pressed};
        color: {tokens.primary_text};
    }}
    QPushButton#CompactBtn[kbFocus="true"]:focus {{
        border: 2px solid {tokens.focus_ring};
        padding: 4px 9px;
    }}
    QPushButton#CompactBtn:disabled {{
        background-color: {tokens.disabled_bg};
        color: {tokens.disabled_text};
        border: 1px solid {tokens.border};
    }}

    QPushButton#CollapseHeader {{
        background-color: transparent;
        border: none;
        border-radius: 10px;
        text-align: left;
        padding: 10px 12px;
        min-height: 24px;
        font-weight: 700;
        color: {tokens.text_secondary};
    }}
    QPushButton#CollapseHeader:hover {{
        background-color: {tokens.surface_interactive};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border_strong};
        padding: 9px 11px;
    }}
    QPushButton#CollapseHeader:pressed {{
        background-color: {tokens.surface_pressed};
        color: {tokens.text_primary};
    }}
    QPushButton#CollapseHeader[kbFocus="true"]:focus {{
        border: 2px solid {tokens.focus_ring};
        padding: 8px 10px;
    }}

    QPushButton#VocabChip {{
        background-color: {tokens.surface_elevated};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border};
        border-radius: 8px;
        padding: 6px 10px;
        min-height: 28px;
        font-size: {scale['caption']}px;
        font-weight: 600;
        text-align: left;
    }}
    QPushButton#VocabChip:hover {{
        background-color: {tokens.surface_interactive};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border_strong};
    }}
    QPushButton#VocabChip:pressed {{
        background-color: {tokens.surface_pressed};
        color: {tokens.text_primary};
    }}
    QPushButton#VocabChip[kbFocus="true"]:focus {{
        border: 2px solid {tokens.focus_ring};
        padding: 5px 9px;
    }}

    QPushButton#LetterChip {{
        background-color: {tokens.surface_elevated};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border};
        border-radius: 8px;
        padding: 4px;
        min-width: 34px;
        min-height: 34px;
        font-size: {scale['caption']}px;
        font-weight: 700;
    }}
    QPushButton#LetterChip:hover {{
        background-color: {tokens.primary};
        color: {tokens.primary_text};
        border: 1px solid {tokens.primary};
    }}
    QPushButton#LetterChip:pressed {{
        background-color: {tokens.primary_pressed};
        color: {tokens.primary_text};
    }}
    QPushButton#LetterChip[kbFocus="true"]:focus {{
        border: 2px solid {tokens.focus_ring};
        padding: 3px;
    }}

    QPushButton#HistoryChip {{
        background-color: {tokens.surface_elevated};
        color: {tokens.text_secondary};
        border: 1px solid {tokens.border};
        border-radius: 8px;
        padding: 6px 10px;
        min-height: 22px;
        font-size: {scale['caption']}px;
        font-weight: 500;
        text-align: left;
    }}
    QPushButton#HistoryChip:hover {{
        background-color: {tokens.surface_interactive};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border_strong};
    }}
    QPushButton#HistoryChip:pressed {{
        background-color: {tokens.surface_pressed};
        color: {tokens.text_primary};
    }}
    QPushButton#HistoryChip[kbFocus="true"]:focus {{
        background-color: {tokens.surface_interactive};
        color: {tokens.text_primary};
        border: 2px solid {tokens.focus_ring};
        padding: 5px 9px;
    }}

    /* Interactive Inputs & Dropdowns */
    QComboBox, QLineEdit, QSpinBox {{
        background-color: {tokens.surface_elevated};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border};
        border-radius: 8px;
        padding: 6px 10px;
        min-height: 28px;
        font-size: {scale['body']}px;
    }}
    QSpinBox {{
        padding: 6px 36px 6px 10px;
        min-height: 30px;
    }}
    QComboBox:hover, QLineEdit:hover, QSpinBox:hover {{
        border: 1px solid {tokens.border_strong};
    }}
    QComboBox:focus, QLineEdit:focus, QSpinBox:focus,
    QComboBox[kbFocus="true"]:focus, QLineEdit[kbFocus="true"]:focus, QSpinBox[kbFocus="true"]:focus {{
        border: 2px solid {tokens.focus_ring};
        padding: 5px 9px;
    }}
    QSpinBox:focus, QSpinBox[kbFocus="true"]:focus {{
        padding: 5px 35px 5px 9px;
    }}
    QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled {{
        background-color: {tokens.disabled_bg};
        color: {tokens.disabled_text};
        border: 1px solid {tokens.border};
    }}
    QSpinBox::up-button, QSpinBox::down-button {{
        subcontrol-origin: border;
        width: 28px;
        background-color: {tokens.surface_interactive};
        border-left: 1px solid {tokens.border};
    }}
    QSpinBox::up-button {{
        subcontrol-position: top right;
        border-top-right-radius: 7px;
        border-bottom: 1px solid {tokens.border};
    }}
    QSpinBox::down-button {{
        subcontrol-position: bottom right;
        border-bottom-right-radius: 7px;
    }}
    QSpinBox::up-button:hover, QSpinBox::down-button:hover {{
        background-color: {tokens.surface_pressed};
    }}
    QSpinBox::up-button:pressed, QSpinBox::down-button:pressed {{
        background-color: {tokens.border_strong};
    }}
    QSpinBox::up-arrow {{
        image: url({chevron_up_path});
        width: 12px;
        height: 12px;
    }}
    QSpinBox::down-arrow {{
        image: url({chevron_path});
        width: 12px;
        height: 12px;
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        border: none;
        width: 28px;
    }}
    QComboBox::down-arrow {{
        image: url({chevron_path});
        width: 12px;
        height: 12px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {tokens.surface};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border_strong};
        selection-background-color: {tokens.primary};
        selection-color: {tokens.primary_text};
    }}

    /* Checkboxes */
    QCheckBox {{
        spacing: 10px;
        color: {tokens.text_primary};
        font-size: {scale['body']}px;
        font-weight: 600;
        padding: 4px 0px;
        outline: none;
    }}
    QCheckBox::indicator {{
        width: 22px;
        height: 22px;
        border-radius: 6px;
        border: 1px solid {tokens.border_strong};
        background-color: {tokens.surface_elevated};
    }}
    QCheckBox::indicator:hover {{
        border: 1px solid {tokens.focus_ring};
    }}
    QCheckBox[kbFocus="true"]:focus::indicator {{
        border: 2px solid {tokens.focus_ring};
    }}
    QCheckBox::indicator:checked {{
        image: url({_CHECK_WHITE_SVG_PATH});
        background-color: {tokens.primary};
        border: 1px solid {tokens.primary};
    }}
    QCheckBox[kbFocus="true"]:focus {{
        color: {tokens.focus_ring};
    }}
    QCheckBox:disabled {{
        color: {tokens.disabled_text};
    }}

    /* Sliders: slim 6px groove, primary fill, clean 18px round handle */
    QSlider {{
        min-height: 24px;
    }}
    QSlider::groove:horizontal {{
        height: 6px;
        background-color: {tokens.surface_elevated};
        border: 1px solid {tokens.border};
        border-radius: 3px;
    }}
    QSlider::sub-page:horizontal {{
        height: 6px;
        background-color: {tokens.primary};
        border: 1px solid {tokens.primary};
        border-radius: 3px;
    }}
    QSlider::add-page:horizontal {{
        height: 6px;
        background-color: {tokens.surface_elevated};
        border: 1px solid {tokens.border};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        background-color: {tokens.surface};
        border: 2px solid {tokens.primary};
        width: 14px;
        height: 14px;
        margin: -7px 0;
        border-radius: 9px;
    }}
    QSlider::handle:horizontal:hover {{
        background-color: {tokens.primary_hover};
        border: 2px solid {tokens.primary_hover};
    }}
    QSlider[kbFocus="true"]:focus::handle:horizontal {{
        background-color: {tokens.focus_ring};
        border: 2px solid {tokens.focus_ring};
    }}

    /* Progress Bar */
    QProgressBar {{
        background-color: {tokens.surface_elevated};
        border: 1px solid {tokens.border};
        border-radius: 6px;
        text-align: center;
        color: {tokens.text_primary};
        font-size: {scale['caption']}px;
        font-weight: 600;
        min-height: 18px;
    }}
    QProgressBar::chunk {{
        background-color: {tokens.primary};
        border-radius: 5px;
    }}

    /* Tabs */
    QTabWidget::pane {{
        border: none;
        background-color: {tokens.background};
    }}
    QTabBar::tab {{
        background-color: {tokens.surface};
        color: {tokens.text_secondary};
        border: 1px solid {tokens.border};
        border-bottom: none;
        padding: 10px 20px;
        margin-right: 6px;
        border-top-left-radius: 10px;
        border-top-right-radius: 10px;
        font-weight: 600;
    }}
    QTabBar::tab:hover {{
        color: {tokens.text_primary};
        border: 1px solid {tokens.border_strong};
        border-bottom: none;
    }}
    QTabBar::tab[kbFocus="true"]:focus {{
        border: 2px solid {tokens.focus_ring};
        border-bottom: none;
        padding: 9px 19px;
    }}
    QTabBar::tab:selected {{
        background-color: {tokens.primary};
        color: {tokens.primary_text};
        border-color: {tokens.primary};
        font-weight: 700;
    }}

    /* Slim Solid Scrollbars (explicitly clear add-line/sub-line/add-page/sub-page) */
    QScrollArea {{
        background-color: transparent;
        border: none;
    }}
    QScrollBar:vertical {{
        background-color: transparent;
        width: 8px;
        margin: 0px;
        border: none;
    }}
    QScrollBar::handle:vertical {{
        background-color: {sb_handle};
        border: none;
        border-radius: 4px;
        min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{
        background-color: {sb_handle_hover};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
        border: none;
        background: none;
    }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: transparent;
        border: none;
    }}
    QScrollBar:horizontal {{
        background-color: transparent;
        height: 8px;
        margin: 0px;
        border: none;
    }}
    QScrollBar::handle:horizontal {{
        background-color: {sb_handle};
        border: none;
        border-radius: 4px;
        min-width: 28px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background-color: {sb_handle_hover};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
        border: none;
        background: none;
    }}
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: transparent;
        border: none;
    }}

    QListWidget {{
        background-color: {tokens.surface_elevated};
        border: 1px solid {tokens.border};
        border-radius: 8px;
        padding: 4px;
        color: {tokens.text_primary};
    }}
    QToolTip {{
        background-color: {tokens.surface_elevated};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border_strong};
        padding: 6px 10px;
        border-radius: 6px;
        font-size: {scale['caption']}px;
    }}
    """


ISL_SIGN_TIPS: Dict[str, str] = {
    "Hello": "Raise an open palm near your shoulder or forehead and wave gently side to side.",
    "How are you": "Point both thumbs up in front of your chest, then move hands slightly forward.",
    "Alright": "Hold your dominant hand with thumb and index tip joined in an 'O', fingers fanned.",
    "Good Morning": "Sweep one flat palm upward from your chin while raising your hand like sunrise.",
    "Good afternoon": "Hold your flat hand at chest height, palm down, and arc forward gently.",
    "Good evening": "Lower a flat hand from eye level toward chest level to show sunset.",
    "Good night": "Cross both relaxed hands downward across your chest as if closing the day.",
    "Thank you": (
        "Touch your chin lightly with flat fingertips and move your hand forward toward the listener."
    ),
    "Pleased": "Place a flat hand gently over your chest and move it in a small slow circle.",
    "Hospital": "Trace a small '+' cross sign with two fingers on your upper arm or in front of you.",
    "Bank": "Cup one hand and tap the other hand cleanly to represent holding/depositing money.",
    "Location": "Point index finger down and tap lightly twice in front of your chest.",
    "City": "Touch fingertips of both hands together like rooftops and alternate small taps.",
    "House": "Touch fingertips of both flat hands together at an angle to form a roof peak.",
    "Court": "Hold both hands like balanced scales and tilt them gently up and down.",
    "Ground": "Sweep both flat palms down and outward at waist level.",
    "India": "Touch the center of your forehead lightly with your index fingertip.",
    "Library": "Hold palms side by side like an open book and sweep one hand horizontally.",
    "Market": "Move cupped hands outward as if showing goods on a stall.",
    "Office": "Form a square box shape with both flat hands in front of your torso.",
    "Park": "Spread fingers of one hand like a tree and move the other hand gently around it.",
    "Restaurant": "Bring pinched fingertips toward your mouth twice (eating gesture).",
    "School": "Clap flat palms lightly together twice in front of your chest.",
    "Store or Shop": (
        "Extend one palm forward and move the other hand upward as if handing an item."
    ),
    "Street or Road": "Hold both flat palms parallel and move them straight forward away from you.",
    "Temple": "Bring both palms together cleanly at chest height in a Namaste posture.",
    "Train Station": "Slide two fingers of one hand forward along the back of your other hand.",
    "University": "Touch your forehead with an open hand and lift slightly upward.",
    "I": "Point your index finger cleanly toward the center of your own chest.",
    "you": "Point your index finger forward toward the person you are addressing.",
    "he": "Point slightly to the side at shoulder height with a clear steady hand.",
    "she": "Point slightly to the other side near cheek/shoulder level.",
    "it": "Point downward slightly to one side toward an object.",
    "we": "Arc your index finger from your left shoulder across to your right shoulder.",
    "you (plural)": "Sweep your pointing finger horizontally from left to right in front of you.",
    "they": "Sweep an open hand horizontally outward to indicate a group.",
    "Bye": "Open and close your raised palm gently in a waving motion.",
}


def get_sign_tip(label: str) -> str:
    """Return a plain-language offline signing hint for a word or A-Z letter."""
    if len(label) == 1 and label.isalpha():
        return (
            f"Fingerspell letter '{label.upper()}': hold your hand steady in the center "
            "of the frame with good lighting for 1 second."
        )
    if label in ISL_SIGN_TIPS:
        return ISL_SIGN_TIPS[label]
    for key, tip in ISL_SIGN_TIPS.items():
        if key.lower() == label.lower():
            return tip
    return (
        f"Perform the '{label}' gesture clearly inside the camera frame at chest-to-shoulder height."
    )
