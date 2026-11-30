"""Design tokens, WCAG AA stylesheets, and offline ISL sign guides for SilentSpeak."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

_CHEVRON_SVG_PATH = (
    Path(__file__).resolve().parent / "assets" / "chevron_down.svg"
).as_posix()


@dataclass(frozen=True)
class ThemeTokens:
    """Semantic color and spacing tokens for SilentSpeak UI themes."""

    name: str
    background: str
    surface: str
    surface_elevated: str
    surface_interactive: str
    border: str
    border_strong: str
    primary: str
    primary_hover: str
    primary_text: str
    success: str
    success_bg: str
    success_text: str
    warning: str
    warning_bg: str
    warning_text: str
    danger: str
    danger_hover: str
    danger_bg: str
    danger_text: str
    text_primary: str
    text_secondary: str
    text_muted: str
    focus_ring: str
    video_bg: str


DARK_TOKENS = ThemeTokens(
    name="dark",
    background="#0B1120",
    surface="#131C31",
    surface_elevated="#1A2540",
    surface_interactive="#223052",
    border="#2B3A5A",
    border_strong="#3E527D",
    primary="#2563EB",
    primary_hover="#1D4ED8",
    primary_text="#FFFFFF",
    success="#22C55E",
    success_bg="#123524",
    success_text="#BBF7D0",
    warning="#F59E0B",
    warning_bg="#3B2506",
    warning_text="#FDE68A",
    danger="#DC2626",
    danger_hover="#B91C1C",
    danger_bg="#3F1219",
    danger_text="#FECACA",
    text_primary="#F8FAFC",
    text_secondary="#CBD5E1",
    text_muted="#94A3B8",
    focus_ring="#60A5FA",
    video_bg="#070B14",
)

HIGH_CONTRAST_TOKENS = ThemeTokens(
    name="high_contrast",
    background="#000000",
    surface="#111111",
    surface_elevated="#1A1A1A",
    surface_interactive="#262626",
    border="#71717A",
    border_strong="#A1A1AA",
    primary="#FACC15",
    primary_hover="#FDE047",
    primary_text="#000000",
    success="#22C55E",
    success_bg="#052E16",
    success_text="#DCFCE7",
    warning="#F59E0B",
    warning_bg="#2E2000",
    warning_text="#FEF08A",
    danger="#DC2626",
    danger_hover="#B91C1C",
    danger_bg="#3B0808",
    danger_text="#FEE2E2",
    text_primary="#FFFFFF",
    text_secondary="#FFFFFF",
    text_muted="#E4E4E7",
    focus_ring="#FACC15",
    video_bg="#000000",
)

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
    is_hc = tokens.name == "high_contrast"

    # High Contrast: borderless panels/cards separated by subtle fill + spacing;
    # interactive elements get a thin 1px border by default and 3px accent on hover/focus.
    card_border = "none" if is_hc else f"1px solid {tokens.border}"
    output_border = "none" if is_hc else f"1px solid {tokens.border_strong}"
    focus_w = "3px" if is_hc else "2px"
    sb_handle = "#71717A" if is_hc else tokens.border_strong
    sb_handle_hover = tokens.focus_ring if is_hc else tokens.text_muted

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
    QFrame#SignCard:hover, QFrame#SignCard:focus {{
        background-color: {tokens.surface_elevated};
        border: {focus_w} solid {tokens.focus_ring};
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
    QPushButton#CategoryPill:hover, QPushButton#CategoryPill:focus {{
        color: {tokens.text_primary};
        border: {focus_w} solid {tokens.focus_ring};
        padding: {"4px 12px" if is_hc else "5px 13px"};
    }}
    QPushButton#CategoryPill:checked {{
        background-color: {tokens.primary};
        color: {tokens.primary_text};
        border: 1px solid {tokens.primary};
        font-weight: 700;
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

    /* Top Status Badges (non-interactive status pills: no heavy border in HC, icon+text always) */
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
    QPushButton#AutoSpeakToggle:checked {{
        background-color: {tokens.primary if is_hc else tokens.success_bg};
        color: {tokens.primary_text if is_hc else tokens.success_text};
        border: 1px solid {tokens.primary if is_hc else tokens.success};
    }}
    QPushButton#AutoSpeakToggle:hover, QPushButton#AutoSpeakToggle:focus {{
        border: {focus_w} solid {tokens.focus_ring};
        padding: {"6px 12px" if is_hc else "7px 13px"};
    }}

    /* Interactive Buttons: 1px border default, 3px accent on hover/focus in High Contrast */
    QPushButton {{
        background-color: {tokens.surface_elevated};
        color: {tokens.text_primary};
        border: 1px solid {tokens.border};
        border-radius: 10px;
        padding: 8px 16px;
        min-height: 28px;
        font-size: {scale['body']}px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: {tokens.surface_interactive};
        border: {focus_w} solid {tokens.focus_ring};
        padding: {"6px 14px" if is_hc else "7px 15px"};
    }}
    QPushButton:pressed {{
        background-color: {tokens.border};
    }}
    QPushButton:checked {{
        background-color: {tokens.primary};
        color: {tokens.primary_text};
        border: 1px solid {tokens.primary};
    }}
    QPushButton:checked:hover {{
        background-color: {tokens.primary_hover};
        border: {focus_w} solid {tokens.text_primary if is_hc else tokens.focus_ring};
        padding: {"6px 14px" if is_hc else "7px 15px"};
    }}
    QPushButton:focus {{
        border: {focus_w} solid {tokens.focus_ring};
        padding: {"6px 14px" if is_hc else "7px 15px"};
    }}
    QPushButton:disabled {{
        opacity: 0.45;
        color: {tokens.text_muted};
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
        border: {focus_w} solid {tokens.text_primary if is_hc else tokens.focus_ring};
        padding: {"6px 14px" if is_hc else "7px 15px"};
    }}
    QPushButton#PrimaryBtn:focus {{
        border: {focus_w} solid {tokens.text_primary};
        padding: {"6px 14px" if is_hc else "7px 15px"};
    }}

    QPushButton#DangerBtn {{
        background-color: {tokens.danger};
        color: #FFFFFF;
        border: 1px solid {tokens.danger};
        min-height: 28px;
        padding: 8px 16px;
        font-weight: 700;
    }}
    QPushButton#DangerBtn:hover {{
        background-color: {tokens.danger_hover};
        border: {focus_w} solid {tokens.focus_ring};
        padding: {"6px 14px" if is_hc else "7px 15px"};
    }}
    QPushButton#DangerBtn:focus {{
        border: {focus_w} solid {tokens.focus_ring};
        padding: {"6px 14px" if is_hc else "7px 15px"};
    }}

    QPushButton#GhostBtn {{
        background-color: {tokens.surface_elevated if is_hc else "transparent"};
        color: {tokens.text_secondary};
        border: 1px solid {tokens.border};
        border-radius: 8px;
        padding: 6px 12px;
        min-height: 32px;
    }}
    QPushButton#GhostBtn:hover {{
        background-color: {tokens.surface_interactive};
        color: {tokens.text_primary};
        border: {focus_w} solid {tokens.focus_ring};
        padding: {"4px 10px" if is_hc else "5px 11px"};
    }}
    QPushButton#GhostBtn:focus {{
        border: {focus_w} solid {tokens.focus_ring};
        padding: {"4px 10px" if is_hc else "5px 11px"};
    }}
    QPushButton#GhostBtn:checked {{
        background-color: {tokens.primary};
        color: {tokens.primary_text};
        border: 1px solid {tokens.primary};
    }}

    QPushButton#CollapseHeader {{
        background-color: {tokens.surface_elevated if is_hc else "transparent"};
        border: {"1px solid " + tokens.border if is_hc else "none"};
        border-radius: 10px;
        text-align: left;
        padding: 10px 12px;
        min-height: 24px;
        font-weight: 700;
        color: {tokens.text_primary if is_hc else tokens.text_secondary};
    }}
    QPushButton#CollapseHeader:hover {{
        background-color: {tokens.surface_interactive};
        color: {tokens.text_primary};
        border: {focus_w} solid {tokens.focus_ring};
        padding: {"8px 10px" if is_hc else "9px 11px"};
    }}
    QPushButton#CollapseHeader:focus {{
        border: {focus_w} solid {tokens.focus_ring};
        padding: {"8px 10px" if is_hc else "9px 11px"};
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
        border: {focus_w} solid {tokens.focus_ring};
        padding: {"4px 8px" if is_hc else "5px 9px"};
    }}
    QPushButton#VocabChip:focus {{
        border: {focus_w} solid {tokens.focus_ring};
        padding: {"4px 8px" if is_hc else "5px 9px"};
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
        border: {focus_w} solid {tokens.focus_ring};
        padding: 2px;
    }}
    QPushButton#LetterChip:focus {{
        border: {focus_w} solid {tokens.focus_ring};
        padding: 2px;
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
    QPushButton#HistoryChip:hover, QPushButton#HistoryChip:focus {{
        background-color: {tokens.surface_interactive};
        color: {tokens.text_primary};
        border: {focus_w} solid {tokens.focus_ring};
        padding: {"4px 8px" if is_hc else "5px 9px"};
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
    QComboBox:hover, QLineEdit:hover, QSpinBox:hover,
    QComboBox:focus, QLineEdit:focus, QSpinBox:focus {{
        border: {focus_w} solid {tokens.focus_ring};
        padding: {"4px 8px" if is_hc else "5px 9px"};
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        border: none;
        width: 28px;
    }}
    QComboBox::down-arrow {{
        image: url({_CHEVRON_SVG_PATH});
        width: 12px;
        height: 12px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {tokens.surface_elevated};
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
    }}
    QCheckBox::indicator {{
        width: 22px;
        height: 22px;
        border-radius: 6px;
        border: 1px solid {tokens.border_strong};
        background-color: {tokens.surface_elevated};
    }}
    QCheckBox::indicator:hover, QCheckBox:focus::indicator {{
        border: {focus_w} solid {tokens.focus_ring};
    }}
    QCheckBox::indicator:checked {{
        background-color: {tokens.primary};
        border: 1px solid {tokens.primary};
    }}
    QCheckBox:focus {{
        color: {tokens.focus_ring};
    }}

    /* Sliders */
    QSlider::groove:horizontal {{
        height: 8px;
        background-color: {tokens.surface_elevated};
        border: 1px solid {tokens.border};
        border-radius: 4px;
    }}
    QSlider::sub-page:horizontal {{
        background-color: {tokens.primary};
        border-radius: 4px;
    }}
    QSlider::handle:horizontal {{
        background-color: {tokens.text_primary};
        border: 2px solid {tokens.primary};
        width: 20px;
        height: 20px;
        margin: -7px 0;
        border-radius: 10px;
    }}
    QSlider::handle:horizontal:hover, QSlider:focus::handle:horizontal {{
        background-color: {tokens.focus_ring};
        border: 3px solid {tokens.focus_ring};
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
    QTabBar::tab:hover, QTabBar::tab:focus {{
        border: {focus_w} solid {tokens.focus_ring};
        border-bottom: none;
        padding: {"8px 18px" if is_hc else "9px 19px"};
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
