"""Offline Sign Directory page: manifest loader, lazy media preview, cards, and detail view."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QEvent, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QMovie, QPainter, QPen, QPixmap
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
    QVBoxLayout,
    QWidget,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
DEFAULT_CATEGORIES = (
    "All",
    "Greetings",
    "Bank",
    "Hospital",
    "Court",
    "Places & Daily",
    "A-Z",
)

# Upper-body pose (0..8) and standard 21-landmark hand edges for 51-landmark sequences
_POSE_EDGES = (
    (1, 2), (1, 7), (2, 8), (7, 8),
    (1, 3), (3, 5), (2, 4), (4, 6),
)
_HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


@dataclass
class SignDirectoryEntry:
    """Single trained model class entry loaded from data/sign_directory/manifest.json."""

    word: str
    category: str
    situations: list[str] = field(default_factory=lambda: ["General"])
    media_rel: str = ""
    media_path: Optional[Path] = None
    instruction: str = ""
    related: list[str] = field(default_factory=list)
    entry_id: str = ""
    class_name: str = ""
    display_name: str = ""
    model_type: str = ""
    class_index: int = -1
    thumbnail_rel: str = ""
    thumbnail_path: Optional[Path] = None
    sample_count: int = 0
    source_sample: str = ""

    def __post_init__(self) -> None:
        if not self.class_name:
            self.class_name = self.word
        if not self.model_type:
            self.model_type = "static" if self.category == "A-Z" else "dynamic"
        if not self.display_name:
            if self.model_type == "static":
                self.display_name = f"Letter {self.word.upper()}"
            elif self.word == "I":
                self.display_name = "I (Pronoun)"
            else:
                self.display_name = self.word[:1].upper() + self.word[1:]
        if not self.entry_id:
            prefix = "alpha" if self.model_type == "static" else "word"
            self.entry_id = f"{prefix}:{self.class_name}"
        if self.thumbnail_path is None and self.media_path is not None:
            if self.media_path.suffix.lower() in IMAGE_EXTS:
                self.thumbnail_path = self.media_path

    @property
    def has_media(self) -> bool:
        return (self.media_path is not None and self.media_path.is_file()) or (
            self.thumbnail_path is not None and self.thumbnail_path.is_file()
        )

    @property
    def preview_image_path(self) -> Optional[Path]:
        if self.thumbnail_path is not None and self.thumbnail_path.is_file():
            return self.thumbnail_path
        if (
            self.media_path is not None
            and self.media_path.is_file()
            and self.media_path.suffix.lower() in IMAGE_EXTS
        ):
            return self.media_path
        return None


def build_thumbnail_cache(entries: list[SignDirectoryEntry]) -> dict[Path, QPixmap]:
    """Load and cache all resting sign preview pixmaps once on startup/reload."""
    cache: dict[Path, QPixmap] = {}
    for entry in entries:
        img_path = entry.preview_image_path
        if img_path is not None and img_path not in cache:
            pix = QPixmap(str(img_path))
            if not pix.isNull():
                cache[img_path] = pix
    return cache


def _fallback_entries_from_vocab(vocab_path: Optional[Path]) -> list[SignDirectoryEntry]:
    """Generate clean placeholder entries from vocabulary.json if manifest is unavailable."""
    entries: list[SignDirectoryEntry] = []
    if vocab_path and vocab_path.is_file():
        try:
            data = json.loads(vocab_path.read_text(encoding="utf-8"))
            for word, meta in data.get("gestures", {}).items():
                raw_cat = str(meta.get("category", "Places & Daily"))
                if raw_cat == "Greeting":
                    cat = "Greetings"
                elif word in {"Hospital", "handsUp"}:
                    cat = "Hospital"
                elif word in {"Bank", "Office"}:
                    cat = "Bank"
                elif word in {"Court", "India"}:
                    cat = "Court"
                else:
                    cat = "Places & Daily"
                domains = [str(d) for d in meta.get("domains", ["General"])]
                entries.append(
                    SignDirectoryEntry(
                        word=str(word),
                        category=cat,
                        situations=domains or ["General"],
                        media_rel="",
                        media_path=None,
                        instruction=f"Perform the {word} sign clearly in front of the camera.",
                        related=[],
                    )
                )
        except Exception:
            pass
    return entries


def _parse_manifest_entries(
    raw: dict,
    base_dir: Path,
    fallback_dir: Optional[Path] = None,
) -> list[SignDirectoryEntry]:
    entries: list[SignDirectoryEntry] = []
    for item in raw.get("entries", []):
        if not isinstance(item, dict):
            continue
        word = str(item.get("word", "")).strip()
        if not word:
            continue
        category = str(item.get("category", "Places & Daily")).strip() or "Places & Daily"
        situations = [str(s) for s in item.get("situations", ["General"]) if str(s).strip()]
        if not situations:
            situations = ["General"]

        def _resolve_rel(rel: str) -> Optional[Path]:
            if not rel:
                return None
            for root in (base_dir, fallback_dir):
                if root is None:
                    continue
                cand = (root / rel).resolve()
                if cand.is_file():
                    return cand
            return None

        media_rel = str(item.get("media", "") or "").strip()
        resolved = _resolve_rel(media_rel)

        thumb_rel = str(item.get("thumbnail", "") or "").strip()
        thumb_resolved = _resolve_rel(thumb_rel)
        if thumb_resolved is None and resolved is not None and resolved.suffix.lower() in IMAGE_EXTS:
            thumb_resolved = resolved

        instruction = str(item.get("instruction", "")).strip() or (
            f"Perform the {word} gesture steadily in good light."
        )
        related = [str(r) for r in item.get("related", []) if str(r).strip()]
        raw_idx = item.get("class_index", -1)
        class_index = int(raw_idx) if isinstance(raw_idx, (int, float)) else -1
        raw_cnt = item.get("sample_count", 0)
        sample_count = int(raw_cnt) if isinstance(raw_cnt, (int, float)) else 0
        entries.append(
            SignDirectoryEntry(
                word=word,
                category=category,
                situations=situations,
                media_rel=media_rel,
                media_path=resolved,
                instruction=instruction,
                related=related,
                entry_id=str(item.get("id", "") or "").strip(),
                class_name=str(item.get("class_name", word) or word).strip(),
                display_name=str(item.get("display_name", "") or "").strip(),
                model_type=str(item.get("model_type", "") or "").strip(),
                class_index=class_index,
                thumbnail_rel=thumb_rel,
                thumbnail_path=thumb_resolved,
                sample_count=sample_count,
                source_sample=str(item.get("source_sample", "") or "").strip(),
            )
        )
    return entries


def load_sign_manifest(
    manifest_path: Path,
    vocab_path: Optional[Path] = None,
    custom_manifest_path: Optional[Path] = None,
) -> Tuple[list[str], list[SignDirectoryEntry]]:
    """Load local Sign Directory manifest safely and merge optional user overlay entries."""
    if not manifest_path.is_file():
        categories = list(DEFAULT_CATEGORIES)
        entries = _fallback_entries_from_vocab(vocab_path)
    else:
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            categories = [str(c) for c in raw.get("categories", [])] or list(DEFAULT_CATEGORIES)
            entries = _parse_manifest_entries(raw, manifest_path.parent)
        except Exception:
            categories = list(DEFAULT_CATEGORIES)
            entries = _fallback_entries_from_vocab(vocab_path)

    if custom_manifest_path is not None and custom_manifest_path.is_file():
        try:
            custom_raw = json.loads(custom_manifest_path.read_text(encoding="utf-8"))
            custom_entries = _parse_manifest_entries(
                custom_raw, custom_manifest_path.parent, fallback_dir=manifest_path.parent
            )
            index_by_key = {
                (e.model_type or "dynamic", e.word.strip().lower()): idx
                for idx, e in enumerate(entries)
            }
            for ce in custom_entries:
                key = (ce.model_type or "dynamic", ce.word.strip().lower())
                if key in index_by_key:
                    entries[index_by_key[key]] = ce
                else:
                    index_by_key[key] = len(entries)
                    entries.append(ce)
        except Exception:
            pass
    return categories, entries


def attach_reference_clip(
    word: str,
    source_media_path: Path,
    manifest_path: Path,
    custom_manifest_path: Optional[Path] = None,
) -> bool:
    """Admin hook: attach a recorded clip (.npy, .mp4, .gif, .png) as a sign's reference.

    In source mode writes alongside manifest_path; when custom_manifest_path is given,
    writes only to the user overlay directory so bundled files remain untouched.
    """
    target_manifest = custom_manifest_path or manifest_path
    if not source_media_path.is_file():
        return False
    if custom_manifest_path is None and not manifest_path.is_file():
        return False
    if target_manifest.is_file():
        try:
            raw = json.loads(target_manifest.read_text(encoding="utf-8"))
        except Exception:
            return False
    else:
        raw = {"entries": []}

    media_dir = target_manifest.parent / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = "".join(ch if ch.isalnum() else "_" for ch in word.lower()).strip("_") or "sign"
    dest_name = f"{safe_stem}{source_media_path.suffix.lower()}"
    dest_path = media_dir / dest_name
    if source_media_path.resolve() != dest_path.resolve():
        shutil.copy2(source_media_path, dest_path)

    rel_path = f"media/{dest_name}"
    updated = False
    target_lower = word.strip().lower()
    for item in raw.get("entries", []):
        if str(item.get("word", "")).strip().lower() == target_lower:
            item["media"] = rel_path
            updated = True
    if not updated:
        raw.setdefault("entries", []).append(
            {
                "word": word,
                "category": "Places & Daily",
                "situations": ["General"],
                "media": rel_path,
                "instruction": f"Perform the recorded reference sign for {word}.",
                "related": [],
            }
        )
    target_manifest.parent.mkdir(parents=True, exist_ok=True)
    target_manifest.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
    return True


class LazyClipPreview(QFrame):
    """Lightweight sign media box backed by startup thumbnail cache and lazy GIF/clip decoding."""

    def __init__(
        self,
        entry: SignDirectoryEntry,
        preview_height: int = 128,
        thumbnail_cache: Optional[dict[Path, QPixmap]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.entry = entry
        self._preview_height = preview_height
        self._playing = False
        self._cap: Optional[cv2.VideoCapture] = None
        self._movie: Optional[QMovie] = None
        self._npy_frames: Optional[np.ndarray] = None
        self._npy_idx = 0
        self._static_pixmap: Optional[QPixmap] = None

        img_path = entry.preview_image_path
        if img_path is not None:
            if thumbnail_cache is not None and img_path in thumbnail_cache:
                self._static_pixmap = thumbnail_cache[img_path]
            else:
                loaded = QPixmap(str(img_path))
                if not loaded.isNull():
                    self._static_pixmap = loaded
                    if thumbnail_cache is not None:
                        thumbnail_cache[img_path] = loaded

        self.setObjectName("SignMediaBox")
        self.setFixedHeight(preview_height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)

        self.media_lbl = QLabel()
        self.media_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.media_lbl.setScaledContents(False)
        self.media_lbl.setWordWrap(True)
        layout.addWidget(self.media_lbl, 1)

        self.badge_lbl = QLabel(self._default_badge_text())
        self.badge_lbl.setObjectName("MutedText")
        self.badge_lbl.setWordWrap(True)
        self.badge_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.badge_lbl)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._step_playback)

        self._render_still()

    def _default_badge_text(self) -> str:
        if self.entry.media_path is not None and self.entry.media_path.is_file():
            if self.entry.media_path.suffix.lower() in IMAGE_EXTS:
                return "Static · Real dataset crop"
            return "▶ Hover for motion GIF"
        if self._static_pixmap is not None and not self._static_pixmap.isNull():
            return "Keyframe strip"
        return "No reference image"

    def _render_still(self) -> None:
        self.media_lbl.setMovie(None)
        if self._static_pixmap is not None and not self._static_pixmap.isNull():
            target_w = min(220, max(120, self.width() - 24))
            target_h = max(64, self._preview_height - 34)
            scaled = self._static_pixmap.scaled(
                QSize(target_w, target_h),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.media_lbl.setPixmap(scaled)
        else:
            self.media_lbl.clear()
            self.media_lbl.setText(f"{self.entry.display_name}\nNo reference image")

    def start_playback(self) -> None:
        """Start lazy decoding only on demand (hover, focus, or detail dialog)."""
        if self._playing:
            return
        self._playing = True
        path = self.entry.media_path
        if path is None or not path.is_file():
            self.badge_lbl.setText("No reference image")
            return

        ext = path.suffix.lower()
        if ext in IMAGE_EXTS:
            if self._static_pixmap is None:
                self._static_pixmap = QPixmap(str(path))
            self._render_still()
            self.badge_lbl.setText("Static · Real dataset crop")
        elif ext == ".gif":
            self._movie = QMovie(str(path))
            self._movie.setCacheMode(QMovie.CacheMode.CacheNone)
            self._movie.setScaledSize(
                QSize(max(160, self.width() - 18), max(80, self._preview_height - 34))
            )
            self.media_lbl.setMovie(self._movie)
            self._movie.start()
            self.badge_lbl.setText("● Playing landmark loop")
        elif ext in VIDEO_EXTS:
            cap = cv2.VideoCapture(str(path))
            if cap.isOpened():
                self._cap = cap
                self.badge_lbl.setText("● Playing clip")
                self._timer.start(80)
                self._step_playback()
            else:
                cap.release()
                self.badge_lbl.setText("Clip unavailable")
        elif ext == ".npy":
            try:
                arr = np.load(str(path))
                if arr.ndim == 2 and arr.shape[0] > 0:
                    self._npy_frames = arr
                    self._npy_idx = 0
                    self.badge_lbl.setText("● Playing landmark clip")
                    self._timer.start(65)
                    self._step_playback()
                    return
            except Exception:
                pass
            self.badge_lbl.setText("Landmark clip unreadable")

    def stop_playback(self) -> None:
        """Stop decoding immediately and free video handles when card loses hover/focus."""
        if not self._playing:
            return
        self._playing = False
        self._timer.stop()
        if self._movie is not None:
            self._movie.stop()
            self.media_lbl.setMovie(None)
            self._movie.deleteLater()
            self._movie = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._npy_frames = None
        self.badge_lbl.setText(self._default_badge_text())
        self._render_still()

    def _step_playback(self) -> None:
        if not self._playing:
            return
        if self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    self.stop_playback()
                    return
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            pix = QPixmap.fromImage(qimg).scaled(
                QSize(max(140, self.width() - 16), max(72, self._preview_height - 34)),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            self.media_lbl.setPixmap(pix)
        elif self._npy_frames is not None:
            frame_vec = self._npy_frames[self._npy_idx]
            self._npy_idx = (self._npy_idx + 1) % len(self._npy_frames)
            pix = self._render_landmark_frame(frame_vec)
            self.media_lbl.setPixmap(pix)

    def _render_landmark_frame(self, vec: np.ndarray) -> QPixmap:
        w = max(160, self.width() - 20)
        h = max(84, self._preview_height - 34)
        pix = QPixmap(w, h)
        pix.fill(QColor("#0F172A"))
        pts_count = len(vec) // 3
        if pts_count <= 0:
            return pix
        pts = vec[: pts_count * 3].reshape(pts_count, 3)
        xs = pts[:, 0]
        ys = pts[:, 1]
        valid = (np.abs(xs) + np.abs(ys)) > 1e-4
        if not np.any(valid):
            return pix

        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        x_min, x_max = float(xs[valid].min()), float(xs[valid].max())
        y_min, y_max = float(ys[valid].min()), float(ys[valid].max())
        span = max(1e-3, x_max - x_min, y_max - y_min)
        pad = 14.0
        scale = min((w - 2 * pad) / span, (h - 2 * pad) / span)

        def to_px(idx: int) -> Optional[Tuple[int, int]]:
            if idx >= pts_count or not valid[idx]:
                return None
            px = int((w - (x_max - x_min) * scale) / 2 + (xs[idx] - x_min) * scale)
            py = int((h - (y_max - y_min) * scale) / 2 + (ys[idx] - y_min) * scale)
            return px, py

        # Pose (0..8) when full 51-landmark array is present, otherwise single hand (0..20)
        if pts_count >= 51:
            painter.setPen(QPen(QColor("#64748B"), 2))
            for a, b in _POSE_EDGES:
                pa, pb = to_px(a), to_px(b)
                if pa and pb:
                    painter.drawLine(pa[0], pa[1], pb[0], pb[1])
            for offset, col_hex in ((9, "#38BDF8"), (30, "#34D399")):
                painter.setPen(QPen(QColor(col_hex), 2))
                for a, b in _HAND_EDGES:
                    pa, pb = to_px(offset + a), to_px(offset + b)
                    if pa and pb:
                        painter.drawLine(pa[0], pa[1], pb[0], pb[1])
        else:
            painter.setPen(QPen(QColor("#60A5FA"), 2))
            for a, b in _HAND_EDGES:
                pa, pb = to_px(a), to_px(b)
                if pa and pb:
                    painter.drawLine(pa[0], pa[1], pb[0], pb[1])

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#F8FAFC"))
        for i in range(min(pts_count, 51)):
            p = to_px(i)
            if p:
                painter.drawEllipse(p[0] - 2, p[1] - 2, 4, 4)
        painter.end()
        return pix

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self.stop_playback()
        super().closeEvent(event)


class SignCard(QFrame):
    """Clickable, keyboard-accessible card showing display name, raw class, and cached preview."""

    activated = pyqtSignal(object)
    hover_started = pyqtSignal(object)
    hover_ended = pyqtSignal(object)

    def __init__(
        self,
        entry: SignDirectoryEntry,
        thumbnail_cache: Optional[dict[Path, QPixmap]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.entry = entry
        self.setObjectName("SignCard")
        self.setProperty("activeMatch", "false")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setToolTip(
            f"{entry.display_name} (class: {entry.class_name}) — {entry.instruction}\nClick for details"
        )
        self.setMinimumHeight(254)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        self.preview = LazyClipPreview(entry, preview_height=118, thumbnail_cache=thumbnail_cache)
        layout.addWidget(self.preview)

        title_row = QHBoxLayout()
        title_row.setSpacing(6)
        self.word_lbl = QLabel(entry.display_name)
        self.word_lbl.setObjectName("SignCardTitle")
        self.word_lbl.setWordWrap(True)

        self.cat_lbl = QLabel(entry.category)
        self.cat_lbl.setObjectName("MutedText")
        title_row.addWidget(self.word_lbl, 1)
        title_row.addWidget(self.cat_lbl)
        layout.addLayout(title_row)

        model_tag = "Dynamic" if entry.model_type == "dynamic" else "Static A–Z"
        idx_str = f"#{entry.class_index}" if entry.class_index >= 0 else ""
        cnt_unit = "clips" if entry.model_type == "dynamic" else "imgs"
        cnt_str = f" · {entry.sample_count} {cnt_unit}" if entry.sample_count > 0 else ""
        raw_str = f" · raw '{entry.class_name}'" if entry.class_name != entry.display_name else ""
        self.meta_lbl = QLabel(f"{model_tag} {idx_str}{raw_str}{cnt_str}".strip())
        self.meta_lbl.setObjectName("MutedText")
        self.meta_lbl.setWordWrap(True)
        layout.addWidget(self.meta_lbl)

        self.instr_lbl = QLabel(entry.instruction)
        self.instr_lbl.setObjectName("SecondaryText")
        self.instr_lbl.setWordWrap(True)
        layout.addWidget(self.instr_lbl, 1)

    def set_active_match(self, active: bool) -> None:
        val = "true" if active else "false"
        if self.property("activeMatch") != val:
            self.setProperty("activeMatch", val)
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()

    def start_preview(self) -> None:
        self.preview.start_playback()

    def stop_preview(self) -> None:
        self.preview.stop_playback()

    def event(self, evt: QEvent) -> bool:  # type: ignore[override]
        etype = evt.type()
        if etype == QEvent.Type.HoverEnter:
            self.hover_started.emit(self)
        elif etype == QEvent.Type.HoverLeave:
            self.hover_ended.emit(self)
        return super().event(evt)

    def focusInEvent(self, evt) -> None:  # type: ignore[override]
        self.hover_started.emit(self)
        super().focusInEvent(evt)

    def focusOutEvent(self, evt) -> None:  # type: ignore[override]
        self.hover_ended.emit(self)
        super().focusOutEvent(evt)

    def mouseReleaseEvent(self, evt) -> None:  # type: ignore[override]
        if evt.button() == Qt.MouseButton.LeftButton:
            self.activated.emit(self.entry)
        super().mouseReleaseEvent(evt)

    def keyPressEvent(self, evt) -> None:  # type: ignore[override]
        if evt.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.activated.emit(self.entry)
            return
        super().keyPressEvent(evt)


class SignDetailDialog(QDialog):
    """Expanded modal card showing larger preview, instruction, and clickable related words."""

    def __init__(
        self,
        entry: SignDirectoryEntry,
        entry_lookup: dict[str, SignDirectoryEntry],
        speak_callback: Optional[Callable[[str], None]] = None,
        practice_callback: Optional[Callable[[str], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._entry_lookup = entry_lookup
        self._speak_callback = speak_callback
        self._practice_callback = practice_callback
        self._entry = entry
        self._preview: Optional[LazyClipPreview] = None

        self.setWindowTitle(f"How to Sign: {entry.word}")
        self.setModal(True)
        self.setMinimumSize(540, 480)
        self.resize(620, 540)

        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(20, 20, 20, 20)
        self._root.setSpacing(14)

        self._render_entry(entry)

    def _clear_layout(self) -> None:
        if self._preview is not None:
            self._preview.stop_playback()
            self._preview = None
        while self._root.count():
            item = self._root.takeAt(0)
            widget = item.widget()
            sub = item.layout()
            if widget is not None:
                widget.deleteLater()
            elif sub is not None:
                while sub.count():
                    child = sub.takeAt(0)
                    if child.widget() is not None:
                        child.widget().deleteLater()

    def _render_entry(self, entry: SignDirectoryEntry) -> None:
        self._clear_layout()
        self._entry = entry
        self.setWindowTitle(f"How to Sign: {entry.display_name}")

        header = QHBoxLayout()
        header.setSpacing(10)
        title = QLabel(entry.display_name)
        title.setObjectName("SectionTitle")
        model_label = "Dynamic Word" if entry.model_type == "dynamic" else "Static A–Z"
        idx_str = f"#{entry.class_index}" if entry.class_index >= 0 else ""
        cnt_str = f" · {entry.sample_count} samples" if entry.sample_count > 0 else ""
        meta = QLabel(
            f"{model_label} {idx_str} · class '{entry.class_name}'{cnt_str} · {', '.join(entry.situations)}"
        )
        meta.setObjectName("SecondaryText")
        meta.setWordWrap(True)
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(meta)
        self._root.addLayout(header)

        self._preview = LazyClipPreview(entry, preview_height=240)
        self._preview.start_playback()
        self._root.addWidget(self._preview)

        instr_card = QFrame()
        instr_card.setObjectName("Card")
        instr_box = QVBoxLayout(instr_card)
        instr_box.setContentsMargins(14, 12, 14, 12)
        instr_box.setSpacing(4)
        how_lbl = QLabel("How to perform this sign")
        how_lbl.setObjectName("SecondaryText")
        body_lbl = QLabel(entry.instruction)
        body_lbl.setWordWrap(True)
        instr_box.addWidget(how_lbl)
        instr_box.addWidget(body_lbl)
        self._root.addWidget(instr_card)

        if entry.related:
            rel_title = QLabel("Related signs")
            rel_title.setObjectName("SecondaryText")
            self._root.addWidget(rel_title)

            rel_row = QHBoxLayout()
            rel_row.setSpacing(8)
            for rel_word in entry.related[:6]:
                target = self._entry_lookup.get(rel_word.lower())
                btn = QPushButton(rel_word)
                btn.setObjectName("CategoryPill")
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                if target is not None:
                    btn.clicked.connect(lambda _=False, t=target: self._render_entry(t))
                else:
                    btn.setEnabled(False)
                rel_row.addWidget(btn)
            rel_row.addStretch(1)
            self._root.addLayout(rel_row)

        footer = QHBoxLayout()
        footer.setSpacing(10)

        if self._speak_callback is not None:
            hear_btn = QPushButton("🔊  Hear Word")
            hear_btn.setMinimumHeight(44)
            hear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            hear_btn.clicked.connect(lambda: self._speak_callback(self._entry.word))
            footer.addWidget(hear_btn)

        self.toggle_play_btn = QPushButton("⏸  Pause Clip")
        self.toggle_play_btn.setMinimumHeight(44)
        self.toggle_play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_play_btn.clicked.connect(self._toggle_clip)
        footer.addWidget(self.toggle_play_btn)

        footer.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.setObjectName("PrimaryBtn")
        close_btn.setMinimumHeight(44)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        self._root.addLayout(footer)

    def _toggle_clip(self) -> None:
        if self._preview is None:
            return
        if self._preview._playing:
            self._preview.stop_playback()
            self.toggle_play_btn.setText("▶  Play Clip")
        else:
            self._preview.start_playback()
            self.toggle_play_btn.setText("⏸  Pause Clip")

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self._preview is not None:
            self._preview.stop_playback()
        super().closeEvent(event)


class LiveSignTile(QFrame):
    """Compact cached sign tile for the right-side panel inside Live Translation."""

    activated = pyqtSignal(object)

    def __init__(
        self,
        entry: SignDirectoryEntry,
        thumbnail_cache: Optional[dict[Path, QPixmap]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.entry = entry
        self.setObjectName("LiveSignTile")
        self.setProperty("activeMatch", "false")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(
            f"{entry.display_name} ({entry.model_type} #{entry.class_index}) — {entry.instruction}"
        )

        vbox = QVBoxLayout(self)
        vbox.setContentsMargins(6, 6, 6, 6)
        vbox.setSpacing(4)

        thumb_lbl = QLabel()
        thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb_lbl.setFixedHeight(46)
        img_path = entry.preview_image_path
        pix = thumbnail_cache.get(img_path) if (thumbnail_cache and img_path) else None
        if pix is not None and not pix.isNull():
            thumb_lbl.setPixmap(
                pix.scaled(
                    QSize(124, 42),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        else:
            thumb_lbl.setObjectName("MutedText")
            thumb_lbl.setText("No ref")
        vbox.addWidget(thumb_lbl)

        name_lbl = QLabel(entry.display_name)
        name_lbl.setObjectName("SecondaryText")
        name_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        name_lbl.setWordWrap(True)
        vbox.addWidget(name_lbl)

        tag_str = "Dynamic" if entry.model_type == "dynamic" else "A–Z"
        meta_lbl = QLabel(f"{tag_str} · #{entry.class_index}" if entry.class_index >= 0 else tag_str)
        meta_lbl.setObjectName("MutedText")
        meta_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        vbox.addWidget(meta_lbl)

    def set_active_match(self, active: bool) -> None:
        val = "true" if active else "false"
        if self.property("activeMatch") != val:
            self.setProperty("activeMatch", val)
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()

    def mouseReleaseEvent(self, evt) -> None:  # type: ignore[override]
        if evt.button() == Qt.MouseButton.LeftButton:
            self.activated.emit(self.entry)
        super().mouseReleaseEvent(evt)


class LiveSignDirectoryPanel(QFrame):
    """Compact, scrollable Sign Directory embedded in the Live tab's right panel."""

    open_full_requested = pyqtSignal()
    entry_clicked = pyqtSignal(object)

    def __init__(
        self,
        entries: list[SignDirectoryEntry],
        thumbnail_cache: dict[Path, QPixmap],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(175)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        self._entries = list(entries)
        self._thumb_cache = thumbnail_cache
        self._tiles: list[LiveSignTile] = []
        self._tile_by_id: dict[str, LiveSignTile] = {}
        self._active_filter = "all"
        self._highlighted_id: Optional[str] = None
        self._pending_highlight: Optional[Tuple[str, str, float]] = None

        self._highlight_timer = QTimer(self)
        self._highlight_timer.setSingleShot(True)
        self._highlight_timer.setInterval(120)
        self._highlight_timer.timeout.connect(self._apply_pending_highlight)

        vbox = QVBoxLayout(self)
        vbox.setContentsMargins(12, 10, 12, 10)
        vbox.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(6)
        self.title_lbl = QLabel(f"Sign Directory ({len(self._entries)})")
        self.title_lbl.setObjectName("SectionTitle")
        self.expand_btn = QPushButton("Full View →")
        self.expand_btn.setObjectName("GhostBtn")
        self.expand_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.expand_btn.setToolTip("Open the full-page interactive Sign Directory")
        self.expand_btn.clicked.connect(self.open_full_requested.emit)
        header.addWidget(self.title_lbl, 1)
        header.addWidget(self.expand_btn)
        vbox.addLayout(header)

        self.active_lbl = QLabel("Active match: —")
        self.active_lbl.setObjectName("MutedText")
        vbox.addWidget(self.active_lbl)

        self.search_input = QLineEdit()
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setPlaceholderText("🔍  Filter 62 signs...")
        self.search_input.textChanged.connect(lambda _t: self._rebuild_tiles())
        vbox.addWidget(self.search_input)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)
        self._mode_pills: dict[str, QPushButton] = {}
        for key, label in (("all", "All"), ("dynamic", "Words"), ("static", "A–Z")):
            btn = QPushButton(label)
            btn.setObjectName("CategoryPill")
            btn.setCheckable(True)
            btn.setChecked(key == "all")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=key: self._select_mode_filter(k))
            self._mode_pills[key] = btn
            filter_row.addWidget(btn, 1)
        vbox.addLayout(filter_row)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.grid_host = QWidget()
        self.grid_layout = QGridLayout(self.grid_host)
        self.grid_layout.setContentsMargins(0, 0, 4, 4)
        self.grid_layout.setSpacing(6)
        self.scroll.setWidget(self.grid_host)
        vbox.addWidget(self.scroll, 1)

        self._rebuild_tiles()

    def reload_entries(
        self,
        entries: list[SignDirectoryEntry],
        thumbnail_cache: dict[Path, QPixmap],
    ) -> None:
        self._entries = list(entries)
        self._thumb_cache = thumbnail_cache
        self.title_lbl.setText(f"Sign Directory ({len(self._entries)})")
        self._rebuild_tiles()

    def _select_mode_filter(self, key: str) -> None:
        self._active_filter = key
        for k, btn in self._mode_pills.items():
            btn.setChecked(k == key)
        self._rebuild_tiles()

    def _rebuild_tiles(self) -> None:
        for t in self._tiles:
            self.grid_layout.removeWidget(t)
            t.hide()
            t.setParent(None)
            t.deleteLater()
        self._tiles.clear()
        self._tile_by_id.clear()

        q = self.search_input.text().strip().lower()
        shown = []
        for entry in self._entries:
            if self._active_filter != "all" and entry.model_type != self._active_filter:
                continue
            if q and q not in f"{entry.display_name} {entry.class_name} {entry.category}".lower():
                continue
            shown.append(entry)

        for idx, entry in enumerate(shown):
            tile = LiveSignTile(entry, thumbnail_cache=self._thumb_cache)
            tile.activated.connect(self.entry_clicked.emit)
            if self._highlighted_id == entry.entry_id:
                tile.set_active_match(True)
            self._tiles.append(tile)
            self._tile_by_id[entry.entry_id] = tile
            r, c = divmod(idx, 2)
            self.grid_layout.addWidget(tile, r, c)
        self.grid_layout.setColumnStretch(0, 1)
        self.grid_layout.setColumnStretch(1, 1)

    def schedule_active_sign(self, label: str, model_type: str = "", confidence: float = 0.0) -> None:
        """Debounced GUI-thread highlight update for live predictions."""
        self._pending_highlight = (label, model_type, confidence)
        self._highlight_timer.start()

    def clear_active_sign(self) -> None:
        self._highlight_timer.stop()
        self._pending_highlight = None
        if self._highlighted_id and self._highlighted_id in self._tile_by_id:
            self._tile_by_id[self._highlighted_id].set_active_match(False)
        self._highlighted_id = None
        self.active_lbl.setText("Active match: —")

    def _apply_pending_highlight(self) -> None:
        if not self._pending_highlight:
            return
        label, model_type, conf = self._pending_highlight
        clean = label.strip().lower()
        match_entry: Optional[SignDirectoryEntry] = None
        for entry in self._entries:
            if model_type and entry.model_type != model_type:
                continue
            if entry.class_name.lower() == clean or entry.word.lower() == clean:
                match_entry = entry
                break
        if match_entry is None:
            self.active_lbl.setText(f"Active match: {label} ({conf:.0%})")
            return

        if self._highlighted_id and self._highlighted_id in self._tile_by_id:
            self._tile_by_id[self._highlighted_id].set_active_match(False)
        self._highlighted_id = match_entry.entry_id
        self.active_lbl.setText(
            f"Active match: {match_entry.display_name} ({conf:.0%})"
        )
        tile = self._tile_by_id.get(match_entry.entry_id)
        if tile is not None:
            tile.set_active_match(True)
            self.scroll.ensureWidgetVisible(tile, 8, 24)


class SignDirectoryPage(QWidget):
    """Page 2: Offline Sign Directory with startup thumbnail caching and model-verified entries."""

    back_requested = pyqtSignal()
    manifest_reloaded = pyqtSignal()
    # FUTURE HOOK: Practice mode is intentionally not built in Phase 4.
    # Connect a future practice controller to this signal or register_practice_hook().
    practice_requested = pyqtSignal(str)

    def __init__(
        self,
        manifest_path: Path,
        vocab_path: Optional[Path] = None,
        speak_callback: Optional[Callable[[str], None]] = None,
        parent: Optional[QWidget] = None,
        custom_manifest_path: Optional[Path] = None,
    ) -> None:
        super().__init__(parent)
        self.manifest_path = manifest_path
        self.custom_manifest_path = custom_manifest_path
        self.vocab_path = vocab_path
        self.speak_callback = speak_callback
        self._practice_hook: Optional[Callable[[str], None]] = None

        self._categories, self._entries = load_sign_manifest(
            manifest_path, vocab_path, custom_manifest_path=custom_manifest_path
        )
        self._thumb_cache: dict[Path, QPixmap] = build_thumbnail_cache(self._entries)
        self._entry_lookup = self._build_lookup(self._entries)
        self._active_category = "All"
        self._active_model_type = "all"
        self._current_situation = "General"
        self._cards: list[SignCard] = []
        self._active_hover_card: Optional[SignCard] = None
        self._active_match_id: Optional[str] = None
        self._pending_match: Optional[Tuple[str, str]] = None
        self._current_cols = 3

        self._match_debounce = QTimer(self)
        self._match_debounce.setSingleShot(True)
        self._match_debounce.setInterval(120)
        self._match_debounce.timeout.connect(self._apply_pending_match)

        self._build_ui()
        self._apply_filters()

    @staticmethod
    def _build_lookup(entries: list[SignDirectoryEntry]) -> dict[str, SignDirectoryEntry]:
        lookup: dict[str, SignDirectoryEntry] = {}
        for entry in entries:
            if entry.entry_id:
                lookup[entry.entry_id.lower()] = entry
            typed_key = f"{entry.model_type}:{entry.word.lower()}"
            lookup[typed_key] = entry
            key = entry.word.lower()
            if key not in lookup or entry.model_type == "dynamic":
                lookup[key] = entry
        return lookup

    def resolve_entry(self, word: str, model_type: str = "") -> Optional[SignDirectoryEntry]:
        clean = word.strip().lower()
        if model_type:
            hit = self._entry_lookup.get(f"{model_type}:{clean}")
            if hit is not None:
                return hit
        return self._entry_lookup.get(clean)

    def register_practice_hook(self, callback: Callable[[str], None]) -> None:
        """Future hook for opening interactive Practice Mode for a given sign word."""
        self._practice_hook = callback

    def trigger_practice_hook(self, word: str) -> None:
        """Emit/invoke registered Practice Mode hook if a future phase installs one."""
        self.practice_requested.emit(word)
        if self._practice_hook is not None:
            self._practice_hook(word)

    def attach_reference_media(self, word: str, source_media_path: Path) -> bool:
        """Admin hook: attach a recorded clip as a sign reference and reload cards live."""
        ok = attach_reference_clip(
            word,
            source_media_path,
            self.manifest_path,
            custom_manifest_path=self.custom_manifest_path,
        )
        if ok:
            self.reload_manifest()
        return ok

    def reload_manifest(self) -> None:
        """Reload manifest.json safely, refresh thumbnail cache, and rebuild cards."""
        self._stop_all_previews()
        self._categories, self._entries = load_sign_manifest(
            self.manifest_path,
            self.vocab_path,
            custom_manifest_path=self.custom_manifest_path,
        )
        self._thumb_cache = build_thumbnail_cache(self._entries)
        self._entry_lookup = self._build_lookup(self._entries)
        self._apply_filters()
        self.manifest_reloaded.emit()

    def schedule_active_sign(self, label: str, model_type: str = "") -> None:
        """Thread-safe debounced card highlighting for live recognized signs."""
        self._pending_match = (label, model_type)
        self._match_debounce.start()

    def _apply_pending_match(self) -> None:
        if not self._pending_match:
            return
        label, model_type = self._pending_match
        entry = self.resolve_entry(label, model_type=model_type)
        new_id = entry.entry_id if entry is not None else None
        if new_id == self._active_match_id:
            return
        self._active_match_id = new_id
        for card in self._cards:
            card.set_active_match(new_id is not None and card.entry.entry_id == new_id)

    def set_current_situation(self, situation: str) -> None:
        """Keep Situation filter aligned with Live Translation's active situation."""
        self._current_situation = situation or "General"
        self.situation_filter_btn.setText(f"🎯  Situation: {self._current_situation}")
        if self.situation_filter_btn.isChecked():
            self._apply_filters()

    def open_for_word_or_situation(
        self,
        word: Optional[str] = None,
        situation: Optional[str] = None,
    ) -> None:
        """Jump into Sign Directory cleanly from Live Translation's 'How to sign?' shortcut."""
        if situation:
            self.set_current_situation(situation)
        raw_txt = (word or "").strip()
        is_letter = raw_txt.upper().startswith("LETTER ")
        clean = (
            raw_txt.replace("Quick: ", "")
            .replace("Letter: ", "")
            .replace("LETTER ", "")
            .strip()
        )
        target = self.resolve_entry(clean, model_type="static" if is_letter else "")
        if target is not None and "listening" not in clean.lower():
            self.search_edit.setText(target.word)
            if is_letter:
                self._select_model_type("static")
                return
        self._apply_filters()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 16)
        root.setSpacing(12)

        # Header Row
        header = QHBoxLayout()
        header.setSpacing(10)

        self.back_btn = QPushButton("←  Back to Live")
        self.back_btn.setObjectName("GhostBtn")
        self.back_btn.setMinimumHeight(44)
        self.back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.back_btn.setToolTip("Return to Live Translation")
        self.back_btn.clicked.connect(self._on_back)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_lbl = QLabel("Sign Directory")
        title_lbl.setObjectName("SectionTitle")
        sub_lbl = QLabel("Hover any card to preview · Click a card for step-by-step instructions")
        sub_lbl.setObjectName("SecondaryText")
        title_col.addWidget(title_lbl)
        title_col.addWidget(sub_lbl)

        self.count_lbl = QLabel("")
        self.count_lbl.setObjectName("OfflineBadgeIdle")

        header.addWidget(self.back_btn)
        header.addLayout(title_col, 1)
        header.addWidget(self.count_lbl)
        root.addLayout(header)

        # Search + Filters Bar
        filter_card = QFrame()
        filter_card.setObjectName("Card")
        filter_vbox = QVBoxLayout(filter_card)
        filter_vbox.setContentsMargins(14, 12, 14, 12)
        filter_vbox.setSpacing(10)

        search_row = QHBoxLayout()
        search_row.setSpacing(8)

        self.search_edit = QLineEdit()
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setMinimumHeight(44)
        self.search_edit.setPlaceholderText("🔍  Search signs, letters (A-Z), or instructions...")
        self.search_edit.textChanged.connect(lambda _t: self._apply_filters())

        self.situation_filter_btn = QPushButton(f"🎯  Situation: {self._current_situation}")
        self.situation_filter_btn.setObjectName("CategoryPill")
        self.situation_filter_btn.setCheckable(True)
        self.situation_filter_btn.setMinimumHeight(44)
        self.situation_filter_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.situation_filter_btn.setToolTip(
            "Filter signs relevant to your active Situation from Live Translation"
        )
        self.situation_filter_btn.toggled.connect(lambda _c: self._apply_filters())

        search_row.addWidget(self.search_edit, 1)
        search_row.addWidget(self.situation_filter_btn)
        filter_vbox.addLayout(search_row)

        cat_row = QHBoxLayout()
        cat_row.setSpacing(8)
        self._cat_buttons: dict[str, QPushButton] = {}
        for cat in self._categories:
            btn = QPushButton(cat)
            btn.setObjectName("CategoryPill")
            btn.setCheckable(True)
            btn.setChecked(cat == "All")
            btn.setMinimumHeight(44)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, c=cat: self._select_category(c))
            self._cat_buttons[cat] = btn
            cat_row.addWidget(btn)
        cat_row.addStretch(1)

        self._model_buttons: dict[str, QPushButton] = {}
        for key, label in (
            ("all", "All Models"),
            ("dynamic", "Dynamic Words"),
            ("static", "Static A–Z"),
        ):
            mbtn = QPushButton(label)
            mbtn.setObjectName("CategoryPill")
            mbtn.setCheckable(True)
            mbtn.setChecked(key == "all")
            mbtn.setMinimumHeight(44)
            mbtn.setCursor(Qt.CursorShape.PointingHandCursor)
            mbtn.clicked.connect(lambda _=False, m=key: self._select_model_type(m))
            self._model_buttons[key] = mbtn
            cat_row.addWidget(mbtn)

        filter_vbox.addLayout(cat_row)
        root.addWidget(filter_card)

        # Scrollable Responsive Grid
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.grid_host = QWidget()
        self.grid_layout = QGridLayout(self.grid_host)
        self.grid_layout.setContentsMargins(0, 0, 8, 8)
        self.grid_layout.setSpacing(12)
        self.scroll.setWidget(self.grid_host)
        root.addWidget(self.scroll, 1)

        self.empty_box = QFrame()
        self.empty_box.setObjectName("Card")
        empty_layout = QVBoxLayout(self.empty_box)
        empty_layout.setContentsMargins(24, 24, 24, 24)
        empty_layout.setSpacing(10)
        empty_msg = QLabel("No matching signs found for your current search or filters.")
        empty_msg.setObjectName("SectionTitle")
        empty_msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        reset_btn = QPushButton("Show All Signs")
        reset_btn.setObjectName("PrimaryBtn")
        reset_btn.setMinimumHeight(44)
        reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        reset_btn.clicked.connect(self.reset_filters)
        empty_layout.addWidget(empty_msg)
        empty_layout.addWidget(reset_btn, 0, Qt.AlignmentFlag.AlignCenter)
        self.empty_box.setVisible(False)
        root.addWidget(self.empty_box)

    def _on_back(self) -> None:
        self._stop_all_previews()
        self.back_requested.emit()

    def reset_filters(self) -> None:
        self.search_edit.clear()
        self.situation_filter_btn.setChecked(False)
        self._active_model_type = "all"
        for m, btn in self._model_buttons.items():
            btn.setChecked(m == "all")
        self._select_category("All")

    def _select_model_type(self, model_type: str) -> None:
        self._active_model_type = model_type
        for m, btn in self._model_buttons.items():
            btn.setChecked(m == model_type)
        self._apply_filters()

    def _select_category(self, category: str) -> None:
        self._active_category = category
        for cat, btn in self._cat_buttons.items():
            btn.setChecked(cat == category)
        self._apply_filters()

    def _filtered_entries(self) -> list[SignDirectoryEntry]:
        q = self.search_edit.text().strip().lower()
        cat = self._active_category
        mtype = self._active_model_type
        match_sit = self.situation_filter_btn.isChecked()
        sit = self._current_situation.lower()

        matched: list[SignDirectoryEntry] = []
        for entry in self._entries:
            if cat != "All" and entry.category != cat:
                continue
            if mtype != "all" and entry.model_type != mtype:
                continue
            if match_sit and sit not in [s.lower() for s in entry.situations]:
                continue
            if q:
                hay = (
                    f"{entry.display_name} {entry.word} "
                    f"{entry.class_name} {entry.category} {entry.instruction}"
                ).lower()
                if q not in hay:
                    continue
            matched.append(entry)
        return matched

    def _clear_grid(self) -> None:
        self._stop_all_previews()
        for card in self._cards:
            self.grid_layout.removeWidget(card)
            card.hide()
            card.setParent(None)
            card.deleteLater()
        self._cards.clear()

    def _compute_columns(self) -> int:
        avail = max(600, self.scroll.viewport().width())
        return max(2, min(4, avail // 300))

    def _apply_filters(self) -> None:
        self._clear_grid()
        items = self._filtered_entries()
        dyn_n = sum(1 for e in self._entries if e.model_type == "dynamic")
        sta_n = sum(1 for e in self._entries if e.model_type == "static")
        self.count_lbl.setText(
            f"Showing {len(items)} of {len(self._entries)} signs ({dyn_n} dynamic · {sta_n} static)"
        )

        has_items = len(items) > 0
        self.scroll.setVisible(has_items)
        self.empty_box.setVisible(not has_items)
        if not has_items:
            return

        cols = self._compute_columns()
        self._current_cols = cols
        for idx, entry in enumerate(items):
            card = SignCard(entry, thumbnail_cache=self._thumb_cache)
            if self._active_match_id and entry.entry_id == self._active_match_id:
                card.set_active_match(True)
            card.activated.connect(self._open_detail_dialog)
            card.hover_started.connect(self._on_card_hover_started)
            card.hover_ended.connect(self._on_card_hover_ended)
            self._cards.append(card)
            row, col = divmod(idx, cols)
            self.grid_layout.addWidget(card, row, col)

        for col in range(4):
            self.grid_layout.setColumnStretch(col, 1 if col < cols else 0)

    def _relayout_grid(self) -> None:
        cols = self._compute_columns()
        if cols == self._current_cols or not self._cards:
            return
        self._current_cols = cols
        for card in self._cards:
            self.grid_layout.removeWidget(card)
        for idx, card in enumerate(self._cards):
            row, col = divmod(idx, cols)
            self.grid_layout.addWidget(card, row, col)
        for col in range(4):
            self.grid_layout.setColumnStretch(col, 1 if col < cols else 0)

    def _on_card_hover_started(self, card: SignCard) -> None:
        if self._active_hover_card is not None and self._active_hover_card is not card:
            self._active_hover_card.stop_preview()
        self._active_hover_card = card
        card.start_preview()

    def _on_card_hover_ended(self, card: SignCard) -> None:
        card.stop_preview()
        if self._active_hover_card is card:
            self._active_hover_card = None

    def _stop_all_previews(self) -> None:
        if self._active_hover_card is not None:
            self._active_hover_card.stop_preview()
            self._active_hover_card = None
        for card in self._cards:
            card.stop_preview()

    def _open_detail_dialog(self, entry: SignDirectoryEntry) -> None:
        self._stop_all_previews()
        dlg = SignDetailDialog(
            entry=entry,
            entry_lookup=self._entry_lookup,
            speak_callback=self.speak_callback,
            practice_callback=self.trigger_practice_hook,
            parent=self,
        )
        dlg.setStyleSheet(self.window().styleSheet())
        dlg.exec()

    def showEvent(self, evt) -> None:  # type: ignore[override]
        super().showEvent(evt)
        self._relayout_grid()

    def resizeEvent(self, evt) -> None:  # type: ignore[override]
        super().resizeEvent(evt)
        self._relayout_grid()

    def hideEvent(self, evt) -> None:  # type: ignore[override]
        self._stop_all_previews()
        super().hideEvent(evt)
