"""PyQt6 Desktop GUI for SilentSpeak (Words, A-Z Alphabet, Prebuilt Gestures & Lip-Cue)."""

import logging
import subprocess
import sys
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Deque, Optional
import cv2
import numpy as np
import psutil
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QFont, QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from silentspeak.alphabet import AlphabetClassifier, FingerspellingBuilder, crop_hand_roi
from silentspeak.capture import WebcamCapture
from silentspeak.collector import GestureSampleCollector
from silentspeak.config import SilentSpeakConfig, load_config
from silentspeak.database import SilentSpeakDB
from silentspeak.features import SEQ_LEN, normalize
from silentspeak.landmarks import HolisticExtractor
from silentspeak.lip_reader import LipActivityTracker, fuse_multimodal_confidence
from silentspeak.model import ONNXGestureClassifier
from silentspeak.postprocess import TemporalSmoother
from silentspeak.prebuilt_gestures import PrebuiltGestureClassifier
from silentspeak.sentence_builder import SentenceBuilder
from silentspeak.tts import OfflineTTS

logger = logging.getLogger(__name__)


class InferenceWorker(QThread):
    """Background capture -> MediaPipe Holistic -> Multi-Model ONNX inference worker."""

    frame_ready = pyqtSignal(QImage, dict)
    gesture_emitted = pyqtSignal(str, float, str)
    letter_emitted = pyqtSignal(str, float)
    prebuilt_emitted = pyqtSignal(str, float, str)
    camera_error = pyqtSignal(str)
    sample_recorded = pyqtSignal(str, int, str, int)
    record_progress = pyqtSignal(int, int)
    record_status = pyqtSignal(str)

    def __init__(self, cfg: SilentSpeakConfig, mode: str = "Hybrid") -> None:
        super().__init__()
        self.cfg = cfg
        self._mode = mode
        self._domain = cfg.app.default_domain
        self._language = cfg.app.default_language
        self._running = False
        self._record_request: Optional[dict] = None
        self._reload_requested = False

        self.capture = WebcamCapture(
            camera_index=cfg.camera.index,
            width=cfg.camera.width,
            height=cfg.camera.height,
            fps=cfg.camera.fps,
            flip_horizontal=cfg.camera.flip_horizontal,
            watchdog_timeout_sec=cfg.camera.watchdog_timeout_sec,
        )
        self.smoother = TemporalSmoother(
            confidence_threshold=cfg.inference.confidence_threshold,
            margin_threshold=cfg.inference.margin_threshold,
            smoothing_window=cfg.inference.smoothing_window,
            majority_min_votes=cfg.inference.majority_min_votes,
            cooldown_frames=cfg.inference.cooldown_frames,
            confidence_alert_window=cfg.alerts.low_confidence_window,
        )
        self.alpha_builder = FingerspellingBuilder()
        self.extractor: Optional[HolisticExtractor] = None
        self.classifier: Optional[ONNXGestureClassifier] = None
        self.alpha_clf: Optional[AlphabetClassifier] = None
        self.prebuilt_clf: Optional[PrebuiltGestureClassifier] = None
        self.lip_tracker: Optional[LipActivityTracker] = None

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self.smoother.reset()

    def set_context(self, domain: str, language: str) -> None:
        self._domain = domain
        self._language = language

    def set_confidence_threshold(self, threshold: float) -> None:
        self.smoother.confidence_threshold = float(threshold)

    def request_record_sample(
        self,
        label: str,
        signer_code: str,
        domain: str,
        phrase_text: str,
        count: int = 1,
    ) -> None:
        self._record_request = {
            "label": label,
            "signer_code": signer_code,
            "domain": domain,
            "phrase_text": phrase_text,
            "remaining": max(1, int(count)),
            "total": max(1, int(count)),
            "pause_frames": 0,
        }

    def request_model_reload(self) -> None:
        self._reload_requested = True

    def stop(self) -> None:
        self._running = False
        self.wait(3000)

    def _load_models(self) -> None:
        mp_model = (
            self.cfg.resolve(self.cfg.paths.artifacts_dir)
            / "mediapipe_models"
            / "holistic_landmarker.task"
        )
        if self.extractor is None and mp_model.exists():
            self.extractor = HolisticExtractor(
                model_path=mp_model,
                min_detection_confidence=self.cfg.landmarks.min_detection_confidence,
                min_tracking_confidence=self.cfg.landmarks.min_tracking_confidence,
                use_video_mode=True,
            )

        onnx_path = self.cfg.resolve(self.cfg.inference.model_path)
        classes_path = self.cfg.resolve(self.cfg.inference.classes_path)
        if onnx_path.exists() and classes_path.exists():
            self.classifier = ONNXGestureClassifier(onnx_path, classes_path)

        alpha_onnx = self.cfg.resolve(self.cfg.inference.alphabet_model_path)
        alpha_cls = self.cfg.resolve(self.cfg.inference.alphabet_classes_path)
        if alpha_onnx.exists() and alpha_cls.exists():
            self.alpha_clf = AlphabetClassifier(alpha_onnx, alpha_cls)

        prebuilt_path = self.cfg.resolve(self.cfg.inference.prebuilt_gesture_model_path)
        if self.prebuilt_clf is None and prebuilt_path.exists():
            self.prebuilt_clf = PrebuiltGestureClassifier(prebuilt_path)

        lip_onnx = self.cfg.resolve(self.cfg.inference.lip_model_path)
        lip_cls = self.cfg.resolve(self.cfg.inference.lip_classes_path)
        self.lip_tracker = LipActivityTracker(
            lip_onnx_path=lip_onnx if lip_onnx.exists() else None,
            lip_classes_path=lip_cls if lip_cls.exists() else None,
        )

    def run(self) -> None:
        if not self.capture.open():
            self.camera_error.emit(
                f"Camera index {self.cfg.camera.index} not found. Check permissions or config.yaml."
            )
            return

        try:
            self._load_models()
        except Exception as exc:
            logger.exception("Model initialization failed")
            traceback.print_exc()
            self.camera_error.emit(f"Model initialization error: {exc}")
            self.capture.close()
            return

        # Reset watchdog AFTER MediaPipe/ONNX initialization so startup latency
        # never triggers a false 3s timeout on the first frame.
        self.capture.reset_watchdog()

        self._running = True
        seq_buffer: Deque[np.ndarray] = deque(maxlen=SEQ_LEN)
        hand_flags: Deque[bool] = deque(maxlen=SEQ_LEN)
        rec_frames: list[np.ndarray] = []
        frame_counter = 0
        reconnect_attempts = 0
        consecutive_errors = 0
        last_infer_ms = 0.0
        last_prebuilt_time = 0.0
        last_prebuilt_gesture: Optional[str] = None
        last_status = {
            "label": "Warming up...",
            "confidence": 0.0,
            "mean_confidence": 0.0,
            "hand_detected": False,
            "face_detected": False,
            "lip_cue": "Neutral",
            "fps": 0.0,
            "latency_ms": 0.0,
            "infer_ms": 0.0,
        }

        db = SilentSpeakDB(self.cfg.resolve(self.cfg.paths.database_path))
        collector = GestureSampleCollector(
            raw_data_dir=self.cfg.resolve(self.cfg.paths.raw_data_dir),
            vocabulary_path=self.cfg.resolve(self.cfg.paths.vocabulary_path),
            db=db,
        )

        try:
            while self._running:
                if self._reload_requested:
                    self._reload_requested = False
                    try:
                        self._load_models()
                        self.smoother.reset()
                    except Exception:
                        logger.exception("Model hot-reload failed")
                        traceback.print_exc()

                ok, frame = self.capture.get_frame()
                if not ok or frame is None:
                    if self.capture.is_watchdog_expired():
                        if reconnect_attempts < 3 and self.capture.reopen():
                            reconnect_attempts += 1
                            self.capture.reset_watchdog()
                            continue
                        self.camera_error.emit(
                            "No camera frames received after 3 reconnection attempts."
                        )
                        break
                    self.msleep(15)
                    continue

                reconnect_attempts = 0
                t0 = time.perf_counter()
                frame_counter += 1

                try:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    if self.extractor is not None and (
                        frame_counter % max(1, self.cfg.inference.frame_skip) == 0
                    ):
                        ts_ms = int(time.perf_counter() * 1000)
                        ext = self.extractor.extract(frame, timestamp_ms=ts_ms, rgb_frame=rgb)
                        seq_buffer.append(ext.vector)
                        hand_flags.append(ext.hand_detected)
                        last_status["hand_detected"] = ext.hand_detected
                        last_status["face_detected"] = ext.face_detected

                        lip_state = None
                        if self.lip_tracker is not None and ext.raw_result is not None:
                            lip_state = self.lip_tracker.update(ext.raw_result.face_landmarks)
                            last_status["lip_cue"] = lip_state.cue_label

                        if self._record_request is not None:
                            req = self._record_request
                            if req["pause_frames"] > 0:
                                req["pause_frames"] -= 1
                            elif not ext.hand_detected:
                                done_n = req["total"] - req["remaining"] + 1
                                self.record_status.emit(
                                    f"Sample {done_n}/{req['total']}: Show your hand to capture..."
                                )
                            else:
                                rec_frames.append(ext.vector)
                                self.record_progress.emit(len(rec_frames), SEQ_LEN)
                                if len(rec_frames) >= SEQ_LEN:
                                    arr = np.stack(rec_frames[:SEQ_LEN], axis=0)
                                    rec_frames.clear()
                                    saved_path = collector.save_sequence(
                                        label=req["label"],
                                        sequence=arr,
                                        signer_code=req["signer_code"],
                                        domain=req["domain"],
                                        phrase_text=req["phrase_text"],
                                    )
                                    cnt = collector.count_samples(req["label"])
                                    req["remaining"] -= 1
                                    rem = req["remaining"]
                                    if rem <= 0:
                                        self._record_request = None
                                    else:
                                        req["pause_frames"] = 12
                                        self.record_progress.emit(0, SEQ_LEN)
                                    self.sample_recorded.emit(
                                        req["label"], cnt, str(saved_path), rem
                                    )

                        if self._mode == "Alphabet" and self.alpha_clf is not None and ext.raw_result:
                            hand_lms = (
                                ext.raw_result.right_hand_landmarks
                                or ext.raw_result.left_hand_landmarks
                            )
                            crop = crop_hand_roi(frame, hand_lms)
                            if crop is not None:
                                t_inf0 = time.perf_counter()
                                letter, conf, _ = self.alpha_clf.predict(crop)
                                last_infer_ms = (time.perf_counter() - t_inf0) * 1000.0
                                last_status["label"] = f"Letter: {letter}"
                                last_status["confidence"] = conf
                                emitted_l = self.alpha_builder.update(letter, conf)
                                if emitted_l:
                                    self.letter_emitted.emit(emitted_l, conf)

                        elif len(seq_buffer) == SEQ_LEN and self.classifier is not None:
                            if not ext.hand_detected:
                                last_prebuilt_gesture = None
                            if sum(hand_flags) < 8:
                                self.smoother.mark_idle()
                                last_status["label"] = "Listening (show hand)"
                                last_status["confidence"] = 0.0
                            else:
                                t_inf0 = time.perf_counter()
                                feat_seq = normalize(np.stack(list(seq_buffer), axis=0))
                                _, _, probs = self.classifier.predict(feat_seq)
                                if self._mode == "Hybrid" and lip_state is not None:
                                    probs = fuse_multimodal_confidence(probs, lip_state)
                                last_infer_ms = (time.perf_counter() - t_inf0) * 1000.0
                                res = self.smoother.update(probs, self.classifier.classes)
                                last_status["label"] = res.label
                                last_status["confidence"] = res.confidence
                                last_status["mean_confidence"] = res.mean_recent_confidence
                                if res.emitted_label:
                                    last_prebuilt_gesture = None
                                    self.gesture_emitted.emit(
                                        res.emitted_label, res.confidence, res.label
                                    )
                                elif (
                                    self._mode == "Hybrid"
                                    and not res.is_confident
                                    and self.prebuilt_clf is not None
                                    and ext.hand_detected
                                    and (time.perf_counter() - last_prebuilt_time) > 1.2
                                    and frame_counter % 6 == 0
                                ):
                                    pb = self.prebuilt_clf.recognize(
                                        frame,
                                        domain=self._domain,
                                        language=self._language,
                                        rgb_frame=rgb,
                                    )
                                    if pb is None:
                                        last_prebuilt_gesture = None
                                    elif pb.gesture != last_prebuilt_gesture:
                                        last_prebuilt_gesture = pb.gesture
                                        last_prebuilt_time = time.perf_counter()
                                        last_status["label"] = f"Quick: {pb.gesture}"
                                        last_status["confidence"] = pb.score
                                        self.prebuilt_emitted.emit(
                                            pb.gesture, pb.score, pb.phrase
                                        )

                        self.extractor.draw_landmarks(
                            rgb, ext, draw_face_subset=self.cfg.landmarks.use_face_subset
                        )

                    consecutive_errors = 0
                except Exception:
                    consecutive_errors += 1
                    logger.exception("Frame processing error (%d)", consecutive_errors)
                    traceback.print_exc()
                    if consecutive_errors >= 15:
                        self.camera_error.emit("Repeated processing errors. Stopping camera.")
                        break

                pipeline_ms = (time.perf_counter() - t0) * 1000.0
                last_status["fps"] = self.capture.measured_fps
                last_status["latency_ms"] = pipeline_ms
                last_status["infer_ms"] = last_infer_ms

                h, w, ch = rgb.shape
                qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
                self.frame_ready.emit(qimg, dict(last_status))
        finally:
            self._running = False
            self.capture.close()
            if self.extractor is not None:
                self.extractor.close()
                self.extractor = None
            if self.prebuilt_clf is not None:
                self.prebuilt_clf.close()
                self.prebuilt_clf = None
            db.close()


class BackgroundTaskWorker(QThread):
    """Runs training or dataset download scripts asynchronously with live output."""

    finished_signal = pyqtSignal(bool, str)
    progress_signal = pyqtSignal(str)

    def __init__(self, root_dir: Path, commands: list[list[str]], success_msg: str) -> None:
        super().__init__()
        self.root_dir = root_dir
        self.commands = commands
        self.success_msg = success_msg

    def run(self) -> None:
        try:
            for cmd in self.commands:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.root_dir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                tail_lines: list[str] = []
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if line:
                        tail_lines.append(line)
                        if len(tail_lines) > 12:
                            tail_lines.pop(0)
                        self.progress_signal.emit(line[:120])
                code = proc.wait()
                if code != 0:
                    self.finished_signal.emit(False, "\n".join(tail_lines) or f"Exit code {code}")
                    return
            self.finished_signal.emit(True, self.success_msg)
        except Exception as exc:
            self.finished_signal.emit(False, str(exc))


class SilentSpeakWindow(QMainWindow):
    """Main desktop application window for SilentSpeak."""

    def __init__(self, cfg: Optional[SilentSpeakConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or load_config()
        self.cfg.ensure_dirs()

        self.setWindowTitle(
            f"{self.cfg.app.name} v{self.cfg.app.version} — Multimodal Sign & Lip Accessibility"
        )
        self.resize(1260, 840)

        self.db = SilentSpeakDB(self.cfg.resolve(self.cfg.paths.database_path))
        self.sentence_builder = SentenceBuilder(
            vocabulary_path=self.cfg.resolve(self.cfg.paths.vocabulary_path),
            domain=self.cfg.app.default_domain,
            language=self.cfg.app.default_language,
        )
        self.tts = OfflineTTS(
            enabled=self.cfg.tts.enabled,
            rate=self.cfg.tts.rate,
            volume=self.cfg.tts.volume,
        )
        self.spelled_letters: list[str] = []

        self._worker: Optional[InferenceWorker] = None
        self._bg_worker: Optional[BackgroundTaskWorker] = None
        self._session_id: Optional[int] = None
        self._admin_unlocked = False
        self._low_fps_since: Optional[float] = None
        self._latencies: Deque[float] = deque(maxlen=60)
        self._last_phrase_time: float = 0.0
        self._pending_speak_phrase: Optional[str] = None

        self._apply_theme()
        self._build_ui()

        self._pause_timer = QTimer(self)
        self._pause_timer.timeout.connect(self._check_pause_speak)
        self._pause_timer.start(250)

        self._sys_timer = QTimer(self)
        self._sys_timer.timeout.connect(self._update_system_metrics)
        self._sys_timer.start(1000)

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #0f172a;
                color: #f8fafc;
                font-family: "Segoe UI", sans-serif;
                font-size: 13px;
            }
            QGroupBox {
                border: 1px solid #334155;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                font-weight: 600;
                color: #cbd5e1;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
            }
            QPushButton {
                background-color: #1e293b;
                border: 1px solid #475569;
                border-radius: 6px;
                padding: 8px 14px;
                font-weight: 600;
                color: #f8fafc;
            }
            QPushButton:hover { background-color: #334155; }
            QPushButton#PrimaryBtn {
                background-color: #2563eb;
                border-color: #3b82f6;
            }
            QPushButton#PrimaryBtn:hover { background-color: #1d4ed8; }
            QPushButton#DangerBtn {
                background-color: #b91c1c;
                border-color: #ef4444;
            }
            QComboBox, QLineEdit, QSpinBox {
                background-color: #1e293b;
                border: 1px solid #475569;
                border-radius: 5px;
                padding: 5px 8px;
                color: #f8fafc;
            }
            QTabWidget::pane {
                border: 1px solid #334155;
                border-radius: 6px;
            }
            QTabBar::tab {
                background: #1e293b;
                padding: 8px 18px;
                margin-right: 4px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
            }
            QTabBar::tab:selected {
                background: #2563eb;
                font-weight: 700;
            }
            """
        )

    def _build_ui(self) -> None:
        self.tabs = QTabWidget()
        tabs = self.tabs
        self.setCentralWidget(tabs)

        # --- Tab 1: Live Translator ---
        live_tab = QWidget()
        live_layout = QVBoxLayout(live_tab)

        top_bar = QHBoxLayout()
        self.privacy_banner = QLabel(
            "CAMERA IDLE  |  100% OFFLINE ON-DEVICE  |  0 NETWORK CALLS"
        )
        self.privacy_banner.setStyleSheet(
            "background-color: #1e293b; color: #94a3b8; padding: 6px 12px; "
            "border-radius: 6px; font-weight: 700;"
        )
        self.alert_banner = QLabel("")
        self.alert_banner.setVisible(False)
        self.alert_banner.setStyleSheet(
            "background-color: #7c2d12; color: #fed7aa; padding: 6px 12px; "
            "border-radius: 6px; font-weight: 700;"
        )
        top_bar.addWidget(self.privacy_banner, 2)
        top_bar.addWidget(self.alert_banner, 2)
        live_layout.addLayout(top_bar)

        mid_layout = QHBoxLayout()

        video_frame = QFrame()
        video_frame.setStyleSheet(
            "background-color: #020617; border: 1px solid #334155; border-radius: 8px;"
        )
        video_vbox = QVBoxLayout(video_frame)
        self.video_label = QLabel("Click 'Start Camera' to begin real-time sign translation")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(680, 440)
        video_vbox.addWidget(self.video_label)

        pill_row = QHBoxLayout()
        self.hand_pill = QLabel("Hand: —")
        self.hand_pill.setStyleSheet("background: #1e293b; padding: 4px 10px; border-radius: 12px;")
        self.lip_pill = QLabel("Lip-Cue: —")
        self.lip_pill.setStyleSheet("background: #1e293b; padding: 4px 10px; border-radius: 12px;")
        self.sign_pill = QLabel("Sign: —")
        self.sign_pill.setStyleSheet("background: #1e293b; padding: 4px 10px; border-radius: 12px;")
        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setFormat("Conf: %p%")
        pill_row.addWidget(self.hand_pill)
        pill_row.addWidget(self.lip_pill)
        pill_row.addWidget(self.sign_pill)
        pill_row.addWidget(self.conf_bar, 1)
        video_vbox.addLayout(pill_row)
        mid_layout.addWidget(video_frame, 3)

        right_col = QVBoxLayout()
        ctrl_box = QGroupBox("Controls & Multimodal Mode")
        ctrl_grid = QGridLayout(ctrl_box)

        self.start_btn = QPushButton("Start Camera")
        self.start_btn.setObjectName("PrimaryBtn")
        self.start_btn.clicked.connect(self._toggle_camera)
        ctrl_grid.addWidget(self.start_btn, 0, 0, 1, 2)

        ctrl_grid.addWidget(QLabel("Mode:"), 1, 0)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Hybrid", "Words", "Alphabet"])
        self.mode_combo.setCurrentText(self.cfg.app.default_mode)
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        ctrl_grid.addWidget(self.mode_combo, 1, 1)

        ctrl_grid.addWidget(QLabel("Domain Pack:"), 2, 0)
        self.domain_combo = QComboBox()
        self.domain_combo.addItems(["General", "Hospital", "Bank"])
        self.domain_combo.setCurrentText(self.cfg.app.default_domain)
        self.domain_combo.currentTextChanged.connect(self._on_domain_changed)
        ctrl_grid.addWidget(self.domain_combo, 2, 1)

        ctrl_grid.addWidget(QLabel("Language:"), 3, 0)
        self.lang_combo = QComboBox()
        lang_items = (
            ["English (en)", "Hindi (hi)"]
            if self.cfg.app.enable_hindi_flag
            else ["English (en)"]
        )
        self.lang_combo.addItems(lang_items)
        self.lang_combo.currentIndexChanged.connect(self._on_lang_changed)
        ctrl_grid.addWidget(self.lang_combo, 3, 1)

        self.speak_chk = QCheckBox("Auto-Speak Offline TTS")
        self.speak_chk.setChecked(self.cfg.tts.enabled)
        self.speak_chk.toggled.connect(self.tts.set_enabled)
        ctrl_grid.addWidget(self.speak_chk, 4, 0, 1, 2)

        ctrl_grid.addWidget(QLabel("Voice Speed:"), 5, 0)
        self.rate_slider = QSlider(Qt.Orientation.Horizontal)
        self.rate_slider.setRange(100, 240)
        self.rate_slider.setValue(self.cfg.tts.rate)
        self.rate_slider.valueChanged.connect(self.tts.set_rate)
        ctrl_grid.addWidget(self.rate_slider, 5, 1)

        ctrl_grid.addWidget(QLabel("Volume:"), 6, 0)
        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setRange(0, 100)
        self.vol_slider.setValue(int(self.cfg.tts.volume * 100))
        self.vol_slider.valueChanged.connect(lambda v: self.tts.set_volume(v / 100.0))
        ctrl_grid.addWidget(self.vol_slider, 6, 1)

        ctrl_grid.addWidget(QLabel("Conf Threshold:"), 7, 0)
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(30, 85)
        self.conf_slider.setValue(int(self.cfg.inference.confidence_threshold * 100))
        self.conf_slider.valueChanged.connect(self._on_conf_changed)
        ctrl_grid.addWidget(self.conf_slider, 7, 1)

        btn_row = QHBoxLayout()
        speak_now_btn = QPushButton("Speak Now")
        speak_now_btn.clicked.connect(
            lambda: self.tts.speak(self.caption_label.text(), force=True)
        )
        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self._clear_captions)
        btn_row.addWidget(speak_now_btn)
        btn_row.addWidget(clear_btn)
        ctrl_grid.addLayout(btn_row, 8, 0, 1, 2)

        alpha_row = QHBoxLayout()
        space_btn = QPushButton("Space")
        space_btn.clicked.connect(self._alpha_space)
        bksp_btn = QPushButton("Backspace")
        bksp_btn.clicked.connect(self._alpha_backspace)
        alpha_row.addWidget(space_btn)
        alpha_row.addWidget(bksp_btn)
        ctrl_grid.addLayout(alpha_row, 9, 0, 1, 2)
        right_col.addWidget(ctrl_box)

        self.metrics_box = QGroupBox("Live Metrics (Section 13.1)")
        self.metrics_box.setVisible(self.cfg.app.enable_metrics_panel)
        m_grid = QGridLayout(self.metrics_box)
        self.fps_lbl = QLabel("FPS: 0.0")
        self.lat_lbl = QLabel("Pipeline Latency: 0.0 ms")
        self.inf_lbl = QLabel("ONNX Inference: 0.0 ms")
        self.ram_lbl = QLabel("RAM / CPU: —")
        m_grid.addWidget(self.fps_lbl, 0, 0)
        m_grid.addWidget(self.lat_lbl, 1, 0)
        m_grid.addWidget(self.inf_lbl, 2, 0)
        m_grid.addWidget(self.ram_lbl, 3, 0)
        right_col.addWidget(self.metrics_box)

        vocab_count = len(self.sentence_builder.list_vocabulary())
        vocab_box = QGroupBox(f"Vocabulary ({vocab_count} ISL Words + A-Z)")
        v_layout = QVBoxLayout(vocab_box)
        self.vocab_list = QListWidget()
        self.vocab_list.addItems(self.sentence_builder.list_vocabulary())
        self.vocab_list.itemDoubleClicked.connect(
            lambda item: self._simulate_or_preview_phrase(item.text())
        )
        v_layout.addWidget(self.vocab_list)
        right_col.addWidget(vocab_box, 1)

        mid_layout.addLayout(right_col, 1)
        live_layout.addLayout(mid_layout, 1)

        cap_box = QFrame()
        cap_box.setStyleSheet(
            "background-color: #020617; border: 2px solid #2563eb; border-radius: 10px; padding: 10px;"
        )
        cap_vbox = QVBoxLayout(cap_box)
        self.tokens_label = QLabel("Signs: —")
        self.tokens_label.setStyleSheet("color: #93c5fd; font-size: 14px; font-weight: 600;")
        self.caption_label = QLabel("Ready. Perform a gesture in front of the camera.")
        self.caption_label.setFont(QFont("Segoe UI", 22, QFont.Weight.Bold))
        self.caption_label.setWordWrap(True)
        self.caption_label.setStyleSheet("color: #ffffff;")
        cap_vbox.addWidget(self.tokens_label)
        cap_vbox.addWidget(self.caption_label)
        live_layout.addWidget(cap_box)

        tabs.addTab(live_tab, "Live Translation")

        # --- Tab 2: Collector, Datasets (Kaggle/HF/LRW) & Admin ---
        admin_tab = QWidget()
        admin_layout = QVBoxLayout(admin_tab)

        lock_row = QHBoxLayout()
        self.admin_status_lbl = QLabel(
            "Admin Mode: LOCKED (required to record samples, download datasets, or retrain)"
        )
        self.unlock_btn = QPushButton("Unlock Admin Mode")
        self.unlock_btn.clicked.connect(self._unlock_admin)
        lock_row.addWidget(self.admin_status_lbl, 1)
        lock_row.addWidget(self.unlock_btn)
        admin_layout.addLayout(lock_row)

        self.admin_panel = QWidget()
        self.admin_panel.setEnabled(False)
        ap_layout = QVBoxLayout(self.admin_panel)

        rec_box = QGroupBox("Gesture Sample Collector (Landmark .npy only — No Video Stored)")
        rec_outer = QHBoxLayout(rec_box)

        rec_preview_col = QVBoxLayout()
        self.admin_video_label = QLabel("Camera preview\n(click Start Camera or Record)")
        self.admin_video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.admin_video_label.setFixedSize(300, 195)
        self.admin_video_label.setStyleSheet(
            "background-color: #020617; border: 1px solid #334155; border-radius: 6px; color: #94a3b8;"
        )
        self.admin_cam_btn = QPushButton("Start Camera")
        self.admin_cam_btn.clicked.connect(self._toggle_camera)
        rec_preview_col.addWidget(self.admin_video_label)
        rec_preview_col.addWidget(self.admin_cam_btn)
        rec_outer.addLayout(rec_preview_col)

        rec_grid = QGridLayout()
        self.rec_label_edit = QLineEdit()
        self.rec_label_edit.setPlaceholderText("e.g., Pain, Doctor, Emergency, Help")
        self.rec_phrase_edit = QLineEdit()
        self.rec_phrase_edit.setPlaceholderText("Spoken phrase, e.g., I am in pain.")
        self.rec_signer_edit = QLineEdit("S01")
        self.rec_domain_combo = QComboBox()
        self.rec_domain_combo.addItems(["General", "Hospital", "Bank"])
        self.rec_target_spin = QSpinBox()
        self.rec_target_spin.setRange(5, 100)
        self.rec_target_spin.setValue(10)

        rec_btn = QPushButton("Record 10 Samples (Auto)")
        rec_btn.setObjectName("PrimaryBtn")
        rec_btn.clicked.connect(lambda: self._record_sample(self.rec_target_spin.value()))
        rec_one_btn = QPushButton("Record 1 Sample")
        rec_one_btn.clicked.connect(lambda: self._record_sample(1))
        self.retrain_btn = QPushButton("Retrain && Hot-Reload ONNX Model")
        self.retrain_btn.clicked.connect(self._trigger_retrain)
        self.rec_progress_bar = QProgressBar()
        self.rec_progress_bar.setRange(0, SEQ_LEN)
        self.rec_progress_bar.setValue(0)
        self.rec_progress_bar.setFormat("Capture: %v / %m frames")
        self.rec_status_lbl = QLabel(
            "Enter a label and click 'Record 10 Samples (Auto)' (auto-starts camera)."
        )

        rec_grid.addWidget(QLabel("Gesture Label:"), 0, 0)
        rec_grid.addWidget(self.rec_label_edit, 0, 1)
        rec_grid.addWidget(QLabel("Domain:"), 0, 2)
        rec_grid.addWidget(self.rec_domain_combo, 0, 3)
        rec_grid.addWidget(QLabel("Phrase Text:"), 1, 0)
        rec_grid.addWidget(self.rec_phrase_edit, 1, 1)
        rec_grid.addWidget(QLabel("Signer Code:"), 1, 2)
        rec_grid.addWidget(self.rec_signer_edit, 1, 3)
        rec_grid.addWidget(QLabel("Target Samples:"), 2, 0)
        rec_grid.addWidget(self.rec_target_spin, 2, 1)
        rec_grid.addWidget(rec_one_btn, 2, 2, 1, 2)
        rec_grid.addWidget(rec_btn, 3, 0, 1, 2)
        rec_grid.addWidget(self.retrain_btn, 3, 2, 1, 2)
        rec_grid.addWidget(self.rec_progress_bar, 4, 0, 1, 4)
        rec_grid.addWidget(self.rec_status_lbl, 5, 0, 1, 4)
        rec_outer.addLayout(rec_grid, 1)
        ap_layout.addWidget(rec_box)

        ds_box = QGroupBox("External Dataset Importer (Kaggle API / Hugging Face / LRW-LRS)")
        ds_grid = QGridLayout(ds_box)
        self.kaggle_slug_edit = QLineEdit("prathumarikeri/indian-sign-language-isl")
        kaggle_btn = QPushButton("Download Kaggle Dataset")
        kaggle_btn.clicked.connect(self._download_kaggle)
        self.hf_repo_edit = QLineEdit("dkourem/Multimodal_Greek_Sign_Language_and_Lip_Reading")
        hf_btn = QPushButton("Download Hugging Face Dataset")
        hf_btn.clicked.connect(self._download_hf)
        self.ds_status_lbl = QLabel(
            "Ready. Kaggle requires ~/.kaggle/kaggle.json; HF works for public repos."
        )

        ds_grid.addWidget(QLabel("Kaggle Slug:"), 0, 0)
        ds_grid.addWidget(self.kaggle_slug_edit, 0, 1)
        ds_grid.addWidget(kaggle_btn, 0, 2)
        ds_grid.addWidget(QLabel("HF Dataset Repo:"), 1, 0)
        ds_grid.addWidget(self.hf_repo_edit, 1, 1)
        ds_grid.addWidget(hf_btn, 1, 2)
        ds_grid.addWidget(self.ds_status_lbl, 2, 0, 1, 3)
        ap_layout.addWidget(ds_box)

        log_box = QGroupBox("Privacy && Local Session Logs (SQLite)")
        log_vbox = QVBoxLayout(log_box)
        log_btn_row = QHBoxLayout()
        self.logging_chk = QCheckBox("Enable Local Session Logging (Off by default)")
        self.logging_chk.setChecked(self.cfg.app.enable_logging)
        refresh_logs_btn = QPushButton("Refresh Logs")
        refresh_logs_btn.clicked.connect(self._refresh_logs)
        del_logs_btn = QPushButton("Delete All Logs")
        del_logs_btn.setObjectName("DangerBtn")
        del_logs_btn.clicked.connect(self._delete_logs)
        log_btn_row.addWidget(self.logging_chk)
        log_btn_row.addWidget(refresh_logs_btn)
        log_btn_row.addWidget(del_logs_btn)
        log_vbox.addLayout(log_btn_row)

        self.logs_list = QListWidget()
        log_vbox.addWidget(self.logs_list)
        ap_layout.addWidget(log_box, 1)

        admin_layout.addWidget(self.admin_panel, 1)
        tabs.addTab(admin_tab, "Collector, Datasets && Admin")

    def _toggle_camera(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self, pending_record: Optional[dict] = None) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._stop_camera()
        self._worker = InferenceWorker(self.cfg, mode=self.mode_combo.currentText())
        self._worker.set_context(
            self.sentence_builder.domain, self.sentence_builder.language
        )
        if pending_record is not None:
            self._worker.request_record_sample(
                pending_record["label"],
                pending_record["signer"],
                pending_record["domain"],
                pending_record["phrase"],
                count=pending_record.get("count", 1),
            )
        self._worker.set_confidence_threshold(self.conf_slider.value() / 100.0)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.gesture_emitted.connect(self._on_gesture_emitted)
        self._worker.letter_emitted.connect(self._on_letter_emitted)
        self._worker.prebuilt_emitted.connect(self._on_prebuilt_emitted)
        self._worker.camera_error.connect(self._on_camera_error)
        self._worker.sample_recorded.connect(self._on_sample_recorded)
        self._worker.record_progress.connect(self._on_record_progress)
        self._worker.record_status.connect(self.rec_status_lbl.setText)
        self._worker.start()

        self.start_btn.setText("Stop Camera")
        self.admin_cam_btn.setText("Stop Camera")
        self.privacy_banner.setText(
            "CAMERA ACTIVE (IN-MEMORY ONLY)  |  OFFLINE  |  0 NETWORK CALLS"
        )
        self.privacy_banner.setStyleSheet(
            "background-color: #14532d; color: #bbf7d0; padding: 6px 12px; "
            "border-radius: 6px; font-weight: 700;"
        )
        if self.logging_chk.isChecked():
            self._session_id = self.db.start_session(
                domain=self.sentence_builder.domain,
                model_id=self.db.get_latest_model_id(),
            )

    def _stop_camera(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        if self._session_id is not None and self._latencies:
            self.db.update_session_latency(self._session_id, float(np.mean(self._latencies)))
        self._session_id = None
        self.start_btn.setText("Start Camera")
        self.admin_cam_btn.setText("Start Camera")
        self.privacy_banner.setText(
            "CAMERA IDLE  |  100% OFFLINE ON-DEVICE  |  0 NETWORK CALLS"
        )
        self.privacy_banner.setStyleSheet(
            "background-color: #1e293b; color: #94a3b8; padding: 6px 12px; "
            "border-radius: 6px; font-weight: 700;"
        )
        self.video_label.setText("Camera stopped.")
        self.admin_video_label.setText("Camera stopped.")
        self.rec_progress_bar.setValue(0)

    def _on_frame(self, qimg: QImage, status: dict) -> None:
        raw_pix = QPixmap.fromImage(qimg)
        active_tab = self.tabs.currentIndex() if hasattr(self, "tabs") else 0
        if active_tab == 0:
            self.video_label.setPixmap(
                raw_pix.scaled(
                    self.video_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                )
            )
        else:
            self.admin_video_label.setPixmap(
                raw_pix.scaled(
                    self.admin_video_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                )
            )

        hand_ok = status.get("hand_detected", False)
        self.hand_pill.setText("Hand: Detected" if hand_ok else "Hand: None")
        self.hand_pill.setStyleSheet(
            f"background: {'#14532d' if hand_ok else '#1e293b'}; padding: 4px 10px; border-radius: 12px;"
        )
        self.lip_pill.setText(f"Lip: {status.get('lip_cue', '—')}")
        self.sign_pill.setText(f"Sign: {status.get('label', '—')}")
        self.conf_bar.setValue(int(status.get("confidence", 0.0) * 100))

        fps = status.get("fps", 0.0)
        lat = status.get("latency_ms", 0.0)
        inf_ms = status.get("infer_ms", 0.0)
        self._latencies.append(lat)
        self.fps_lbl.setText(f"FPS: {fps:.1f}")
        self.lat_lbl.setText(f"Pipeline Latency: {lat:.1f} ms")
        self.inf_lbl.setText(f"ONNX Inference: {inf_ms:.2f} ms")
        self._check_runbook_alerts(fps, lat, status.get("mean_confidence", 1.0))

    def _check_runbook_alerts(self, fps: float, lat_ms: float, mean_conf: float) -> None:
        alerts = []
        now = time.perf_counter()
        if 0.1 < fps < self.cfg.alerts.low_fps_threshold:
            if self._low_fps_since is None:
                self._low_fps_since = now
            elif (now - self._low_fps_since) >= self.cfg.alerts.low_fps_duration_sec:
                alerts.append("Low FPS (<15): lower resolution or set frame_skip=2.")
        else:
            self._low_fps_since = None

        if lat_ms > self.cfg.alerts.high_latency_ms:
            alerts.append("High Latency (>400ms): close background apps or skip frames.")
        if 0.0 < mean_conf < self.cfg.alerts.low_confidence_mean:
            alerts.append("Low Confidence: improve lighting and keep 0.5-2m distance.")

        if alerts:
            self.alert_banner.setText(" | ".join(alerts))
            self.alert_banner.setVisible(True)
        else:
            self.alert_banner.setVisible(False)

    def _on_gesture_emitted(self, label: str, confidence: float, _raw: str) -> None:
        phrase = self.sentence_builder.add_gesture(label)
        self.tokens_label.setText(f"Signs: {self.sentence_builder.get_token_stream_text()}")
        self.caption_label.setText(phrase)
        if self.speak_chk.isChecked():
            self.tts.speak(phrase)
        self._maybe_log(label, confidence)

    def _on_prebuilt_emitted(self, gesture: str, confidence: float, phrase: str) -> None:
        self.tokens_label.setText(f"Quick Gesture: {gesture}")
        self.caption_label.setText(phrase)
        if self.speak_chk.isChecked():
            self.tts.speak(phrase)
        self._maybe_log(f"Prebuilt:{gesture}", confidence)

    def _on_letter_emitted(self, letter: str, _confidence: float) -> None:
        self.spelled_letters.append(letter)
        spelled = "".join(self.spelled_letters)
        self.tokens_label.setText(f"Fingerspelling: {' '.join(self.spelled_letters)}")
        self.caption_label.setText(spelled)

    def _alpha_space(self) -> None:
        if self.spelled_letters and self.spelled_letters[-1] != " ":
            word = "".join(self.spelled_letters).split(" ")[-1]
            self.spelled_letters.append(" ")
            self.caption_label.setText("".join(self.spelled_letters))
            if word and self.speak_chk.isChecked():
                self.tts.speak(word)

    def _alpha_backspace(self) -> None:
        if self.spelled_letters:
            self.spelled_letters.pop()
            self.caption_label.setText("".join(self.spelled_letters) or "Ready.")

    def _maybe_log(self, label: str, confidence: float) -> None:
        if self.logging_chk.isChecked():
            if self._session_id is None:
                self._session_id = self.db.start_session(
                    domain=self.sentence_builder.domain,
                    model_id=self.db.get_latest_model_id(),
                )
            self.db.log_translation(self._session_id, label, confidence)

    def _check_pause_speak(self) -> None:
        if self._pending_speak_phrase and self.speak_chk.isChecked():
            if (time.perf_counter() - self._last_phrase_time) >= 0.35:
                self.tts.speak(self._pending_speak_phrase)
                self._pending_speak_phrase = None

    def _simulate_or_preview_phrase(self, label: str) -> None:
        phrase = self.sentence_builder.add_gesture(label)
        self.tokens_label.setText(f"Signs: {self.sentence_builder.get_token_stream_text()}")
        self.caption_label.setText(phrase)
        if self.speak_chk.isChecked():
            self.tts.speak(phrase)

    def _on_mode_changed(self, mode: str) -> None:
        if self._worker is not None:
            self._worker.set_mode(mode)

    def _on_domain_changed(self, domain: str) -> None:
        self.sentence_builder.set_domain(domain)
        if self._worker is not None:
            self._worker.set_context(domain, self.sentence_builder.language)

    def _on_lang_changed(self, idx: int) -> None:
        lang = "hi" if idx == 1 else "en"
        self.sentence_builder.set_language(lang)
        self.tts.set_language(lang)
        if self._worker is not None:
            self._worker.set_context(self.sentence_builder.domain, lang)

    def _on_conf_changed(self, value: int) -> None:
        if self._worker is not None:
            self._worker.set_confidence_threshold(value / 100.0)

    def _clear_captions(self) -> None:
        self.sentence_builder.clear()
        self.spelled_letters.clear()
        self.tokens_label.setText("Signs: —")
        self.caption_label.setText("Ready.")

    def _on_camera_error(self, msg: str) -> None:
        self._stop_camera()
        QMessageBox.warning(self, "Camera Alert", msg)

    def _unlock_admin(self) -> None:
        if self._admin_unlocked:
            self._admin_unlocked = False
            self.admin_panel.setEnabled(False)
            self.admin_status_lbl.setText(
                "Admin Mode: LOCKED (required to record samples, download datasets, or retrain)"
            )
            self.unlock_btn.setText("Unlock Admin Mode")
            return
        pin, ok = QInputDialog.getText(
            self, "Admin Authentication", "Enter Admin PIN (default: 1234):", QLineEdit.EchoMode.Password
        )
        if ok and pin == self.cfg.app.admin_pin:
            self._admin_unlocked = True
            self.admin_panel.setEnabled(True)
            self.admin_status_lbl.setText("Admin Mode: UNLOCKED")
            self.unlock_btn.setText("Lock Admin Mode")
            self._refresh_logs()
        elif ok:
            QMessageBox.warning(self, "Access Denied", "Incorrect Admin PIN.")

    def _record_sample(self, count: int = 10) -> None:
        label = self.rec_label_edit.text().strip()
        if not label:
            QMessageBox.warning(self, "Missing Label", "Enter a gesture label first.")
            return
        phrase = self.rec_phrase_edit.text().strip() or label
        signer = self.rec_signer_edit.text().strip() or "S01"
        domain = self.rec_domain_combo.currentText()
        self.rec_progress_bar.setValue(0)
        if self._worker is None or not self._worker.isRunning():
            self.rec_status_lbl.setText(
                f"Starting camera to record {count} sample(s) for '{label}'..."
            )
            self._start_camera(
                pending_record={
                    "label": label,
                    "signer": signer,
                    "domain": domain,
                    "phrase": phrase,
                    "count": count,
                }
            )
            return
        self.rec_status_lbl.setText(f"Recording {count} sample(s) for '{label}' — show hand...")
        self._worker.request_record_sample(label, signer, domain, phrase, count=count)

    def _on_record_progress(self, current: int, total: int) -> None:
        self.rec_progress_bar.setMaximum(total)
        self.rec_progress_bar.setValue(current)

    def _on_sample_recorded(
        self, label: str, count: int, saved_path: str, remaining: int
    ) -> None:
        self.rec_progress_bar.setValue(SEQ_LEN if remaining == 0 else 0)
        target = self.rec_target_spin.value()
        if remaining > 0:
            self.rec_status_lbl.setText(
                f"Saved '{label}' ({count}/{target}) — {remaining} more in burst; adjust hand slightly..."
            )
        else:
            self.rec_status_lbl.setText(
                f"Done! '{label}' has {count}/{target} samples ({Path(saved_path).name}). Click Retrain!"
            )
        self.sentence_builder.load_vocabulary()
        self.vocab_list.clear()
        self.vocab_list.addItems(self.sentence_builder.list_vocabulary())

    def _run_bg_task(self, commands: list[list[str]], ok_msg: str, status_lbl: QLabel) -> None:
        if self._bg_worker is not None and self._bg_worker.isRunning():
            return
        self.retrain_btn.setEnabled(False)
        status_lbl.setText("Starting background task...")
        self._bg_worker = BackgroundTaskWorker(self.cfg.root_dir, commands, ok_msg)
        self._bg_worker.progress_signal.connect(status_lbl.setText)
        self._bg_worker.finished_signal.connect(
            lambda ok, msg: self._on_bg_finished(ok, msg, status_lbl)
        )
        self._bg_worker.start()

    def _on_bg_finished(self, ok: bool, msg: str, status_lbl: QLabel) -> None:
        self.retrain_btn.setEnabled(True)
        status_lbl.setText(msg if ok else "Task failed (see popup).")
        if ok:
            self.sentence_builder.load_vocabulary()
            self.vocab_list.clear()
            self.vocab_list.addItems(self.sentence_builder.list_vocabulary())
            if self._worker is not None and self._worker.isRunning():
                self._worker.request_model_reload()
        else:
            QMessageBox.warning(self, "Background Task Error", msg)

    def _trigger_retrain(self) -> None:
        py = sys.executable
        cmds = [
            [
                py,
                str(self.cfg.root_dir / "scripts" / "prepare_dataset.py"),
                "--no-import",
                "--min-per-class",
                "70",
            ],
            [
                py,
                str(self.cfg.root_dir / "scripts" / "train.py"),
                "--arch",
                "tcn_1d",
                "--epochs",
                "40",
            ],
        ]
        self._run_bg_task(cmds, "Model retrained & hot-reloaded!", self.rec_status_lbl)

    def _download_kaggle(self) -> None:
        slug = self.kaggle_slug_edit.text().strip()
        if not slug:
            return
        script = str(self.cfg.root_dir / "scripts" / "download_datasets.py")
        cmds = [[sys.executable, script, "--kaggle-slug", slug]]
        self._run_bg_task(cmds, f"Downloaded Kaggle dataset: {slug}", self.ds_status_lbl)

    def _download_hf(self) -> None:
        repo = self.hf_repo_edit.text().strip()
        if not repo:
            return
        script = str(self.cfg.root_dir / "scripts" / "download_datasets.py")
        cmds = [[sys.executable, script, "--hf-dataset", repo]]
        self._run_bg_task(cmds, f"Downloaded Hugging Face dataset: {repo}", self.ds_status_lbl)

    def _refresh_logs(self) -> None:
        self.logs_list.clear()
        for row in self.db.get_recent_logs(50):
            self.logs_list.addItem(
                f"[{row['timestamp']}] {row['label']} ({row['confidence']:.0%})"
            )

    def _delete_logs(self) -> None:
        self.db.clear_all_logs()
        self.logs_list.clear()
        QMessageBox.information(self, "Logs Cleared", "All local translation logs deleted.")

    def _update_system_metrics(self) -> None:
        proc = psutil.Process()
        mem_mb = proc.memory_info().rss / (1024 * 1024)
        cpu_pct = psutil.cpu_percent(interval=None)
        self.ram_lbl.setText(f"RAM: {mem_mb:.0f} MB | CPU: {cpu_pct:.0f}%")

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._stop_camera()
        self.tts.shutdown()
        self.db.close()
        super().closeEvent(event)
