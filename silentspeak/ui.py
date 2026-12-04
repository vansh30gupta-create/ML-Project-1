"""PyQt6 Desktop GUI for SilentSpeak (Words, A-Z Alphabet, Prebuilt Gestures & Lip-Cue)."""

import logging
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Deque, Optional
import cv2
import numpy as np
import psutil
from PyQt6.QtCore import QEvent, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon, QImage, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedLayout,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from silentspeak.__version__ import __version__
from silentspeak.admin_auth import ChangePinDialog, verify_admin_pin
from silentspeak.alphabet import AlphabetClassifier, FingerspellingBuilder, crop_hand_roi
from silentspeak.capture import WebcamCapture
from silentspeak.collector import GestureSampleCollector
from silentspeak.config import SilentSpeakConfig, load_config
from silentspeak.database import SilentSpeakDB
from silentspeak.features import SEQ_LEN, normalize
from silentspeak.landmarks import HolisticExtractor
from silentspeak.lip_reader import (
    LIP_FEATURE_DIM,
    LIP_SEQ_LEN,
    LipActivityTracker,
    fuse_multimodal_confidence,
)
from silentspeak.model import ONNXGestureClassifier
from silentspeak.paths import (
    custom_manifest_path,
    custom_vocabulary_path,
    is_frozen,
    resource_path,
)
from silentspeak.postprocess import TemporalSmoother
from silentspeak.prebuilt_gestures import PrebuiltGestureClassifier
from silentspeak.sentence_builder import SentenceBuilder
from silentspeak.settings_page import (
    SettingsPage,
    _enumerate_local_cameras,
    _enumerate_local_voices,
)
from silentspeak.sign_directory import LiveSignDirectoryPanel, SignDirectoryPage
from silentspeak.tts import OfflineTTS
from silentspeak.ui_settings import UserSettings, load_user_settings, save_user_settings
from silentspeak.ui_theme import build_stylesheet, resolve_theme_tokens
from silentspeak.ui_widgets import (
    CameraSurface,
    OnboardingOverlay,
)

logger = logging.getLogger(__name__)


class DeviceCacheWorker(QThread):
    """Caches local cameras and offline SAPI voices in the background at launch."""

    devices_ready = pyqtSignal(list, list)

    def run(self) -> None:
        coinit = False
        if sys.platform == "win32":
            try:
                import pythoncom

                pythoncom.CoInitialize()
                coinit = True
            except Exception:
                pass
        try:
            cameras = _enumerate_local_cameras()
            voices = _enumerate_local_voices()
            self.devices_ready.emit(cameras, voices)
        finally:
            if coinit:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:
                    pass


class InferenceWorker(QThread):
    """Persistent background worker: preloads models once and streams webcam on demand."""

    frame_ready = pyqtSignal(QImage, dict)
    gesture_emitted = pyqtSignal(str, float, str)
    letter_emitted = pyqtSignal(str, float)
    prebuilt_emitted = pyqtSignal(str, float, str)
    camera_error = pyqtSignal(str)
    model_error = pyqtSignal(str)
    sample_recorded = pyqtSignal(str, int, str, int)
    record_progress = pyqtSignal(int, int)
    record_status = pyqtSignal(str)

    def __init__(self, cfg: SilentSpeakConfig, mode: str = "Hybrid") -> None:
        super().__init__()
        self.cfg = cfg
        self._mode = mode
        self._domain = cfg.app.default_domain
        self._language = cfg.app.default_language
        self._cond = threading.Condition()
        self._streaming = False
        self._start_pending = False
        self._stop_pending = False
        self._shutdown = False
        self._reload_requested = False
        self._stream_generation = 0
        self._camera_index = cfg.camera.index
        self._flip_horizontal = cfg.camera.flip_horizontal
        self._record_request: Optional[dict] = None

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

    def set_flip_horizontal(self, flip: bool) -> None:
        with self._cond:
            self._flip_horizontal = bool(flip)
        self.capture.flip_horizontal = bool(flip)

    def request_start(
        self,
        camera_index: int,
        flip_horizontal: bool,
        mode: str,
        domain: str,
        language: str,
        threshold: float,
        generation: int,
    ) -> None:
        with self._cond:
            self._camera_index = int(camera_index)
            self._flip_horizontal = bool(flip_horizontal)
            self._mode = mode
            self._domain = domain
            self._language = language
            self.smoother.confidence_threshold = float(threshold)
            self._stream_generation = int(generation)
            self._stop_pending = False
            self._start_pending = True
            self._cond.notify_all()

    def stop_stream(self) -> None:
        """Stop webcam capture and release device while keeping worker and models alive."""
        with self._cond:
            self._start_pending = False
            self._stop_pending = True
            self._streaming = False
            self._stream_generation += 1
            self._record_request = None
            self._cond.notify_all()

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

    def cancel_record_sample(self) -> None:
        self._record_request = None
        self.record_progress.emit(0, SEQ_LEN)

    def request_model_reload(self) -> None:
        with self._cond:
            self._reload_requested = True
            self._cond.notify_all()

    def shutdown(self) -> None:
        """Terminate worker thread cleanly on application exit."""
        with self._cond:
            self._shutdown = True
            self._start_pending = False
            self._stop_pending = True
            self._streaming = False
            self._cond.notify_all()
        if not self.wait(4000):
            self.capture.close()
            self.wait(1000)

    def stop(self) -> None:
        self.shutdown()

    def _load_models(self, force_reload: bool = False) -> None:
        mp_model = (
            self.cfg.resolve_read(self.cfg.paths.artifacts_dir)
            / "mediapipe_models"
            / "holistic_landmarker.task"
        )
        if not mp_model.is_file():
            raise FileNotFoundError(f"Required MediaPipe Holistic model not found: {mp_model}")
        if force_reload and self.extractor is not None:
            self.extractor.close()
            self.extractor = None
        if self.extractor is None:
            self.extractor = HolisticExtractor(
                model_path=mp_model,
                min_detection_confidence=self.cfg.landmarks.min_detection_confidence,
                min_tracking_confidence=self.cfg.landmarks.min_tracking_confidence,
                use_video_mode=True,
            )

        onnx_path = self.cfg.resolve_read(self.cfg.inference.model_path)
        classes_path = self.cfg.resolve_read(self.cfg.inference.classes_path)
        if not onnx_path.is_file():
            raise FileNotFoundError(
                f"Configured word recognition model not found: {onnx_path}"
            )
        if not classes_path.is_file():
            raise FileNotFoundError(
                f"Configured word classes file not found: {classes_path}"
            )
        if force_reload or self.classifier is None:
            self.classifier = ONNXGestureClassifier(onnx_path, classes_path)

        alpha_onnx = self.cfg.resolve_read(self.cfg.inference.alphabet_model_path)
        alpha_cls = self.cfg.resolve_read(self.cfg.inference.alphabet_classes_path)
        if not alpha_onnx.is_file() or not alpha_cls.is_file():
            raise FileNotFoundError(
                f"Configured alphabet model/classes missing: {alpha_onnx}, {alpha_cls}"
            )
        if force_reload or self.alpha_clf is None:
            self.alpha_clf = AlphabetClassifier(alpha_onnx, alpha_cls)

        prebuilt_path = self.cfg.resolve_read(self.cfg.inference.prebuilt_gesture_model_path)
        if not prebuilt_path.is_file():
            raise FileNotFoundError(
                f"Configured MediaPipe GestureRecognizer model not found: {prebuilt_path}"
            )
        if force_reload and self.prebuilt_clf is not None:
            self.prebuilt_clf.close()
            self.prebuilt_clf = None
        if self.prebuilt_clf is None:
            self.prebuilt_clf = PrebuiltGestureClassifier(prebuilt_path)

        lip_onnx = self.cfg.resolve_read(self.cfg.inference.lip_model_path)
        lip_cls = self.cfg.resolve_read(self.cfg.inference.lip_classes_path)
        if not lip_onnx.is_file() or not lip_cls.is_file():
            raise FileNotFoundError(
                f"Configured lip-cue model/classes missing: {lip_onnx}, {lip_cls}"
            )
        if force_reload or self.lip_tracker is None:
            self.lip_tracker = LipActivityTracker(
                lip_onnx_path=lip_onnx,
                lip_classes_path=lip_cls,
            )

    def _warmup_models(self) -> None:
        """Run one dummy frame/tensor through loaded models so Start Camera has no cold lag."""
        dummy_bgr = np.zeros((self.cfg.camera.height, self.cfg.camera.width, 3), dtype=np.uint8)
        if self.extractor is not None:
            self.extractor.extract(dummy_bgr, timestamp_ms=int(time.perf_counter() * 1000))
        if self.prebuilt_clf is not None:
            self.prebuilt_clf.recognize(dummy_bgr, domain=self._domain, language=self._language)
        if self.classifier is not None:
            dummy_seq = np.zeros(
                (SEQ_LEN, self.cfg.landmarks.engineered_feature_dim), dtype=np.float32
            )
            self.classifier.predict_proba(dummy_seq)
        if self.alpha_clf is not None:
            dummy_crop = np.zeros((128, 128, 3), dtype=np.uint8)
            self.alpha_clf.predict(dummy_crop)
        if self.lip_tracker is not None and self.lip_tracker._onnx_clf is not None:
            dummy_lip = np.zeros((LIP_SEQ_LEN, LIP_FEATURE_DIM), dtype=np.float32)
            self.lip_tracker._onnx_clf.predict_proba(dummy_lip)

    def _stream_session(
        self,
        gen: int,
        cam_idx: int,
        flip_h: bool,
        collector: GestureSampleCollector,
    ) -> None:
        self.capture.camera_index = cam_idx
        self.capture.flip_horizontal = flip_h

        if not self.capture.open():
            with self._cond:
                still_wanted = (
                    not self._stop_pending
                    and not self._shutdown
                    and gen == self._stream_generation
                )
            if still_wanted:
                self.camera_error.emit(
                    f"Could not open camera index {cam_idx}.\n\n"
                    "Advice: close other apps using the webcam, check Windows Camera "
                    "permissions, or select a different camera in Settings."
                )
            return

        with self._cond:
            if self._stop_pending or self._shutdown or gen != self._stream_generation:
                self.capture.close()
                return

        if self.extractor is None or self.classifier is None or self.lip_tracker is None:
            try:
                self._load_models()
                self._warmup_models()
            except Exception as exc:
                logger.exception("Model initialization failed")
                traceback.print_exc()
                self.capture.close()
                self.model_error.emit(
                    f"Could not load the configured recognition models:\n\n{exc}"
                )
                return

        self.capture.reset_watchdog()
        self.smoother.reset()
        self.alpha_builder.reset()
        if self.lip_tracker is not None:
            self.lip_tracker.reset()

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
            "is_confident": False,
            "mean_confidence": 0.0,
            "hand_detected": False,
            "face_detected": False,
            "lip_cue": "Neutral",
            "fps": 0.0,
            "latency_ms": 0.0,
            "infer_ms": 0.0,
            "generation": gen,
        }

        try:
            while True:
                with self._cond:
                    if (
                        not self._streaming
                        or self._stop_pending
                        or self._shutdown
                        or self._start_pending
                        or gen != self._stream_generation
                    ):
                        break
                    reload_now = self._reload_requested
                    self._reload_requested = False

                if reload_now:
                    try:
                        self._load_models(force_reload=True)
                        self._warmup_models()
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
                            "No camera frames received after 3 reconnection attempts.\n\n"
                            "Advice: check that your webcam is plugged in and not used by another app."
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
                        elif rec_frames:
                            rec_frames.clear()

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
                                last_status["is_confident"] = (
                                    conf >= self.alpha_builder.confidence_threshold
                                )
                                emitted_l = self.alpha_builder.update(letter, conf)
                                if emitted_l:
                                    self.letter_emitted.emit(emitted_l, conf)

                        elif len(seq_buffer) == SEQ_LEN and self.classifier is not None:
                            if not ext.hand_detected:
                                last_prebuilt_gesture = None
                            if sum(hand_flags) < 8:
                                self.smoother.mark_idle()
                                last_status["label"] = "Listening..."
                                last_status["confidence"] = 0.0
                                last_status["is_confident"] = False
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
                                last_status["is_confident"] = res.is_confident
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
                                        last_status["is_confident"] = True
                                        self.prebuilt_emitted.emit(
                                            pb.gesture, pb.score, pb.phrase
                                        )

                        self.extractor.draw_landmarks(rgb, ext, draw_face_subset=False)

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
                last_status["generation"] = gen

                h, w, ch = rgb.shape
                qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
                with self._cond:
                    if self._stop_pending or self._shutdown or gen != self._stream_generation:
                        break
                self.frame_ready.emit(qimg, dict(last_status))
        finally:
            with self._cond:
                self._streaming = False
            self.capture.close()

    def run(self) -> None:
        try:
            self._load_models()
            self._warmup_models()
        except Exception as exc:
            logger.exception("Background model preload failed")
            self.model_error.emit(
                f"Could not load the configured recognition models:\n\n{exc}"
            )

        db = SilentSpeakDB(self.cfg.resolve_writable(self.cfg.paths.database_path))
        collector = GestureSampleCollector(
            raw_data_dir=self.cfg.resolve_writable(self.cfg.paths.raw_data_dir),
            vocabulary_path=self.cfg.resolve_read(self.cfg.paths.vocabulary_path),
            db=db,
            custom_vocabulary_path=(custom_vocabulary_path() if is_frozen() else None),
        )

        try:
            while True:
                with self._cond:
                    while (
                        not self._start_pending
                        and not self._reload_requested
                        and not self._shutdown
                    ):
                        self._cond.wait()
                    if self._shutdown:
                        break
                    reload_now = self._reload_requested
                    self._reload_requested = False
                    start_now = self._start_pending
                    if start_now:
                        self._start_pending = False
                        self._stop_pending = False
                        self._streaming = True
                        gen = self._stream_generation
                        cam_idx = self._camera_index
                        flip_h = self._flip_horizontal
                    else:
                        gen = self._stream_generation
                        cam_idx = self._camera_index
                        flip_h = self._flip_horizontal

                if reload_now:
                    try:
                        self._load_models(force_reload=True)
                        self._warmup_models()
                        self.smoother.reset()
                    except Exception:
                        logger.exception("Model hot-reload failed")
                        traceback.print_exc()

                if start_now:
                    self._stream_session(gen, cam_idx, flip_h, collector)
        finally:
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


def _validate_required_models(cfg: SilentSpeakConfig) -> None:
    """Fail fast with a clear error if any configured inference model is missing."""
    required = [
        ("word recognition model", cfg.resolve_read(cfg.inference.model_path)),
        ("word classes file", cfg.resolve_read(cfg.inference.classes_path)),
        ("alphabet model", cfg.resolve_read(cfg.inference.alphabet_model_path)),
        ("alphabet classes file", cfg.resolve_read(cfg.inference.alphabet_classes_path)),
        ("lip-cue model", cfg.resolve_read(cfg.inference.lip_model_path)),
        ("lip-cue classes file", cfg.resolve_read(cfg.inference.lip_classes_path)),
        (
            "MediaPipe Holistic model",
            cfg.resolve_read(cfg.paths.artifacts_dir)
            / "mediapipe_models"
            / "holistic_landmarker.task",
        ),
        (
            "MediaPipe GestureRecognizer model",
            cfg.resolve_read(cfg.inference.prebuilt_gesture_model_path),
        ),
    ]
    missing = [f"{label}: {path}" for label, path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required recognition model files are missing:\n  " + "\n  ".join(missing)
        )


class SilentSpeakWindow(QMainWindow):
    """Main desktop application window for SilentSpeak."""

    def __init__(self, cfg: Optional[SilentSpeakConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or load_config()
        self.cfg.ensure_dirs()
        _validate_required_models(self.cfg)

        self.setWindowTitle(
            f"{self.cfg.app.name} v{__version__} — Offline Sign Language Translator"
        )
        ico_path = resource_path("silentspeak/assets/app.ico")
        if ico_path.is_file():
            self.setWindowIcon(QIcon(str(ico_path)))
        self.setMinimumSize(1120, 680)
        self.resize(1280, 780)

        self.db = SilentSpeakDB(self.cfg.resolve_writable(self.cfg.paths.database_path))
        self.sentence_builder = SentenceBuilder(
            vocabulary_path=self.cfg.resolve_read(self.cfg.paths.vocabulary_path),
            domain=self.cfg.app.default_domain,
            language=self.cfg.app.default_language,
            custom_vocabulary_path=(custom_vocabulary_path() if is_frozen() else None),
        )
        self.tts = OfflineTTS(
            enabled=self.cfg.tts.enabled,
            rate=self.cfg.tts.rate,
            volume=self.cfg.tts.volume,
        )
        self.spelled_letters: list[str] = []

        # Load persistent user settings from %APPDATA%/SilentSpeak/settings.json
        self._user_settings: UserSettings = load_user_settings(self.cfg)
        self._text_scale: int = self._user_settings.text_scale_pct
        self._theme_choice: str = self._user_settings.theme
        self._keyboard_nav: bool = False
        self._is_recording_active: bool = False

        self._worker: Optional[InferenceWorker] = None
        self._camera_active: bool = False
        self._camera_starting: bool = False
        self._stream_generation: int = 0
        self._cached_cameras: Optional[list[tuple[str, int]]] = None
        self._cached_voices: Optional[list[str]] = None
        self._live_mode_choice: str = "Auto"
        self._active_mode: str = self._user_settings.translation_mode
        self._settings_return_page: Optional[QWidget] = None
        self._confidence_threshold: float = float(self.cfg.inference.confidence_threshold)
        self._bg_worker: Optional[BackgroundTaskWorker] = None
        self._session_id: Optional[int] = None
        self._admin_unlocked = False
        self._admin_idle_timeout_ms = 5 * 60 * 1000
        self._rec_countdown_left: int = 0
        self._rec_pending: Optional[dict] = None
        self._rec_burst_total: int = 0
        self._rec_burst_done: int = 0
        self._low_fps_since: Optional[float] = None
        self._latencies: Deque[float] = deque(maxlen=60)
        self._last_phrase_time: float = 0.0
        self._pending_speak_phrase: Optional[str] = None
        self._sentence_history: Deque[str] = deque(maxlen=10)
        self._last_tip_update: float = 0.0
        self._last_luma: float = 128.0
        self._last_recorded_clip: Optional[tuple[str, str]] = None

        # Apply persisted voice & camera preferences to backend config/TTS
        self.tts.set_language(self.sentence_builder.language)
        self.tts.set_rate(self._user_settings.tts_rate)
        self.tts.set_volume(self._user_settings.tts_volume / 100.0)
        self.tts.set_voice(self._user_settings.tts_voice)
        self.cfg.camera.index = self._user_settings.camera_index
        self.cfg.camera.flip_horizontal = self._user_settings.mirror_camera

        self._build_ui()
        self._apply_theme()
        self._setup_tab_order()

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
            hints = app.styleHints()
            if hasattr(hints, "colorSchemeChanged"):
                hints.colorSchemeChanged.connect(self._on_system_color_scheme_changed)

        # First-run 3-step onboarding overlay
        if not self._user_settings.onboarding_done:
            self.onboarding_overlay.reset_and_show()
        else:
            self.onboarding_overlay.setVisible(False)

        self._pause_timer = QTimer(self)
        self._pause_timer.timeout.connect(self._check_pause_speak)
        self._pause_timer.start(250)

        self._sys_timer = QTimer(self)
        self._sys_timer.timeout.connect(self._update_system_metrics)
        self._sys_timer.start(1000)

        self._admin_idle_timer = QTimer(self)
        self._admin_idle_timer.setSingleShot(True)
        self._admin_idle_timer.timeout.connect(self._lock_admin)

        self._rec_countdown_timer = QTimer(self)
        self._rec_countdown_timer.setInterval(1000)
        self._rec_countdown_timer.timeout.connect(self._on_countdown_tick)

        self._camera_start_timer = QTimer(self)
        self._camera_start_timer.setSingleShot(True)
        self._camera_start_timer.setInterval(10000)
        self._camera_start_timer.timeout.connect(self._on_camera_start_timeout)

        # Preload & warm up models and cache camera/voice lists in background at launch
        self._init_worker()
        self._device_worker = DeviceCacheWorker(self)
        self._device_worker.devices_ready.connect(self._on_devices_cached)
        self._device_worker.start()

    def _init_worker(self) -> None:
        self._worker = InferenceWorker(self.cfg, mode=self._active_mode)
        self._worker.set_context(
            self.sentence_builder.domain, self.sentence_builder.language
        )
        self._worker.set_confidence_threshold(self._confidence_threshold)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.gesture_emitted.connect(self._on_gesture_emitted)
        self._worker.letter_emitted.connect(self._on_letter_emitted)
        self._worker.prebuilt_emitted.connect(self._on_prebuilt_emitted)
        self._worker.camera_error.connect(self._on_camera_error)
        self._worker.model_error.connect(self._on_model_error)
        self._worker.sample_recorded.connect(self._on_sample_recorded)
        self._worker.record_progress.connect(self._on_record_progress)
        self._worker.record_status.connect(self.rec_status_lbl.setText)
        self._worker.start()

    def _on_devices_cached(
        self, cameras: list[tuple[str, int]], voices: list[str]
    ) -> None:
        self._cached_cameras = cameras
        self._cached_voices = voices
        if hasattr(self, "settings_tab"):
            self.settings_tab.set_devices(
                cameras,
                voices,
                current_camera_index=self._user_settings.camera_index,
                current_voice=self._user_settings.tts_voice,
            )

    def _current_tokens(self):
        return resolve_theme_tokens(self._theme_choice)

    def _on_system_color_scheme_changed(self, *_args) -> None:
        if self._theme_choice == "System":
            self._apply_theme()

    def _apply_theme(self) -> None:
        tokens = self._current_tokens()
        qss = build_stylesheet(tokens, self._text_scale)
        self.setStyleSheet(qss)
        if hasattr(self, "camera_surface"):
            self.camera_surface.apply_tokens(tokens)
        if hasattr(self, "onboarding_overlay"):
            self.onboarding_overlay.apply_tokens(tokens)
        if hasattr(self, "admin_video_label"):
            self.admin_video_label.setStyleSheet(
                f"background-color: {tokens.video_bg}; border: 1px solid {tokens.border}; "
                f"border-radius: 10px; color: {tokens.text_muted};"
            )
        if hasattr(self, "rec_indicator_lbl"):
            self._set_rec_indicator(self._is_recording_active)

    def _speak_directory_word(self, word: str) -> None:
        self.tts.set_language(self.sentence_builder.language)
        spoken = (
            self.sentence_builder.get_phrase_for_gesture(word)
            if self.sentence_builder.language == "hi"
            else word
        )
        self.tts.speak(spoken, force=True)

    def _build_settings_tab(self) -> SettingsPage:
        page = SettingsPage(
            settings=self._user_settings,
            app_name=self.cfg.app.name,
            app_version=__version__,
            cached_cameras=self._cached_cameras,
            cached_voices=self._cached_voices,
        )
        page.back_requested.connect(self._leave_settings_page)
        page.text_scale_changed.connect(self._on_text_scale_changed)
        page.theme_changed.connect(self._on_theme_changed)
        # CONNECTS TO EXISTING BACKEND: self.tts.set_rate & self.tts.set_volume
        page.voice_rate_changed.connect(self._on_voice_rate_changed)
        page.voice_volume_changed.connect(self._on_voice_volume_changed)
        page.voice_name_changed.connect(self._on_voice_name_changed)
        page.test_voice_requested.connect(self._test_voice)
        # CONNECTS TO EXISTING BACKEND: self._on_mode_changed
        page.translation_mode_changed.connect(self._on_mode_changed)
        # CONNECTS TO EXISTING BACKEND: self.cfg.camera (used by InferenceWorker)
        page.camera_index_changed.connect(self._on_camera_index_changed)
        page.mirror_camera_changed.connect(self._on_mirror_camera_changed)
        page.reset_defaults_requested.connect(self._reset_settings_to_defaults)
        page.open_admin_requested.connect(self._on_lock_icon_clicked)
        return page

    def _build_ui(self) -> None:
        # Use QStackedWidget so Settings & Admin are full pages (not popups/tabs)
        self.tabs = QStackedWidget()
        self.setCentralWidget(self.tabs)

        self.directory_tab = SignDirectoryPage(
            manifest_path=self.cfg.resolve_read("data/sign_directory/manifest.json"),
            vocab_path=self.cfg.resolve_read(self.cfg.paths.vocabulary_path),
            speak_callback=self._speak_directory_word,
            custom_manifest_path=(custom_manifest_path() if is_frozen() else None),
        )
        self.live_tab = self._build_live_tab()
        self.directory_tab.set_current_situation(self.domain_combo.currentText())
        self.directory_tab.back_requested.connect(
            lambda: self.tabs.setCurrentWidget(self.live_tab)
        )
        self.directory_tab.manifest_reloaded.connect(self._sync_live_directory_panel)
        self.settings_tab = self._build_settings_tab()
        self.admin_tab = self._build_admin_tab()

        self.tabs.addWidget(self.live_tab)
        self.tabs.addWidget(self.directory_tab)
        self.tabs.addWidget(self.settings_tab)
        self.tabs.addWidget(self.admin_tab)
        self.tabs.setCurrentWidget(self.live_tab)

    def _sync_live_directory_panel(self) -> None:
        if hasattr(self, "live_directory_panel") and hasattr(self, "directory_tab"):
            self.live_directory_panel.reload_entries(
                self.directory_tab._entries,
                self.directory_tab._thumb_cache,
            )
            if hasattr(self, "_right_dir_btn"):
                self._right_dir_btn.setText(
                    f"Directory ({len(self.directory_tab._entries)})"
                )

    def _switch_right_panel(self, index: int) -> None:
        self._right_stack.setCurrentIndex(index)
        self._right_controls_btn.setChecked(index == 0)
        self._right_dir_btn.setChecked(index == 1)

    def _open_sign_directory(self, focus_current: bool = False) -> None:
        word = None
        if focus_current:
            lbl_text = self.detected_sign_lbl.text().split("·")[0].strip()
            if lbl_text and "listening" not in lbl_text.lower() and "idle" not in lbl_text.lower():
                word = lbl_text
        self.directory_tab.open_for_word_or_situation(
            word=word,
            situation=self.domain_combo.currentText(),
        )
        self.tabs.setCurrentWidget(self.directory_tab)

    def _open_settings_page(self) -> None:
        cur = self.tabs.currentWidget()
        if cur is not self.settings_tab:
            self._settings_return_page = cur
        self.tabs.setCurrentWidget(self.settings_tab)
        self.settings_tab.load_from_settings(self._user_settings)

    def _leave_settings_page(self) -> None:
        target = self._settings_return_page
        if (
            target is None
            or target is self.settings_tab
            or self.tabs.indexOf(target) < 0
            or (target is self.admin_tab and not self._admin_unlocked)
        ):
            target = self.live_tab
        self.tabs.setCurrentWidget(target)

    def _build_live_tab(self) -> QWidget:
        """Build Page 1: Live Translation (focused controls, fits cleanly at 1280x720)."""
        tab_host = QWidget()
        host_stack = QStackedLayout(tab_host)
        host_stack.setStackingMode(QStackedLayout.StackingMode.StackAll)
        host_stack.setContentsMargins(0, 0, 0, 0)

        content_widget = QWidget()
        root = QVBoxLayout(content_widget)
        root.setContentsMargins(16, 12, 16, 16)
        root.setSpacing(12)

        # ------------------------------------------------------------------
        # 1. Top Bar: Title, Status Chip, Warnings/Tips, Settings, Help, Lock
        # ------------------------------------------------------------------
        top_bar = QHBoxLayout()
        top_bar.setSpacing(10)

        app_title = QLabel(self.cfg.app.name)
        app_title.setObjectName("SectionTitle")

        self.privacy_banner = QLabel("● Camera idle  ·  100% Offline")
        self.privacy_banner.setObjectName("OfflineBadgeIdle")
        self.privacy_banner.setToolTip(
            "All camera tracking, sign recognition, and speech run locally with zero internet calls."
        )

        # Shown ONLY while camera is running; amber for warnings, neutral for tips
        self.alert_banner = QLabel("")
        self.alert_banner.setObjectName("AlertBanner")
        self.alert_banner.setVisible(False)

        self.directory_btn = QPushButton("📖  Sign Directory")
        self.directory_btn.setObjectName("GhostBtn")
        self.directory_btn.setMinimumHeight(44)
        self.directory_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.directory_btn.setToolTip("Open Sign Directory to browse & learn ISL signs")
        self.directory_btn.clicked.connect(lambda: self._open_sign_directory(focus_current=False))

        self.open_settings_btn = QPushButton("⚙")
        self.open_settings_btn.setObjectName("IconGhostBtn")
        self.open_settings_btn.setMinimumSize(44, 44)
        self.open_settings_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_settings_btn.setToolTip("Settings (Theme, Text size, Voice, Mode, Camera)")
        self.open_settings_btn.clicked.connect(self._open_settings_page)

        self.help_btn = QPushButton("?  Help")
        self.help_btn.setObjectName("GhostBtn")
        self.help_btn.setMinimumHeight(44)
        self.help_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.help_btn.setToolTip("Show 3-step getting started guide")
        self.help_btn.clicked.connect(lambda: self.onboarding_overlay.reset_and_show())

        self.admin_lock_btn = QPushButton("🔒")
        self.admin_lock_btn.setObjectName("IconGhostBtn")
        self.admin_lock_btn.setMinimumSize(44, 44)
        self.admin_lock_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.admin_lock_btn.setToolTip("Admin & Developer Tools (PIN protected)")
        self.admin_lock_btn.clicked.connect(self._on_lock_icon_clicked)

        top_bar.addWidget(app_title)
        top_bar.addWidget(self.privacy_banner)
        top_bar.addWidget(self.alert_banner)
        top_bar.addStretch(1)
        top_bar.addWidget(self.directory_btn)
        top_bar.addWidget(self.open_settings_btn)
        top_bar.addWidget(self.help_btn)
        top_bar.addWidget(self.admin_lock_btn)
        root.addLayout(top_bar)

        # ------------------------------------------------------------------
        # 2. Middle Workspace: Left Camera Feed (~66%) | Right Controls (~34%)
        # ------------------------------------------------------------------
        mid_layout = QHBoxLayout()
        mid_layout.setSpacing(16)

        # Left: Camera Surface (empty state CTA -> live video + 70% black overlay cards)
        self.camera_surface = CameraSurface()
        # CONNECTS TO EXISTING BACKEND: self._toggle_camera
        self.camera_surface.start_requested.connect(self._toggle_camera)
        self.video_label = self.camera_surface.video_label
        mid_layout.addWidget(self.camera_surface, 3)

        # Right: Focused Controls Card (ONLY Start/Stop, Language, Situation,
        # Words|Alphabet|Auto, Auto-Speak, Sensitivity — fits without scrolling at 1280x720)
        right_panel = QWidget()
        right_panel.setMinimumWidth(330)
        right_panel.setMaximumWidth(400)
        right_col = QVBoxLayout(right_panel)
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(10)

        right_switch_row = QHBoxLayout()
        right_switch_row.setSpacing(6)
        self._right_controls_btn = QPushButton("Controls")
        self._right_controls_btn.setObjectName("CategoryPill")
        self._right_controls_btn.setCheckable(True)
        self._right_controls_btn.setChecked(True)
        self._right_controls_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self._right_dir_btn = QPushButton(
            f"Directory ({len(self.directory_tab._entries)})"
        )
        self._right_dir_btn.setObjectName("CategoryPill")
        self._right_dir_btn.setCheckable(True)
        self._right_dir_btn.setChecked(False)
        self._right_dir_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        right_switch_row.addWidget(self._right_controls_btn, 1)
        right_switch_row.addWidget(self._right_dir_btn, 1)
        right_col.addLayout(right_switch_row)

        self._right_stack = QStackedWidget()
        controls_page = QWidget()
        controls_vbox = QVBoxLayout(controls_page)
        controls_vbox.setContentsMargins(0, 0, 0, 0)
        controls_vbox.setSpacing(0)

        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        ctrl_card.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum
        )
        ctrl_layout = QVBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(14, 12, 14, 12)
        ctrl_layout.setSpacing(8)

        self.start_btn = QPushButton("▶  Start Camera")
        self.start_btn.setObjectName("PrimaryBtn")
        self.start_btn.setMinimumHeight(42)
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.setToolTip("Start or stop webcam translation (Shortcut: Space)")
        # CONNECTS TO EXISTING BACKEND: self._toggle_camera
        self.start_btn.clicked.connect(self._toggle_camera)
        ctrl_layout.addWidget(self.start_btn)

        # Language
        lang_col = QVBoxLayout()
        lang_col.setSpacing(4)
        lang_lbl = QLabel("Language")
        lang_lbl.setObjectName("SecondaryText")
        self.lang_combo = QComboBox()
        lang_items = (
            ["English (en)", "Hindi (hi)"]
            if self.cfg.app.enable_hindi_flag
            else ["English (en)"]
        )
        self.lang_combo.addItems(lang_items)
        self.lang_combo.setToolTip("Choose spoken and written output language")
        # CONNECTS TO EXISTING BACKEND: self._on_lang_changed
        self.lang_combo.currentIndexChanged.connect(self._on_lang_changed)
        lang_col.addWidget(lang_lbl)
        lang_col.addWidget(self.lang_combo)
        ctrl_layout.addLayout(lang_col)

        # Situation (renamed from Domain Pack)
        sit_col = QVBoxLayout()
        sit_col.setSpacing(4)
        sit_lbl = QLabel("Situation")
        sit_lbl.setObjectName("SecondaryText")
        self.domain_combo = QComboBox()
        self.domain_combo.addItems(list(self.sentence_builder.SUPPORTED_DOMAINS))
        self.domain_combo.setCurrentText(self.cfg.app.default_domain)
        self.domain_combo.setToolTip(
            "Tailor translated sentences for your situation (General, Hospital, or Bank)"
        )
        # CONNECTS TO EXISTING BACKEND: self._on_domain_changed
        self.domain_combo.currentTextChanged.connect(self._on_domain_changed)
        sit_col.addWidget(sit_lbl)
        sit_col.addWidget(self.domain_combo)
        ctrl_layout.addLayout(sit_col)

        # Signing Input: Words | Alphabet | Auto
        mode_col = QVBoxLayout()
        mode_col.setSpacing(6)
        mode_lbl = QLabel("Signing Input")
        mode_lbl.setObjectName("SecondaryText")
        mode_col.addWidget(mode_lbl)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        self._live_mode_buttons: dict[str, QPushButton] = {}
        mode_tip = (
            "Words: full sign words.\n"
            "Alphabet: A-Z fingerspelling.\n"
            "Auto: uses your Settings preference (Hands + lips or Hands only)."
        )
        for choice in ("Words", "Alphabet", "Auto"):
            btn = QPushButton(choice)
            btn.setCheckable(True)
            btn.setMinimumHeight(44)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(mode_tip)
            # CONNECTS TO EXISTING BACKEND: self._on_live_mode_selected -> worker.set_mode
            btn.clicked.connect(lambda _=False, c=choice: self._on_live_mode_selected(c))
            self._live_mode_buttons[choice] = btn
            mode_row.addWidget(btn)
        mode_col.addLayout(mode_row)
        ctrl_layout.addLayout(mode_col)
        self._on_live_mode_selected("Auto")

        # Auto-Speak Toggle Switch with clear ON/OFF state
        self.speak_chk = QPushButton()
        self.speak_chk.setObjectName("AutoSpeakToggle")
        self.speak_chk.setCheckable(True)
        self.speak_chk.setChecked(self.cfg.tts.enabled)
        self.speak_chk.setMinimumHeight(44)
        self.speak_chk.setCursor(Qt.CursorShape.PointingHandCursor)
        self.speak_chk.setToolTip(
            "Turn automatic offline voice output ON or OFF when signs are recognized"
        )
        # CONNECTS TO EXISTING BACKEND: self.tts.set_enabled
        self.speak_chk.toggled.connect(self._on_auto_speak_toggled)
        self._on_auto_speak_toggled(self.cfg.tts.enabled)
        ctrl_layout.addWidget(self.speak_chk)

        # Sensitivity (Low / Medium / High, default Medium)
        sens_col = QVBoxLayout()
        sens_col.setSpacing(6)
        sens_lbl = QLabel("Sensitivity")
        sens_lbl.setObjectName("SecondaryText")
        sens_col.addWidget(sens_lbl)

        sens_row = QHBoxLayout()
        sens_row.setSpacing(6)
        self._sens_buttons: dict[str, QPushButton] = {}
        sens_tooltip = (
            "Low: fewer accidental matches (requires clearer signs).\n"
            "Medium: balanced everyday accuracy (default).\n"
            "High: picks up quick or subtle signs more easily."
        )
        for level in ("Low", "Medium", "High"):
            btn = QPushButton(level)
            btn.setCheckable(True)
            btn.setMinimumHeight(44)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(sens_tooltip)
            btn.clicked.connect(lambda _=False, lvl=level: self._on_sensitivity_selected(lvl))
            self._sens_buttons[level] = btn
            sens_row.addWidget(btn)
        sens_col.addLayout(sens_row)
        ctrl_layout.addLayout(sens_col)

        # Default Medium sensitivity (0.55)
        self._on_sensitivity_selected("Medium")

        controls_vbox.addWidget(ctrl_card)
        controls_vbox.addStretch(1)

        self.live_directory_panel = LiveSignDirectoryPanel(
            entries=self.directory_tab._entries,
            thumbnail_cache=self.directory_tab._thumb_cache,
        )
        self.live_directory_panel.open_full_requested.connect(
            lambda: self._open_sign_directory(focus_current=False)
        )
        self.live_directory_panel.entry_clicked.connect(
            self.directory_tab._open_detail_dialog
        )

        self._right_stack.addWidget(controls_page)
        self._right_stack.addWidget(self.live_directory_panel)
        self._right_controls_btn.clicked.connect(lambda: self._switch_right_panel(0))
        self._right_dir_btn.clicked.connect(lambda: self._switch_right_panel(1))
        right_col.addWidget(self._right_stack, 1)

        mid_layout.addWidget(right_panel, 1)
        root.addLayout(mid_layout, 1)

        # ------------------------------------------------------------------
        # 3. Bottom Output Panel (Largest Element on Screen)
        # ------------------------------------------------------------------
        output_card = QFrame()
        output_card.setObjectName("OutputCard")
        out_vbox = QVBoxLayout(output_card)
        out_vbox.setContentsMargins(20, 14, 20, 16)
        out_vbox.setSpacing(10)

        # Top meta row: Listening... / confident sign + % | sign sequence trail
        meta_row = QHBoxLayout()
        meta_row.setSpacing(12)

        self.detected_sign_lbl = QLabel("Camera idle  ·  Press Start Camera to begin")
        self.detected_sign_lbl.setObjectName("DetectedSignLine")

        self.tokens_label = QLabel("Signs: —")
        self.tokens_label.setObjectName("MutedText")

        self.how_to_sign_btn = QPushButton("📖  How to sign?")
        self.how_to_sign_btn.setObjectName("GhostBtn")
        self.how_to_sign_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.how_to_sign_btn.setToolTip("Open Sign Directory for the current sign or situation")
        self.how_to_sign_btn.clicked.connect(lambda: self._open_sign_directory(focus_current=True))

        meta_row.addWidget(self.detected_sign_lbl)
        meta_row.addStretch(1)
        meta_row.addWidget(self.tokens_label)
        meta_row.addWidget(self.how_to_sign_btn)
        out_vbox.addLayout(meta_row)

        # Main hero row: Large bold translated sentence + Action Buttons
        hero_row = QHBoxLayout()
        hero_row.setSpacing(16)

        self.caption_label = QLabel("Your translated sentence will appear here")
        self.caption_label.setObjectName("HeroSentence")
        self.caption_label.setWordWrap(True)
        self.caption_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.caption_label.setMinimumHeight(52)
        hero_row.addWidget(self.caption_label, 1)

        actions_row = QHBoxLayout()
        actions_row.setSpacing(8)

        self.speak_now_btn = QPushButton("🔊  Speak")
        self.speak_now_btn.setObjectName("PrimaryBtn")
        self.speak_now_btn.setMinimumHeight(46)
        self.speak_now_btn.setMinimumWidth(116)
        self.speak_now_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.speak_now_btn.setToolTip("Speak the current sentence aloud (Shortcut: Enter)")
        # CONNECTS TO EXISTING BACKEND: self.tts.speak
        self.speak_now_btn.clicked.connect(self._speak_current_output)

        self.space_btn = QPushButton("␣  Space")
        self.space_btn.setMinimumHeight(46)
        self.space_btn.setToolTip("Add a word space when spelling letters")
        # CONNECTS TO EXISTING BACKEND: self._alpha_space
        self.space_btn.clicked.connect(self._alpha_space)

        self.bksp_btn = QPushButton("⌫  Back")
        self.bksp_btn.setMinimumHeight(46)
        self.bksp_btn.setToolTip("Delete the last letter or word (Shortcut: Backspace)")
        # CONNECTS TO EXISTING BACKEND: self._alpha_backspace
        self.bksp_btn.clicked.connect(self._alpha_backspace)

        self.clear_btn = QPushButton("✕  Clear")
        self.clear_btn.setMinimumHeight(46)
        self.clear_btn.setToolTip("Clear current translation (Shortcut: Esc)")
        # CONNECTS TO EXISTING BACKEND: self._clear_captions
        self.clear_btn.clicked.connect(self._clear_captions)

        self.copy_btn = QPushButton("📋  Copy")
        self.copy_btn.setMinimumHeight(46)
        self.copy_btn.setToolTip("Copy the translated sentence to clipboard")
        self.copy_btn.clicked.connect(self._copy_current_output)

        actions_row.addWidget(self.speak_now_btn)
        actions_row.addWidget(self.space_btn)
        actions_row.addWidget(self.bksp_btn)
        actions_row.addWidget(self.clear_btn)
        actions_row.addWidget(self.copy_btn)
        hero_row.addLayout(actions_row)
        out_vbox.addLayout(hero_row)

        # Single Recent Phrases control (slim horizontal scrollbar, click = speak again)
        recent_row = QHBoxLayout()
        recent_row.setSpacing(10)
        recent_lbl = QLabel("Recent:")
        recent_lbl.setObjectName("SecondaryText")
        recent_row.addWidget(recent_lbl)

        self.history_drawer = QScrollArea()
        self.history_drawer.setWidgetResizable(True)
        self.history_drawer.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.history_drawer.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.history_drawer.setFixedHeight(42)
        self.history_host = QWidget()
        self.history_row = QHBoxLayout(self.history_host)
        self.history_row.setContentsMargins(0, 2, 0, 2)
        self.history_row.setSpacing(8)
        self.history_drawer.setWidget(self.history_host)
        recent_row.addWidget(self.history_drawer, 1)
        out_vbox.addLayout(recent_row)
        self._refresh_history_bar()

        root.addWidget(output_card)

        # Layer 0: main content, Layer 1: 3-step onboarding overlay
        self.onboarding_overlay = OnboardingOverlay()
        self.onboarding_overlay.completed.connect(self._on_onboarding_completed)

        host_stack.addWidget(content_widget)
        host_stack.addWidget(self.onboarding_overlay)
        return tab_host

    def _build_admin_tab(self) -> QWidget:
        """Build Page 4: Admin & Developer Tools (hidden behind PIN lock, never a tab)."""
        admin_tab = QWidget()
        admin_layout = QVBoxLayout(admin_tab)
        admin_layout.setContentsMargins(16, 12, 16, 16)
        admin_layout.setSpacing(12)

        # Header Row (aligned with Sign Directory & Settings)
        header_row = QHBoxLayout()
        header_row.setSpacing(10)

        self.admin_back_btn = QPushButton("←  Back to Live")
        self.admin_back_btn.setObjectName("GhostBtn")
        self.admin_back_btn.setMinimumHeight(44)
        self.admin_back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.admin_back_btn.setToolTip("Return to Live Translation")
        self.admin_back_btn.clicked.connect(lambda: self.tabs.setCurrentWidget(self.live_tab))

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_lbl = QLabel("Admin & Developer Tools")
        title_lbl.setObjectName("SectionTitle")
        sub_lbl = QLabel(
            "Record custom signs, retrain the offline model, inspect metrics, and manage logs"
        )
        sub_lbl.setObjectName("SecondaryText")
        title_col.addWidget(title_lbl)
        title_col.addWidget(sub_lbl)

        self.admin_status_lbl = QLabel("🔒 Locked")
        self.admin_status_lbl.setObjectName("OfflineBadgeIdle")

        self.change_pin_btn = QPushButton("🔑  Change PIN")
        self.change_pin_btn.setObjectName("GhostBtn")
        self.change_pin_btn.setMinimumHeight(44)
        self.change_pin_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.change_pin_btn.setToolTip("Change the Admin PIN")
        self.change_pin_btn.setEnabled(False)
        self.change_pin_btn.clicked.connect(self._open_change_pin)

        self.unlock_btn = QPushButton("🔓  Unlock Admin")
        self.unlock_btn.setObjectName("PrimaryBtn")
        self.unlock_btn.setMinimumHeight(44)
        self.unlock_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.unlock_btn.clicked.connect(self._unlock_admin)

        header_row.addWidget(self.admin_back_btn)
        header_row.addLayout(title_col, 1)
        header_row.addWidget(self.admin_status_lbl)
        header_row.addWidget(self.change_pin_btn)
        header_row.addWidget(self.unlock_btn)
        admin_layout.addLayout(header_row)

        admin_scroll = QScrollArea()
        admin_scroll.setWidgetResizable(True)
        admin_scroll.setFrameShape(QFrame.Shape.NoFrame)
        admin_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.admin_panel = QWidget()
        self.admin_panel.setEnabled(False)
        ap_layout = QVBoxLayout(self.admin_panel)
        ap_layout.setContentsMargins(0, 0, 8, 8)
        ap_layout.setSpacing(14)

        # ------------------------------------------------------------------
        # Card 1: Live Pipeline & System Metrics
        # ------------------------------------------------------------------
        metrics_card = QFrame()
        metrics_card.setObjectName("Card")
        metrics_vbox = QVBoxLayout(metrics_card)
        metrics_vbox.setContentsMargins(16, 14, 16, 14)
        metrics_vbox.setSpacing(10)

        metrics_head = QHBoxLayout()
        metrics_title = QLabel("Live Pipeline & System Metrics")
        metrics_title.setObjectName("SectionTitle")
        metrics_sub = QLabel("Real-time camera, ONNX inference, and resource usage")
        metrics_sub.setObjectName("MutedText")
        metrics_head.addWidget(metrics_title)
        metrics_head.addStretch(1)
        metrics_head.addWidget(metrics_sub)
        metrics_vbox.addLayout(metrics_head)

        tiles_row = QHBoxLayout()
        tiles_row.setSpacing(10)

        def _make_metric_tile(caption: str, initial_val: str) -> tuple[QFrame, QLabel]:
            tile = QFrame()
            tile.setObjectName("MetricTile")
            tv = QVBoxLayout(tile)
            tv.setContentsMargins(12, 10, 12, 10)
            tv.setSpacing(2)
            cap_lbl = QLabel(caption)
            cap_lbl.setObjectName("MutedText")
            val_lbl = QLabel(initial_val)
            val_lbl.setObjectName("MetricValue")
            tv.addWidget(cap_lbl)
            tv.addWidget(val_lbl)
            return tile, val_lbl

        fps_tile, self.fps_lbl = _make_metric_tile("Camera FPS", "0.0")
        lat_tile, self.lat_lbl = _make_metric_tile("Pipeline Latency", "0.0 ms")
        inf_tile, self.inf_lbl = _make_metric_tile("ONNX Inference", "0.0 ms")
        ram_tile, self.ram_lbl = _make_metric_tile("RAM / CPU", "—")
        for tile in (fps_tile, lat_tile, inf_tile, ram_tile):
            tiles_row.addWidget(tile, 1)
        metrics_vbox.addLayout(tiles_row)
        ap_layout.addWidget(metrics_card)

        # ------------------------------------------------------------------
        # Card 2: Custom Gesture Collector & Model Training
        # ------------------------------------------------------------------
        rec_card = QFrame()
        rec_card.setObjectName("Card")
        rec_vbox = QVBoxLayout(rec_card)
        rec_vbox.setContentsMargins(16, 14, 16, 16)
        rec_vbox.setSpacing(12)

        rec_head = QHBoxLayout()
        rec_title = QLabel("Custom Gesture Collector & Model Training")
        rec_title.setObjectName("SectionTitle")
        rec_privacy = QLabel("Landmark .npy only · Zero video stored")
        rec_privacy.setObjectName("OfflineBadgeIdle")
        rec_head.addWidget(rec_title)
        rec_head.addStretch(1)
        rec_head.addWidget(rec_privacy)
        rec_vbox.addLayout(rec_head)

        rec_body = QHBoxLayout()
        rec_body.setSpacing(18)

        # Left column: Preview & Camera Control
        rec_preview_col = QVBoxLayout()
        rec_preview_col.setSpacing(8)
        rec_badge_row = QHBoxLayout()
        self.rec_indicator_lbl = QLabel("STANDBY")
        self.rec_indicator_lbl.setObjectName("MutedText")
        self.rec_count_lbl = QLabel("0 / 10 samples")
        self.rec_count_lbl.setObjectName("SecondaryText")
        rec_badge_row.addWidget(self.rec_indicator_lbl)
        rec_badge_row.addStretch(1)
        rec_badge_row.addWidget(self.rec_count_lbl)
        rec_preview_col.addLayout(rec_badge_row)

        self.admin_video_label = QLabel("Camera preview\n(click Start Camera or Record)")
        self.admin_video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.admin_video_label.setFixedSize(320, 200)

        cam_ctrl_row = QHBoxLayout()
        cam_ctrl_row.setSpacing(8)
        self.admin_cam_btn = QPushButton("▶  Start Camera")
        self.admin_cam_btn.setMinimumHeight(42)
        self.admin_cam_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.admin_cam_btn.clicked.connect(self._toggle_camera)

        self.cancel_rec_btn = QPushButton("Cancel")
        self.cancel_rec_btn.setObjectName("DangerBtn")
        self.cancel_rec_btn.setMinimumHeight(42)
        self.cancel_rec_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_rec_btn.setToolTip("Cancel active countdown or recording")
        self.cancel_rec_btn.setVisible(False)
        self.cancel_rec_btn.clicked.connect(self._cancel_recording)

        cam_ctrl_row.addWidget(self.admin_cam_btn, 1)
        cam_ctrl_row.addWidget(self.cancel_rec_btn)

        rec_preview_col.addWidget(self.admin_video_label)
        rec_preview_col.addLayout(cam_ctrl_row)
        rec_preview_col.addStretch(1)
        rec_body.addLayout(rec_preview_col)

        # Right column: Form + Actions + Progress
        rec_form_col = QVBoxLayout()
        rec_form_col.setSpacing(10)

        form_grid = QGridLayout()
        form_grid.setHorizontalSpacing(12)
        form_grid.setVerticalSpacing(8)

        lbl_title = QLabel("Gesture Label")
        lbl_title.setObjectName("SecondaryText")
        self.rec_label_edit = QLineEdit()
        self.rec_label_edit.setPlaceholderText("e.g., Pain, Doctor, Water, Help")
        self.rec_label_edit.textChanged.connect(self._update_collector_sample_count)

        dom_title = QLabel("Situation / Domain")
        dom_title.setObjectName("SecondaryText")
        self.rec_domain_combo = QComboBox()
        self.rec_domain_combo.addItems(["General", "Hospital", "Bank"])

        phr_title = QLabel("Spoken Phrase")
        phr_title.setObjectName("SecondaryText")
        self.rec_phrase_edit = QLineEdit()
        self.rec_phrase_edit.setPlaceholderText("e.g., I am in pain.")

        meta_row = QHBoxLayout()
        meta_row.setSpacing(10)
        sig_col = QVBoxLayout()
        sig_col.setSpacing(4)
        sig_title = QLabel("Signer Code")
        sig_title.setObjectName("SecondaryText")
        self.rec_signer_edit = QLineEdit("S01")
        self.rec_signer_edit.setMaximumWidth(110)
        sig_col.addWidget(sig_title)
        sig_col.addWidget(self.rec_signer_edit)

        cnt_col = QVBoxLayout()
        cnt_col.setSpacing(4)
        cnt_title = QLabel("Burst Samples")
        cnt_title.setObjectName("SecondaryText")
        self.rec_target_spin = QSpinBox()
        self.rec_target_spin.setRange(1, 100)
        self.rec_target_spin.setValue(10)
        self.rec_target_spin.valueChanged.connect(self._update_collector_sample_count)
        cnt_col.addWidget(cnt_title)
        cnt_col.addWidget(self.rec_target_spin)

        meta_row.addLayout(sig_col)
        meta_row.addLayout(cnt_col)
        meta_row.addStretch(1)

        form_grid.addWidget(lbl_title, 0, 0)
        form_grid.addWidget(dom_title, 0, 1)
        form_grid.addWidget(self.rec_label_edit, 1, 0)
        form_grid.addWidget(self.rec_domain_combo, 1, 1)
        form_grid.addWidget(phr_title, 2, 0)
        form_grid.addWidget(self.rec_phrase_edit, 3, 0)
        form_grid.addLayout(meta_row, 2, 1, 2, 1)
        form_grid.setColumnStretch(0, 3)
        form_grid.setColumnStretch(1, 2)
        rec_form_col.addLayout(form_grid)

        rec_actions_grid = QGridLayout()
        rec_actions_grid.setHorizontalSpacing(10)
        rec_actions_grid.setVerticalSpacing(8)

        self.rec_btn = QPushButton("●  Record Samples (3-2-1)")
        self.rec_btn.setObjectName("PrimaryBtn")
        self.rec_btn.setMinimumHeight(44)
        self.rec_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rec_btn.clicked.connect(lambda: self._record_sample(self.rec_target_spin.value()))

        self.rec_one_btn = QPushButton("Record 1 Sample (3-2-1)")
        self.rec_one_btn.setMinimumHeight(44)
        self.rec_one_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rec_one_btn.clicked.connect(lambda: self._record_sample(1))

        self.attach_dir_btn = QPushButton("📎  Attach Clip to Sign Directory")
        self.attach_dir_btn.setMinimumHeight(44)
        self.attach_dir_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.attach_dir_btn.setToolTip(
            "Attach the latest recorded sample as the Sign Directory reference clip for this sign"
        )
        self.attach_dir_btn.clicked.connect(self._attach_last_clip_to_directory)

        self.retrain_btn = QPushButton(
            "↻  Retrain (Developer Source Only)"
            if is_frozen()
            else "↻  Retrain && Hot-Reload Model"
        )
        self.retrain_btn.setMinimumHeight(44)
        self.retrain_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        if is_frozen():
            self.retrain_btn.setEnabled(False)
            self.retrain_btn.setToolTip(
                "In-app retraining requires running from source with Python and PyTorch. "
                "Recorded .npy samples are saved safely in your user data folder."
            )
        else:
            self.retrain_btn.setToolTip(
                "Prepare dataset, retrain TCN ONNX model, and hot-reload into live recognition"
            )
        self.retrain_btn.clicked.connect(self._trigger_retrain)

        rec_actions_grid.addWidget(self.rec_btn, 0, 0)
        rec_actions_grid.addWidget(self.rec_one_btn, 0, 1)
        rec_actions_grid.addWidget(self.attach_dir_btn, 1, 0)
        rec_actions_grid.addWidget(self.retrain_btn, 1, 1)
        rec_form_col.addLayout(rec_actions_grid)

        self.rec_progress_bar = QProgressBar()
        self.rec_progress_bar.setRange(0, SEQ_LEN)
        self.rec_progress_bar.setValue(0)
        self.rec_progress_bar.setFormat("Capture: %v / %m frames")
        rec_form_col.addWidget(self.rec_progress_bar)

        self.rec_status_lbl = QLabel(
            "Enter a Gesture Label and click 'Record Samples (3-2-1)' (auto-starts camera)."
        )
        self.rec_status_lbl.setObjectName("SecondaryText")
        self.rec_status_lbl.setWordWrap(True)
        rec_form_col.addWidget(self.rec_status_lbl)

        rec_body.addLayout(rec_form_col, 1)
        rec_vbox.addLayout(rec_body)
        ap_layout.addWidget(rec_card)

        # ------------------------------------------------------------------
        # Card 3: Privacy & Local Session Logs (SQLite)
        # ------------------------------------------------------------------
        log_card = QFrame()
        log_card.setObjectName("Card")
        log_vbox = QVBoxLayout(log_card)
        log_vbox.setContentsMargins(16, 14, 16, 14)
        log_vbox.setSpacing(10)

        log_head = QHBoxLayout()
        log_head.setSpacing(10)
        log_title = QLabel("Privacy & Local Session Logs (SQLite)")
        log_title.setObjectName("SectionTitle")
        self.log_count_lbl = QLabel("0 entries")
        self.log_count_lbl.setObjectName("MutedText")

        self.logging_chk = QCheckBox("Enable Local Logging")
        self.logging_chk.setChecked(self.cfg.app.enable_logging)
        self.logging_chk.setToolTip(
            "Store recognized sign labels locally in SQLite (off by default for privacy)"
        )
        self.logging_chk.toggled.connect(self._on_logging_toggled)

        self.refresh_logs_btn = QPushButton("Refresh")
        self.refresh_logs_btn.setObjectName("GhostBtn")
        self.refresh_logs_btn.setMinimumHeight(40)
        self.refresh_logs_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_logs_btn.clicked.connect(self._refresh_logs)

        self.del_logs_btn = QPushButton("Delete All Logs")
        self.del_logs_btn.setObjectName("DangerBtn")
        self.del_logs_btn.setMinimumHeight(40)
        self.del_logs_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.del_logs_btn.clicked.connect(self._delete_logs)

        log_head.addWidget(log_title)
        log_head.addWidget(self.log_count_lbl)
        log_head.addStretch(1)
        log_head.addWidget(self.logging_chk)
        log_head.addWidget(self.refresh_logs_btn)
        log_head.addWidget(self.del_logs_btn)
        log_vbox.addLayout(log_head)

        self.logs_list = QListWidget()
        self.logs_list.setMinimumHeight(140)
        log_vbox.addWidget(self.logs_list)
        ap_layout.addWidget(log_card, 1)

        admin_scroll.setWidget(self.admin_panel)
        admin_layout.addWidget(admin_scroll, 1)
        return admin_tab

    def _setup_tab_order(self) -> None:
        """Ensure logical keyboard tab traversal across primary controls and output actions."""
        order = [
            self.camera_surface.empty_start_btn,
            self.how_to_sign_btn,
            self.speak_now_btn,
            self.space_btn,
            self.bksp_btn,
            self.clear_btn,
            self.copy_btn,
            self.start_btn,
            self.lang_combo,
            self.domain_combo,
            self._live_mode_buttons["Words"],
            self._live_mode_buttons["Alphabet"],
            self._live_mode_buttons["Auto"],
            self.speak_chk,
            self._sens_buttons["Low"],
            self._sens_buttons["Medium"],
            self._sens_buttons["High"],
            self.directory_btn,
            self.open_settings_btn,
            self.help_btn,
            self.admin_lock_btn,
        ]
        for first, second in zip(order, order[1:]):
            self.setTabOrder(first, second)

    def eventFilter(self, obj, event) -> bool:  # type: ignore[override]
        """Global keyboard shortcuts, keyboard-only focus outlines, and Admin auto-lock."""
        etype = event.type()
        if (
            self._admin_unlocked
            and etype in (QEvent.Type.KeyPress, QEvent.Type.MouseButtonPress)
        ):
            self._admin_idle_timer.start(self._admin_idle_timeout_ms)

        if etype == QEvent.Type.KeyPress:
            if event.key() in (
                Qt.Key.Key_Tab,
                Qt.Key.Key_Backtab,
                Qt.Key.Key_Left,
                Qt.Key.Key_Right,
                Qt.Key.Key_Up,
                Qt.Key.Key_Down,
            ):
                self._keyboard_nav = True
        elif etype == QEvent.Type.MouseButtonPress:
            self._keyboard_nav = False
        elif etype == QEvent.Type.FocusIn and isinstance(obj, QWidget):
            reason = event.reason()
            kb_reasons = (
                Qt.FocusReason.TabFocusReason,
                Qt.FocusReason.BacktabFocusReason,
                Qt.FocusReason.ShortcutFocusReason,
            )
            is_kb = reason in kb_reasons or (
                reason == Qt.FocusReason.OtherFocusReason and self._keyboard_nav
            )
            if obj.property("kbFocus") != is_kb:
                obj.setProperty("kbFocus", is_kb)
                obj.style().unpolish(obj)
                obj.style().polish(obj)
        elif etype == QEvent.Type.FocusOut and isinstance(obj, QWidget):
            if obj.property("kbFocus"):
                obj.setProperty("kbFocus", False)
                obj.style().unpolish(obj)
                obj.style().polish(obj)

        if etype == QEvent.Type.KeyPress and self.isActiveWindow():
            focus_w = QApplication.focusWidget()
            is_typing_field = isinstance(
                focus_w, (QLineEdit, QSpinBox, QAbstractItemView)
            ) or (isinstance(focus_w, QComboBox) and focus_w.view().isVisible())
            if is_typing_field:
                return super().eventFilter(obj, event)

            cur_tab = self.tabs.currentWidget()
            if cur_tab is self.settings_tab:
                if event.key() == Qt.Key.Key_Escape:
                    self._leave_settings_page()
                    return True
                return super().eventFilter(obj, event)

            if cur_tab is self.live_tab:
                if self.onboarding_overlay.isVisible():
                    key = event.key()
                    if key == Qt.Key.Key_Escape:
                        self.onboarding_overlay._finish()
                        return True
                    if key == Qt.Key.Key_Left:
                        self.onboarding_overlay._prev_step()
                        return True
                    if key in (Qt.Key.Key_Right, Qt.Key.Key_Return, Qt.Key.Key_Enter):
                        self.onboarding_overlay._next_step()
                        return True
                    return super().eventFilter(obj, event)

                key = event.key()
                if key == Qt.Key.Key_Space:
                    if (
                        isinstance(focus_w, QPushButton)
                        and focus_w not in (self.start_btn, self.camera_surface.empty_start_btn)
                    ):
                        return super().eventFilter(obj, event)
                    if not self._camera_starting:
                        self._toggle_camera()
                    return True
                if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                    if (
                        isinstance(focus_w, QPushButton)
                        and focus_w is not self.speak_now_btn
                    ):
                        return super().eventFilter(obj, event)
                    self._speak_current_output()
                    return True
                if key == Qt.Key.Key_Backspace:
                    self._alpha_backspace()
                    return True
                if key == Qt.Key.Key_Escape:
                    self._clear_captions()
                    return True

        return super().eventFilter(obj, event)

    # ------------------------------------------------------------------
    # Accessibility & UI State Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _sensitivity_to_threshold(sensitivity: int) -> float:
        return max(0.30, min(0.85, (100 - int(sensitivity)) / 100.0))

    def _on_live_mode_selected(self, choice: str) -> None:
        self._live_mode_choice = choice
        for name, btn in self._live_mode_buttons.items():
            btn.setChecked(name == choice)
        if choice == "Auto":
            self._active_mode = self._user_settings.translation_mode
        else:
            self._active_mode = choice
        # CONNECTS TO EXISTING BACKEND: self._worker.set_mode
        if self._worker is not None:
            self._worker.set_mode(self._active_mode)

    def _on_auto_speak_toggled(self, enabled: bool) -> None:
        self.speak_chk.setText(
            "🔊  Auto-Speak: ON" if enabled else "🔇  Auto-Speak: OFF"
        )
        # CONNECTS TO EXISTING BACKEND: self.tts.set_enabled
        self.tts.set_enabled(enabled)

    def _on_sensitivity_selected(self, level: str) -> None:
        level_map = {"Low": 28, "Medium": 45, "High": 65}
        for name, btn in self._sens_buttons.items():
            btn.setChecked(name == level)
        self._on_conf_changed(level_map.get(level, 45))

    def _persist_settings(self) -> None:
        save_user_settings(self._user_settings)

    def _on_onboarding_completed(self) -> None:
        self._user_settings.onboarding_done = True
        self._persist_settings()

    def _on_text_scale_changed(self, pct: int) -> None:
        self._text_scale = max(80, min(200, int(pct)))
        self._user_settings.text_scale_pct = self._text_scale
        self._apply_theme()
        self._persist_settings()

    def _on_theme_changed(self, theme_choice: str) -> None:
        self._theme_choice = (
            theme_choice if theme_choice in ("Dark", "Light", "System") else "Dark"
        )
        self._user_settings.theme = self._theme_choice
        self._apply_theme()
        self._persist_settings()

    def _on_voice_rate_changed(self, rate: int) -> None:
        self._user_settings.tts_rate = int(rate)
        # CONNECTS TO EXISTING BACKEND: self.tts.set_rate
        self.tts.set_rate(rate)
        self._persist_settings()

    def _on_voice_volume_changed(self, volume_pct: int) -> None:
        self._user_settings.tts_volume = int(volume_pct)
        # CONNECTS TO EXISTING BACKEND: self.tts.set_volume
        self.tts.set_volume(volume_pct / 100.0)
        self._persist_settings()

    def _on_voice_name_changed(self, voice_name: str) -> None:
        self._user_settings.tts_voice = voice_name
        self.tts.set_voice(voice_name)
        self._persist_settings()

    def _test_voice(self) -> None:
        # CONNECTS TO EXISTING BACKEND: self.tts.speak
        self.tts.set_language(self.sentence_builder.language)
        msg = (
            "नमस्ते, साइलेंटस्पीक ऑफलाइन आवाज़ तैयार है।"
            if self.sentence_builder.language == "hi"
            else "Hello, SilentSpeak offline voice is ready."
        )
        self.tts.speak(msg, force=True)

    def _on_camera_index_changed(self, cam_idx: int) -> None:
        self._user_settings.camera_index = int(cam_idx)
        self.cfg.camera.index = int(cam_idx)
        self._persist_settings()
        if self._camera_active or self._camera_starting:
            self._start_camera()

    def _on_mirror_camera_changed(self, mirror: bool) -> None:
        self._user_settings.mirror_camera = bool(mirror)
        self.cfg.camera.flip_horizontal = bool(mirror)
        self._persist_settings()
        if self._worker is not None:
            self._worker.set_flip_horizontal(bool(mirror))

    def _reset_settings_to_defaults(self) -> None:
        onboarding_done = self._user_settings.onboarding_done
        self._user_settings = UserSettings.from_config(self.cfg)
        self._user_settings.onboarding_done = onboarding_done
        self._text_scale = self._user_settings.text_scale_pct
        self._theme_choice = self._user_settings.theme
        self.tts.set_rate(self._user_settings.tts_rate)
        self.tts.set_volume(self._user_settings.tts_volume / 100.0)
        self.tts.set_voice(self._user_settings.tts_voice)
        self.cfg.camera.index = self._user_settings.camera_index
        self.cfg.camera.flip_horizontal = self._user_settings.mirror_camera
        if self._live_mode_choice == "Auto":
            self._active_mode = self._user_settings.translation_mode
            if self._worker is not None:
                self._worker.set_mode(self._active_mode)
        if hasattr(self, "settings_tab"):
            self.settings_tab.load_from_settings(self._user_settings)
        self._apply_theme()
        self._persist_settings()

    def _set_output_sentence(self, phrase: str, sign_label: str = "", conf: float = 0.0) -> None:
        self.caption_label.setText(phrase)
        if sign_label:
            if conf > 0.0:
                self.detected_sign_lbl.setText(f"{sign_label.upper()}  ·  {conf:.0%}")
            else:
                self.detected_sign_lbl.setText(sign_label.upper())
        self._push_history(phrase)

    def _push_history(self, phrase: str) -> None:
        clean = phrase.strip()
        if (
            not clean
            or clean == "Your translated sentence will appear here"
            or clean == "Ready."
        ):
            return
        # Remove consecutive duplicates
        if not self._sentence_history or self._sentence_history[0] != clean:
            self._sentence_history.appendleft(clean)
            self._refresh_history_bar()

    def _refresh_history_bar(self) -> None:
        while self.history_row.count() > 0:
            item = self.history_row.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()

        if not self._sentence_history:
            empty_lbl = QLabel("Recent phrases will appear here")
            empty_lbl.setObjectName("MutedText")
            self.history_row.addWidget(empty_lbl)
            self.history_row.addStretch(1)
            return

        for text in self._sentence_history:
            preview = text if len(text) <= 32 else f"{text[:29]}..."
            chip = QPushButton(preview)
            chip.setObjectName("HistoryChip")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setToolTip(f"{text}\n(Click to speak again)")
            chip.clicked.connect(lambda _=False, t=text: self._recall_history_sentence(t))
            self.history_row.addWidget(chip)
        self.history_row.addStretch(1)

    def _recall_history_sentence(self, text: str) -> None:
        self.caption_label.setText(text)
        self.detected_sign_lbl.setText("RECALLED FROM HISTORY")
        self.tts.speak(text, force=True)

    def _speak_current_output(self) -> None:
        text = self.caption_label.text().strip()
        if (
            not text
            or text == "Your translated sentence will appear here"
            or text == "Ready."
        ):
            return
        self.tts.speak(text, force=True)

    def _copy_current_output(self) -> None:
        text = self.caption_label.text().strip()
        if (
            not text
            or text == "Your translated sentence will appear here"
            or text == "Ready."
        ):
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
            self.copy_btn.setText("✓  Copied")
            QTimer.singleShot(1400, lambda: self.copy_btn.setText("📋  Copy"))

    # ------------------------------------------------------------------
    # Camera & Inference Backend Wiring (existing function names preserved)
    # ------------------------------------------------------------------
    def _apply_camera_ui_state(self, state: str) -> None:
        """Synchronize Start/Stop buttons and offline badge for idle, starting, or running."""
        configs = {
            "idle": (
                True,
                "▶  Start Camera",
                "PrimaryBtn",
                "",
                "● Camera idle  ·  100% Offline",
                "OfflineBadgeIdle",
            ),
            "starting": (
                False,
                "⏳  Starting camera…",
                "PrimaryBtn",
                "",
                "⏳ Starting camera…  ·  100% Offline",
                "OfflineBadgeIdle",
            ),
            "running": (
                True,
                "■  Stop Camera",
                "DangerBtn",
                "DangerBtn",
                "✓ Camera active  ·  100% Offline",
                "OfflineBadgeActive",
            ),
        }
        enabled, btn_text, start_obj, admin_obj, badge_text, badge_obj = configs[state]
        for btn, obj_name in ((self.start_btn, start_obj), (self.admin_cam_btn, admin_obj)):
            btn.setEnabled(enabled)
            btn.setText(btn_text)
            btn.setObjectName(obj_name)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self.privacy_banner.setText(badge_text)
        self.privacy_banner.setObjectName(badge_obj)
        self.privacy_banner.style().unpolish(self.privacy_banner)
        self.privacy_banner.style().polish(self.privacy_banner)

    def _toggle_camera(self) -> None:
        if self._camera_starting:
            return
        if self._camera_active:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self, pending_record: Optional[dict] = None) -> None:
        if self._camera_active or self._camera_starting:
            self._stop_camera()

        if self._worker is None or not self._worker.isRunning():
            self._init_worker()
        assert self._worker is not None

        self._stream_generation += 1
        gen = self._stream_generation
        self._camera_starting = True
        self._camera_active = False
        self._low_fps_since = None

        if pending_record is not None:
            self._worker.request_record_sample(
                pending_record["label"],
                pending_record["signer"],
                pending_record["domain"],
                pending_record["phrase"],
                count=pending_record.get("count", 1),
            )

        self._apply_camera_ui_state("starting")
        self.camera_surface.set_starting()
        self.detected_sign_lbl.setText("Starting camera…")

        self._camera_start_timer.start(10000)
        self._worker.request_start(
            camera_index=self.cfg.camera.index,
            flip_horizontal=self.cfg.camera.flip_horizontal,
            mode=self._active_mode,
            domain=self.sentence_builder.domain,
            language=self.sentence_builder.language,
            threshold=self._confidence_threshold,
            generation=gen,
        )

        if self.logging_chk.isChecked():
            self._session_id = self.db.start_session(
                domain=self.sentence_builder.domain,
                model_id=self.db.get_latest_model_id(),
            )

    def _on_camera_start_timeout(self) -> None:
        if not self._camera_starting:
            return
        idx = self.cfg.camera.index
        self._stop_camera()
        msg = (
            f"Camera index {idx} did not respond within 10 seconds.\n\n"
            "Advice: close other apps using the webcam (Zoom, Teams, browser), "
            "check Windows Camera privacy permissions, or choose a different camera in Settings."
        )
        self.camera_surface.set_error_state(msg)
        QMessageBox.warning(self, "Camera Alert", msg)

    def _stop_camera(self) -> None:
        self._camera_start_timer.stop()
        self._camera_starting = False
        self._camera_active = False
        self._stream_generation += 1
        self._low_fps_since = None
        if self._worker is not None:
            self._worker.stop_stream()
        if self._session_id is not None and self._latencies:
            self.db.update_session_latency(self._session_id, float(np.mean(self._latencies)))
        self._session_id = None

        self._apply_camera_ui_state("idle")

        # Reset ONLY video area, live status chips, and confidence display
        # (preserve translated sentence and recent phrase history).
        self._rec_countdown_timer.stop()
        self._rec_pending = None
        self._set_rec_indicator(False)
        self.cancel_rec_btn.setVisible(False)
        self.camera_surface.set_idle()
        self.admin_video_label.setPixmap(QPixmap())
        self.admin_video_label.setText("Camera preview\n(click Start Camera or Record)")
        self.detected_sign_lbl.setText("Camera idle  ·  Press Start Camera to begin")
        self.fps_lbl.setText("0.0")
        self.lat_lbl.setText("0.0 ms")
        self.inf_lbl.setText("0.0 ms")
        self.rec_progress_bar.setValue(0)
        self.alert_banner.setVisible(False)

    @staticmethod
    def _estimate_luma(qimg: QImage) -> float:
        """Sample a 3x3 pixel grid in microseconds so 30 FPS rendering never stalls."""
        w, h = qimg.width(), qimg.height()
        if w <= 0 or h <= 0:
            return 128.0
        total = 0.0
        for fx in (0.25, 0.5, 0.75):
            for fy in (0.25, 0.5, 0.75):
                c = qimg.pixelColor(int(w * fx), int(h * fy))
                total += 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
        return total / 9.0

    def _on_frame(self, qimg: QImage, status: dict) -> None:
        if (not self._camera_active and not self._camera_starting) or self._worker is None:
            return
        if status.get("generation") != self._stream_generation:
            return
        if self._camera_starting:
            self._camera_start_timer.stop()
            self._camera_starting = False
            self._camera_active = True
            self._apply_camera_ui_state("running")
            self.camera_surface.set_running()
            self.detected_sign_lbl.setText("Listening...")
        raw_pix = QPixmap.fromImage(qimg)
        current_tab = self.tabs.currentWidget() if hasattr(self, "tabs") else None
        if current_tab is self.live_tab or current_tab is None:
            self.video_label.setPixmap(
                raw_pix.scaled(
                    self.video_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                )
            )
        elif current_tab is self.admin_tab:
            self.admin_video_label.setPixmap(
                raw_pix.scaled(
                    self.admin_video_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                )
            )

        hand_ok = bool(status.get("hand_detected", False))
        lip_cue = str(status.get("lip_cue", "Neutral"))
        mean_conf = float(status.get("mean_confidence", 1.0))
        conf = float(status.get("confidence", 0.0))
        is_confident = bool(status.get("is_confident", False))
        raw_label = str(status.get("label", ""))

        # Lightweight coaching tips throttled to ~3 Hz
        now = time.perf_counter()
        if (now - self._last_tip_update) >= 0.35:
            self._last_tip_update = now
            self._last_luma = self._estimate_luma(qimg)

        tip = ""
        border_state = "ready" if hand_ok else "warn"
        if self._last_luma < 48.0:
            tip = "Improve lighting — your room looks dim"
            border_state = "warn"
        elif not hand_ok:
            tip = "Keep hand inside the frame"
            border_state = "warn"
        elif 0.0 < mean_conf < self.cfg.alerts.low_confidence_mean:
            tip = "Move closer and hold each sign clearly"
            border_state = "warn"

        self.camera_surface.update_live_status(
            hand_detected=hand_ok,
            lip_cue=lip_cue,
            tip=tip,
            state=border_state,
        )

        # Below confidence threshold: show only "Listening..." (no "UNKNOWN", no %)
        lower_lbl = raw_label.lower()
        if (
            is_confident
            and conf > 0.0
            and raw_label
            and "unknown" not in lower_lbl
            and "listening" not in lower_lbl
        ):
            clean_lbl = raw_label.replace("Quick: ", "").replace("Letter: ", "")
            self.detected_sign_lbl.setText(f"{clean_lbl.upper()}  ·  {conf:.0%}")
        else:
            self.detected_sign_lbl.setText("Listening...")

        fps = float(status.get("fps", 0.0))
        lat = float(status.get("latency_ms", 0.0))
        inf_ms = float(status.get("infer_ms", 0.0))
        self._latencies.append(lat)
        self.fps_lbl.setText(f"{fps:.1f}")
        self.lat_lbl.setText(f"{lat:.1f} ms")
        self.inf_lbl.setText(f"{inf_ms:.2f} ms")
        self._check_runbook_alerts(fps, lat, mean_conf)

    def _check_runbook_alerts(self, fps: float, lat_ms: float, mean_conf: float) -> None:
        if not self._camera_active:
            self.alert_banner.setVisible(False)
            return

        warnings: list[str] = []
        tips: list[str] = []
        now = time.perf_counter()
        if 0.1 < fps < self.cfg.alerts.low_fps_threshold:
            if self._low_fps_since is None:
                self._low_fps_since = now
            elif (now - self._low_fps_since) >= self.cfg.alerts.low_fps_duration_sec:
                warnings.append("⚠ Video running slowly — try closing extra apps")
        else:
            self._low_fps_since = None

        if lat_ms > self.cfg.alerts.high_latency_ms:
            warnings.append("⚠ Slight delay detected — close heavy background apps")
        if 0.0 < mean_conf < self.cfg.alerts.low_confidence_mean:
            tips.append("💡 Tip: Sit in bright light and face the camera")

        if warnings:
            self.alert_banner.setObjectName("AlertBanner")
            self.alert_banner.setText("  |  ".join(warnings))
            self.alert_banner.style().unpolish(self.alert_banner)
            self.alert_banner.style().polish(self.alert_banner)
            self.alert_banner.setVisible(True)
        elif tips:
            self.alert_banner.setObjectName("TipBanner")
            self.alert_banner.setText("  |  ".join(tips))
            self.alert_banner.style().unpolish(self.alert_banner)
            self.alert_banner.style().polish(self.alert_banner)
            self.alert_banner.setVisible(True)
        else:
            self.alert_banner.setVisible(False)

    def _on_gesture_emitted(self, label: str, confidence: float, _raw: str) -> None:
        phrase = self.sentence_builder.add_gesture(label)
        self.tokens_label.setText(f"Signs: {self.sentence_builder.get_token_stream_text()}")
        self._set_output_sentence(phrase, sign_label=label, conf=confidence)
        if hasattr(self, "live_directory_panel"):
            self.live_directory_panel.schedule_active_sign(label, model_type="dynamic", confidence=confidence)
        if hasattr(self, "directory_tab"):
            self.directory_tab.schedule_active_sign(label, model_type="dynamic")
        if self.speak_chk.isChecked():
            self.tts.speak(phrase)
        self._maybe_log(label, confidence)

    def _on_prebuilt_emitted(self, gesture: str, confidence: float, phrase: str) -> None:
        self.tokens_label.setText(f"Quick Sign: {gesture.replace('_', ' ')}")
        self._set_output_sentence(phrase, sign_label=gesture.replace("_", " "), conf=confidence)
        if self.speak_chk.isChecked():
            self.tts.speak(phrase)
        self._maybe_log(f"Prebuilt:{gesture}", confidence)

    def _on_letter_emitted(self, letter: str, confidence: float) -> None:
        self.spelled_letters.append(letter)
        spelled = "".join(self.spelled_letters)
        self.tokens_label.setText(f"Spelling: {' '.join(self.spelled_letters)}")
        self.caption_label.setText(spelled)
        self.detected_sign_lbl.setText(f"LETTER {letter.upper()}  ·  {confidence:.0%}")
        if hasattr(self, "live_directory_panel"):
            self.live_directory_panel.schedule_active_sign(letter, model_type="static", confidence=confidence)
        if hasattr(self, "directory_tab"):
            self.directory_tab.schedule_active_sign(letter, model_type="static")

    def _alpha_space(self) -> None:
        if self.spelled_letters and self.spelled_letters[-1] != " ":
            word = "".join(self.spelled_letters).split(" ")[-1]
            self.spelled_letters.append(" ")
            full_text = "".join(self.spelled_letters)
            self.caption_label.setText(full_text)
            if word and self.speak_chk.isChecked():
                self.tts.speak(word)

    def _alpha_backspace(self) -> None:
        if self.spelled_letters:
            self.spelled_letters.pop()
            self.caption_label.setText(
                "".join(self.spelled_letters) or "Your translated sentence will appear here"
            )
            self.tokens_label.setText(
                f"Spelling: {' '.join(self.spelled_letters)}" if self.spelled_letters else "Signs: —"
            )
        elif self.sentence_builder.tokens:
            # Also support deleting the last signed word cleanly
            remaining = self.sentence_builder.tokens[:-1]
            self.sentence_builder.clear()
            phrase = ""
            for tok in remaining:
                phrase = self.sentence_builder.add_gesture(tok)
            if phrase:
                self.caption_label.setText(phrase)
                self.tokens_label.setText(f"Signs: {self.sentence_builder.get_token_stream_text()}")
            else:
                self._clear_captions()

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
        self._set_output_sentence(phrase, sign_label=label, conf=1.0)
        if self.speak_chk.isChecked():
            self.tts.speak(phrase)

    def _on_mode_changed(self, mode: str) -> None:
        self._user_settings.translation_mode = mode
        self._persist_settings()
        if self._live_mode_choice == "Auto":
            self._active_mode = mode
            if self._worker is not None:
                self._worker.set_mode(mode)

    def _on_domain_changed(self, domain: str) -> None:
        self.sentence_builder.set_domain(domain)
        if hasattr(self, "directory_tab"):
            self.directory_tab.set_current_situation(domain)
        if self._worker is not None:
            self._worker.set_context(domain, self.sentence_builder.language)

    def _on_lang_changed(self, idx: int) -> None:
        lang = "hi" if idx == 1 else "en"
        self.sentence_builder.set_language(lang)
        self.tts.set_language(lang)
        if self._worker is not None:
            self._worker.set_context(self.sentence_builder.domain, lang)

    def _on_conf_changed(self, value: int) -> None:
        self._confidence_threshold = self._sensitivity_to_threshold(value)
        if self._worker is not None:
            self._worker.set_confidence_threshold(self._confidence_threshold)

    def _clear_captions(self) -> None:
        self.sentence_builder.clear()
        self.spelled_letters.clear()
        self.tokens_label.setText("Signs: —")
        self.detected_sign_lbl.setText(
            "Listening..." if self._camera_active else "Camera idle  ·  Press Start Camera to begin"
        )
        self.caption_label.setText("Your translated sentence will appear here")

    def _on_camera_error(self, msg: str) -> None:
        self._stop_camera()
        self.camera_surface.set_error_state(msg)
        QMessageBox.warning(self, "Camera Alert", msg)

    def _on_model_error(self, msg: str) -> None:
        self._stop_camera()
        self.camera_surface.set_error_state(msg)
        QMessageBox.critical(self, "Model Load Error", msg)

    def _on_lock_icon_clicked(self) -> None:
        if self._admin_unlocked:
            self.tabs.setCurrentWidget(self.admin_tab)
            self._admin_idle_timer.start(self._admin_idle_timeout_ms)
            return
        self._unlock_admin()

    def _lock_admin(self, auto_locked: bool = False) -> None:
        self._admin_idle_timer.stop()
        if self._rec_countdown_timer.isActive():
            self._rec_countdown_timer.stop()
        self._rec_pending = None
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel_record_sample()
        self._set_rec_indicator(False)
        self.cancel_rec_btn.setVisible(False)
        self._admin_unlocked = False
        self.admin_panel.setEnabled(False)
        self.change_pin_btn.setEnabled(False)
        self.admin_status_lbl.setText(
            "🔒 Locked (auto-locked)" if auto_locked else "🔒 Locked"
        )
        self.admin_status_lbl.setObjectName("OfflineBadgeIdle")
        self.admin_status_lbl.style().unpolish(self.admin_status_lbl)
        self.admin_status_lbl.style().polish(self.admin_status_lbl)
        self.unlock_btn.setText("🔓  Unlock Admin")
        self.unlock_btn.setObjectName("PrimaryBtn")
        self.unlock_btn.style().unpolish(self.unlock_btn)
        self.unlock_btn.style().polish(self.unlock_btn)
        self.admin_lock_btn.setText("🔒")
        self.admin_lock_btn.setToolTip("Open Admin & Developer Tools (PIN required)")
        if self.tabs.currentWidget() is self.admin_tab:
            self.tabs.setCurrentWidget(self.live_tab)

    def _open_change_pin(self) -> None:
        dlg = ChangePinDialog(
            first_run=False,
            require_current=True,
            initial_pin=self.cfg.app.admin_pin,
            parent=self,
        )
        dlg.setStyleSheet(self.styleSheet())
        dlg.exec()

    def _unlock_admin(self) -> None:
        if self._admin_unlocked:
            self._lock_admin(auto_locked=False)
            return
        pin, ok = QInputDialog.getText(
            self, "Admin Authentication", "Enter Admin PIN:", QLineEdit.EchoMode.Password
        )
        if not ok:
            return
        matched, must_change = verify_admin_pin(pin, initial_pin=self.cfg.app.admin_pin)
        if not matched:
            QMessageBox.warning(self, "Access Denied", "Incorrect Admin PIN.")
            return
        self._admin_unlocked = True
        self.admin_panel.setEnabled(True)
        self.change_pin_btn.setEnabled(True)
        self.admin_status_lbl.setText("🔓 Unlocked · 5m auto-lock")
        self.admin_status_lbl.setObjectName("OfflineBadgeActive")
        self.admin_status_lbl.style().unpolish(self.admin_status_lbl)
        self.admin_status_lbl.style().polish(self.admin_status_lbl)
        self.unlock_btn.setText("🔒  Lock")
        self.unlock_btn.setObjectName("GhostBtn")
        self.unlock_btn.style().unpolish(self.unlock_btn)
        self.unlock_btn.style().polish(self.unlock_btn)
        self.admin_lock_btn.setText("🔓")
        self.admin_lock_btn.setToolTip("Admin unlocked — click to open Admin & Developer Tools")
        self.tabs.setCurrentWidget(self.admin_tab)
        self._admin_idle_timer.start(self._admin_idle_timeout_ms)
        self._update_collector_sample_count()
        self._refresh_logs()
        if must_change:
            dlg = ChangePinDialog(
                first_run=True,
                require_current=False,
                initial_pin=self.cfg.app.admin_pin,
                parent=self,
            )
            dlg.setStyleSheet(self.styleSheet())
            dlg.exec()

    def _set_rec_indicator(self, recording: bool) -> None:
        self._is_recording_active = bool(recording)
        tokens = self._current_tokens()
        if recording:
            self.rec_indicator_lbl.setText("● REC")
            self.rec_indicator_lbl.setStyleSheet(
                f"color: {tokens.danger_text}; font-weight: 800; font-size: 13px; "
                f"padding: 4px 10px; border-radius: 6px; "
                f"background-color: {tokens.danger_bg}; border: 1px solid {tokens.danger};"
            )
        else:
            self.rec_indicator_lbl.setText("● STANDBY")
            self.rec_indicator_lbl.setStyleSheet(
                f"color: {tokens.text_muted}; font-weight: 700; font-size: 12px; padding: 4px 8px;"
            )

    def _update_collector_sample_count(self) -> None:
        if self._rec_countdown_timer.isActive() or (
            self._worker is not None and self._worker._record_request is not None
        ):
            return
        label = self.rec_label_edit.text().strip()
        target = self.rec_target_spin.value()
        if not label:
            self.rec_count_lbl.setText(f"0 / {target} samples")
            return
        class_dir = self.cfg.resolve_writable(self.cfg.paths.raw_data_dir) / label
        existing = len(list(class_dir.glob("*.npy"))) if class_dir.is_dir() else 0
        self.rec_count_lbl.setText(f"{existing} saved (Burst: {target})")

    def _record_sample(self, count: int = 10) -> None:
        if self._bg_worker is not None and self._bg_worker.isRunning():
            QMessageBox.information(
                self, "Training Running", "Wait for model retraining to finish before recording."
            )
            return
        label = self.rec_label_edit.text().strip()
        if not label:
            QMessageBox.warning(self, "Missing Label", "Enter a gesture label first.")
            return
        if self._rec_countdown_timer.isActive() or (
            self._worker is not None and self._worker._record_request is not None
        ):
            return
        phrase = self.rec_phrase_edit.text().strip() or label
        signer = self.rec_signer_edit.text().strip() or "S01"
        domain = self.rec_domain_combo.currentText()
        target = self.rec_target_spin.value()
        self.rec_progress_bar.setValue(0)
        self._rec_burst_total = count
        self._rec_burst_done = 0
        self.rec_count_lbl.setText(f"0 / {count} samples (Target: {target})")
        self._rec_pending = {
            "label": label,
            "signer": signer,
            "domain": domain,
            "phrase": phrase,
            "count": count,
        }
        if not (self._camera_active or self._camera_starting):
            self.rec_status_lbl.setText(f"Starting camera for '{label}'...")
            self._start_camera()
        self._rec_countdown_left = 3
        self._set_rec_indicator(False)
        self.cancel_rec_btn.setVisible(True)
        self.rec_status_lbl.setText(
            f"Get ready to sign '{label}' — recording starts in {self._rec_countdown_left}..."
        )
        self._rec_countdown_timer.start(1000)

    def _cancel_recording(self) -> None:
        if self._rec_countdown_timer.isActive():
            self._rec_countdown_timer.stop()
        self._rec_pending = None
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel_record_sample()
        self._set_rec_indicator(False)
        self.cancel_rec_btn.setVisible(False)
        self.rec_progress_bar.setValue(0)
        self.rec_status_lbl.setText("Recording cancelled.")
        self._update_collector_sample_count()

    def _on_countdown_tick(self) -> None:
        self._rec_countdown_left -= 1
        if self._rec_countdown_left > 0:
            label = (self._rec_pending or {}).get("label", "gesture")
            self.rec_status_lbl.setText(
                f"Get ready to sign '{label}' — recording starts in {self._rec_countdown_left}..."
            )
            return
        self._rec_countdown_timer.stop()
        pending = self._rec_pending
        self._rec_pending = None
        if not pending or self._worker is None or not (
            self._camera_active or self._camera_starting
        ):
            self._set_rec_indicator(False)
            self.cancel_rec_btn.setVisible(False)
            self.rec_status_lbl.setText("Recording cancelled (camera not running).")
            return
        self._set_rec_indicator(True)
        self.rec_status_lbl.setText(
            f"Recording {pending['count']} sample(s) for '{pending['label']}' — show hand..."
        )
        # Connect to existing InferenceWorker capture slot
        self._worker.request_record_sample(
            pending["label"],
            pending["signer"],
            pending["domain"],
            pending["phrase"],
            count=pending["count"],
        )

    def _on_record_progress(self, current: int, total: int) -> None:
        self.rec_progress_bar.setMaximum(total)
        self.rec_progress_bar.setValue(current)

    def _on_sample_recorded(
        self, label: str, count: int, saved_path: str, remaining: int
    ) -> None:
        self._last_recorded_clip = (label, saved_path)
        self.rec_progress_bar.setValue(SEQ_LEN if remaining == 0 else 0)
        target = self.rec_target_spin.value()
        self._rec_burst_done = min(self._rec_burst_total, self._rec_burst_done + 1)
        self.rec_count_lbl.setText(
            f"{self._rec_burst_done} / {self._rec_burst_total} samples (Total: {count}/{target})"
        )
        if remaining > 0:
            self.rec_status_lbl.setText(
                f"Saved '{label}' ({count}/{target}) — {remaining} more in burst; adjust hand slightly..."
            )
        else:
            self._set_rec_indicator(False)
            self.cancel_rec_btn.setVisible(False)
            self.rec_status_lbl.setText(
                f"Done! '{label}' has {count}/{target} samples ({Path(saved_path).name}). Click Retrain!"
            )
        self.sentence_builder.load_vocabulary()
        if hasattr(self, "directory_tab"):
            self.directory_tab.reload_manifest()

    def _attach_last_clip_to_directory(self) -> None:
        """Attach the latest recorded clip (or sample for this label) to Sign Directory."""
        target_clip = self._last_recorded_clip
        if not target_clip:
            label = self.rec_label_edit.text().strip()
            if label:
                class_dir = self.cfg.resolve_writable(self.cfg.paths.raw_data_dir) / label
                if class_dir.is_dir():
                    samples = sorted(
                        class_dir.glob("*.npy"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )
                    if samples:
                        target_clip = (label, str(samples[0]))
        if not target_clip:
            QMessageBox.information(
                self,
                "No Recorded Clip",
                "Record a sample first (or enter a Gesture Label with saved samples), "
                "then click Attach Clip to Sign Directory.",
            )
            return
        label, saved_path = target_clip
        if hasattr(self, "directory_tab") and self.directory_tab.attach_reference_media(
            label, Path(saved_path)
        ):
            self.rec_status_lbl.setText(
                f"Attached '{Path(saved_path).name}' as Sign Directory reference for '{label}'."
            )
        else:
            QMessageBox.warning(
                self,
                "Attach Failed",
                "Could not attach the recorded clip to data/sign_directory/manifest.json.",
            )

    def _set_training_busy(self, busy: bool) -> None:
        for btn in (self.rec_btn, self.rec_one_btn, self.attach_dir_btn):
            btn.setEnabled(not busy)
        self.retrain_btn.setEnabled((not busy) and (not is_frozen()))

    def _run_bg_task(self, commands: list[list[str]], ok_msg: str, status_lbl: QLabel) -> None:
        if self._bg_worker is not None and self._bg_worker.isRunning():
            return
        self._set_training_busy(True)
        status_lbl.setText("Starting background task...")
        self._bg_worker = BackgroundTaskWorker(self.cfg.root_dir, commands, ok_msg)
        self._bg_worker.progress_signal.connect(status_lbl.setText)
        self._bg_worker.finished_signal.connect(
            lambda ok, msg: self._on_bg_finished(ok, msg, status_lbl)
        )
        self._bg_worker.start()

    def _on_bg_finished(self, ok: bool, msg: str, status_lbl: QLabel) -> None:
        self._set_training_busy(False)
        status_lbl.setText(msg if ok else "Task failed (see popup).")
        if ok:
            self.sentence_builder.load_vocabulary()
            if hasattr(self, "directory_tab"):
                self.directory_tab.reload_manifest()
            if self._worker is not None and self._worker.isRunning():
                self._worker.request_model_reload()
        else:
            QMessageBox.warning(self, "Background Task Error", msg)

    def _trigger_retrain(self) -> None:
        if is_frozen():
            QMessageBox.information(
                self,
                "Retrain Unavailable in Packaged App",
                "In-app model retraining requires running SilentSpeak from source with "
                "Python and PyTorch.\n\nYour recorded .npy samples are saved in your user "
                "data folder and can be trained from source anytime.",
            )
            return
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

    def _on_logging_toggled(self, enabled: bool) -> None:
        self.cfg.app.enable_logging = bool(enabled)
        if not enabled:
            if self._session_id is not None and self._latencies:
                self.db.update_session_latency(self._session_id, float(np.mean(self._latencies)))
            self._session_id = None
        elif self._camera_active and self._session_id is None:
            self._session_id = self.db.start_session(
                domain=self.sentence_builder.domain,
                model_id=self.db.get_latest_model_id(),
            )
        self._refresh_logs()

    def _refresh_logs(self) -> None:
        self.logs_list.clear()
        rows = self.db.get_recent_logs(50)
        for row in rows:
            self.logs_list.addItem(
                f"[{row['timestamp']}] {row['label']} ({row['confidence']:.0%})"
            )
        if hasattr(self, "log_count_lbl"):
            state_txt = "logging ON" if self.logging_chk.isChecked() else "logging OFF"
            self.log_count_lbl.setText(f"{len(rows)} entries · {state_txt}")

    def _delete_logs(self) -> None:
        reply = QMessageBox.question(
            self,
            "Delete All Logs",
            "Delete all saved local translation logs? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.db.clear_all_logs()
        self._refresh_logs()
        QMessageBox.information(self, "Logs Cleared", "All local translation logs deleted.")

    def _update_system_metrics(self) -> None:
        if not hasattr(self, "ram_lbl"):
            return
        proc = psutil.Process()
        mem_mb = proc.memory_info().rss / (1024 * 1024)
        cpu_pct = psutil.cpu_percent(interval=None)
        self.ram_lbl.setText(f"{mem_mb:.0f} MB / {cpu_pct:.0f}%")

    def closeEvent(self, event) -> None:  # type: ignore[override]
        app = QApplication.instance()
        if app is not None:
            hints = app.styleHints()
            if hasattr(hints, "colorSchemeChanged"):
                try:
                    hints.colorSchemeChanged.disconnect(self._on_system_color_scheme_changed)
                except (TypeError, RuntimeError):
                    pass
        self._stop_camera()
        if self._worker is not None:
            self._worker.shutdown()
            self._worker = None
        if hasattr(self, "_device_worker") and self._device_worker.isRunning():
            self._device_worker.wait(2000)
        if self._bg_worker is not None and self._bg_worker.isRunning():
            self._bg_worker.wait(2000)
        self.tts.shutdown()
        self.db.close()
        super().closeEvent(event)
