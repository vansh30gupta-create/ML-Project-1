"""Entry point for SilentSpeak desktop application."""

import argparse
import ctypes
import logging
from logging.handlers import RotatingFileHandler
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication, QMessageBox

from silentspeak.__version__ import __version__
from silentspeak.config import load_config
from silentspeak.paths import is_frozen, logs_dir, resource_path

_MUTEX_HANDLE: Optional[int] = None


def _setup_logging() -> None:
    handlers: list[logging.Handler] = []
    if not is_frozen() or sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    try:
        log_dir = logs_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "app.log",
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.WARNING if not is_frozen() else logging.INFO)
        handlers.append(file_handler)
    except Exception:
        pass

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers or None,
        force=True,
    )


def _configure_windows_shell() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            f"GLA.Team90.SilentSpeak.{__version__}"
        )
    except Exception:
        pass


def _acquire_single_instance_lock() -> bool:
    """Ensure only one GUI instance holds the webcam at a time on Windows."""
    global _MUTEX_HANDLE
    if sys.platform != "win32":
        return True
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.CreateMutexW(None, False, "Local\\SilentSpeakSingleInstanceMutex")
        if not handle:
            return True
        already_exists = kernel32.GetLastError() == 183  # ERROR_ALREADY_EXISTS
        if already_exists:
            kernel32.CloseHandle(handle)
            return False
        _MUTEX_HANDLE = int(handle)
        return True
    except Exception:
        return True


def _release_single_instance_lock() -> None:
    global _MUTEX_HANDLE
    if sys.platform == "win32" and _MUTEX_HANDLE is not None:
        try:
            ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(_MUTEX_HANDLE))
        except Exception:
            pass
        _MUTEX_HANDLE = None


def _show_fatal_error(title: str, message: str) -> None:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    QMessageBox.critical(None, title, message)


def run_selftest() -> int:
    """Validate bundled paths, models, dummy inference, and SQLite without opening UI/camera."""
    import numpy as np

    from silentspeak.alphabet import AlphabetClassifier
    from silentspeak.database import SilentSpeakDB
    from silentspeak.features import SEQ_LEN, normalize
    from silentspeak.landmarks import HolisticExtractor
    from silentspeak.lip_reader import LIP_FEATURE_DIM, LIP_SEQ_LEN, LipActivityTracker
    from silentspeak.model import ONNXGestureClassifier
    from silentspeak.prebuilt_gestures import PrebuiltGestureClassifier
    from silentspeak.sentence_builder import SentenceBuilder

    logger = logging.getLogger("silentspeak.selftest")
    try:
        cfg = load_config()
        cfg.ensure_dirs()
        hindi_tts_dir = resource_path("artifacts/tts/hindi")

        required_files = [
            ("config.yaml", resource_path("config.yaml")),
            ("vocabulary", cfg.resolve_read(cfg.paths.vocabulary_path)),
            ("sign_manifest", cfg.resolve_read("data/sign_directory/manifest.json")),
            (
                "holistic_task",
                cfg.resolve_read(cfg.paths.artifacts_dir)
                / "mediapipe_models"
                / "holistic_landmarker.task",
            ),
            (
                "prebuilt_task",
                cfg.resolve_read(cfg.inference.prebuilt_gesture_model_path),
            ),
            ("word_onnx", cfg.resolve_read(cfg.inference.model_path)),
            ("word_classes", cfg.resolve_read(cfg.inference.classes_path)),
            ("alphabet_onnx", cfg.resolve_read(cfg.inference.alphabet_model_path)),
            ("alphabet_classes", cfg.resolve_read(cfg.inference.alphabet_classes_path)),
            ("lip_onnx", cfg.resolve_read(cfg.inference.lip_model_path)),
            ("lip_classes", cfg.resolve_read(cfg.inference.lip_classes_path)),
            ("hindi_tts_config", hindi_tts_dir / "config.json"),
            ("hindi_tts_manifest", hindi_tts_dir / "onnx" / "onnx_manifest.json"),
            ("hindi_tts_text_encoder", hindi_tts_dir / "onnx" / "text_encoder.onnx"),
            ("hindi_tts_flow_decoder", hindi_tts_dir / "onnx" / "flow_decoder.onnx"),
            ("hindi_tts_vocoder", hindi_tts_dir / "onnx" / "vocoder.onnx"),
        ]
        missing = [f"{name}: {path}" for name, path in required_files if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing required runtime files:\n  " + "\n  ".join(missing))

        blank_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        extractor = HolisticExtractor(
            model_path=dict(required_files)["holistic_task"],
            min_detection_confidence=cfg.landmarks.min_detection_confidence,
            min_tracking_confidence=cfg.landmarks.min_tracking_confidence,
            use_video_mode=False,
        )
        try:
            ext = extractor.extract(blank_bgr)
        finally:
            extractor.close()

        seq_raw = np.repeat(ext.vector[None, :], SEQ_LEN, axis=0)
        feat_seq = normalize(seq_raw)

        word_clf = ONNXGestureClassifier(
            dict(required_files)["word_onnx"],
            dict(required_files)["word_classes"],
        )
        w_lbl, w_conf, _ = word_clf.predict(feat_seq)

        alpha_clf = AlphabetClassifier(
            dict(required_files)["alphabet_onnx"],
            dict(required_files)["alphabet_classes"],
        )
        a_lbl, a_conf, _ = alpha_clf.predict(np.zeros((128, 128, 3), dtype=np.uint8))

        prebuilt_clf = PrebuiltGestureClassifier(dict(required_files)["prebuilt_task"])
        try:
            prebuilt_clf.recognize(blank_bgr)
        finally:
            prebuilt_clf.close()

        lip_tracker = LipActivityTracker(
            lip_onnx_path=dict(required_files)["lip_onnx"],
            lip_classes_path=dict(required_files)["lip_classes"],
        )
        lip_tracker.update([])
        if lip_tracker._onnx_clf is not None:
            lip_tracker._onnx_clf.predict_proba(
                np.zeros((LIP_SEQ_LEN, LIP_FEATURE_DIM), dtype=np.float32)
            )

        sb = SentenceBuilder(dict(required_files)["vocabulary"])
        assert len(sb.list_vocabulary()) > 0

        from indic_tiny_tts.export.onnx_infer import TinyTTSOnnx

        hindi_tts = TinyTTSOnnx(hindi_tts_dir, threads=1)
        for voice in ("female", "male"):
            audio = hindi_tts.synthesize(
                "नमस्ते, साइलेंटस्पीक ऑफलाइन आवाज़ तैयार है।",
                voice=voice,
                seed=42,
            )
            if audio.size == 0 or not np.isfinite(audio).all():
                raise RuntimeError(f"Hindi TTS self-test failed for voice {voice!r}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            db = SilentSpeakDB(Path(tmp_dir) / "selftest.db")
            try:
                db.upsert_gesture("SelfTest", "Self test phrase")
                assert db.get_recent_logs(5) == []
            finally:
                db.close()

        summary = (
            f"[PASS] SilentSpeak v{__version__} selftest passed "
            f"(word={w_lbl}:{w_conf:.2f}, alpha={a_lbl}:{a_conf:.2f}, "
            f"classes={len(word_clf.classes)}, hindi_voices=female+male)"
        )
        logger.info(summary)
        print(summary)
        return 0
    except Exception as exc:
        logger.exception("Selftest failed")
        print(f"[FAIL] SilentSpeak v{__version__} selftest failed: {exc}", file=sys.stderr)
        return 1


def _excepthook(exc_type, exc_value, exc_tb) -> None:
    msg = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    logging.getLogger("silentspeak").error("Unhandled exception:\n%s", msg)
    if sys.stderr is not None:
        print(msg, file=sys.stderr)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Verify bundled models, both Hindi voices, paths, and SQLite without opening UI/camera.",
    )
    args, qt_args = parser.parse_known_args(argv)

    _setup_logging()
    sys.excepthook = _excepthook

    if args.selftest:
        return run_selftest()

    _configure_windows_shell()
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName("SilentSpeak")
    app.setApplicationVersion(__version__)

    ico_path = resource_path("silentspeak/assets/app.ico")
    if ico_path.is_file():
        app.setWindowIcon(QIcon(str(ico_path)))

    if not _acquire_single_instance_lock():
        QMessageBox.information(
            None,
            "SilentSpeak Already Running",
            "Another copy of SilentSpeak is already running.\n"
            "Please use the open SilentSpeak window so the webcam is not shared.",
        )
        return 0

    try:
        from silentspeak.ui import SilentSpeakWindow

        cfg = load_config()
        cfg.ensure_dirs()
        window = SilentSpeakWindow(cfg)
        window.show()
        return app.exec()
    except Exception as exc:
        logging.getLogger("silentspeak").exception("Fatal startup error")
        _show_fatal_error(
            "SilentSpeak Startup Error",
            f"SilentSpeak could not start:\n\n{exc}\n\n"
            f"Details were saved to:\n{logs_dir() / 'app.log'}",
        )
        return 1
    finally:
        _release_single_instance_lock()


if __name__ == "__main__":
    sys.exit(main())
