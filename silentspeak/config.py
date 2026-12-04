"""Configuration loader and typed settings for SilentSpeak."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@dataclass
class AppConfig:
    name: str = "SilentSpeak"
    version: str = "1.1.0"
    default_domain: str = "General"
    default_language: str = "en"
    default_mode: str = "Hybrid"
    admin_pin: str = "1234"
    enable_hindi_flag: bool = True
    enable_metrics_panel: bool = True
    enable_logging: bool = False
    log_retention_days: int = 30


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    flip_horizontal: bool = True
    watchdog_timeout_sec: float = 3.0


@dataclass
class LandmarksConfig:
    sequence_length: int = 30
    raw_feature_dim: int = 153
    engineered_feature_dim: int = 454
    use_face_subset: bool = True
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass
class InferenceConfig:
    model_path: str = "artifacts/models/silentspeak.onnx"
    classes_path: str = "artifacts/models/classes.json"
    alphabet_model_path: str = "artifacts/models/silentspeak_alphabet.onnx"
    alphabet_classes_path: str = "artifacts/models/alphabet_classes.json"
    lip_model_path: str = "artifacts/models/silentspeak_lipcue.onnx"
    lip_classes_path: str = "artifacts/models/lipcue_classes.json"
    prebuilt_gesture_model_path: str = "artifacts/mediapipe_models/gesture_recognizer.task"
    confidence_threshold: float = 0.65
    margin_threshold: float = 0.12
    smoothing_window: int = 7
    majority_min_votes: int = 4
    cooldown_frames: int = 15
    pause_speak_sec: float = 1.5
    frame_skip: int = 1
    retrain_arch: str = "compact_cnn_bigru"
    min_samples_per_class: int = 30
    min_samples_hard_limit: int = 3


@dataclass
class TTSConfig:
    enabled: bool = True
    rate: int = 165
    volume: float = 0.95


@dataclass
class AlertsConfig:
    low_fps_threshold: float = 15.0
    low_fps_duration_sec: float = 10.0
    high_latency_ms: float = 400.0
    low_confidence_mean: float = 0.60
    low_confidence_window: int = 20


@dataclass
class PathsConfig:
    vocabulary_path: str = "data/vocabulary.json"
    database_path: str = "data/silentspeak.db"
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    artifacts_dir: str = "artifacts"


@dataclass
class SilentSpeakConfig:
    app: AppConfig = field(default_factory=AppConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    landmarks: LandmarksConfig = field(default_factory=LandmarksConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    alerts: AlertsConfig = field(default_factory=AlertsConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    root_dir: Path = PROJECT_ROOT

    def resolve(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.root_dir / p)

    def model_bundle_paths(self) -> Dict[str, Path]:
        """Return unified model, checkpoint, class map, metadata, and backup paths."""
        onnx_path = self.resolve(self.inference.model_path)
        classes_path = self.resolve(self.inference.classes_path)
        pt_path = onnx_path.with_suffix(".pt")
        meta_path = onnx_path.with_suffix(".meta.json")
        backup_dir = onnx_path.parent / "backups"
        return {
            "onnx": onnx_path,
            "pt": pt_path,
            "classes": classes_path,
            "meta": meta_path,
            "backup_dir": backup_dir,
        }

    def ensure_dirs(self) -> None:
        for d in [
            self.resolve(self.paths.raw_data_dir),
            self.resolve(self.paths.processed_data_dir),
            self.resolve(self.paths.artifacts_dir),
            self.resolve(self.paths.artifacts_dir) / "models",
            self.resolve(self.paths.artifacts_dir) / "metrics",
            self.resolve(self.paths.artifacts_dir) / "plots",
            self.resolve(self.paths.database_path).parent,
        ]:
            d.mkdir(parents=True, exist_ok=True)


def _merge_dataclass(dc_cls: Any, data: Dict[str, Any]) -> Any:
    valid_keys = {k: v for k, v in data.items() if k in dc_cls.__dataclass_fields__}
    return dc_cls(**valid_keys)


def load_config(config_path: Path | str | None = None) -> SilentSpeakConfig:
    """Load configuration from config.yaml, falling back to safe defaults."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    raw: Dict[str, Any] = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    return SilentSpeakConfig(
        app=_merge_dataclass(AppConfig, raw.get("app", {})),
        camera=_merge_dataclass(CameraConfig, raw.get("camera", {})),
        landmarks=_merge_dataclass(LandmarksConfig, raw.get("landmarks", {})),
        inference=_merge_dataclass(InferenceConfig, raw.get("inference", {})),
        tts=_merge_dataclass(TTSConfig, raw.get("tts", {})),
        alerts=_merge_dataclass(AlertsConfig, raw.get("alerts", {})),
        paths=_merge_dataclass(PathsConfig, raw.get("paths", {})),
        root_dir=path.resolve().parent if path.exists() else PROJECT_ROOT,
    )
