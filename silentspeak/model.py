"""Sequence gesture recognition models (PyTorch) and ONNX CPU inference."""

import json
import logging
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from silentspeak.paths import resource_path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

logger = logging.getLogger("silentspeak.model")


def _require_torch() -> None:
    if not _TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for training and model export; ONNX inference runs without torch."
        )


if _TORCH_AVAILABLE:

    class AttentionPool1D(nn.Module):
        """Learnable temporal attention pooling over sequence steps."""

        def __init__(self, hidden_dim: int) -> None:
            super().__init__()
            self.attn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.Tanh(),
                nn.Linear(hidden_dim // 2, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            weights = F.softmax(self.attn(x), dim=1)
            return torch.sum(x * weights, dim=1)

    class CNNBiGRUClassifier(nn.Module):
        """Hybrid 1D-CNN + BiGRU + Attention+Mean Pooling for gesture sequences."""

        def __init__(
            self,
            input_dim: int = 454,
            num_classes: int = 36,
            dropout: float = 0.35,
        ) -> None:
            super().__init__()
            self.proj = nn.Sequential(
                nn.Linear(input_dim, 160),
                nn.LayerNorm(160),
                nn.GELU(),
                nn.Dropout(0.20),
            )
            self.conv1 = nn.Sequential(
                nn.Conv1d(160, 160, kernel_size=3, padding=1),
                nn.BatchNorm1d(160),
                nn.GELU(),
                nn.Dropout(0.15),
            )
            self.conv2 = nn.Sequential(
                nn.Conv1d(160, 160, kernel_size=5, padding=2),
                nn.BatchNorm1d(160),
                nn.GELU(),
            )
            self.gru = nn.GRU(
                input_size=160,
                hidden_size=96,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.attn_pool = AttentionPool1D(192)
            self.head = nn.Sequential(
                nn.LayerNorm(384),
                nn.Dropout(dropout),
                nn.Linear(384, 128),
                nn.GELU(),
                nn.Dropout(dropout * 0.7),
                nn.Linear(128, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.proj(x)
            c_in = h.transpose(1, 2)
            c1 = self.conv1(c_in) + c_in
            c2 = self.conv2(c1) + c1
            seq_feat, _ = self.gru(c2.transpose(1, 2))
            pooled = torch.cat([self.attn_pool(seq_feat), seq_feat.mean(dim=1)], dim=-1)
            return self.head(pooled)

    class BiLSTMClassifier(nn.Module):
        """Bidirectional LSTM + Attention baseline aligned with Synopsis Section 10.1."""

        def __init__(
            self,
            input_dim: int = 454,
            num_classes: int = 36,
            dropout: float = 0.35,
        ) -> None:
            super().__init__()
            self.proj = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.20),
            )
            self.lstm = nn.LSTM(
                input_size=128,
                hidden_size=96,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=0.25,
            )
            self.attn_pool = AttentionPool1D(192)
            self.head = nn.Sequential(
                nn.LayerNorm(384),
                nn.Dropout(dropout),
                nn.Linear(384, 128),
                nn.GELU(),
                nn.Dropout(dropout * 0.7),
                nn.Linear(128, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.proj(x)
            seq_feat, _ = self.lstm(h)
            pooled = torch.cat([self.attn_pool(seq_feat), seq_feat.mean(dim=1)], dim=-1)
            return self.head(pooled)

    class ResidualTCNClassifier(nn.Module):
        """Dilated 1D-CNN temporal classifier for ultra-low-latency CPU inference."""

        def __init__(
            self,
            input_dim: int = 454,
            num_classes: int = 36,
            dropout: float = 0.35,
        ) -> None:
            super().__init__()
            self.proj = nn.Sequential(
                nn.Linear(input_dim, 160),
                nn.LayerNorm(160),
                nn.GELU(),
            )
            self.blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv1d(160, 160, kernel_size=3, padding=d, dilation=d),
                        nn.BatchNorm1d(160),
                        nn.GELU(),
                        nn.Dropout(0.20),
                        nn.Conv1d(160, 160, kernel_size=3, padding=d, dilation=d),
                        nn.BatchNorm1d(160),
                    )
                    for d in (1, 2, 4)
                ]
            )
            self.head = nn.Sequential(
                nn.LayerNorm(320),
                nn.Dropout(dropout),
                nn.Linear(320, 128),
                nn.GELU(),
                nn.Dropout(dropout * 0.7),
                nn.Linear(128, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.proj(x).transpose(1, 2)
            for blk in self.blocks:
                h = F.gelu(h + blk(h))
            avg_pool = h.mean(dim=-1)
            max_pool = h.amax(dim=-1)
            return self.head(torch.cat([avg_pool, max_pool], dim=-1))

    class CompactBiGRUClassifier(nn.Module):
        """Regularized 1D-CNN (GroupNorm) + BiGRU + Attention+Mean Pooling classifier."""

        def __init__(
            self,
            input_dim: int = 454,
            num_classes: int = 36,
            dropout: float = 0.42,
        ) -> None:
            super().__init__()
            self.proj = nn.Sequential(
                nn.Linear(input_dim, 112),
                nn.LayerNorm(112),
                nn.GELU(),
                nn.Dropout(0.28),
            )
            self.conv = nn.Sequential(
                nn.Conv1d(112, 112, kernel_size=3, padding=1),
                nn.GroupNorm(8, 112),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Conv1d(112, 112, kernel_size=5, padding=2),
                nn.GroupNorm(8, 112),
                nn.GELU(),
            )
            self.gru = nn.GRU(
                input_size=112,
                hidden_size=72,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.attn_pool = AttentionPool1D(144)
            self.head = nn.Sequential(
                nn.LayerNorm(288),
                nn.Dropout(dropout),
                nn.Linear(288, 96),
                nn.GELU(),
                nn.Dropout(dropout * 0.75),
                nn.Linear(96, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.proj(x)
            c_in = h.transpose(1, 2)
            c_out = self.conv(c_in) + c_in
            seq_feat, _ = self.gru(c_out.transpose(1, 2))
            pooled = torch.cat([self.attn_pool(seq_feat), seq_feat.mean(dim=1)], dim=-1)
            return self.head(pooled)


def build_model(
    arch: str = "cnn_bigru",
    input_dim: int = 454,
    num_classes: int = 36,
    dropout: float = 0.35,
) -> "nn.Module":
    """Factory for supported sequence gesture classifiers."""
    _require_torch()
    key = arch.lower().strip()
    if key == "compact_cnn_bigru":
        return CompactBiGRUClassifier(
            input_dim=input_dim, num_classes=num_classes, dropout=max(dropout, 0.40)
        )
    if key == "cnn_bigru":
        return CNNBiGRUClassifier(input_dim=input_dim, num_classes=num_classes, dropout=dropout)
    if key == "bilstm":
        return BiLSTMClassifier(input_dim=input_dim, num_classes=num_classes, dropout=dropout)
    if key in ("tcn_1d", "1d_cnn", "tcn"):
        return ResidualTCNClassifier(input_dim=input_dim, num_classes=num_classes, dropout=dropout)
    raise ValueError(
        f"Unsupported architecture '{arch}'. "
        "Use 'compact_cnn_bigru', 'cnn_bigru', 'bilstm', or 'tcn_1d'."
    )


def export_to_onnx(
    model: "nn.Module",
    onnx_path: Path | str,
    seq_len: int = 30,
    input_dim: int = 454,
) -> Path:
    """Export trained PyTorch model atomically to ONNX with dynamic batch axis."""
    _require_torch()
    import os

    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".onnx.tmp")
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, seq_len, input_dim, dtype=torch.float32)

    torch.onnx.export(
        model_cpu,
        dummy,
        str(tmp_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    os.replace(tmp_path, out_path)
    return out_path


def save_model_bundle(
    model: "nn.Module",
    classes: List[str],
    onnx_path: Path | str,
    classes_path: Path | str,
    arch: str,
    seq_len: int = 30,
    input_dim: int = 454,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Path]:
    """Atomically back up previous artifacts, verify new ONNX+classes bundle, and swap in."""
    _require_torch()
    onnx_dst = Path(onnx_path)
    classes_dst = Path(classes_path)
    pt_dst = onnx_dst.with_suffix(".pt")
    meta_dst = onnx_dst.with_suffix(".meta.json")
    onnx_dst.parent.mkdir(parents=True, exist_ok=True)
    classes_dst.parent.mkdir(parents=True, exist_ok=True)

    # Stage to temporary files inside target folder before touching live model
    onnx_tmp = onnx_dst.with_name(f".{onnx_dst.stem}.tmp.onnx")
    pt_tmp = pt_dst.with_name(f".{pt_dst.stem}.tmp.pt")
    classes_tmp = classes_dst.with_name(f".{classes_dst.stem}.tmp.json")
    meta_tmp = meta_dst.with_name(f".{meta_dst.stem}.tmp.json")

    model_cpu = model.to("cpu").eval()
    export_to_onnx(model_cpu, onnx_tmp, seq_len=seq_len, input_dim=input_dim)
    torch.save(
        {
            "arch": arch,
            "classes": [str(c) for c in classes],
            "state_dict": model_cpu.state_dict(),
            "input_dim": int(input_dim),
            "seq_len": int(seq_len),
        },
        pt_tmp,
    )
    classes_tmp.write_text(
        json.dumps([str(c) for c in classes], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta_payload: Dict[str, Any] = {
        "architecture": arch,
        "num_classes": len(classes),
        "classes": [str(c) for c in classes],
        "input_shape": [int(seq_len), int(input_dim)],
        "sequence_length": int(seq_len),
        "feature_dim": int(input_dim),
        "preprocessing": "silentspeak.features.normalize",
        "trained_at": stamp,
        "onnx_path": str(onnx_dst),
        "pt_path": str(pt_dst),
        "classes_path": str(classes_dst),
    }
    if extra_meta:
        meta_payload.update(extra_meta)
    meta_tmp.write_text(
        json.dumps(meta_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Sanity verification BEFORE swapping into live path
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_tmp), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_meta = sess.get_outputs()[0]
    out_shape = out_meta.shape
    num_out = out_shape[-1] if out_shape and isinstance(out_shape[-1], int) else None
    dummy = np.zeros((1, seq_len, input_dim), dtype=np.float32)
    logits = sess.run([out_meta.name], {in_name: dummy})[0]
    if logits.shape[-1] != len(classes) or (num_out is not None and num_out != len(classes)):
        raise ValueError(
            f"Staged ONNX output size ({logits.shape[-1]}) != classes length ({len(classes)})"
        )
    probs = _softmax(logits)[0]
    if not np.all(np.isfinite(probs)) or abs(float(probs.sum()) - 1.0) > 1e-3:
        raise ValueError("Staged ONNX model produced non-finite or unnormalized probabilities.")
    del sess

    # Back up existing live bundle before swap
    backup_dir = onnx_dst.parent / "backups" / stamp
    if any(p.exists() for p in (onnx_dst, pt_dst, classes_dst, meta_dst)):
        backup_dir.mkdir(parents=True, exist_ok=True)
        for src in (onnx_dst, pt_dst, classes_dst, meta_dst):
            if src.exists():
                shutil.copy2(src, backup_dir / src.name)

    # Remove stale legacy external weights / staging artifacts if present
    stale_staging = classes_dst.parent / ".classes.staging.json"
    if stale_staging.exists():
        stale_staging.unlink()
    stale_data = onnx_dst.with_name(onnx_dst.name + ".data")
    tmp_data = onnx_tmp.with_name(onnx_tmp.name + ".data")

    os.replace(pt_tmp, pt_dst)
    os.replace(classes_tmp, classes_dst)
    os.replace(meta_tmp, meta_dst)
    os.replace(onnx_tmp, onnx_dst)
    if tmp_data.exists():
        os.replace(tmp_data, stale_data)
    elif stale_data.exists():
        stale_data.unlink()

    logger.info(
        "[MODEL SAVED] path=%s classes=%d arch=%s timestamp=%s",
        onnx_dst,
        len(classes),
        arch,
        stamp,
    )
    return {
        "onnx": onnx_dst,
        "pt": pt_dst,
        "classes": classes_dst,
        "meta": meta_dst,
        "backup_dir": backup_dir,
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class ONNXGestureClassifier:
    """Fast CPU inference wrapper with bundle metadata & automatic hot-reload."""

    def __init__(
        self,
        onnx_path: Path | str,
        classes_path: Path | str,
        auto_reload_interval_sec: float = 0.5,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.classes_path = Path(classes_path)
        self.meta_path = self.onnx_path.with_suffix(".meta.json")
        self.auto_reload_interval_sec = float(auto_reload_interval_sec)
        self._last_stat_check: float = 0.0
        self._loaded_mtimes: Tuple[int, int, int] = (-1, -1, -1)
        self.model_metadata: Dict[str, Any] = {}
        self.classes: List[str] = []
        self._load_bundle()

    def _current_mtimes(self) -> Tuple[int, int, int]:
        def _mt(p: Path) -> int:
            try:
                return p.stat().st_mtime_ns if p.exists() else -1
            except OSError:
                return -1

        return (_mt(self.onnx_path), _mt(self.classes_path), _mt(self.meta_path))

    def _load_bundle(self) -> None:
        import onnxruntime as ort

        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {self.onnx_path}")
        if not self.classes_path.exists() and not self.meta_path.exists():
            raise FileNotFoundError(f"Classes file not found at {self.classes_path}")

        loaded_classes: List[str] = []
        meta_data: Dict[str, Any] = {}
        if self.meta_path.exists():
            try:
                meta_data = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if isinstance(meta_data.get("classes"), list):
                    loaded_classes = [str(c) for c in meta_data["classes"]]
            except Exception:
                meta_data = {}

        if not loaded_classes and self.classes_path.exists():
            with open(self.classes_path, "r", encoding="utf-8") as f:
                loaded_classes = [str(c) for c in json.load(f)]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        input_name = session.get_inputs()[0].name
        output_meta = session.get_outputs()[0]
        output_name = output_meta.name

        out_shape = output_meta.shape
        num_out = out_shape[-1] if out_shape and isinstance(out_shape[-1], int) else None
        if num_out is not None and num_out != len(loaded_classes):
            pt_fallback = self.onnx_path.with_suffix(".pt")
            recovered = False
            if self.classes_path.exists():
                try:
                    cls_file = [str(c) for c in json.loads(self.classes_path.read_text(encoding="utf-8"))]
                    if len(cls_file) == num_out:
                        loaded_classes = cls_file
                        recovered = True
                except Exception:
                    recovered = False
            if not recovered and pt_fallback.exists() and torch is not None:
                try:
                    ckpt = torch.load(pt_fallback, weights_only=True)
                    ckpt_classes = ckpt.get("classes", [])
                    if len(ckpt_classes) == num_out:
                        loaded_classes = [str(c) for c in ckpt_classes]
                        recovered = True
                except Exception:
                    recovered = False
            if not recovered:
                raise ValueError(
                    f"ONNX output dim ({num_out}) does not match classes length ({len(loaded_classes)})."
                )

        self.session = session
        self.input_name = input_name
        self.output_name = output_name
        self.classes = loaded_classes
        self.model_metadata = meta_data
        self._loaded_mtimes = self._current_mtimes()
        self._last_stat_check = time.monotonic()

        stamp = meta_data.get("trained_at") or datetime.fromtimestamp(
            max(0, self._loaded_mtimes[0]) / 1e9, tz=timezone.utc
        ).strftime("%Y%m%dT%H%M%SZ")
        logger.info(
            "[MODEL LOADED] path=%s classes=%d timestamp=%s",
            self.onnx_path,
            len(self.classes),
            stamp,
        )

    def _maybe_reload(self) -> None:
        if self.auto_reload_interval_sec < 0:
            return
        now = time.monotonic()
        if (now - self._last_stat_check) < self.auto_reload_interval_sec:
            return
        self._last_stat_check = now
        cur = self._current_mtimes()
        if cur != self._loaded_mtimes and cur[0] > 0:
            try:
                self._load_bundle()
            except Exception as exc:
                logger.warning("Deferred auto-reload due to transient error: %s", exc)

    def predict_proba(self, window: np.ndarray) -> np.ndarray:
        """Run inference on (T, F) or (B, T, F) feature array and return probabilities."""
        self._maybe_reload()
        arr = np.asarray(window, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.expand_dims(arr, axis=0)
        logits = self.session.run([self.output_name], {self.input_name: arr})[0]
        return _softmax(logits)

    def predict(self, window: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """Predict top-1 label, confidence, and full probability vector (Section 10.2)."""
        self._maybe_reload()
        arr = np.asarray(window, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] >= 15 and arr.shape[1] == 454:
            flags = arr[:, 299:301]
            # Gate real landmark sequences when hands are mostly absent or stationary/idle
            if bool(np.all((flags == 0.0) | (flags == 1.0))):
                active = (flags[:, 0] > 0.5) | (flags[:, 1] > 0.5)
                active_count = int(active.sum())
                vel_hand = float(np.abs(arr[active, 328:454]).mean()) if active_count > 0 else 0.0
                if active_count < 5 or vel_hand < 0.0025:
                    uniform = np.full(
                        len(self.classes), 1.0 / max(1, len(self.classes)), dtype=np.float32
                    )
                    idx = 0
                    return self.classes[idx], float(uniform[idx]), uniform

        probs = self.predict_proba(arr)[0]
        idx = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx]), probs


def benchmark_onnx_latency(
    classifier: ONNXGestureClassifier,
    seq_len: int = 30,
    input_dim: int = 454,
    warmup: int = 10,
    runs: int = 100,
) -> Dict[str, float]:
    """Measure CPU inference latency in milliseconds."""
    dummy = np.random.randn(1, seq_len, input_dim).astype(np.float32)
    for _ in range(warmup):
        classifier.predict_proba(dummy)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        classifier.predict_proba(dummy)
        times.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times))
    return {
        "mean_ms": mean_ms,
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "fps_capacity": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
    }


def predict(
    window: np.ndarray,
    onnx_path: Optional[Path | str] = None,
    classes_path: Optional[Path | str] = None,
) -> Tuple[str, float]:
    """Module-level convenience function matching Section 10.2 snapshot."""
    m_path = Path(onnx_path) if onnx_path else resource_path("artifacts/models/silentspeak_v2.onnx")
    c_path = (
        Path(classes_path)
        if classes_path
        else resource_path("artifacts/models/classes.json")
    )
    clf = ONNXGestureClassifier(m_path, c_path)
    label, conf, _ = clf.predict(window)
    return label, conf
