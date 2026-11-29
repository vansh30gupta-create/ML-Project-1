"""Sequence gesture recognition models (PyTorch) and ONNX CPU inference."""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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


def build_model(
    arch: str = "cnn_bigru",
    input_dim: int = 454,
    num_classes: int = 36,
    dropout: float = 0.35,
) -> nn.Module:
    """Factory for supported sequence gesture classifiers."""
    key = arch.lower().strip()
    if key == "cnn_bigru":
        return CNNBiGRUClassifier(input_dim=input_dim, num_classes=num_classes, dropout=dropout)
    if key == "bilstm":
        return BiLSTMClassifier(input_dim=input_dim, num_classes=num_classes, dropout=dropout)
    if key in ("tcn_1d", "1d_cnn", "tcn"):
        return ResidualTCNClassifier(input_dim=input_dim, num_classes=num_classes, dropout=dropout)
    raise ValueError(f"Unsupported architecture '{arch}'. Use 'cnn_bigru', 'bilstm', or 'tcn_1d'.")


def export_to_onnx(
    model: nn.Module,
    onnx_path: Path | str,
    seq_len: int = 30,
    input_dim: int = 454,
) -> Path:
    """Export trained PyTorch model atomically to ONNX with dynamic batch axis."""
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


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class ONNXGestureClassifier:
    """Fast CPU inference wrapper around exported ONNX model."""

    def __init__(self, onnx_path: Path | str, classes_path: Path | str) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.classes_path = Path(classes_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {self.onnx_path}")
        if not self.classes_path.exists():
            raise FileNotFoundError(f"Classes file not found at {self.classes_path}")

        with open(self.classes_path, "r", encoding="utf-8") as f:
            self.classes: List[str] = json.load(f)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        output_meta = self.session.get_outputs()[0]
        self.output_name = output_meta.name

        out_shape = output_meta.shape
        num_out = out_shape[-1] if out_shape and isinstance(out_shape[-1], int) else None
        if num_out is not None and num_out != len(self.classes):
            pt_fallback = self.onnx_path.with_suffix(".pt")
            recovered = False
            if pt_fallback.exists():
                try:
                    ckpt = torch.load(pt_fallback, weights_only=True)
                    ckpt_classes = ckpt.get("classes", [])
                    if len(ckpt_classes) == num_out:
                        self.classes = [str(c) for c in ckpt_classes]
                        recovered = True
                except Exception:
                    recovered = False
            if not recovered:
                raise ValueError(
                    f"ONNX output dim ({num_out}) does not match classes length ({len(self.classes)})."
                )

    def predict_proba(self, window: np.ndarray) -> np.ndarray:
        """Run inference on (T, F) or (B, T, F) feature array and return probabilities."""
        arr = np.asarray(window, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.expand_dims(arr, axis=0)
        logits = self.session.run([self.output_name], {self.input_name: arr})[0]
        return _softmax(logits)

    def predict(self, window: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """Predict top-1 label, confidence, and full probability vector (Section 10.2)."""
        probs = self.predict_proba(window)[0]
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
    root = Path(__file__).resolve().parent.parent
    m_path = Path(onnx_path) if onnx_path else root / "artifacts" / "models" / "silentspeak.onnx"
    c_path = Path(classes_path) if classes_path else root / "artifacts" / "models" / "classes.json"
    clf = ONNXGestureClassifier(m_path, c_path)
    label, conf, _ = clf.predict(window)
    return label, conf
