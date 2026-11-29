"""Train Lip-Cue / Visual-Speech ONNX classifier (compatible with LRW/LRS lip sequences)."""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.config import load_config  # noqa: E402
from silentspeak.lip_reader import LIP_FEATURE_DIM, LIP_SEQ_LEN  # noqa: E402
from silentspeak.model import CNNBiGRUClassifier, export_to_onnx  # noqa: E402


def _build_bootstrap_lip_dataset(seed: int = 42) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Create realistic lip-kinematic bootstrap dataset when LRW/LRS clips are absent."""
    rng = np.random.default_rng(seed)
    classes = ["Neutral_Closed", "Speaking_Emphasis", "Open_Vowel"]
    samples, labels = [], []

    for cls_idx in range(len(classes)):
        for _ in range(180):
            seq = rng.normal(0.0, 0.02, size=(LIP_SEQ_LEN, LIP_FEATURE_DIM)).astype(np.float32)
            seq[:, -1] = 1.0  # face_detected flag
            t = np.linspace(0.0, 2.0 * np.pi, LIP_SEQ_LEN, dtype=np.float32)
            if cls_idx == 0:  # Neutral / closed mouth
                seq[:, 16] = 0.06 + rng.normal(0.0, 0.01, size=LIP_SEQ_LEN)
                seq[:, 17] = 0.03 + rng.normal(0.0, 0.01, size=LIP_SEQ_LEN)
            elif cls_idx == 1:  # Active speaking oscillation
                wave = 0.22 + 0.14 * np.abs(np.sin(2.5 * t + rng.uniform(0, 3.14)))
                seq[:, 16] = wave + 0.06
                seq[:, 17] = wave
                seq[:, 18] = 0.72 + 0.08 * np.cos(2.5 * t)
            else:  # Sustained open vowel
                seq[:, 16] = 0.48 + rng.normal(0.0, 0.03, size=LIP_SEQ_LEN)
                seq[:, 17] = 0.40 + rng.normal(0.0, 0.03, size=LIP_SEQ_LEN)
                seq[:, 18] = 0.62 + rng.normal(0.0, 0.03, size=LIP_SEQ_LEN)
            samples.append(seq)
            labels.append(cls_idx)

    return np.stack(samples, axis=0), np.array(labels, dtype=np.int64), classes


def _load_lip_dir(lip_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    xs, ys = [], []
    classes = sorted([d.name for d in lip_dir.iterdir() if d.is_dir()])
    for idx, cls_name in enumerate(classes):
        for f in (lip_dir / cls_name).glob("*.npy"):
            arr = np.load(f).astype(np.float32)
            if arr.shape == (LIP_SEQ_LEN, LIP_FEATURE_DIM):
                xs.append(arr)
                ys.append(idx)
    if not xs:
        raise RuntimeError(f"No valid ({LIP_SEQ_LEN}, {LIP_FEATURE_DIM}) files in {lip_dir}")
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64), classes


def train_lip_model(epochs: int = 25, batch_size: int = 32) -> dict:
    cfg = load_config()
    cfg.ensure_dirs()
    lip_dir = cfg.root_dir / "data" / "lip_raw"

    if lip_dir.exists() and any(lip_dir.iterdir()):
        X, y, classes = _load_lip_dir(lip_dir)
        source = "lip_raw"
    else:
        X, y, classes = _build_bootstrap_lip_dataset()
        source = "kinematic_bootstrap"

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    split = int(0.8 * len(X))
    tr_idx, val_idx = perm[:split], perm[split:]

    model = CNNBiGRUClassifier(input_dim=LIP_FEATURE_DIM, num_classes=len(classes), dropout=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    tr_ds = TensorDataset(torch.from_numpy(X[tr_idx]), torch.from_numpy(y[tr_idx]))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        val_preds = torch.argmax(model(torch.from_numpy(X[val_idx])), dim=-1).numpy()
    val_acc = float(np.mean(val_preds == y[val_idx]))

    models_dir = cfg.resolve(cfg.paths.artifacts_dir) / "models"
    onnx_path = models_dir / "silentspeak_lipcue.onnx"
    classes_path = models_dir / "lipcue_classes.json"
    with open(classes_path, "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)
    export_to_onnx(model, onnx_path, seq_len=LIP_SEQ_LEN, input_dim=LIP_FEATURE_DIM)

    summary = {
        "source": source,
        "classes": classes,
        "val_accuracy": round(val_acc, 4),
        "onnx_path": str(onnx_path),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SilentSpeak Lip-Cue ONNX classifier.")
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    train_lip_model(epochs=args.epochs)
