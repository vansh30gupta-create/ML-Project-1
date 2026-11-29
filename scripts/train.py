"""Training pipeline for SilentSpeak sequence classifiers with ONNX export."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.config import load_config  # noqa: E402
from silentspeak.database import SilentSpeakDB  # noqa: E402
from silentspeak.model import (  # noqa: E402
    ONNXGestureClassifier,
    benchmark_onnx_latency,
    build_model,
    export_to_onnx,
)


class StandardizedModel(nn.Module):
    """Wraps a sequence classifier with train-fitted feature standardization."""

    def __init__(self, core: nn.Module, mean: np.ndarray, std: np.ndarray) -> None:
        super().__init__()
        self.core = core
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 1, -1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 1, -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = torch.clamp((x - self.mean) / self.std, -10.0, 10.0)
        return self.core(x_norm)


def _apply_train_regularization(x: torch.Tensor) -> torch.Tensor:
    """Apply mild temporal frame masking and Gaussian noise during training."""
    if np.random.rand() < 0.4:
        _, t, _ = x.shape
        t_start = np.random.randint(0, max(1, t - 4))
        width = np.random.randint(1, 4)
        x = x.clone()
        x[:, t_start : t_start + width, :] = 0.0
    if np.random.rand() < 0.5:
        x = x + torch.randn_like(x) * 0.03
    return x


def _evaluate_loader(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> Tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    all_preds, all_true = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)
            all_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
            all_true.extend(yb.cpu().numpy().tolist())
    n = max(1, len(all_true))
    acc = float(np.mean(np.array(all_preds) == np.array(all_true)))
    bal_acc = float(balanced_accuracy_score(all_true, all_preds))
    return total_loss / n, acc, bal_acc


def train_architecture(
    arch: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    epochs: int = 55,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> Tuple[nn.Module, Dict[str, List[float]], float]:
    """Train a single PyTorch architecture and return best standardized model + history."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mean = X_train.mean(axis=(0, 1)).astype(np.float32)
    std = np.maximum(X_train.std(axis=(0, 1)), 1e-3).astype(np.float32)

    X_tr_std = np.clip((X_train - mean) / std, -10.0, 10.0).astype(np.float32)
    X_val_std = np.clip((X_val - mean) / std, -10.0, 10.0).astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_tr_std), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val_std), torch.from_numpy(y_val))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    present_classes = np.unique(y_train)
    weights_arr = np.ones(num_classes, dtype=np.float32)
    cw = compute_class_weight("balanced", classes=present_classes, y=y_train)
    for cls_id, w in zip(present_classes, cw):
        weights_arr[int(cls_id)] = float(np.clip(w, 0.5, 4.0))
    class_weights = torch.tensor(weights_arr, dtype=torch.float32, device=device)

    core = build_model(arch=arch, input_dim=X_train.shape[-1], num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(core.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.06)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_score = -1.0
    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_state = None
    patience = 15
    no_improve = 0

    for epoch in range(1, epochs + 1):
        core.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            xb_reg = _apply_train_regularization(xb)
            optimizer.zero_grad()
            logits = core(xb_reg)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(core.parameters(), max_norm=2.0)
            optimizer.step()

            tr_loss += float(loss.item()) * len(yb)
            tr_correct += int((torch.argmax(logits, dim=-1) == yb).sum().item())
            tr_total += len(yb)

        scheduler.step()
        tr_loss /= max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)
        val_loss, val_acc, val_bal = _evaluate_loader(core, val_loader, criterion, device)
        combo_score = 0.5 * val_acc + 0.5 * val_bal

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        if combo_score > best_score or (
            abs(combo_score - best_score) < 1e-6 and val_loss < best_val_loss
        ):
            best_score = combo_score
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in core.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"[{arch}] Epoch {epoch:02d}/{epochs} | "
                f"train_acc={tr_acc:.3f} | val_acc={val_acc:.3f} bal={val_bal:.3f}",
                flush=True,
            )
        if no_improve >= patience and epoch >= 20:
            print(
                f"[{arch}] Early stopping at epoch {epoch} (best val_acc={best_val_acc:.3f})",
                flush=True,
            )
            break

    if best_state is not None:
        core.load_state_dict(best_state)
    wrapped = StandardizedModel(core.to("cpu"), mean=mean, std=std).eval()
    return wrapped, history, float(best_val_acc)


def save_training_curves(
    histories: Dict[str, Dict[str, List[float]]], out_path: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for arch, hist in histories.items():
        ax1.plot(hist["train_loss"], label=f"{arch} train")
        ax1.plot(hist["val_loss"], linestyle="--", label=f"{arch} val")
        ax2.plot(hist["train_acc"], label=f"{arch} train")
        ax2.plot(hist["val_acc"], linestyle="--", label=f"{arch} val")
    ax1.set_title("Training & Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.set_title("Training & Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_training(arch: str = "all", epochs: int = 55, batch_size: int = 32, lr: float = 1e-3) -> None:
    cfg = load_config()
    cfg.ensure_dirs()

    npz_path = cfg.resolve(cfg.paths.processed_data_dir) / "dataset.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Dataset not found at {npz_path}. Run prepare_dataset.py first.")

    data = np.load(npz_path)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    classes = [str(c) for c in data["classes"]]
    num_classes = len(classes)

    arches = ["cnn_bigru", "bilstm", "tcn_1d"] if arch == "all" else [arch]
    histories: Dict[str, Dict[str, List[float]]] = {}
    results: List[Dict[str, object]] = []
    best_model = None
    best_arch = None
    best_score = -1.0

    models_dir = cfg.resolve(cfg.paths.artifacts_dir) / "models"
    metrics_dir = cfg.resolve(cfg.paths.artifacts_dir) / "metrics"
    plots_dir = cfg.resolve(cfg.paths.artifacts_dir) / "plots"

    cand_classes_json = models_dir / ".classes.staging.json"
    with open(cand_classes_json, "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)

    for candidate in arches:
        t0 = time.perf_counter()
        model, hist, val_acc = train_architecture(
            candidate, X_train, y_train, X_val, y_val, num_classes,
            epochs=epochs, batch_size=batch_size, lr=lr,
        )
        train_sec = time.perf_counter() - t0
        histories[candidate] = hist

        with torch.no_grad():
            test_logits = model(torch.from_numpy(X_test))
            test_preds = torch.argmax(test_logits, dim=-1).numpy()
        test_acc = float(np.mean(test_preds == y_test))

        cand_onnx = models_dir / f"{candidate}.onnx"
        export_to_onnx(model, cand_onnx, seq_len=X_train.shape[1], input_dim=X_train.shape[2])
        clf = ONNXGestureClassifier(cand_onnx, cand_classes_json)
        latency = benchmark_onnx_latency(clf, seq_len=X_train.shape[1], input_dim=X_train.shape[2])

        results.append(
            {
                "architecture": candidate,
                "val_accuracy": round(val_acc, 4),
                "test_accuracy": round(test_acc, 4),
                "train_seconds": round(train_sec, 2),
                "onnx_mean_ms": round(latency["mean_ms"], 3),
                "onnx_p95_ms": round(latency["p95_ms"], 3),
            }
        )
        print(
            f"Summary [{candidate}] val_acc={val_acc:.2%} test_acc={test_acc:.2%} "
            f"ONNX CPU={latency['mean_ms']:.2f} ms",
            flush=True,
        )

        if val_acc > best_score:
            best_score = val_acc
            best_model = model
            best_arch = candidate

    assert best_model is not None and best_arch is not None
    best_onnx = cfg.resolve(cfg.inference.model_path)
    best_pt = models_dir / "silentspeak.pt"
    torch.save(
        {
            "arch": best_arch,
            "classes": classes,
            "state_dict": best_model.state_dict(),
            "input_dim": int(X_train.shape[2]),
            "seq_len": int(X_train.shape[1]),
        },
        best_pt,
    )
    export_to_onnx(best_model, best_onnx, seq_len=X_train.shape[1], input_dim=X_train.shape[2])
    classes_json = cfg.resolve(cfg.inference.classes_path)
    os.replace(cand_classes_json, classes_json)

    save_training_curves(histories, plots_dir / "training_curves.png")
    with open(metrics_dir / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump({"best_architecture": best_arch, "models": results}, f, indent=2)

    db = SilentSpeakDB(cfg.resolve(cfg.paths.database_path))
    try:
        best_test_acc = next(r["test_accuracy"] for r in results if r["architecture"] == best_arch)
        db.register_model_version(
            version=f"{cfg.app.version}-{best_arch}",
            accuracy=float(best_test_acc),
            file_path=str(best_onnx),
        )
    finally:
        db.close()

    print(f"\nBest architecture: {best_arch} -> exported to {best_onnx}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SilentSpeak gesture models.")
    parser.add_argument("--arch", default="all", choices=["all", "cnn_bigru", "bilstm", "tcn_1d"])
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    run_training(arch=args.arch, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
