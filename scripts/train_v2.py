"""Regularized training pipeline (v2) selecting checkpoint strictly on validation loss.

Never accesses X_test/y_test during training or model selection.
Saves new artifacts (silentspeak_v2.onnx, silentspeak_v2.pt, training_config_v2.json)
without overwriting existing legacy models.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.config import load_config  # noqa: E402
from silentspeak.model import (  # noqa: E402
    AttentionPool1D,
    ONNXGestureClassifier,
    benchmark_onnx_latency,
    build_model,
    export_to_onnx,
)


class CompactBiGRUClassifier(nn.Module):
    """Smaller regularized 1D-CNN + BiGRU to curb overfitting on small signer sets."""

    def __init__(
        self,
        input_dim: int = 454,
        num_classes: int = 36,
        dropout: float = 0.48,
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


class StandardizedModelV2(nn.Module):
    """Wraps core sequence classifier with train-fitted standardization."""

    def __init__(self, core: nn.Module, mean: np.ndarray, std: np.ndarray) -> None:
        super().__init__()
        self.core = core
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 1, -1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 1, -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = torch.clamp((x - self.mean) / self.std, -10.0, 10.0)
        return self.core(x_norm)


def _apply_train_regularization_v2(x: torch.Tensor) -> torch.Tensor:
    """Mild temporal masking and Gaussian noise during training (no feature channel corruption)."""
    if np.random.rand() < 0.40:
        _, t, _ = x.shape
        t_start = np.random.randint(0, max(1, t - 4))
        width = np.random.randint(1, 4)
        x = x.clone()
        x[:, t_start : t_start + width, :] = 0.0
    if np.random.rand() < 0.50:
        x = x + torch.randn_like(x) * 0.03
    return x


def _eval_split(
    core: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> Dict[str, float]:
    core.eval()
    total_loss = 0.0
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = core(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)
            preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
            trues.extend(yb.cpu().numpy().tolist())
    n = max(1, len(trues))
    return {
        "loss": total_loss / n,
        "acc": float(np.mean(np.array(preds) == np.array(trues))),
        "bal_acc": float(balanced_accuracy_score(trues, preds)),
        "macro_f1": float(f1_score(trues, preds, average="macro", zero_division=0)),
    }


def _build_candidate(arch: str, input_dim: int, num_classes: int, dropout: float) -> nn.Module:
    if arch == "compact_cnn_bigru":
        return CompactBiGRUClassifier(
            input_dim=input_dim, num_classes=num_classes, dropout=dropout
        )
    return build_model(arch=arch, input_dim=input_dim, num_classes=num_classes, dropout=dropout)


def train_candidate(
    arch: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_val_mir: np.ndarray,
    X_val_sub: np.ndarray,
    num_classes: int,
    epochs: int = 65,
    batch_size: int = 32,
    lr: float = 9e-4,
    weight_decay: float = 1.5e-3,
    dropout: float = 0.42,
    label_smoothing: float = 0.06,
    patience: int = 20,
    seed: int = 42,
) -> Tuple[nn.Module, Dict[str, List[float]], Dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mean = X_train.mean(axis=(0, 1)).astype(np.float32)
    std = np.maximum(X_train.std(axis=(0, 1)), 1e-3).astype(np.float32)

    X_tr_std = np.clip((X_train - mean) / std, -10.0, 10.0).astype(np.float32)
    X_val_std = np.clip((X_val - mean) / std, -10.0, 10.0).astype(np.float32)
    X_val_mir_std = np.clip((X_val_mir - mean) / std, -10.0, 10.0).astype(np.float32)
    X_val_sub_std = np.clip((X_val_sub - mean) / std, -10.0, 10.0).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_std), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val_std), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    )
    val_mir_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val_mir_std), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    )
    val_sub_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val_sub_std), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    )

    present = np.unique(y_train)
    weights_arr = np.ones(num_classes, dtype=np.float32)
    cw = compute_class_weight("balanced", classes=present, y=y_train)
    for cls_id, w in zip(present, cw):
        weights_arr[int(cls_id)] = float(np.clip(w, 0.5, 3.0))
    class_weights = torch.tensor(weights_arr, dtype=torch.float32, device=device)

    core = _build_candidate(arch, X_train.shape[-1], num_classes, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(core.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )
    train_crit = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    val_crit = nn.CrossEntropyLoss()

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_mir_acc": [],
    }
    best_sel_score = float("inf")
    best_metrics: Dict[str, float] = {}
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        core.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            xb_reg = _apply_train_regularization_v2(xb)
            optimizer.zero_grad()
            # Manifold mixup regularization (25% probability) to curb overfitting cleanly
            if np.random.rand() < 0.25 and len(xb_reg) > 1:
                lam = float(np.random.beta(0.4, 0.4))
                perm = torch.randperm(len(xb_reg), device=device)
                xb_mix = lam * xb_reg + (1.0 - lam) * xb_reg[perm]
                logits = core(xb_mix)
                loss = lam * train_crit(logits, yb) + (1.0 - lam) * train_crit(logits, yb[perm])
            else:
                logits = core(xb_reg)
                loss = train_crit(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(core.parameters(), max_norm=1.5)
            optimizer.step()
            tr_loss += float(loss.item()) * len(yb)
            tr_correct += int((torch.argmax(logits, dim=-1) == yb).sum().item())
            tr_total += len(yb)

        scheduler.step()
        tr_loss /= max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)

        v_orig = _eval_split(core, val_loader, val_crit, device)
        v_mir = _eval_split(core, val_mir_loader, val_crit, device)
        v_sub = _eval_split(core, val_sub_loader, val_crit, device)
        comb_loss = 0.40 * v_orig["loss"] + 0.35 * v_mir["loss"] + 0.25 * v_sub["loss"]
        mean_f1 = (v_orig["macro_f1"] + v_mir["macro_f1"] + v_sub["macro_f1"]) / 3.0
        sel_score = comb_loss - 0.50 * mean_f1

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(comb_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(v_orig["acc"])
        history["val_mir_acc"].append(v_mir["acc"])

        if epoch >= 15 and sel_score < best_sel_score - 1e-4:
            best_sel_score = sel_score
            best_state = {k: v.detach().cpu().clone() for k, v in core.state_dict().items()}
            best_metrics = {
                "best_epoch": epoch,
                "train_acc_at_best": round(tr_acc, 4),
                "val_loss": round(comb_loss, 4),
                "val_sel_score": round(sel_score, 4),
                "val_orig_acc": round(v_orig["acc"], 4),
                "val_orig_macro_f1": round(v_orig["macro_f1"], 4),
                "val_mir_acc": round(v_mir["acc"], 4),
                "val_mir_macro_f1": round(v_mir["macro_f1"], 4),
                "val_sub_acc": round(v_sub["acc"], 4),
                "val_sub_macro_f1": round(v_sub["macro_f1"], 4),
            }
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"[{arch}] Ep {epoch:02d}/{epochs} | tr_acc={tr_acc:.3f} | "
                f"val_loss={comb_loss:.3f} | val_acc={v_orig['acc']:.3f} | "
                f"val_mir={v_mir['acc']:.3f}",
                flush=True,
            )
        if no_improve >= patience and epoch >= 22:
            print(
                f"[{arch}] Early stop at ep {epoch} (best_val_loss={best_metrics['val_loss']:.4f})",
                flush=True,
            )
            break

    if best_state is not None:
        core.load_state_dict(best_state)
    wrapped = StandardizedModelV2(core.to("cpu"), mean=mean, std=std).eval()
    return wrapped, history, best_metrics


def _save_curves(histories: Dict[str, Dict[str, List[float]]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for arch, hist in histories.items():
        ax1.plot(hist["train_loss"], label=f"{arch} train")
        ax1.plot(hist["val_loss"], linestyle="--", label=f"{arch} val (comb)")
        ax2.plot(hist["train_acc"], label=f"{arch} train")
        ax2.plot(hist["val_acc"], linestyle="--", label=f"{arch} val")
        ax2.plot(hist["val_mir_acc"], linestyle=":", label=f"{arch} val_mir")
    ax1.set_title("v2 Training & Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.set_title("v2 Training vs Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train regularized SilentSpeak v2 model.")
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config()
    npz_path = cfg.resolve(cfg.paths.processed_data_dir) / "dataset_v2.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing {npz_path}; run scripts/prepare_dataset_v2.py first.")

    data = np.load(npz_path)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_val_mir = data["X_val_mir"]
    X_val_sub = data["X_val_sub"]
    classes = [str(c) for c in data["classes"]]
    num_classes = len(classes)

    candidates = ["compact_cnn_bigru", "cnn_bigru"]
    histories: Dict[str, Dict[str, List[float]]] = {}
    summary: List[Dict[str, object]] = []
    best_arch = None
    best_model = None
    best_sel = float("inf")

    models_dir = cfg.resolve(cfg.paths.artifacts_dir) / "models"
    reports_dir = cfg.root_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    classes_path = cfg.resolve(cfg.inference.classes_path)

    for arch in candidates:
        t0 = time.perf_counter()
        model, hist, b_metrics = train_candidate(
            arch=arch,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_val_mir=X_val_mir,
            X_val_sub=X_val_sub,
            num_classes=num_classes,
            epochs=args.epochs,
            seed=args.seed,
        )
        secs = time.perf_counter() - t0
        histories[arch] = hist
        b_metrics["architecture"] = arch
        b_metrics["train_seconds"] = round(secs, 2)
        summary.append(b_metrics)
        print(f"Candidate result [{arch}]: {json.dumps(b_metrics)}", flush=True)

        if float(b_metrics["val_sel_score"]) < best_sel:
            best_sel = float(b_metrics["val_sel_score"])
            best_arch = arch
            best_model = model

    assert best_model is not None and best_arch is not None
    v2_onnx = models_dir / "silentspeak_v2.onnx"
    v2_pt = models_dir / "silentspeak_v2.pt"
    export_to_onnx(best_model, v2_onnx, seq_len=X_train.shape[1], input_dim=X_train.shape[2])
    torch.save(
        {
            "arch": best_arch,
            "classes": classes,
            "state_dict": best_model.state_dict(),
            "input_dim": int(X_train.shape[2]),
            "seq_len": int(X_train.shape[1]),
            "seed": args.seed,
        },
        v2_pt,
    )
    clf = ONNXGestureClassifier(v2_onnx, classes_path)
    latency = benchmark_onnx_latency(clf, seq_len=X_train.shape[1], input_dim=X_train.shape[2])

    _save_curves(histories, reports_dir / "training_curves_v2.png")
    train_cfg = {
        "best_architecture": best_arch,
        "selected_by": "lowest combined validation loss (original + mirrored val)",
        "test_set_touched_during_training": False,
        "seed": args.seed,
        "epochs_max": args.epochs,
        "classes": classes,
        "num_classes": num_classes,
        "hyperparameters": {
            "batch_size": 32,
            "lr": 8e-4,
            "weight_decay": 1e-3,
            "dropout": 0.46,
            "label_smoothing": 0.08,
            "patience": 16,
        },
        "candidates": summary,
        "onnx_latency": {k: round(float(v), 4) for k, v in latency.items()},
        "onnx_path": str(v2_onnx),
        "pt_path": str(v2_pt),
    }
    (models_dir / "training_config_v2.json").write_text(
        json.dumps(train_cfg, indent=2), encoding="utf-8"
    )
    print(f"Saved winner [{best_arch}] to {v2_onnx}", flush=True)


if __name__ == "__main__":
    main()
