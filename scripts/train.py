"""Unified training pipeline for SilentSpeak with atomic bundle swap & backup."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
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
    save_model_bundle,
)


def _setup_logger(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("silentspeak.train")
    if not log.handlers:
        log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh = logging.FileHandler(log_dir / "training.log", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        log.addHandler(fh)
        log.addHandler(sh)
    return log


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
) -> Tuple[float, float, float, float]:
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
    macro_f1 = float(f1_score(all_true, all_preds, average="macro", zero_division=0))
    return total_loss / n, acc, bal_acc, macro_f1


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
    X_val_mir: Optional[np.ndarray] = None,
    X_val_sub: Optional[np.ndarray] = None,
    use_mixup: bool = False,
) -> Tuple[nn.Module, Dict[str, List[float]], float]:
    """Train a sequence classifier and select checkpoint by validation loss/accuracy."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mean = X_train.mean(axis=(0, 1)).astype(np.float32)
    std = np.maximum(X_train.std(axis=(0, 1)), 1e-3).astype(np.float32)

    X_tr_std = np.clip((X_train - mean) / std, -10.0, 10.0).astype(np.float32)
    X_val_std = np.clip((X_val - mean) / std, -10.0, 10.0).astype(np.float32)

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
    mir_loader = None
    if X_val_mir is not None and len(X_val_mir) == len(y_val):
        X_mir_std = np.clip((X_val_mir - mean) / std, -10.0, 10.0).astype(np.float32)
        mir_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_mir_std), torch.from_numpy(y_val)),
            batch_size=batch_size,
            shuffle=False,
        )
    sub_loader = None
    if X_val_sub is not None and len(X_val_sub) == len(y_val):
        X_sub_std = np.clip((X_val_sub - mean) / std, -10.0, 10.0).astype(np.float32)
        sub_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_sub_std), torch.from_numpy(y_val)),
            batch_size=batch_size,
            shuffle=False,
        )

    present_classes = np.unique(y_train)
    weights_arr = np.ones(num_classes, dtype=np.float32)
    cw = compute_class_weight("balanced", classes=present_classes, y=y_train)
    for cls_id, w in zip(present_classes, cw):
        weights_arr[int(cls_id)] = float(np.clip(w, 0.5, 4.0))
    class_weights = torch.tensor(weights_arr, dtype=torch.float32, device=device)

    core = build_model(arch=arch, input_dim=X_train.shape[-1], num_classes=num_classes).to(device)
    wd = 1.5e-3 if arch == "compact_cnn_bigru" else 2e-4
    optimizer = torch.optim.AdamW(core.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.06)
    val_criterion = nn.CrossEntropyLoss()

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_sel = float("inf")
    best_val_acc = 0.0
    best_state = None
    patience = 15
    no_improve = 0
    min_sel_epoch = 12 if epochs >= 25 else max(1, epochs // 3)

    for epoch in range(1, epochs + 1):
        core.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            xb_reg = _apply_train_regularization(xb)
            optimizer.zero_grad()
            if use_mixup and np.random.rand() < 0.25 and len(xb_reg) > 1:
                lam = float(np.random.beta(0.4, 0.4))
                perm = torch.randperm(len(xb_reg), device=device)
                xb_mix = lam * xb_reg + (1.0 - lam) * xb_reg[perm]
                logits = core(xb_mix)
                loss = lam * criterion(logits, yb) + (1.0 - lam) * criterion(logits, yb[perm])
            else:
                logits = core(xb_reg)
                loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(core.parameters(), max_norm=1.8)
            optimizer.step()

            tr_loss += float(loss.item()) * len(yb)
            tr_correct += int((torch.argmax(logits, dim=-1) == yb).sum().item())
            tr_total += len(yb)

        scheduler.step()
        tr_loss /= max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)

        v_loss, v_acc, v_bal, v_f1 = _evaluate_loader(core, val_loader, val_criterion, device)
        losses = [v_loss]
        f1s = [v_f1]
        if mir_loader is not None:
            m_loss, m_acc, _, m_f1 = _evaluate_loader(core, mir_loader, val_criterion, device)
            losses.append(m_loss)
            f1s.append(m_f1)
        else:
            m_acc = v_acc
        if sub_loader is not None:
            s_loss, _, _, s_f1 = _evaluate_loader(core, sub_loader, val_criterion, device)
            losses.append(s_loss)
            f1s.append(s_f1)

        comb_loss = float(np.mean(losses))
        mean_f1 = float(np.mean(f1s))
        sel_score = comb_loss - 0.50 * mean_f1

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(comb_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(v_acc)

        if (epoch >= min_sel_epoch and sel_score < best_sel - 1e-4) or best_state is None:
            best_sel = sel_score
            best_val_acc = 0.5 * v_acc + 0.5 * m_acc
            best_state = {k: v.detach().cpu().clone() for k, v in core.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"[{arch}] Ep {epoch:02d}/{epochs} | tr_acc={tr_acc:.3f} | "
                f"val_acc={v_acc:.3f} mir={m_acc:.3f} f1={mean_f1:.3f}",
                flush=True,
            )
        if no_improve >= patience and epoch >= max(18, epochs // 2):
            print(
                f"[{arch}] Early stop at ep {epoch} (best val_acc={best_val_acc:.3f})",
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


def _save_eval_reports(
    reports_dir: Path,
    classes: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    header_info: str,
) -> Tuple[float, float, List[str]]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    acc = float(np.mean(y_pred == y_true))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    labels_all = list(range(len(classes)))
    rep = classification_report(
        y_true, y_pred, labels=labels_all, target_names=classes, digits=3, zero_division=0
    )
    weak: List[str] = []
    cm = confusion_matrix(y_true, y_pred, labels=labels_all)
    for i, cname in enumerate(classes):
        sup = int(cm[i].sum())
        if sup > 0:
            rec = float(cm[i, i]) / sup
            if rec < 0.85:
                weak.append(f"{cname} ({rec:.1%}, n={sup})")

    txt = (
        f"{header_info}\n"
        f"Test Accuracy: {acc:.2%} | Macro F1: {macro_f1:.2%} | Weak (<85%): {weak}\n\n"
        f"{rep}\n"
    )
    (reports_dir / "retrain_evaluation_report.txt").write_text(txt, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(cm, cmap="Blues")
    ax.set_title(f"Confusion Matrix (Acc={acc:.1%}, MacroF1={macro_f1:.1%})")
    ax.set_xticks(labels_all)
    ax.set_yticks(labels_all)
    ax.set_xticklabels(classes, rotation=90, fontsize=7)
    ax.set_yticklabels(classes, fontsize=7)
    plt.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix_retrain.png", dpi=150)
    plt.close(fig)
    return acc, macro_f1, weak


def run_training(
    arch: str = "auto",
    epochs: int = 40,
    batch_size: int = 48,
    lr: float = 9e-4,
    seed: int = 42,
    strict_arch: bool = False,
) -> Dict[str, object]:
    cfg = load_config()
    cfg.ensure_dirs()
    log = _setup_logger(cfg.root_dir / "logs")

    try:
        npz_path = cfg.resolve(cfg.paths.processed_data_dir) / "dataset.npz"
        if not npz_path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {npz_path}. Run prepare_dataset.py first."
            )

        data = np.load(npz_path)
        X_train, y_train = data["X_train"], data["y_train"]
        X_val, y_val = data["X_val"], data["y_val"]
        X_test, y_test = data["X_test"], data["y_test"]
        X_val_mir = data["X_val_mir"] if "X_val_mir" in data.files else None
        X_val_sub = data["X_val_sub"] if "X_val_sub" in data.files else None
        X_test_mir = data["X_test_mir"] if "X_test_mir" in data.files else None
        classes = [str(c) for c in data["classes"]]
        num_classes = len(classes)

        bundle = cfg.model_bundle_paths()
        metrics_dir = cfg.resolve(cfg.paths.artifacts_dir) / "metrics"
        plots_dir = cfg.resolve(cfg.paths.artifacts_dir) / "plots"
        reports_dir = cfg.root_dir / "reports"

        preferred = getattr(cfg.inference, "retrain_arch", "compact_cnn_bigru")
        if strict_arch:
            arches = (
                ["compact_cnn_bigru", "cnn_bigru", "bilstm"]
                if arch == "all"
                else [arch]
            )
        else:
            arches = [preferred] if arch in ("auto", "tcn_1d") else (
                ["compact_cnn_bigru", "cnn_bigru"] if arch == "all" else [arch]
            )

        histories: Dict[str, Dict[str, List[float]]] = {}
        results: List[Dict[str, object]] = []
        best_model = None
        best_arch = None
        best_score = -1.0

        for candidate in arches:
            t0 = time.perf_counter()
            model, hist, val_acc = train_architecture(
                candidate,
                X_train,
                y_train,
                X_val,
                y_val,
                num_classes,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                seed=seed,
                X_val_mir=X_val_mir,
                X_val_sub=X_val_sub,
                use_mixup=(candidate == "compact_cnn_bigru"),
            )
            train_sec = time.perf_counter() - t0
            histories[candidate] = hist

            eval_x = X_test_mir if X_test_mir is not None else X_test
            with torch.no_grad():
                test_preds = torch.argmax(model(torch.from_numpy(eval_x)), dim=-1).numpy()
            test_acc = float(np.mean(test_preds == y_test))
            results.append(
                {
                    "architecture": candidate,
                    "val_accuracy": round(val_acc, 4),
                    "test_accuracy": round(test_acc, 4),
                    "train_seconds": round(train_sec, 2),
                }
            )
            log.info(
                "Candidate [%s] val_acc=%.2f%% test_acc=%.2f%% (%.1fs)",
                candidate,
                val_acc * 100.0,
                test_acc * 100.0,
                train_sec,
            )
            if val_acc > best_score:
                best_score = val_acc
                best_model = model
                best_arch = candidate

        assert best_model is not None and best_arch is not None

        eval_x = X_test_mir if X_test_mir is not None else X_test
        with torch.no_grad():
            final_preds = torch.argmax(best_model(torch.from_numpy(eval_x)), dim=-1).numpy()
        rep_acc, rep_f1, weak = _save_eval_reports(
            reports_dir,
            classes,
            y_test,
            final_preds,
            header_info=f"Arch={best_arch} | Classes={num_classes} | Seed={seed}",
        )

        saved_paths = save_model_bundle(
            model=best_model,
            classes=classes,
            onnx_path=bundle["onnx"],
            classes_path=bundle["classes"],
            arch=best_arch,
            seq_len=int(X_train.shape[1]),
            input_dim=int(X_train.shape[2]),
            extra_meta={
                "seed": seed,
                "epochs": epochs,
                "val_accuracy": round(best_score, 4),
                "test_accuracy": round(rep_acc, 4),
                "test_macro_f1": round(rep_f1, 4),
                "weak_classes": weak,
            },
        )

        clf = ONNXGestureClassifier(saved_paths["onnx"], saved_paths["classes"])
        latency = benchmark_onnx_latency(
            clf, seq_len=int(X_train.shape[1]), input_dim=int(X_train.shape[2])
        )
        save_training_curves(histories, plots_dir / "training_curves.png")
        (metrics_dir / "model_comparison.json").write_text(
            json.dumps({"best_architecture": best_arch, "models": results}, indent=2),
            encoding="utf-8",
        )

        db = SilentSpeakDB(cfg.resolve(cfg.paths.database_path))
        try:
            db.register_model_version(
                version=f"{cfg.app.version}-{best_arch}",
                accuracy=float(rep_acc),
                file_path=str(saved_paths["onnx"]),
            )
        finally:
            db.close()

        summary = {
            "best_architecture": best_arch,
            "num_classes": num_classes,
            "onnx_path": str(saved_paths["onnx"]),
            "classes_path": str(saved_paths["classes"]),
            "meta_path": str(saved_paths["meta"]),
            "backup_dir": str(saved_paths["backup_dir"]),
            "test_accuracy": round(rep_acc, 4),
            "test_macro_f1": round(rep_f1, 4),
            "weak_classes": weak,
            "onnx_mean_ms": round(latency["mean_ms"], 3),
        }
        log.info("Retrain complete: %s", json.dumps(summary))
        print(f"\nBest architecture: {best_arch} -> exported to {saved_paths['onnx']}", flush=True)
        return summary
    except Exception as exc:
        log.error("Training pipeline failed: %s\n%s", exc, traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SilentSpeak gesture models.")
    parser.add_argument(
        "--arch",
        default="auto",
        choices=["auto", "all", "compact_cnn_bigru", "cnn_bigru", "bilstm", "tcn_1d"],
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=9e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict-arch", action="store_true")
    args = parser.parse_args()
    run_training(
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        strict_arch=args.strict_arch,
    )
