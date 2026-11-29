"""Fine-tune pretrained MobileNetV3-Small on ISL A-Z hand crops and export to ONNX."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import datasets, models, transforms

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.config import load_config  # noqa: E402
from silentspeak.database import SilentSpeakDB  # noqa: E402


DEFAULT_HANDCROP_DIR = Path(r"D:\ML Project\ISL Hand Gesture Dataset\ISL_handcrop")


def build_mobilenet_v3(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def export_alphabet_onnx(model: nn.Module, onnx_path: Path, image_size: int = 128) -> Path:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    return onnx_path


def train_alphabet(
    data_dir: Path = DEFAULT_HANDCROP_DIR,
    extra_train_dir: Path | None = None,
    epochs: int = 12,
    batch_size: int = 64,
    image_size: int = 128,
    lr: float = 8e-4,
    seed: int = 42,
) -> dict:
    cfg = load_config()
    cfg.ensure_dirs()
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(f"Expected train/ and val/ folders inside {data_dir}")

    train_tfms = transforms.Compose(
        [
            transforms.Resize((image_size + 16, image_size + 16)),
            transforms.RandomResizedCrop(image_size, scale=(0.82, 1.0)),
            transforms.RandomRotation(14),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    val_tfms = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    train_ds = datasets.ImageFolder(str(train_dir), transform=train_tfms)
    val_ds = datasets.ImageFolder(str(val_dir), transform=val_tfms)
    classes: List[str] = list(train_ds.classes)

    datasets_to_concat = [train_ds]
    if extra_train_dir and extra_train_dir.exists():
        ext_ds = datasets.ImageFolder(str(extra_train_dir), transform=train_tfms)
        if ext_ds.classes == classes:
            datasets_to_concat.append(ext_ds)
            print(f"Included extra alphabet training images: {len(ext_ds)}")

    full_train_ds = ConcatDataset(datasets_to_concat) if len(datasets_to_concat) > 1 else train_ds
    train_loader = DataLoader(full_train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_mobilenet_v3(len(classes), pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_acc = -1.0
    best_state = None
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_correct, tr_total = 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_correct += int((torch.argmax(logits, dim=-1) == yb).sum().item())
            tr_total += len(yb)
        scheduler.step()

        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb.to(device))
                val_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
                val_true.extend(yb.numpy().tolist())
        val_acc = accuracy_score(val_true, val_preds)
        print(
            f"[MobileNetV3-Small] Epoch {epoch:02d}/{epochs} | "
            f"train_acc={tr_correct / max(1, tr_total):.4f} | val_acc={val_acc:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    models_dir = cfg.resolve(cfg.paths.artifacts_dir) / "models"
    metrics_dir = cfg.resolve(cfg.paths.artifacts_dir) / "metrics"
    plots_dir = cfg.resolve(cfg.paths.artifacts_dir) / "plots"

    classes_path = models_dir / "alphabet_classes.json"
    with open(classes_path, "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)

    onnx_path = models_dir / "silentspeak_alphabet.onnx"
    export_alphabet_onnx(model, onnx_path, image_size=image_size)
    torch.save({"classes": classes, "state_dict": model.state_dict()}, models_dir / "silentspeak_alphabet.pt")

    # Verify ONNX predictions on val set
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    onnx_preds, onnx_true = [], []
    lat_times = []
    for xb, yb in val_loader:
        arr = xb.numpy().astype(np.float32)
        t_inf0 = time.perf_counter()
        logits = sess.run([out_name], {in_name: arr})[0]
        lat_times.append((time.perf_counter() - t_inf0) * 1000.0 / max(1, len(arr)))
        onnx_preds.extend(np.argmax(logits, axis=-1).tolist())
        onnx_true.extend(yb.numpy().tolist())

    top1 = float(accuracy_score(onnx_true, onnx_preds))
    macro_f1 = float(f1_score(onnx_true, onnx_preds, average="macro", zero_division=0))
    report = classification_report(onnx_true, onnx_preds, target_names=classes, digits=3, zero_division=0)

    cm = confusion_matrix(onnx_true, onnx_preds)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_title(f"ISL A-Z Alphabet MobileNetV3 ONNX (Acc: {top1:.2%})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    fig.savefig(plots_dir / "alphabet_confusion_matrix.png", dpi=160)
    plt.close(fig)

    summary = {
        "architecture": "mobilenet_v3_small",
        "num_classes": len(classes),
        "train_samples": len(full_train_ds),
        "val_samples": len(val_ds),
        "top1_accuracy": round(top1, 4),
        "macro_f1": round(macro_f1, 4),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "mean_ms_per_image": round(float(np.mean(lat_times)), 3),
        "onnx_path": str(onnx_path),
    }
    with open(metrics_dir / "alphabet_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(metrics_dir / "alphabet_evaluation.txt", "w", encoding="utf-8") as f:
        f.write(
            f"=== SILENTSPEAK ISL ALPHABET EVALUATION (MobileNetV3-Small ONNX) ===\n\n"
            f"Top-1 Accuracy: {top1:.2%}\n"
            f"Macro F1-Score: {macro_f1:.2%}\n"
            f"Mean ONNX Time: {summary['mean_ms_per_image']:.3f} ms/img\n\n"
            f"{report}\n"
        )

    db = SilentSpeakDB(cfg.resolve(cfg.paths.database_path))
    try:
        db.register_model_version("1.0.0-alphabet-mobilenetv3", top1, str(onnx_path))
    finally:
        db.close()

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ISL A-Z MobileNetV3 ONNX model.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_HANDCROP_DIR)
    parser.add_argument("--extra-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    train_alphabet(
        data_dir=args.data_dir,
        extra_train_dir=args.extra_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
