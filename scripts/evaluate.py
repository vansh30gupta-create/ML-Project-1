"""Evaluation script: accuracy, balanced accuracy, macro F1, confusion matrix, latency."""

import json
import sys
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.config import load_config  # noqa: E402
from silentspeak.model import ONNXGestureClassifier, benchmark_onnx_latency  # noqa: E402


def evaluate() -> dict:
    cfg = load_config()
    cfg.ensure_dirs()

    npz_path = cfg.resolve(cfg.paths.processed_data_dir) / "dataset.npz"
    onnx_path = cfg.resolve(cfg.inference.model_path)
    classes_path = cfg.resolve(cfg.inference.classes_path)

    data = np.load(npz_path)
    X_test, y_test = data["X_test"], data["y_test"]

    clf = ONNXGestureClassifier(onnx_path, classes_path)
    probs = clf.predict_proba(X_test)
    y_pred = np.argmax(probs, axis=-1)

    top1_acc = float(accuracy_score(y_test, y_pred))
    bal_acc = float(balanced_accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    report = classification_report(
        y_test, y_pred, target_names=clf.classes, digits=3, zero_division=0
    )
    latency = benchmark_onnx_latency(clf, seq_len=X_test.shape[1], input_dim=X_test.shape[2])

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=clf.classes,
        yticklabels=clf.classes,
        ax=ax,
    )
    ax.set_title(f"SilentSpeak Confusion Matrix (Top-1 Acc: {top1_acc:.2%})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plots_dir = cfg.resolve(cfg.paths.artifacts_dir) / "plots"
    fig.savefig(plots_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    metrics = {
        "top1_accuracy": round(top1_acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "test_samples": int(len(y_test)),
        "num_classes": len(clf.classes),
        "onnx_latency": latency,
    }

    metrics_dir = cfg.resolve(cfg.paths.artifacts_dir) / "metrics"
    with open(metrics_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    report_text = (
        "=== SILENTSPEAK EVALUATION REPORT (ONNX CPU) ===\n\n"
        f"Top-1 Accuracy:    {top1_acc:.2%}\n"
        f"Balanced Accuracy: {bal_acc:.2%}\n"
        f"Macro F1-Score:    {macro_f1:.2%}\n"
        f"ONNX CPU Latency:  {latency['mean_ms']:.2f} ms (p95: {latency['p95_ms']:.2f} ms)\n\n"
        "--- Classification Report ---\n"
        f"{report}\n"
    )
    with open(metrics_dir / "evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)
    return metrics


if __name__ == "__main__":
    evaluate()
