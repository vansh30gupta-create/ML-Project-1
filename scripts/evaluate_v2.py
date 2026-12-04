"""Phase 3 evaluation comparing old (silentspeak.onnx) vs new (silentspeak_v2.onnx).

Evaluates both models on the exact same untouched session-disjoint test set
(both standard unmirrored and mirrored webcam views) and saves detailed metrics,
per-class tables, top confused pairs, and confusion matrices into reports/.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple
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
    precision_recall_fscore_support,
)

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.config import load_config  # noqa: E402
from silentspeak.model import ONNXGestureClassifier, benchmark_onnx_latency  # noqa: E402


def _eval_array(
    clf: ONNXGestureClassifier, X: np.ndarray, y: np.ndarray
) -> Dict[str, object]:
    probs = clf.predict_proba(X)
    y_pred = np.argmax(probs, axis=-1)
    top1 = float(accuracy_score(y, y_pred))
    bal = float(balanced_accuracy_score(y, y_pred))
    macro_f1 = float(f1_score(y, y_pred, average="macro", zero_division=0))
    prec, rec, f1, supp = precision_recall_fscore_support(
        y, y_pred, labels=list(range(len(clf.classes))), zero_division=0
    )

    per_class = {}
    zero_classes = []
    below_85 = []
    for i, cname in enumerate(clf.classes):
        s_i = int(supp[i])
        r_i = float(rec[i])
        per_class[cname] = {
            "support": s_i,
            "accuracy_recall": round(r_i, 4),
            "precision": round(float(prec[i]), 4),
            "f1": round(float(f1[i]), 4),
        }
        if s_i > 0 and r_i == 0.0:
            zero_classes.append(cname)
        if s_i > 0 and r_i < 0.85:
            below_85.append({"class": cname, "accuracy": round(r_i, 4), "f1": round(float(f1[i]), 4)})

    cm = confusion_matrix(y, y_pred, labels=list(range(len(clf.classes))))
    confused: Counter[Tuple[str, str]] = Counter()
    for t_i in range(len(clf.classes)):
        for p_i in range(len(clf.classes)):
            if t_i != p_i and cm[t_i, p_i] > 0:
                confused[(clf.classes[t_i], clf.classes[p_i])] = int(cm[t_i, p_i])

    top10 = [
        {"true": t, "predicted": p, "count": cnt}
        for (t, p), cnt in confused.most_common(10)
    ]

    return {
        "samples": int(len(y)),
        "top1_accuracy": round(top1, 4),
        "balanced_accuracy": round(bal, 4),
        "macro_f1": round(macro_f1, 4),
        "zero_accuracy_classes": zero_classes,
        "below_85_classes": below_85,
        "top10_confused_pairs": top10,
        "per_class": per_class,
        "cm": cm,
        "y_pred": y_pred,
    }


def _save_cm_png(cm: np.ndarray, classes: List[str], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(15, 13))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def evaluate_comparison() -> Dict[str, object]:
    cfg = load_config()
    root = cfg.root_dir
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    npz_v2 = np.load(cfg.resolve(cfg.paths.processed_data_dir) / "dataset_v2.npz")
    X_train, y_train = npz_v2["X_train"], npz_v2["y_train"]
    X_val, y_val = npz_v2["X_val"], npz_v2["y_val"]
    X_test, y_test = npz_v2["X_test"], npz_v2["y_test"]
    X_val_mir, X_test_mir = npz_v2["X_val_mir"], npz_v2["X_test_mir"]

    classes_path = cfg.resolve(cfg.inference.classes_path)
    models_dir = cfg.resolve(cfg.paths.artifacts_dir) / "models"
    old_clf = ONNXGestureClassifier(models_dir / "silentspeak.onnx", classes_path)
    new_clf = ONNXGestureClassifier(models_dir / "silentspeak_v2.onnx", classes_path)
    assert old_clf.classes == new_clf.classes

    old_tr = _eval_array(old_clf, X_train, y_train)
    old_va = _eval_array(old_clf, X_val, y_val)
    old_te = _eval_array(old_clf, X_test, y_test)
    old_te_mir = _eval_array(old_clf, X_test_mir, y_test)

    new_tr = _eval_array(new_clf, X_train, y_train)
    new_va = _eval_array(new_clf, X_val, y_val)
    new_va_mir = _eval_array(new_clf, X_val_mir, y_val)
    new_te = _eval_array(new_clf, X_test, y_test)
    new_te_mir = _eval_array(new_clf, X_test_mir, y_test)

    new_lat = benchmark_onnx_latency(new_clf, seq_len=X_test.shape[1], input_dim=X_test.shape[2])
    old_lat = benchmark_onnx_latency(old_clf, seq_len=X_test.shape[1], input_dim=X_test.shape[2])

    _save_cm_png(
        new_te["cm"],
        new_clf.classes,
        f"SilentSpeak v2 (Unmirrored Untouched Test, n={len(y_test)}) — Top-1: {new_te['top1_accuracy']:.2%}",
        reports_dir / "confusion_matrix_v2.png",
    )
    _save_cm_png(
        new_te_mir["cm"],
        new_clf.classes,
        f"SilentSpeak v2 (Mirrored Webcam Test, n={len(y_test)}) — Top-1: {new_te_mir['top1_accuracy']:.2%}",
        reports_dir / "confusion_matrix_v2_mirrored.png",
    )

    cls_rep_orig = classification_report(
        y_test,
        new_te["y_pred"],
        labels=list(range(len(new_clf.classes))),
        target_names=new_clf.classes,
        digits=3,
        zero_division=0,
    )
    cls_rep_mir = classification_report(
        y_test,
        new_te_mir["y_pred"],
        labels=list(range(len(new_clf.classes))),
        target_names=new_clf.classes,
        digits=3,
        zero_division=0,
    )

    lines = [
        "=== SILENTSPEAK OLD VS NEW MODEL COMPARISON (UNTOUCHED TEST SET) ===",
        "",
        f"Untouched Test Samples (session-disjoint across 36 classes): {len(y_test)}",
        f"Old Model (silentspeak.onnx)  | Unmirrored Test: Acc={old_te['top1_accuracy']:.2%}, "
        f"MacroF1={old_te['macro_f1']:.2%}, ZeroClasses={old_te['zero_accuracy_classes']}",
        f"Old Model (silentspeak.onnx)  | Mirrored Test:   Acc={old_te_mir['top1_accuracy']:.2%}, "
        f"MacroF1={old_te_mir['macro_f1']:.2%}, ZeroClasses={len(old_te_mir['zero_accuracy_classes'])}",
        f"New Model (silentspeak_v2)    | Train={new_tr['top1_accuracy']:.2%}, "
        f"Val={new_va['top1_accuracy']:.2%} (MirVal={new_va_mir['top1_accuracy']:.2%})",
        f"New Model (silentspeak_v2)    | Unmirrored Test: Acc={new_te['top1_accuracy']:.2%}, "
        f"MacroF1={new_te['macro_f1']:.2%}, ZeroClasses={new_te['zero_accuracy_classes']}",
        f"New Model (silentspeak_v2)    | Mirrored Test:   Acc={new_te_mir['top1_accuracy']:.2%}, "
        f"MacroF1={new_te_mir['macro_f1']:.2%}, ZeroClasses={new_te_mir['zero_accuracy_classes']}",
        f"Latency: old={old_lat['mean_ms']:.2f} ms | new={new_lat['mean_ms']:.2f} ms",
        "",
        "--- Top 10 Confused Pairs (New Model, Unmirrored Test) ---",
    ]
    for item in new_te["top10_confused_pairs"]:
        lines.append(f"  {item['true']} -> {item['predicted']}: {item['count']}")
    lines += [
        "",
        "--- Classification Report (New Model, Unmirrored Test) ---",
        cls_rep_orig,
        "--- Classification Report (New Model, Mirrored Webcam Test) ---",
        cls_rep_mir,
    ]
    (reports_dir / "classification_report_v2.txt").write_text("\n".join(lines), encoding="utf-8")

    # Strip non-JSON arrays before saving summary JSON
    def _clean(d: Dict[str, object]) -> Dict[str, object]:
        return {k: v for k, v in d.items() if k not in {"cm", "y_pred"}}

    payload = {
        "old_model": {
            "path": "artifacts/models/silentspeak.onnx",
            "train": _clean(old_tr),
            "val": _clean(old_va),
            "test_unmirrored": _clean(old_te),
            "test_mirrored": _clean(old_te_mir),
            "latency": {k: round(float(v), 4) for k, v in old_lat.items()},
        },
        "new_model": {
            "path": "artifacts/models/silentspeak_v2.onnx",
            "train": _clean(new_tr),
            "val_unmirrored": _clean(new_va),
            "val_mirrored": _clean(new_va_mir),
            "test_unmirrored": _clean(new_te),
            "test_mirrored": _clean(new_te_mir),
            "latency": {k: round(float(v), 4) for k, v in new_lat.items()},
        },
    }
    (reports_dir / "eval_v2_comparison.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print("\n".join(lines[:14]))
    return payload


if __name__ == "__main__":
    evaluate_comparison()
