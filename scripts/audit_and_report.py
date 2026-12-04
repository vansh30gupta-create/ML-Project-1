"""Phase 5 evaluation & data-leakage audit script.

Evaluates existing ONNX models (without modifying weights) with exact label
name alignment against classes.json / alphabet_classes.json, audits train/val/test
leakage and model-selection protocol, and saves reports into reports/.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torchvision import transforms

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.alphabet import AlphabetClassifier  # noqa: E402
from silentspeak.config import load_config  # noqa: E402
from silentspeak.model import ONNXGestureClassifier, benchmark_onnx_latency  # noqa: E402

HANDCROP_DIR = Path(r"D:\ML Project\ISL Hand Gesture Dataset\ISL_handcrop")


def _align_npz_split(
    X: np.ndarray,
    y_npz: np.ndarray,
    npz_classes: List[str],
    model_classes: List[str],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    model_idx = {c: i for i, c in enumerate(model_classes)}
    keep_mask = []
    mapped_y = []
    excluded: Counter[str] = Counter()
    for i, raw_idx in enumerate(y_npz):
        cls_name = str(npz_classes[int(raw_idx)])
        if cls_name in model_idx:
            keep_mask.append(i)
            mapped_y.append(model_idx[cls_name])
        else:
            excluded[cls_name] += 1
    return X[keep_mask], np.array(mapped_y, dtype=np.int64), dict(excluded)


def evaluate_word_models(reports_dir: Path) -> Dict[str, object]:
    cfg = load_config()
    npz_path = cfg.resolve(cfg.paths.processed_data_dir) / "dataset.npz"
    classes_path = cfg.resolve(cfg.inference.classes_path)
    onnx_path = cfg.resolve(cfg.inference.model_path)

    data = np.load(npz_path)
    npz_classes = [str(c) for c in data["classes"]]
    model_classes: List[str] = json.loads(classes_path.read_text(encoding="utf-8"))

    X_val, y_val, excl_val = _align_npz_split(data["X_val"], data["y_val"], npz_classes, model_classes)
    X_test, y_test, excl_test = _align_npz_split(data["X_test"], data["y_test"], npz_classes, model_classes)

    clf = ONNXGestureClassifier(onnx_path, classes_path)
    val_probs = clf.predict_proba(X_val)
    val_preds = np.argmax(val_probs, axis=-1)

    probs = clf.predict_proba(X_test)
    y_pred = np.argmax(probs, axis=-1)

    top1_acc = float(accuracy_score(y_test, y_pred))
    bal_acc = float(balanced_accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    val_top1 = float(accuracy_score(y_val, val_preds))
    val_bal = float(balanced_accuracy_score(y_val, val_preds))

    latency = benchmark_onnx_latency(clf, seq_len=X_test.shape[1], input_dim=X_test.shape[2])

    cls_rep = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(model_classes))),
        target_names=model_classes,
        digits=3,
        zero_division=0,
    )

    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(model_classes))))
    fig, ax = plt.subplots(figsize=(15, 13))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=model_classes,
        yticklabels=model_classes,
        ax=ax,
    )
    ax.set_title(
        f"SilentSpeak Word Model (silentspeak.onnx, 36 classes) Confusion Matrix — Test Top-1: {top1_acc:.2%}"
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    # Also record sibling architectures on aligned test split
    siblings: Dict[str, Dict[str, float]] = {}
    for sib_name in ("cnn_bigru.onnx", "bilstm.onnx", "tcn_1d.onnx"):
        sib_path = onnx_path.parent / sib_name
        if sib_path.exists():
            sib_clf = ONNXGestureClassifier(sib_path, classes_path)
            sib_preds = np.array(
                [np.argmax(sib_clf.predict_proba(X_test[i : i + 1]), axis=-1)[0] for i in range(len(X_test))]
            )
            siblings[sib_name] = {
                "test_top1_accuracy": round(float(accuracy_score(y_test, sib_preds)), 4),
                "test_balanced_accuracy": round(float(balanced_accuracy_score(y_test, sib_preds)), 4),
                "test_macro_f1": round(
                    float(f1_score(y_test, sib_preds, average="macro", zero_division=0)),
                    4,
                ),
            }

    metrics = {
        "model_path": str(onnx_path),
        "num_supported_classes": len(model_classes),
        "npz_total_classes": len(npz_classes),
        "excluded_untrained_val_samples": excl_val,
        "excluded_untrained_test_samples": excl_test,
        "aligned_val_samples": int(len(y_val)),
        "aligned_test_samples": int(len(y_test)),
        "val_top1_accuracy": round(val_top1, 4),
        "val_balanced_accuracy": round(val_bal, 4),
        "test_top1_accuracy": round(top1_acc, 4),
        "test_balanced_accuracy": round(bal_acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_weighted_f1": round(weighted_f1, 4),
        "onnx_latency": {k: round(float(v), 4) for k, v in latency.items()},
        "sibling_models_aligned_test": siblings,
    }
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    rep_txt = (
        "=== SILENTSPEAK WORD MODEL EVALUATION REPORT (INDEX-ALIGNED ONNX CPU) ===\n\n"
        f"Model:                  {onnx_path.name} (36 trained classes)\n"
        f"Dataset source:         {npz_path.name} (38 staging classes; excluded untrained {excl_test})\n"
        f"Aligned Test Samples:   {len(y_test)}\n"
        f"Aligned Val Samples:    {len(y_val)}\n"
        f"Val Top-1 / Balanced:   {val_top1:.2%} / {val_bal:.2%}\n"
        f"Test Top-1 Accuracy:    {top1_acc:.2%}\n"
        f"Test Balanced Accuracy: {bal_acc:.2%}\n"
        f"Test Macro F1-Score:    {macro_f1:.2%}\n"
        f"Test Weighted F1-Score: {weighted_f1:.2%}\n"
        f"ONNX CPU Latency:       {latency['mean_ms']:.2f} ms (p95: {latency['p95_ms']:.2f} ms)\n\n"
        "--- Classification Report (Test Split, Index-Aligned) ---\n"
        f"{cls_rep}\n"
    )
    (reports_dir / "classification_report.txt").write_text(rep_txt, encoding="utf-8")
    return metrics


def evaluate_alphabet_model(reports_dir: Path) -> Dict[str, object]:
    cfg = load_config()
    onnx_path = cfg.resolve(cfg.inference.alphabet_model_path)
    classes_path = cfg.resolve(cfg.inference.alphabet_classes_path)
    val_dir = HANDCROP_DIR / "val"

    clf = AlphabetClassifier(onnx_path, classes_path)
    classes = list(clf.classes)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    pil_val_tfm = transforms.Compose(
        [
            transforms.Resize((clf.image_size, clf.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    y_true: List[int] = []
    preds_pil: List[int] = []
    preds_live_cv2: List[int] = []
    import cv2

    for letter in classes:
        idx = class_to_idx[letter]
        for img_path in sorted((val_dir / letter).glob("*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            y_true.append(idx)

            with Image.open(img_path) as im:
                rgb_pil = im.convert("RGB")
                tensor_pil = pil_val_tfm(rgb_pil).unsqueeze(0).numpy().astype(np.float32)
                logits_pil = clf.session.run([clf.output_name], {clf.input_name: tensor_pil})[0]
                preds_pil.append(int(np.argmax(logits_pil, axis=-1)[0]))

            bgr = cv2.imread(str(img_path))
            _, _, probs_live = clf.predict(bgr)
            preds_live_cv2.append(int(np.argmax(probs_live)))

    y_true_arr = np.array(y_true, dtype=np.int64)
    y_pil_arr = np.array(preds_pil, dtype=np.int64)
    y_live_arr = np.array(preds_live_cv2, dtype=np.int64)

    pil_acc = float(accuracy_score(y_true_arr, y_pil_arr))
    pil_bal = float(balanced_accuracy_score(y_true_arr, y_pil_arr))
    pil_f1 = float(f1_score(y_true_arr, y_pil_arr, average="macro", zero_division=0))

    live_acc = float(accuracy_score(y_true_arr, y_live_arr))
    live_bal = float(balanced_accuracy_score(y_true_arr, y_live_arr))
    live_f1 = float(f1_score(y_true_arr, y_live_arr, average="macro", zero_division=0))

    rep = classification_report(
        y_true_arr,
        y_live_arr,
        labels=list(range(len(classes))),
        target_names=classes,
        digits=4,
        zero_division=0,
    )

    cm = confusion_matrix(y_true_arr, y_live_arr, labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
    )
    ax.set_title(
        f"SilentSpeak Alphabet (silentspeak_alphabet.onnx, A-Z) — Live Acc: {live_acc:.2%}"
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    fig.savefig(reports_dir / "alphabet_confusion_matrix.png", dpi=180)
    plt.close(fig)

    metrics = {
        "model_path": str(onnx_path),
        "num_classes": len(classes),
        "val_samples": int(len(y_true_arr)),
        "note_on_split": (
            "train_alphabet.py uses only train/ and val/ splits; "
            "val was also used for best-checkpoint selection."
        ),
        "pil_train_preproc_val_accuracy": round(pil_acc, 4),
        "pil_train_preproc_val_balanced_accuracy": round(pil_bal, 4),
        "pil_train_preproc_val_macro_f1": round(pil_f1, 4),
        "live_cv2_preproc_val_accuracy": round(live_acc, 4),
        "live_cv2_preproc_val_balanced_accuracy": round(live_bal, 4),
        "live_cv2_preproc_val_macro_f1": round(live_f1, 4),
        "pil_vs_live_prediction_agreement": round(float(np.mean(y_pil_arr == y_live_arr)), 4),
    }
    (reports_dir / "alphabet_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    rep_txt = (
        "=== SILENTSPEAK ALPHABET MODEL EVALUATION REPORT (ONNX CPU) ===\n\n"
        f"Model:                    {onnx_path.name} (26 classes A-Z)\n"
        f"Validation Samples:       {len(y_true_arr)}\n"
        f"PIL Val Transform Acc:    {pil_acc:.2%} (macro F1: {pil_f1:.2%})\n"
        f"Live cv2.resize Acc:      {live_acc:.2%} (macro F1: {live_f1:.2%})\n"
        f"Preproc Agreement Rate:   {metrics['pil_vs_live_prediction_agreement']:.2%}\n\n"
        "--- Classification Report (Live cv2.resize Path) ---\n"
        f"{rep}\n"
    )
    (reports_dir / "alphabet_classification_report.txt").write_text(rep_txt, encoding="utf-8")
    return metrics


def audit_data_leakage(reports_dir: Path) -> Dict[str, object]:
    cfg = load_config()
    raw_dir = cfg.resolve(cfg.paths.raw_data_dir)
    npz_path = cfg.resolve(cfg.paths.processed_data_dir) / "dataset.npz"
    data = np.load(npz_path)

    X_tr = data["X_train"].reshape(len(data["X_train"]), -1).astype(np.float64)
    X_val = data["X_val"].reshape(len(data["X_val"]), -1).astype(np.float64)
    X_test = data["X_test"].reshape(len(data["X_test"]), -1).astype(np.float64)

    def _exact_and_near_dups(X_a: np.ndarray, X_b: np.ndarray) -> Dict[str, object]:
        # Compute min L2 distance from each row in split B to any row in split A without 3D alloc
        min_dists = np.array(
            [float(np.linalg.norm(X_a - row, axis=-1).min()) for row in X_b],
            dtype=np.float64,
        )
        return {
            "exact_zero_dist_matches": int(np.sum(min_dists < 1e-6)),
            "near_dup_dist_lt_1": int(np.sum(min_dists < 1.0)),
            "min_l2_distance": round(float(min_dists.min()), 6) if len(min_dists) else None,
            "median_min_l2_distance": round(float(np.median(min_dists)), 4) if len(min_dists) else None,
        }

    # Check group/session distribution per class in data/raw
    class_session_counts: Dict[str, int] = {}
    fallback_random_split_classes: List[str] = []
    for cls_dir in sorted(d for d in raw_dir.iterdir() if d.is_dir()):
        files = sorted(cls_dir.glob("*.npy"))
        groups = {f.stem.split("__")[0] if "__" in f.stem else f.stem[:12] for f in files}
        class_session_counts[cls_dir.name] = len(groups)
        if len(groups) < 3 or len(files) < 12:
            fallback_random_split_classes.append(cls_dir.name)

    # Alphabet train vs val file-byte SHA256 + filename overlap
    tr_hashes: Dict[str, List[str]] = {}
    val_hashes: Dict[str, List[str]] = {}
    tr_names = set()
    val_names = set()
    for split_name, bucket, name_set in (
        ("train", tr_hashes, tr_names),
        ("val", val_hashes, val_names),
    ):
        for p in sorted((HANDCROP_DIR / split_name).rglob("*")):
            if p.is_file():
                rel = f"{p.parent.name}/{p.name}"
                name_set.add(rel)
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                bucket.setdefault(digest, []).append(rel)

    shared_hashes = set(tr_hashes.keys()) & set(val_hashes.keys())

    audit = {
        "word_dataset": {
            "train_vs_val": _exact_and_near_dups(X_tr, X_val),
            "train_vs_test": _exact_and_near_dups(X_tr, X_test),
            "val_vs_test": _exact_and_near_dups(X_val, X_test),
            "raw_classes_count": len(class_session_counts),
            "classes_with_lt3_session_groups_using_sample_random_split": fallback_random_split_classes,
            "class_session_group_counts": class_session_counts,
            "model_selection_audit": (
                "scripts/train.py selects best checkpoint & best architecture using val_acc "
                "(not test_acc). However, perform_group_aware_split falls back to random "
                "sample-level split for classes with <3 session groups or <12 samples "
                f"({len(fallback_random_split_classes)} of {len(class_session_counts)} classes)."
            ),
        },
        "alphabet_dataset": {
            "train_files": len(tr_names),
            "val_files": len(val_names),
            "identical_rel_paths_between_train_and_val": len(tr_names & val_names),
            "exact_byte_duplicate_hashes_between_train_and_val": len(shared_hashes),
            "sample_shared_pairs": [
                {"train": tr_hashes[h][0], "val": val_hashes[h][0]}
                for h in list(shared_hashes)[:5]
            ],
            "model_selection_audit": (
                "scripts/train_alphabet.py has no separate test set; val_ds was used for best-epoch "
                "checkpoint selection and reported in alphabet_metrics.json."
            ),
        },
    }
    (reports_dir / "data_leakage_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main() -> None:
    cfg = load_config()
    reports_dir = cfg.root_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    word_res = evaluate_word_models(reports_dir)
    alpha_res = evaluate_alphabet_model(reports_dir)
    leak_res = audit_data_leakage(reports_dir)
    print(json.dumps({"word": word_res, "alphabet": alpha_res, "leakage": leak_res}, indent=2))


if __name__ == "__main__":
    main()
