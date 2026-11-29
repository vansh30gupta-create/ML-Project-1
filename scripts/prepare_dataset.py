"""Dataset preparation, safe group-aware splitting, and signer-invariant augmentation."""

import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.config import load_config  # noqa: E402
from silentspeak.features import RAW_FEATURE_DIM, SEQ_LEN, convert_258_to_153, normalize  # noqa: E402


def import_external_processed(
    external_processed_dir: Path,
    external_manifest_csv: Path,
    target_raw_dir: Path,
) -> int:
    """Import pre-extracted ISL .npy sequences into data/raw/<label>/ preserving session IDs."""
    if not external_processed_dir.exists() or not external_manifest_csv.exists():
        return 0

    imported = 0
    with open(external_manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("status", "VALID") != "VALID":
                continue
            label = row["class_label"].strip()
            stem = Path(row["filename"]).stem
            session_id = row.get("session_id", "S01").strip()
            safe_label = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")
            src = external_processed_dir / f"{label}_{stem}.npy"
            if not src.exists():
                src = external_processed_dir / f"{safe_label}_{stem}.npy"
            if not src.exists():
                continue
            dst_dir = target_raw_dir / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / f"{session_id}__{stem}.npy"
            if not dst.exists():
                shutil.copy2(src, dst)
                imported += 1
    return imported


def load_raw_sequences(raw_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load (N, 30, 153) raw sequences, string labels, and session/signer groups."""
    X_list: List[np.ndarray] = []
    y_list: List[str] = []
    groups: List[str] = []

    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    class_dirs = sorted([d for d in raw_dir.iterdir() if d.is_dir()])
    for class_dir in class_dirs:
        label = class_dir.name
        for npy_file in sorted(class_dir.glob("*.npy")):
            arr = np.load(npy_file).astype(np.float32)
            if arr.ndim != 2 or arr.shape[0] != SEQ_LEN:
                continue
            arr = convert_258_to_153(arr)
            if arr.shape[1] != RAW_FEATURE_DIM:
                continue
            group = (
                npy_file.stem.split("__")[0]
                if "__" in npy_file.stem
                else npy_file.stem.split("_")[0]
            )
            X_list.append(arr)
            y_list.append(label)
            groups.append(group)

    if not X_list:
        raise RuntimeError(f"No valid ({SEQ_LEN}, {RAW_FEATURE_DIM}) .npy samples found in {raw_dir}")

    classes = sorted(list(set(y_list)))
    return np.stack(X_list, axis=0), np.array(y_list), np.array(groups), classes


def _group_split_subset(
    X_sub: np.ndarray, y_sub: np.ndarray, groups_sub: np.ndarray, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(y_sub)
    unique_groups = np.unique(groups_sub)
    num_classes = len(np.unique(y_sub))

    if len(unique_groups) >= 6:
        best_score = None
        best_split = None
        for n_test in range(4, min(8, len(unique_groups)) + 1):
            for s in range(seed, seed + 50):
                sgkf = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=s)
                for tv_idx, test_idx in sgkf.split(X_sub, y_sub, groups=groups_sub):
                    y_tv, g_tv = y_sub[tv_idx], groups_sub[tv_idx]
                    if len(np.unique(g_tv)) < 3:
                        continue
                    for n_val in range(3, min(6, len(np.unique(g_tv))) + 1):
                        sgkf_v = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=s)
                        for tr_sub, val_sub in sgkf_v.split(X_sub[tv_idx], y_tv, groups=g_tv):
                            tr_idx = tv_idx[tr_sub]
                            val_idx = tv_idx[val_sub]
                            cov = (
                                len(np.unique(y_sub[tr_idx])),
                                len(np.unique(y_sub[val_idx])),
                                len(np.unique(y_sub[test_idx])),
                            )
                            ratios = np.array([len(tr_idx), len(val_idx), len(test_idx)]) / n
                            err = float(np.square(ratios - np.array([0.70, 0.15, 0.15])).sum())
                            score = (min(cov), sum(cov), -err)
                            if best_score is None or score > best_score:
                                best_score = score
                                best_split = (tr_idx, val_idx, test_idx)
        if best_split is not None and best_score[0] == num_classes:
            return best_split

    idx = np.arange(n)
    tr_idx, vt_idx = train_test_split(idx, test_size=0.30, stratify=y_sub, random_state=seed)
    val_sub, test_sub = train_test_split(
        np.arange(len(vt_idx)), test_size=0.50, stratify=y_sub[vt_idx], random_state=seed
    )
    return tr_idx, vt_idx[val_sub], vt_idx[test_sub]


def perform_group_aware_split(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split samples into train/val/test safely across both multi-session and 1-10 sample classes."""
    rng = np.random.default_rng(seed)
    class_groups: Dict[int, set] = {}
    class_indices: Dict[int, List[int]] = {}
    for idx, (cls, grp) in enumerate(zip(y, groups)):
        class_groups.setdefault(int(cls), set()).add(str(grp))
        class_indices.setdefault(int(cls), []).append(idx)

    multi_classes = [c for c, gs in class_groups.items() if len(gs) >= 3 and len(class_indices[c]) >= 12]
    few_classes = [c for c in class_indices if c not in multi_classes]

    tr_all, val_all, test_all = [], [], []
    if multi_classes:
        mask = np.isin(y, multi_classes)
        orig_indices = np.where(mask)[0]
        m_tr, m_val, m_test = _group_split_subset(X[mask], y[mask], groups[mask], seed)
        tr_all.extend(orig_indices[m_tr].tolist())
        val_all.extend(orig_indices[m_val].tolist())
        test_all.extend(orig_indices[m_test].tolist())

    for c in few_classes:
        idxs = np.array(class_indices[c], dtype=np.int64)
        rng.shuffle(idxs)
        cnt = len(idxs)
        if cnt == 1:
            tr_all.extend(idxs.tolist())
            val_all.extend(idxs.tolist())
        elif cnt <= 5:
            tr_all.extend(idxs[:-1].tolist())
            val_all.extend(idxs[-1:].tolist())
        else:
            n_val = max(1, int(round(0.15 * cnt)))
            n_test = max(1, int(round(0.15 * cnt)))
            n_tr = cnt - n_val - n_test
            tr_all.extend(idxs[:n_tr].tolist())
            val_all.extend(idxs[n_tr : n_tr + n_val].tolist())
            test_all.extend(idxs[n_tr + n_val :].tolist())

    return (
        np.array(tr_all, dtype=np.int64),
        np.array(val_all, dtype=np.int64),
        np.array(test_all, dtype=np.int64),
    )


def augment_raw_sequence(seq: np.ndarray, rng: np.random.Generator, strong: bool = False) -> np.ndarray:
    """Apply signer-invariant kinematic augmentations to raw (30, 153) sequence."""
    out = seq.copy().reshape(SEQ_LEN, 51, 3)
    mask = np.any(out != 0.0, axis=-1)

    # 1. Temporal speed stretch + small phase jitter (other signers sign faster/slower)
    if rng.random() < 0.8:
        speed = rng.uniform(0.76, 1.24) if strong else rng.uniform(0.84, 1.16)
        new_len = max(12, int(SEQ_LEN * speed))
        t_orig = np.linspace(0.0, 1.0, SEQ_LEN)
        t_new = np.linspace(0.0, 1.0, new_len)
        flat = out.reshape(SEQ_LEN, RAW_FEATURE_DIM)
        stretched = np.column_stack([np.interp(t_new, t_orig, flat[:, j]) for j in range(RAW_FEATURE_DIM)])
        t_fixed = np.linspace(0.0, 1.0, SEQ_LEN)
        resampled = np.column_stack(
            [np.interp(t_fixed, t_new, stretched[:, j]) for j in range(RAW_FEATURE_DIM)]
        )
        out = resampled.reshape(SEQ_LEN, 51, 3).astype(np.float32)
        if strong and rng.random() < 0.5:
            shift_t = int(rng.integers(-2, 3))
            if shift_t != 0:
                out = np.roll(out, shift=shift_t, axis=0)
        mask = np.any(out != 0.0, axis=-1)

    # 2. Small 2D camera roll rotation
    if rng.random() < 0.7:
        max_deg = 11.0 if strong else 7.0
        angle = np.deg2rad(rng.uniform(-max_deg, max_deg))
        c, s = np.cos(angle), np.sin(angle)
        center = np.array([0.5, 0.5], dtype=np.float32)
        xy = out[:, :, :2] - center
        rx = xy[:, :, 0] * c - xy[:, :, 1] * s + center[0]
        ry = xy[:, :, 0] * s + xy[:, :, 1] * c + center[1]
        out[:, :, 0] = np.where(mask, rx, 0.0)
        out[:, :, 1] = np.where(mask, ry, 0.0)

    # 3. Anisotropic spatial scaling + position shift (different height/distance/camera framing)
    if rng.random() < 0.75:
        sx = rng.uniform(0.88, 1.14) if strong else rng.uniform(0.93, 1.07)
        sy = rng.uniform(0.88, 1.14) if strong else rng.uniform(0.93, 1.07)
        scale_xyz = np.array([sx, sy, 0.5 * (sx + sy)], dtype=np.float32)
        shift = rng.uniform(-0.035, 0.035, size=(1, 1, 3)).astype(np.float32)
        out = np.where(mask[:, :, None], (out - 0.5) * scale_xyz + 0.5 + shift, 0.0)

    # 4. Gaussian sensor noise
    if rng.random() < 0.75:
        std = 0.008 if strong else 0.006
        noise = rng.normal(0.0, std, size=out.shape).astype(np.float32)
        out = np.where(mask[:, :, None], out + noise, 0.0)

    return out.reshape(SEQ_LEN, RAW_FEATURE_DIM).astype(np.float32)


def prepare_dataset(
    aug_multiplier: int = 4,
    min_train_per_class: int = 70,
    seed: int = 42,
    import_source: bool = True,
) -> Dict[str, object]:
    """Prepare dataset.npz with engineered features and class-balanced signer-invariant augmentation."""
    cfg = load_config()
    cfg.ensure_dirs()
    raw_dir = cfg.resolve(cfg.paths.raw_data_dir)
    processed_dir = cfg.resolve(cfg.paths.processed_data_dir)

    if import_source:
        ext_proc = Path(r"D:\ML Project\silentspeak\data\processed")
        ext_man = Path(r"D:\ML Project\silentspeak\data\manifest.csv")
        copied = import_external_processed(ext_proc, ext_man, raw_dir)
        if copied > 0:
            print(f"Imported {copied} ISL landmark sequences into {raw_dir}", flush=True)

    X_raw, y_str, groups, classes = load_raw_sequences(raw_dir)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[c] for c in y_str], dtype=np.int64)

    tr_idx, val_idx, test_idx = perform_group_aware_split(X_raw, y_idx, groups, seed=seed)
    X_tr_raw, y_tr = X_raw[tr_idx], y_idx[tr_idx]
    X_val_raw, y_val = X_raw[val_idx], y_idx[val_idx]
    X_test_raw, y_test = X_raw[test_idx], y_idx[test_idx]

    # Balanced augmentation per class so 10-sample admin gestures match base-class representation
    rng = np.random.default_rng(seed)
    tr_raw_list = [X_tr_raw]
    tr_y_list = [y_tr]
    tr_counts = Counter(y_tr.tolist())

    for cls_id in range(len(classes)):
        cls_mask = np.where(y_tr == cls_id)[0]
        if len(cls_mask) == 0:
            continue
        base_cnt = len(cls_mask)
        target_total = max(base_cnt * (1 + aug_multiplier), min_train_per_class)
        needed_aug = max(0, target_total - base_cnt)
        strong_aug = base_cnt <= 10
        chosen = rng.choice(cls_mask, size=needed_aug, replace=True)
        aug_seqs = np.stack(
            [augment_raw_sequence(X_tr_raw[i], rng, strong=strong_aug) for i in chosen],
            axis=0,
        )
        tr_raw_list.append(aug_seqs)
        tr_y_list.append(np.full(needed_aug, cls_id, dtype=np.int64))

    X_tr_aug_raw = np.concatenate(tr_raw_list, axis=0)
    y_tr_aug = np.concatenate(tr_y_list, axis=0)

    print(
        f"Computing 454-dim engineered features (train={len(X_tr_aug_raw)}, "
        f"val={len(X_val_raw)}, test={len(X_test_raw)}, classes={len(classes)})...",
        flush=True,
    )
    X_train = normalize(X_tr_aug_raw)
    X_val = normalize(X_val_raw)
    X_test = normalize(X_test_raw) if len(X_test_raw) > 0 else X_val.copy()
    if len(X_test_raw) == 0:
        y_test = y_val.copy()

    out_npz = processed_dir / "dataset.npz"
    np.savez_compressed(
        out_npz,
        X_train=X_train,
        y_train=y_tr_aug,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        classes=np.array(classes),
    )

    summary = {
        "num_classes": len(classes),
        "raw_total": int(len(X_raw)),
        "min_raw_per_class": int(min(tr_counts.values())) if tr_counts else 0,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "feature_dim": int(X_train.shape[-1]),
        "dataset_path": str(out_npz),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare SilentSpeak dataset.")
    parser.add_argument("--aug", type=int, default=4, help="Train augmentation multiplier")
    parser.add_argument("--min-per-class", type=int, default=70, help="Min balanced train samples per class")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-import", action="store_true", help="Skip external import")
    args = parser.parse_args()
    prepare_dataset(
        aug_multiplier=args.aug,
        min_train_per_class=args.min_per_class,
        seed=args.seed,
        import_source=not args.no_import,
    )
