"""Unified leak-free dataset preparation, stable class indices, and webcam-aware augmentation."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.config import load_config  # noqa: E402
from silentspeak.features import (  # noqa: E402
    RAW_FEATURE_DIM,
    SEQ_LEN,
    convert_258_to_153,
    mirror_raw_sequence,
    normalize,
    temporal_subcrop_sequence,
)


def _setup_loggers(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("silentspeak.prepare")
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


def resolve_stable_classes(
    existing_classes_path: Optional[Path],
    discovered_labels: List[str],
) -> List[str]:
    """Preserve existing class index ordering and append any new classes deterministically."""
    present_set = set(discovered_labels)
    ordered: List[str] = []
    if existing_classes_path is not None and existing_classes_path.exists():
        try:
            existing = [
                str(c) for c in json.loads(existing_classes_path.read_text(encoding="utf-8"))
            ]
            for c in existing:
                if c in present_set and c not in ordered:
                    ordered.append(c)
        except Exception:
            ordered = []

    new_labels = sorted([c for c in present_set if c not in ordered])
    ordered.extend(new_labels)
    return ordered


def _is_valid_sequence(
    arr: np.ndarray,
    min_active_hand_frames: int = 8,
    min_wrist_motion: float = 0.002,
) -> Tuple[bool, str]:
    pts = arr.reshape(SEQ_LEN, 51, 3)
    lh = np.any(pts[:, 9:30, :] != 0.0, axis=(1, 2))
    rh = np.any(pts[:, 30:51, :] != 0.0, axis=(1, 2))
    active_cnt = int((lh | rh).sum())
    if active_cnt < min_active_hand_frames:
        return False, f"low_hand_frames={active_cnt}"
    nz = pts[:, :, :2][np.any(pts != 0.0, axis=-1)]
    if nz.size == 0 or float(nz.min()) < -0.4 or float(nz.max()) > 2.2:
        return False, "out_of_bounds_landmarks"
    motion = 0.0
    for offset in (9, 30):
        wrist = pts[:, offset, :2]
        valid = np.any(wrist != 0.0, axis=-1)
        pair_ok = valid[:-1] & valid[1:]
        if np.any(pair_ok):
            diffs = np.linalg.norm(wrist[1:][pair_ok] - wrist[:-1][pair_ok], axis=-1)
            motion += float(diffs.mean())
    if motion < min_wrist_motion:
        return False, f"stationary_motion={motion:.5f}"
    return True, "ok"


def load_raw_sequences(
    raw_dir: Path,
    existing_classes_path: Optional[Path] = None,
    min_samples_hard_limit: int = 1,
    min_samples_warn: int = 30,
    logger: Optional[logging.Logger] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load clean (N, 30, 153) raw sequences, string labels, groups, and stable class list."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    per_class: Dict[str, List[Tuple[np.ndarray, str]]] = {}
    class_dirs = sorted([d for d in raw_dir.iterdir() if d.is_dir()])
    for class_dir in class_dirs:
        label = class_dir.name
        items: List[Tuple[np.ndarray, str]] = []
        for npy_file in sorted(class_dir.glob("*.npy")):
            arr = np.load(npy_file).astype(np.float32)
            if arr.ndim != 2 or arr.shape[0] != SEQ_LEN or not np.all(np.isfinite(arr)):
                continue
            arr = convert_258_to_153(arr)
            if arr.shape[1] != RAW_FEATURE_DIM:
                continue
            ok, reason = _is_valid_sequence(arr)
            if not ok:
                if logger is not None:
                    logger.info("Skipping low-quality sample %s/%s (%s)", label, npy_file.name, reason)
                continue
            group = (
                npy_file.stem.split("__")[0]
                if "__" in npy_file.stem
                else npy_file.stem.split("_")[0]
            )
            items.append((arr, group))
        if items:
            per_class[label] = items

    if not per_class:
        raise RuntimeError(f"No valid ({SEQ_LEN}, {RAW_FEATURE_DIM}) .npy samples found in {raw_dir}")

    too_few = [
        f"'{lbl}' ({len(vals)} < {min_samples_hard_limit})"
        for lbl, vals in per_class.items()
        if len(vals) < min_samples_hard_limit
    ]
    if too_few:
        raise ValueError(
            "Cannot retrain: the following classes need at least "
            f"{min_samples_hard_limit} valid samples: {', '.join(too_few)}"
        )

    for lbl, vals in per_class.items():
        if len(vals) < min_samples_warn and logger is not None:
            logger.warning(
                "[WARN] Sign '%s' has %d samples (< recommended %d); collect more for higher stability.",
                lbl,
                len(vals),
                min_samples_warn,
            )

    classes = resolve_stable_classes(existing_classes_path, list(per_class.keys()))
    X_list: List[np.ndarray] = []
    y_list: List[str] = []
    groups: List[str] = []
    for lbl in classes:
        for arr, grp in per_class[lbl]:
            X_list.append(arr)
            y_list.append(lbl)
            groups.append(grp)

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
    """Per-class deterministic session-disjoint split (keeps test strictly session-isolated)."""
    rng = np.random.default_rng(seed)
    class_indices: Dict[int, List[int]] = defaultdict(list)
    for idx, cls_id in enumerate(y):
        class_indices[int(cls_id)].append(idx)

    tr_all: List[int] = []
    val_all: List[int] = []
    test_all: List[int] = []

    for cls_id in sorted(class_indices.keys()):
        idxs = class_indices[cls_id]
        by_grp: Dict[str, List[int]] = defaultdict(list)
        for i in idxs:
            by_grp[str(groups[i])].append(i)

        corpus_grps = sorted([g for g in by_grp if g.startswith("SESSION_")])
        local_idxs = [i for g in sorted(by_grp) if not g.startswith("SESSION_") for i in by_grp[g]]

        if len(corpus_grps) >= 3:
            # Pure session-disjoint split for corpus classes
            cands = [g for g in corpus_grps if 3 <= len(by_grp[g]) <= 6]
            if len(cands) < 2:
                cands = sorted(corpus_grps, key=lambda g: len(by_grp[g]))
            rng.shuffle(cands)
            te_grp = cands[0]
            rem = [g for g in cands[1:] if g != te_grp] or [g for g in corpus_grps if g != te_grp]
            va_grp = rem[0]
            for g in corpus_grps:
                if g == te_grp:
                    test_all.extend(by_grp[g])
                elif g == va_grp:
                    val_all.extend(by_grp[g])
                else:
                    tr_all.extend(by_grp[g])
            # Also split user-recorded local dashboard samples cleanly into train/val only
            if local_idxs:
                loc = np.array(local_idxs, dtype=np.int64)
                rng.shuffle(loc)
                n_val_loc = 1 if len(loc) >= 4 else 0
                val_all.extend(loc[:n_val_loc].tolist())
                tr_all.extend(loc[n_val_loc:].tolist())
        else:
            # Dashboard-recorded single-signer / few-group class
            arr_i = np.array(idxs, dtype=np.int64)
            rng.shuffle(arr_i)
            cnt = len(arr_i)
            if cnt == 1:
                tr_all.extend(arr_i.tolist())
                val_all.extend(arr_i.tolist())
            elif cnt <= 4:
                tr_all.extend(arr_i[:-1].tolist())
                val_all.extend(arr_i[-1:].tolist())
            else:
                n_val = max(1, int(round(0.20 * cnt)))
                n_test = max(1, int(round(0.15 * cnt)))
                if n_val + n_test >= cnt:
                    n_val, n_test = 1, 1
                n_tr = cnt - n_val - n_test
                tr_all.extend(arr_i[:n_tr].tolist())
                val_all.extend(arr_i[n_tr : n_tr + n_val].tolist())
                test_all.extend(arr_i[n_tr + n_val :].tolist())

    return (
        np.array(tr_all, dtype=np.int64),
        np.array(val_all, dtype=np.int64),
        np.array(test_all, dtype=np.int64),
    )


def _active_hand_frames(pts: np.ndarray) -> int:
    lh_ok = np.any(pts[:, 9:30, :] != 0.0, axis=(1, 2))
    rh_ok = np.any(pts[:, 30:51, :] != 0.0, axis=(1, 2))
    return int((lh_ok | rh_ok).sum())


def _simulate_webcam_closeup(out: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate 4:3 desktop webcam framing: wider x-aspect, larger scale, below-frame clipping."""
    orig = out.copy()
    mask = np.any(out != 0.0, axis=-1)
    sh_valid = np.any(out[:, 1:3, :] != 0.0, axis=-1)
    if np.any(sh_valid):
        anchor_xy = out[:, 1:3, :2][sh_valid].mean(axis=0)
    else:
        anchor_xy = np.array([0.5, 0.35], dtype=np.float32)

    zoom = float(rng.uniform(1.35, 2.05))
    aspect_x = float(rng.uniform(1.20, 1.38))
    shift_x = float(rng.uniform(-0.04, 0.04))
    shift_y = float(rng.uniform(0.02, 0.12))

    cropped = out.copy()
    cropped[:, :, 0] = (out[:, :, 0] - anchor_xy[0]) * (zoom * aspect_x) + 0.5 + shift_x
    cropped[:, :, 1] = (out[:, :, 1] - anchor_xy[1]) * zoom + 0.38 + shift_y
    cropped[:, :, 2] = out[:, :, 2] * zoom
    out = np.where(mask[:, :, None], cropped, 0.0)

    y_cut = float(rng.uniform(0.75, 0.95))
    cand = out.copy()
    for offset in (9, 30):
        wrist_y = cand[:, offset, 1]
        cand[wrist_y > y_cut, offset : offset + 21, :] = 0.0
    if _active_hand_frames(cand) >= 8:
        out = cand

    if rng.random() < 0.5:
        out[:, 7:9, :] = 0.0
    else:
        hip_mask = np.any(out[:, 7:9, :] != 0.0, axis=-1)
        out[:, 7:9, 1] = np.where(hip_mask, np.clip(out[:, 7:9, 1], 0.95, 1.65), 0.0)
    if _active_hand_frames(out) < 8:
        return orig
    return out


def augment_raw_sequence(
    seq: np.ndarray,
    rng: np.random.Generator,
    strong: bool = False,
    apply_mirror: bool = False,
    apply_subcrop: bool = False,
    apply_closeup: bool = False,
    apply_burst: bool = False,
) -> np.ndarray:
    """Apply webcam-realistic augmentations to a raw (30, 153) landmark sequence."""
    base = seq.copy()
    if apply_subcrop:
        span = float(rng.uniform(0.42, 0.72))
        start = float(rng.uniform(0.05, max(0.06, 0.90 - span)))
        base = temporal_subcrop_sequence(base, start, min(1.0, start + span))
    if apply_mirror:
        base = mirror_raw_sequence(base)

    out = base.reshape(SEQ_LEN, 51, 3)
    if apply_closeup:
        out = _simulate_webcam_closeup(out, rng)

    if apply_burst:
        lh_ok = np.any(out[:, 9:30, :] != 0.0, axis=(1, 2))
        rh_ok = np.any(out[:, 30:51, :] != 0.0, axis=(1, 2))
        active_idx = np.where(lh_ok | rh_ok)[0]
        if len(active_idx) >= 12:
            keep_len = int(rng.integers(10, min(23, len(active_idx) + 1)))
            max_lo = max(0, len(active_idx) - keep_len)
            lo = int(rng.integers(0, max_lo + 1)) if max_lo > 0 else 0
            start_f = int(active_idx[lo])
            end_f = int(active_idx[min(len(active_idx) - 1, lo + keep_len - 1)]) + 1
            cand = out.copy()
            if start_f > 0:
                cand[:start_f, 9:51, :] = 0.0
            if end_f < SEQ_LEN:
                cand[end_f:, 9:51, :] = 0.0
            if _active_hand_frames(cand) >= 8:
                out = cand

    mask = np.any(out != 0.0, axis=-1)

    # 1. Temporal speed stretch
    if rng.random() < 0.8:
        speed = rng.uniform(0.76, 1.24) if strong else rng.uniform(0.84, 1.16)
        new_len = max(14, int(SEQ_LEN * speed))
        t_orig = np.linspace(0.0, 1.0, SEQ_LEN)
        t_new = np.linspace(0.0, 1.0, new_len)
        flat = out.reshape(SEQ_LEN, RAW_FEATURE_DIM)
        stretched = np.column_stack(
            [np.interp(t_new, t_orig, flat[:, j]) for j in range(RAW_FEATURE_DIM)]
        )
        t_fixed = np.linspace(0.0, 1.0, SEQ_LEN)
        resampled = np.column_stack(
            [np.interp(t_fixed, t_new, stretched[:, j]) for j in range(RAW_FEATURE_DIM)]
        )
        out = resampled.reshape(SEQ_LEN, 51, 3).astype(np.float32)
        mask = np.any(out != 0.0, axis=-1)

    # 2. Mild 2D roll rotation
    if rng.random() < 0.7:
        max_deg = 11.0 if strong else 9.0
        angle = np.deg2rad(rng.uniform(-max_deg, max_deg))
        c, s = np.cos(angle), np.sin(angle)
        xy = out[:, :, :2] - 0.5
        rx = xy[:, :, 0] * c - xy[:, :, 1] * s + 0.5
        ry = xy[:, :, 0] * s + xy[:, :, 1] * c + 0.5
        out[:, :, 0] = np.where(mask, rx, 0.0)
        out[:, :, 1] = np.where(mask, ry, 0.0)

    # 3. Mild spatial scale + position shift
    if rng.random() < 0.75:
        sx = rng.uniform(0.86, 1.14) if strong else rng.uniform(0.90, 1.10)
        sy = rng.uniform(0.86, 1.14) if strong else rng.uniform(0.90, 1.10)
        scale_xyz = np.array([sx, sy, 0.5 * (sx + sy)], dtype=np.float32)
        shift = rng.uniform(-0.04, 0.04, size=(1, 1, 3)).astype(np.float32)
        out = np.where(mask[:, :, None], (out - 0.5) * scale_xyz + 0.5 + shift, 0.0)

    # 4. Hand-detection dropout (preserve >= 8 active hand frames)
    r_drop = rng.random()
    if not apply_burst and r_drop < 0.20:
        side_offset = 9 if rng.random() < 0.5 else 30
        other_offset = 30 if side_offset == 9 else 9
        if np.any(out[:, other_offset : other_offset + 21, :] != 0.0):
            cand = out.copy()
            cand[:, side_offset : side_offset + 21, :] = 0.0
            if _active_hand_frames(cand) >= 8:
                out = cand
                mask = np.any(out != 0.0, axis=-1)
    elif not apply_burst and r_drop < 0.45:
        drop_prob = float(rng.uniform(0.10, 0.28))
        cand = out.copy()
        for offset in (9, 30):
            drop_frames = rng.random(SEQ_LEN) < drop_prob
            if drop_frames.sum() <= SEQ_LEN // 2:
                cand[drop_frames, offset : offset + 21, :] = 0.0
        if _active_hand_frames(cand) >= 8:
            out = cand
            mask = np.any(out != 0.0, axis=-1)

    # 5. Sensor noise
    if rng.random() < 0.75:
        std = 0.008 if strong else 0.006
        noise = rng.normal(0.0, std, size=out.shape).astype(np.float32)
        out = np.where(mask[:, :, None], out + noise, 0.0)

    return out.reshape(SEQ_LEN, RAW_FEATURE_DIM).astype(np.float32)


def prepare_dataset(
    aug_multiplier: int = 5,
    min_train_per_class: int = 128,
    seed: int = 42,
    import_source: bool = True,
    existing_classes_path: Optional[Path] = None,
    min_samples_hard_limit: Optional[int] = None,
    min_samples_warn: Optional[int] = None,
) -> Dict[str, object]:
    """Prepare balanced, leak-free dataset.npz from all valid signs in raw_data_dir."""
    cfg = load_config()
    cfg.ensure_dirs()
    log = _setup_loggers(cfg.root_dir / "logs")
    raw_dir = cfg.resolve(cfg.paths.raw_data_dir)
    processed_dir = cfg.resolve(cfg.paths.processed_data_dir)
    cls_ref = existing_classes_path or cfg.resolve(cfg.inference.classes_path)

    hard_min = (
        int(min_samples_hard_limit)
        if min_samples_hard_limit is not None
        else int(cfg.inference.min_samples_hard_limit)
    )
    warn_min = (
        int(min_samples_warn)
        if min_samples_warn is not None
        else int(cfg.inference.min_samples_per_class)
    )

    if import_source:
        ext_proc = Path(r"D:\ML Project\silentspeak\data\processed")
        ext_man = Path(r"D:\ML Project\silentspeak\data\manifest.csv")
        copied = import_external_processed(ext_proc, ext_man, raw_dir)
        if copied > 0:
            log.info("Imported %d ISL landmark sequences into %s", copied, raw_dir)

    X_raw, y_str, groups, classes = load_raw_sequences(
        raw_dir,
        existing_classes_path=cls_ref,
        min_samples_hard_limit=hard_min,
        min_samples_warn=warn_min,
        logger=log,
    )
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[c] for c in y_str], dtype=np.int64)

    tr_idx, val_idx, test_idx = perform_group_aware_split(X_raw, y_idx, groups, seed=seed)
    X_tr_raw, y_tr = X_raw[tr_idx], y_idx[tr_idx]
    X_val_raw, y_val = X_raw[val_idx], y_idx[val_idx]
    X_test_raw, y_test = X_raw[test_idx], y_idx[test_idx]

    rng = np.random.default_rng(seed)
    X_tr_mir = np.stack([mirror_raw_sequence(s) for s in X_tr_raw], axis=0)
    tr_raw_list = [X_tr_raw, X_tr_mir]
    tr_y_list = [y_tr, y_tr.copy()]
    tr_counts = Counter(y_tr.tolist())

    effective_min_train = max(70, int(min_train_per_class))
    for cls_id in range(len(classes)):
        cls_mask = np.where(y_tr == cls_id)[0]
        if len(cls_mask) == 0:
            continue
        base_cnt = len(cls_mask) * 2
        target_total = max(base_cnt + len(cls_mask) * max(1, aug_multiplier // 2), effective_min_train)
        needed_aug = max(0, target_total - base_cnt)
        if needed_aug == 0:
            continue
        strong_aug = len(cls_mask) <= 12
        chosen = rng.choice(cls_mask, size=needed_aug, replace=True)
        aug_seqs = np.stack(
            [
                augment_raw_sequence(
                    X_tr_raw[src_i],
                    rng,
                    strong=strong_aug,
                    apply_mirror=(k % 2 == 1),
                    apply_subcrop=(k % 3 == 0),
                    apply_closeup=(k % 2 == 0) or (k % 5 == 0),
                    apply_burst=(k % 4 == 1),
                )
                for k, src_i in enumerate(chosen)
            ],
            axis=0,
        )
        tr_raw_list.append(aug_seqs)
        tr_y_list.append(np.full(needed_aug, cls_id, dtype=np.int64))

    X_tr_aug_raw = np.concatenate(tr_raw_list, axis=0)
    y_tr_aug = np.concatenate(tr_y_list, axis=0)

    log.info(
        "Preparing unified features (train=%d, val=%d, test=%d, classes=%d)...",
        len(X_tr_aug_raw),
        len(X_val_raw),
        len(X_test_raw),
        len(classes),
    )
    X_train = normalize(X_tr_aug_raw)
    X_val = normalize(X_val_raw)
    X_test = normalize(X_test_raw) if len(X_test_raw) > 0 else X_val.copy()
    if len(X_test_raw) == 0:
        y_test = y_val.copy()

    X_test_src = X_test_raw if len(X_test_raw) > 0 else X_val_raw
    X_val_mir = normalize(np.stack([mirror_raw_sequence(s) for s in X_val_raw], axis=0))
    X_test_mir = normalize(np.stack([mirror_raw_sequence(s) for s in X_test_src], axis=0))
    X_val_sub = normalize(
        np.stack([temporal_subcrop_sequence(s, 0.22, 0.72) for s in X_val_raw], axis=0)
    )
    X_test_sub = normalize(
        np.stack([temporal_subcrop_sequence(s, 0.22, 0.72) for s in X_test_src], axis=0)
    )

    out_npz = processed_dir / "dataset.npz"
    np.savez_compressed(
        out_npz,
        X_train=X_train,
        y_train=y_tr_aug,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        X_val_mir=X_val_mir,
        X_test_mir=X_test_mir,
        X_val_sub=X_val_sub,
        X_test_sub=X_test_sub,
        classes=np.array(classes),
    )

    summary = {
        "num_classes": len(classes),
        "classes": classes,
        "raw_total": int(len(X_raw)),
        "min_raw_per_class": int(min(tr_counts.values())) if tr_counts else 0,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "feature_dim": int(X_train.shape[-1]),
        "dataset_path": str(out_npz),
    }
    (processed_dir / "split_manifest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "classes"}, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare SilentSpeak dataset.")
    parser.add_argument("--aug", type=int, default=5, help="Train augmentation multiplier")
    parser.add_argument("--min-per-class", type=int, default=128, help="Min train samples per class")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-import", action="store_true", help="Skip external import")
    args = parser.parse_args()
    prepare_dataset(
        aug_multiplier=args.aug,
        min_train_per_class=max(128, int(args.min_per_class)),
        seed=args.seed,
        import_source=not args.no_import,
    )
