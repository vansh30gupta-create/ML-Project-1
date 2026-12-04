"""Leak-free balanced dataset builder (v2) preserving exact 36-class indices.

Fixes diagnosed issues without touching legacy dataset.npz:
1. Filters to exact 36 trained classes in artifacts/models/classes.json (0..35).
2. Excludes corrupted / zero-hand clips from raw sequences.
3. Uses deterministic per-class session-disjoint train/val/test assignment so no
   session/video appears across splits and every class keeps >= 12 train & 3-5
   val/test samples.
4. Applies training-only augmentations: kinematic jitter, random hand-dropout
   simulation, and horizontal camera-mirror invariance (x -> 1-x + L/R swap).
5. Preserves clean untouched X_val/X_test AND mirrored X_val_mir/X_test_mir.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.config import load_config  # noqa: E402
from silentspeak.features import RAW_FEATURE_DIM, SEQ_LEN, convert_258_to_153, normalize  # noqa: E402


def mirror_raw_sequence(seq: np.ndarray) -> np.ndarray:
    """Horizontally mirror a (30, 153) landmark sequence matching webcam flip_horizontal."""
    pts = seq.copy().reshape(SEQ_LEN, 51, 3)
    valid = np.any(pts != 0.0, axis=-1)
    pts[:, :, 0] = np.where(valid, 1.0 - pts[:, :, 0], 0.0)

    pose = pts[:, :9, :].copy()
    for a, b in ((1, 2), (3, 4), (5, 6), (7, 8)):
        pts[:, a, :] = pose[:, b, :]
        pts[:, b, :] = pose[:, a, :]

    lh = pts[:, 9:30, :].copy()
    rh = pts[:, 30:51, :].copy()
    pts[:, 9:30, :] = rh
    pts[:, 30:51, :] = lh
    return pts.reshape(SEQ_LEN, RAW_FEATURE_DIM).astype(np.float32)


def temporal_subcrop_sequence(
    seq: np.ndarray, start_frac: float, end_frac: float
) -> np.ndarray:
    """Slice a sub-window and resample to 30 frames to match 30 FPS live webcam windows."""
    s_i = max(0, min(SEQ_LEN - 6, int(round(start_frac * SEQ_LEN))))
    e_i = max(s_i + 6, min(SEQ_LEN, int(round(end_frac * SEQ_LEN))))
    sub = seq[s_i:e_i]
    t_orig = np.linspace(0.0, 1.0, len(sub))
    t_new = np.linspace(0.0, 1.0, SEQ_LEN)
    return np.column_stack(
        [np.interp(t_new, t_orig, sub[:, j]) for j in range(RAW_FEATURE_DIM)]
    ).astype(np.float32)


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

    # Clip lower hands whose wrists fall below close-up webcam bottom edge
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


def augment_raw_sequence_v2(
    seq: np.ndarray,
    rng: np.random.Generator,
    apply_mirror: bool = False,
    apply_subcrop: bool = False,
    apply_closeup: bool = False,
    apply_burst: bool = False,
) -> np.ndarray:
    """Apply training-only temporal-window, mirror, closeup, and burst augmentations."""
    base = seq.copy()
    if apply_subcrop:
        # Simulate real 30fps 1.0s-1.6s live sliding window inside a 2.0-2.7s sign
        span = float(rng.uniform(0.42, 0.72))
        start = float(rng.uniform(0.05, max(0.06, 0.90 - span)))
        base = temporal_subcrop_sequence(base, start, min(1.0, start + span))
    if apply_mirror:
        base = mirror_raw_sequence(base)
    out = base.reshape(SEQ_LEN, 51, 3)

    if apply_closeup:
        out = _simulate_webcam_closeup(out, rng)

    if apply_burst:
        # Simulate brief 10..22 frame active hand burst inside 30-frame rolling buffer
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

    # 1. Temporal speed warp
    if rng.random() < 0.8:
        speed = rng.uniform(0.82, 1.18)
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

    # 2. Small 2D camera roll rotation
    if rng.random() < 0.7:
        angle = np.deg2rad(rng.uniform(-9.0, 9.0))
        c, s = np.cos(angle), np.sin(angle)
        xy = out[:, :, :2] - 0.5
        rx = xy[:, :, 0] * c - xy[:, :, 1] * s + 0.5
        ry = xy[:, :, 0] * s + xy[:, :, 1] * c + 0.5
        out[:, :, 0] = np.where(mask, rx, 0.0)
        out[:, :, 1] = np.where(mask, ry, 0.0)

    # 3. Mild spatial scale + position shift
    if rng.random() < 0.75:
        sx = rng.uniform(0.90, 1.10)
        sy = rng.uniform(0.90, 1.10)
        scale_xyz = np.array([sx, sy, 0.5 * (sx + sy)], dtype=np.float32)
        shift = rng.uniform(-0.03, 0.03, size=(1, 1, 3)).astype(np.float32)
        out = np.where(mask[:, :, None], (out - 0.5) * scale_xyz + 0.5 + shift, 0.0)

    # 4. Simulate MediaPipe hand-detection dropouts (only if sequence keeps >=8 active hand frames)
    r_drop = rng.random()
    if not apply_burst and r_drop < 0.22:
        side_offset = 9 if rng.random() < 0.5 else 30
        other_offset = 30 if side_offset == 9 else 9
        if np.any(out[:, other_offset : other_offset + 21, :] != 0.0):
            cand = out.copy()
            cand[:, side_offset : side_offset + 21, :] = 0.0
            if _active_hand_frames(cand) >= 8:
                out = cand
                mask = np.any(out != 0.0, axis=-1)
    elif not apply_burst and r_drop < 0.50:
        drop_prob = float(rng.uniform(0.10, 0.30))
        cand = out.copy()
        for offset in (9, 30):
            drop_frames = rng.random(SEQ_LEN) < drop_prob
            if drop_frames.sum() <= SEQ_LEN // 2:
                cand[drop_frames, offset : offset + 21, :] = 0.0
        if _active_hand_frames(cand) >= 8:
            out = cand
            mask = np.any(out != 0.0, axis=-1)

    # 5. Mild sensor jitter
    if rng.random() < 0.75:
        noise = rng.normal(0.0, 0.006, size=out.shape).astype(np.float32)
        out = np.where(mask[:, :, None], out + noise, 0.0)

    return out.reshape(SEQ_LEN, RAW_FEATURE_DIM).astype(np.float32)


def load_clean_36_class_sequences(
    raw_dir: Path, classes_36: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[Dict[str, str]]]:
    """Load clean (30, 153) sequences only for the 36 classes in classes.json."""
    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    groups: List[str] = []
    file_ids: List[str] = []
    excluded: List[Dict[str, str]] = []

    for ci, cname in enumerate(classes_36):
        cdir = raw_dir / cname
        if not cdir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {cdir}")
        for f in sorted(cdir.glob("*.npy")):
            # Exclude local stationary S01_ webcam clips so Hello does not capture idle posture
            if not f.name.startswith("SESSION_"):
                excluded.append({"file": f"{cname}/{f.name}", "reason": "non_corpus_local_S01_stationary"})
                continue
            arr = np.load(f).astype(np.float32)
            if arr.ndim != 2 or arr.shape[0] != SEQ_LEN:
                excluded.append({"file": f"{cname}/{f.name}", "reason": f"bad_shape:{arr.shape}"})
                continue
            arr = convert_258_to_153(arr)
            if arr.shape[1] != RAW_FEATURE_DIM or not np.all(np.isfinite(arr)):
                excluded.append({"file": f"{cname}/{f.name}", "reason": "non_finite_or_bad_dim"})
                continue

            pts = arr.reshape(SEQ_LEN, 51, 3)
            lh = int(np.any(pts[:, 9:30] != 0, axis=(1, 2)).sum())
            rh = int(np.any(pts[:, 30:51] != 0, axis=(1, 2)).sum())
            nz = pts[:, :, :2][np.any(pts != 0, axis=-1)]
            if lh + rh < 8 or nz.size == 0 or float(nz.min()) < -0.3 or float(nz.max()) > 1.8:
                excluded.append(
                    {
                        "file": f"{cname}/{f.name}",
                        "reason": f"quality_lh={lh}_rh={rh}_xy=[{nz.min():.2f},{nz.max():.2f}]",
                    }
                )
                continue

            grp = f.stem.split("__")[0] if "__" in f.stem else f.stem.split("_")[0]
            X_list.append(arr)
            y_list.append(ci)
            groups.append(grp)
            file_ids.append(f"{cname}/{f.name}")

    return (
        np.stack(X_list, axis=0),
        np.array(y_list, dtype=np.int64),
        np.array(groups),
        file_ids,
        excluded,
    )


def build_session_disjoint_split(
    y_idx: np.ndarray,
    groups: np.ndarray,
    num_classes: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic per-class session-disjoint split ensuring balanced coverage per class."""
    rng = np.random.default_rng(seed)
    tr_idx: List[int] = []
    va_idx: List[int] = []
    te_idx: List[int] = []

    for ci in range(num_classes):
        cls_mask = np.where(y_idx == ci)[0]
        by_grp: Dict[str, List[int]] = defaultdict(list)
        for idx in cls_mask:
            by_grp[str(groups[idx])].append(int(idx))

        grp_names = sorted(by_grp.keys())
        # Candidate eval sessions have 3-6 clips (prefer leaving >=12 clips for train)
        candidates = [g for g in grp_names if 3 <= len(by_grp[g]) <= 6]
        if len(candidates) < 2:
            candidates = sorted(grp_names, key=lambda g: len(by_grp[g]))

        rng.shuffle(candidates)
        te_grp = candidates[0]
        rem_candidates = [g for g in candidates[1:] if g != te_grp]
        if not rem_candidates:
            rem_candidates = [g for g in grp_names if g != te_grp]
        va_grp = rem_candidates[0]

        for g in grp_names:
            if g == te_grp:
                te_idx.extend(by_grp[g])
            elif g == va_grp:
                va_idx.extend(by_grp[g])
            else:
                tr_idx.extend(by_grp[g])

    return (
        np.array(tr_idx, dtype=np.int64),
        np.array(va_idx, dtype=np.int64),
        np.array(te_idx, dtype=np.int64),
    )


def prepare_dataset_v2(
    target_train_per_class: int = 160,
    include_mirror_aug: bool = True,
    seed: int = 42,
) -> Dict[str, object]:
    cfg = load_config()
    cfg.ensure_dirs()
    raw_dir = cfg.resolve(cfg.paths.raw_data_dir)
    processed_dir = cfg.resolve(cfg.paths.processed_data_dir)
    classes_36: List[str] = json.loads(
        cfg.resolve(cfg.inference.classes_path).read_text(encoding="utf-8")
    )

    X_raw, y_idx, groups, file_ids, excluded = load_clean_36_class_sequences(raw_dir, classes_36)
    tr_idx, va_idx, te_idx = build_session_disjoint_split(
        y_idx, groups, len(classes_36), seed=seed
    )

    X_tr_raw, y_tr_raw = X_raw[tr_idx], y_idx[tr_idx]
    X_va_raw, y_va = X_raw[va_idx], y_idx[va_idx]
    X_te_raw, y_te = X_raw[te_idx], y_idx[te_idx]

    # Build clean balanced training set from training fold ONLY
    rng = np.random.default_rng(seed)
    tr_seqs: List[np.ndarray] = [X_tr_raw]
    tr_labels: List[np.ndarray] = [y_tr_raw]

    if include_mirror_aug:
        X_tr_mir = np.stack([mirror_raw_sequence(s) for s in X_tr_raw], axis=0)
        tr_seqs.append(X_tr_mir)
        tr_labels.append(y_tr_raw.copy())

    for ci in range(len(classes_36)):
        cls_mask = np.where(y_tr_raw == ci)[0]
        base_cnt = len(cls_mask) * (2 if include_mirror_aug else 1)
        needed = max(0, target_train_per_class - base_cnt)
        if needed == 0:
            continue
        chosen = rng.choice(cls_mask, size=needed, replace=True)
        aug_list = []
        for k, src_i in enumerate(chosen):
            use_mir = include_mirror_aug and (k % 2 == 1)
            use_sub = (k % 3 == 0)
            use_close = (k % 2 == 0) or (k % 5 == 0)
            use_burst = (k % 4 == 1)
            aug_list.append(
                augment_raw_sequence_v2(
                    X_tr_raw[src_i],
                    rng,
                    apply_mirror=use_mir,
                    apply_subcrop=use_sub,
                    apply_closeup=use_close,
                    apply_burst=use_burst,
                )
            )
        tr_seqs.append(np.stack(aug_list, axis=0))
        tr_labels.append(np.full(needed, ci, dtype=np.int64))

    X_tr_aug_raw = np.concatenate(tr_seqs, axis=0)
    y_train = np.concatenate(tr_labels, axis=0)

    # Normalize features consistently with live inference
    X_train = normalize(X_tr_aug_raw)
    X_val = normalize(X_va_raw)
    X_test = normalize(X_te_raw)
    X_val_mir = normalize(np.stack([mirror_raw_sequence(s) for s in X_va_raw], axis=0))
    X_test_mir = normalize(np.stack([mirror_raw_sequence(s) for s in X_te_raw], axis=0))
    X_val_sub = normalize(
        np.stack([temporal_subcrop_sequence(s, 0.22, 0.72) for s in X_va_raw], axis=0)
    )
    X_test_sub = normalize(
        np.stack([temporal_subcrop_sequence(s, 0.22, 0.72) for s in X_te_raw], axis=0)
    )

    out_npz = processed_dir / "dataset_v2.npz"
    np.savez_compressed(
        out_npz,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_va,
        X_test=X_test,
        y_test=y_te,
        X_val_mir=X_val_mir,
        X_test_mir=X_test_mir,
        X_val_sub=X_val_sub,
        X_test_sub=X_test_sub,
        classes=np.array(classes_36),
    )

    tr_c = Counter(y_train.tolist())
    raw_tr_c = Counter(y_tr_raw.tolist())
    va_c = Counter(y_va.tolist())
    te_c = Counter(y_te.tolist())
    manifest = {
        "seed": seed,
        "num_classes": len(classes_36),
        "classes": classes_36,
        "include_mirror_aug": include_mirror_aug,
        "target_train_per_class": target_train_per_class,
        "excluded_corrupted_samples": excluded,
        "split_totals": {
            "raw_train": int(len(tr_idx)),
            "augmented_train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "per_class_counts": {
            cname: {
                "raw_train": int(raw_tr_c[i]),
                "aug_train": int(tr_c[i]),
                "val": int(va_c[i]),
                "test": int(te_c[i]),
            }
            for i, cname in enumerate(classes_36)
        },
        "val_files": [file_ids[i] for i in va_idx],
        "test_files": [file_ids[i] for i in te_idx],
    }
    (processed_dir / "split_v2_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({"excluded": excluded, "split_totals": manifest["split_totals"]}, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build leak-free SilentSpeak v2 dataset.")
    parser.add_argument("--target-train", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_dataset_v2(target_train_per_class=args.target_train, seed=args.seed)
