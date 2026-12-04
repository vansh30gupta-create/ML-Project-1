"""Feature normalization and kinematic engineering for SilentSpeak.

Transforms raw (153,) or (T, 153) landmark vectors into wrist-relative,
shoulder-normalized, scale-invariant, and velocity-augmented (T, 454) features.
"""

from typing import Sequence
import numpy as np

RAW_FEATURE_DIM = 153
LEGACY_FEATURE_DIM = 258
ENGINEERED_FEATURE_DIM = 454
SEQ_LEN = 30

UPPER_BODY_POSE_INDICES: Sequence[int] = (0, 11, 12, 13, 14, 15, 16, 23, 24)
NOSE_IDX = 0
LEFT_SHOULDER_IDX = 1
RIGHT_SHOULDER_IDX = 2
LEFT_HAND_OFFSET = 9
RIGHT_HAND_OFFSET = 30
FINGERTIP_INDICES = (4, 8, 12, 16, 20)
EPSILON = 1e-6


def convert_258_to_153(arr: np.ndarray) -> np.ndarray:
    """Convert legacy 258-dim holistic vectors (33*4 pose + 63 LH + 63 RH) to 153-dim."""
    if arr.shape[-1] == RAW_FEATURE_DIM:
        return arr.astype(np.float32)
    if arr.shape[-1] != LEGACY_FEATURE_DIM:
        raise ValueError(f"Expected last dim 153 or 258, got {arr.shape}")

    orig_shape = arr.shape
    flat = arr.reshape(-1, LEGACY_FEATURE_DIM)
    pose_part = flat[:, :132].reshape(-1, 33, 4)
    upper_pose = pose_part[:, list(UPPER_BODY_POSE_INDICES), :3].reshape(-1, 27)
    out = np.concatenate([upper_pose, flat[:, 132:195], flat[:, 195:258]], axis=-1)
    return out.reshape(*orig_shape[:-1], RAW_FEATURE_DIM).astype(np.float32)


def _shoulder_normalize_frame(pts: np.ndarray) -> np.ndarray:
    """Center and scale (51, 3) landmarks by shoulder midpoint and shoulder width."""
    out = pts.copy()
    p_ls = out[LEFT_SHOULDER_IDX]
    p_rs = out[RIGHT_SHOULDER_IDX]
    shoulders_ok = np.any(p_ls != 0.0) and np.any(p_rs != 0.0)

    if shoulders_ok:
        midpoint = (p_ls + p_rs) * 0.5
        width = float(np.linalg.norm(p_ls - p_rs))
        if width < EPSILON:
            width = 1.0
    else:
        p_nose = out[NOSE_IDX]
        midpoint = p_nose if np.any(p_nose != 0.0) else np.zeros(3, dtype=np.float32)
        width = 1.0

    detected = np.any(out != 0.0, axis=-1)
    out[detected] = (out[detected] - midpoint) / width
    return out


def _wrist_normalize_hand(hand_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Normalize a single (21, 3) hand relative to its wrist and palm scale."""
    present = float(np.any(hand_pts != 0.0))
    if not present:
        return np.zeros((21, 3), dtype=np.float32), np.zeros(5, dtype=np.float32), 0.0

    wrist = hand_pts[0]
    rel = hand_pts - wrist
    palm_scale = max(
        float(np.linalg.norm(rel[9])),
        float(np.linalg.norm(rel[5])),
        1e-4,
    )
    rel_scaled = (rel / palm_scale).astype(np.float32)
    tip_dists = np.array(
        [float(np.linalg.norm(rel_scaled[idx])) for idx in FINGERTIP_INDICES],
        dtype=np.float32,
    )
    return rel_scaled, tip_dists, 1.0


def _frame_engineered_features(raw_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute static engineered features (301,) and shoulder-normed (153,) for one frame."""
    pts = raw_vec.reshape(51, 3).astype(np.float32)
    s_pts = _shoulder_normalize_frame(pts)

    lh_pts = pts[LEFT_HAND_OFFSET : LEFT_HAND_OFFSET + 21]
    rh_pts = pts[RIGHT_HAND_OFFSET : RIGHT_HAND_OFFSET + 21]
    lh_rel, lh_tips, lh_flag = _wrist_normalize_hand(lh_pts)
    rh_rel, rh_tips, rh_flag = _wrist_normalize_hand(rh_pts)

    s_nose = s_pts[NOSE_IDX]
    s_ls = s_pts[LEFT_SHOULDER_IDX]
    s_rs = s_pts[RIGHT_SHOULDER_IDX]
    s_lw = s_pts[LEFT_HAND_OFFSET]
    s_rw = s_pts[RIGHT_HAND_OFFSET]

    lh_dists = (
        np.array(
            [
                np.linalg.norm(s_lw - s_nose),
                np.linalg.norm(s_lw - s_ls),
                np.linalg.norm(s_lw - s_rs),
            ],
            dtype=np.float32,
        )
        if lh_flag
        else np.zeros(3, dtype=np.float32)
    )
    rh_dists = (
        np.array(
            [
                np.linalg.norm(s_rw - s_nose),
                np.linalg.norm(s_rw - s_ls),
                np.linalg.norm(s_rw - s_rs),
            ],
            dtype=np.float32,
        )
        if rh_flag
        else np.zeros(3, dtype=np.float32)
    )

    if lh_flag and rh_flag:
        inter_delta = (s_lw - s_rw).astype(np.float32)
        inter_dist = np.array([float(np.linalg.norm(inter_delta))], dtype=np.float32)
    else:
        inter_delta = np.zeros(3, dtype=np.float32)
        inter_dist = np.zeros(1, dtype=np.float32)

    geom = np.concatenate(
        [
            lh_dists,
            rh_dists,
            inter_dist,
            inter_delta,
            lh_tips,
            rh_tips,
            np.array([lh_flag, rh_flag], dtype=np.float32),
        ]
    )
    s_flat = s_pts.flatten().astype(np.float32)
    static = np.concatenate([s_flat, lh_rel.flatten(), rh_rel.flatten(), geom])
    return static.astype(np.float32), s_flat


def _interpolate_short_gaps(arr_2d: np.ndarray, max_gap: int = 4) -> np.ndarray:
    """Linearly fill short (<= max_gap frames) landmark dropouts inside active windows."""
    pts = arr_2d.reshape(-1, 51, 3).copy()
    t_len = pts.shape[0]
    if t_len < 3:
        return arr_2d

    # Group contiguous landmark units: pose points individually (0..8), left hand (9..29), right hand (30..50)
    units = [[i] for i in range(9)] + [list(range(9, 30)), list(range(30, 51))]
    for idxs in units:
        sub = pts[:, idxs, :]
        valid = np.any(sub != 0.0, axis=(1, 2))
        if valid.sum() < 2 or valid.all():
            continue
        t = 0
        while t < t_len:
            if valid[t]:
                t += 1
                continue
            gap_start = t
            while t < t_len and not valid[t]:
                t += 1
            gap_end = t - 1
            gap_len = gap_end - gap_start + 1
            if gap_start > 0 and t < t_len and gap_len <= max_gap:
                left = pts[gap_start - 1, idxs, :]
                right = pts[t, idxs, :]
                for k in range(1, gap_len + 1):
                    alpha = k / float(gap_len + 1)
                    pts[gap_start + k - 1, idxs, :] = (1.0 - alpha) * left + alpha * right
    return pts.reshape(t_len, RAW_FEATURE_DIM).astype(np.float32)


def normalize(vec: np.ndarray) -> np.ndarray:
    """Normalize raw landmark vector(s) into engineered feature representation.

    Supports shapes:
      - (153,) or (258,) -> (454,)
      - (T, 153) or (T, 258) -> (T, 454)
      - (N, T, 153) or (N, T, 258) -> (N, T, 454)
    """
    arr = convert_258_to_153(np.asarray(vec, dtype=np.float32))

    if arr.ndim == 1:
        static, _ = _frame_engineered_features(arr)
        vel = np.zeros(RAW_FEATURE_DIM, dtype=np.float32)
        return np.concatenate([static, vel]).astype(np.float32)

    if arr.ndim == 2:
        arr = _interpolate_short_gaps(arr, max_gap=4)
        t_len = arr.shape[0]
        statics = np.empty((t_len, 301), dtype=np.float32)
        s_coords = np.empty((t_len, RAW_FEATURE_DIM), dtype=np.float32)
        for t in range(t_len):
            statics[t], s_coords[t] = _frame_engineered_features(arr[t])

        vel = np.zeros_like(s_coords)
        if t_len > 1:
            valid_curr = s_coords[1:] != 0.0
            valid_prev = s_coords[:-1] != 0.0
            valid_pair = valid_curr & valid_prev
            diff = np.clip(s_coords[1:] - s_coords[:-1], -5.0, 5.0)
            vel[1:] = np.where(valid_pair, diff, 0.0)

        return np.concatenate([statics, vel], axis=-1).astype(np.float32)

    if arr.ndim == 3:
        return np.stack([normalize(seq) for seq in arr], axis=0).astype(np.float32)

    raise ValueError(f"Unsupported input shape for normalize: {arr.shape}")


def mirror_raw_sequence(seq: np.ndarray) -> np.ndarray:
    """Horizontally mirror a (30, 153) landmark sequence matching webcam flip_horizontal."""
    pts = np.asarray(seq, dtype=np.float32).copy().reshape(SEQ_LEN, 51, 3)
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
    """Slice a temporal sub-window and resample to 30 frames to match 30 FPS live windows."""
    arr = np.asarray(seq, dtype=np.float32)
    s_i = max(0, min(SEQ_LEN - 6, int(round(start_frac * SEQ_LEN))))
    e_i = max(s_i + 6, min(SEQ_LEN, int(round(end_frac * SEQ_LEN))))
    sub = arr[s_i:e_i]
    t_orig = np.linspace(0.0, 1.0, len(sub))
    t_new = np.linspace(0.0, 1.0, SEQ_LEN)
    return np.column_stack(
        [np.interp(t_new, t_orig, sub[:, j]) for j in range(RAW_FEATURE_DIM)]
    ).astype(np.float32)
