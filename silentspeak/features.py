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
