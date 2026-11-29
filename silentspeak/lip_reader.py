"""Lip-reading & mouth-cue multimodal stream using MediaPipe face landmarks."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Optional, Sequence, Tuple
import numpy as np


# Key outer/inner lip landmark indices in MediaPipe FaceMesh (468+ points)
LIP_INDICES: Tuple[int, ...] = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,  # lower outer lip
    409, 270, 269, 267, 0, 37, 39, 40, 185,              # upper outer lip
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,    # inner lip
    415, 310, 311, 312, 13, 82, 81, 80, 191,
)
KEY_LIP_POINTS: Tuple[int, ...] = (61, 291, 0, 17, 13, 14, 78, 308)
LIP_FEATURE_DIM = 24
LIP_SEQ_LEN = 15


@dataclass
class LipCueState:
    face_detected: bool
    mouth_aspect_ratio: float
    lip_width_norm: float
    motion_energy: float
    is_articulating: bool
    cue_label: str
    lip_keyword: Optional[str] = None
    lip_keyword_conf: float = 0.0


def extract_lip_features(face_landmarks: Sequence[Any]) -> np.ndarray:
    """Extract 24-dim normalized lip-shape descriptor from face landmarks."""
    if not face_landmarks or len(face_landmarks) <= 415:
        return np.zeros(LIP_FEATURE_DIM, dtype=np.float32)

    pts = np.array(
        [[face_landmarks[i].x, face_landmarks[i].y, face_landmarks[i].z] for i in KEY_LIP_POINTS],
        dtype=np.float32,
    )
    left_c, right_c = pts[0], pts[1]
    center = (left_c + right_c) * 0.5
    mouth_width = max(float(np.linalg.norm(right_c[:2] - left_c[:2])), 1e-4)

    rel_xy = ((pts[:, :2] - center[:2]) / mouth_width).flatten()  # 16 floats
    outer_h = float(np.linalg.norm(pts[2, :2] - pts[3, :2])) / mouth_width
    inner_h = float(np.linalg.norm(pts[4, :2] - pts[5, :2])) / mouth_width
    inner_w = float(np.linalg.norm(pts[6, :2] - pts[7, :2])) / mouth_width

    # Relative symmetry & openness summary (8 floats -> total 24)
    upper_drop = float(pts[4, 1] - pts[2, 1]) / mouth_width
    lower_drop = float(pts[3, 1] - pts[5, 1]) / mouth_width
    extras = np.array(
        [outer_h, inner_h, inner_w, mouth_width, upper_drop, lower_drop, 0.0, 1.0],
        dtype=np.float32,
    )
    feat = np.concatenate([rel_xy, extras]).astype(np.float32)
    assert feat.shape == (LIP_FEATURE_DIM,)
    return feat


class LipActivityTracker:
    """Tracks temporal lip kinematics and optionally classifies lip keywords via ONNX."""

    def __init__(
        self,
        window_size: int = LIP_SEQ_LEN,
        lip_onnx_path: Optional[Path | str] = None,
        lip_classes_path: Optional[Path | str] = None,
    ) -> None:
        self.window_size = window_size
        self._history: Deque[np.ndarray] = deque(maxlen=window_size)
        self._onnx_clf = None
        if lip_onnx_path and lip_classes_path:
            p_onnx, p_cls = Path(lip_onnx_path), Path(lip_classes_path)
            if p_onnx.exists() and p_cls.exists():
                from silentspeak.model import ONNXGestureClassifier

                self._onnx_clf = ONNXGestureClassifier(p_onnx, p_cls)

    def reset(self) -> None:
        self._history.clear()

    def update(self, face_landmarks: Sequence[Any]) -> LipCueState:
        feat = extract_lip_features(face_landmarks)
        face_ok = float(feat[-1]) > 0.5
        self._history.append(feat)

        if not face_ok:
            return LipCueState(
                face_detected=False,
                mouth_aspect_ratio=0.0,
                lip_width_norm=0.0,
                motion_energy=0.0,
                is_articulating=False,
                cue_label="No Face",
            )

        mar = float(feat[17])
        width_norm = float(feat[19])
        energy = 0.0
        if len(self._history) >= 3:
            arr = np.stack(list(self._history), axis=0)
            diffs = np.diff(arr[:, :20], axis=0)
            energy = float(np.mean(np.abs(diffs)))

        articulating = energy > 0.015 or mar > 0.22
        if mar > 0.35:
            cue = "Mouth Open / Emphasis"
        elif articulating:
            cue = "Speaking / Lip Motion"
        else:
            cue = "Neutral / Closed"

        kw, kw_conf = None, 0.0
        if self._onnx_clf is not None and len(self._history) == self.window_size and articulating:
            seq = np.stack(list(self._history), axis=0)
            kw, kw_conf, _ = self._onnx_clf.predict(seq)

        return LipCueState(
            face_detected=True,
            mouth_aspect_ratio=mar,
            lip_width_norm=width_norm,
            motion_energy=energy,
            is_articulating=articulating,
            cue_label=cue,
            lip_keyword=kw,
            lip_keyword_conf=kw_conf,
        )


def fuse_multimodal_confidence(
    sign_probs: np.ndarray, lip_state: LipCueState, boost: float = 0.04
) -> np.ndarray:
    """Slightly sharpen top probability when signer lip articulation aligns with signing."""
    probs = np.asarray(sign_probs, dtype=np.float32).copy()
    if not lip_state.face_detected or not lip_state.is_articulating or probs.size == 0:
        return probs
    top_idx = int(np.argmax(probs))
    probs[top_idx] = min(1.0, float(probs[top_idx]) + boost)
    total = float(np.sum(probs))
    return probs / total if total > 0 else probs
