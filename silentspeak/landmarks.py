"""MediaPipe Holistic Tasks wrapper for SilentSpeak (hands, face subset, pose)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple
import cv2
import numpy as np

from silentspeak.features import RAW_FEATURE_DIM, UPPER_BODY_POSE_INDICES

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)

UPPER_POSE_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
)

FACE_SUBSET_INDICES: Tuple[int, ...] = (
    1, 13, 14, 61, 291, 33, 133, 362, 263, 70, 300,
)


@dataclass
class LandmarkExtraction:
    vector: np.ndarray
    hand_detected: bool
    pose_detected: bool
    face_detected: bool
    mouth_open_ratio: float
    raw_result: Any = None


def pad_to_square_rgb(rgb_frame: np.ndarray) -> Tuple[np.ndarray, int, int, int, int, int]:
    """Pad an RGB frame to square dimensions to preserve ROI aspect ratio in MediaPipe."""
    h, w = rgb_frame.shape[:2]
    if h == w:
        return rgb_frame, h, w, h, 0, 0
    side = max(h, w)
    pad_top = (side - h) // 2
    pad_bottom = side - h - pad_top
    pad_left = (side - w) // 2
    pad_right = side - w - pad_left
    sq = cv2.copyMakeBorder(
        rgb_frame,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )
    return sq, h, w, side, pad_top, pad_left


def _unpad_landmark_list(
    landmarks: Sequence[Any], orig_h: int, orig_w: int, side: int, pad_top: int, pad_left: int
) -> None:
    """Map normalized coordinates from square padded image back to original (w, h)."""
    if not landmarks or (orig_h == side and orig_w == side):
        return
    z_scale = side / max(1, orig_w)
    for lm in landmarks:
        lm.x = (lm.x * side - pad_left) / max(1, orig_w)
        lm.y = (lm.y * side - pad_top) / max(1, orig_h)
        lm.z = lm.z * z_scale


def _landmarks_to_xyz(
    landmarks: Sequence[Any], indices: Optional[Sequence[int]] = None
) -> np.ndarray:
    if not landmarks:
        return np.array([], dtype=np.float32)
    selected = [landmarks[i] for i in indices] if indices is not None else landmarks
    return np.array([[lm.x, lm.y, lm.z] for lm in selected], dtype=np.float32).flatten()


def _compute_mouth_open_ratio(face_landmarks: Sequence[Any]) -> float:
    if len(face_landmarks) <= 291:
        return 0.0
    upper_lip = face_landmarks[13]
    lower_lip = face_landmarks[14]
    left_mouth = face_landmarks[61]
    right_mouth = face_landmarks[291]
    width = float(np.hypot(right_mouth.x - left_mouth.x, right_mouth.y - left_mouth.y))
    if width < 1e-5:
        return 0.0
    height = float(np.hypot(lower_lip.x - upper_lip.x, lower_lip.y - upper_lip.y))
    return float(height / width)


class HolisticExtractor:
    """Offline MediaPipe Holistic Tasks extractor for real-time webcam frames."""

    def __init__(
        self,
        model_path: Path | str,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        use_video_mode: bool = True,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe Holistic model not found at {self.model_path}"
            )

        self._mp = mp
        self._use_video_mode = use_video_mode
        self._last_ts_ms = -1
        mode = vision.RunningMode.VIDEO if use_video_mode else vision.RunningMode.IMAGE
        options = vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mode,
            min_face_detection_confidence=min_detection_confidence,
            min_face_landmarks_confidence=min_tracking_confidence,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_landmarks_confidence=min_tracking_confidence,
            min_hand_landmarks_confidence=min_detection_confidence,
        )
        self._landmarker = vision.HolisticLandmarker.create_from_options(options)

    def extract(
        self,
        bgr_frame: np.ndarray,
        timestamp_ms: Optional[int] = None,
        rgb_frame: Optional[np.ndarray] = None,
    ) -> LandmarkExtraction:
        """Extract 153-dim landmark vector and detection status from BGR/RGB frame."""
        if self._landmarker is None:
            raise RuntimeError("HolisticExtractor has been closed.")
        if bgr_frame is None or bgr_frame.size == 0:
            raise ValueError("Empty frame passed to HolisticExtractor.extract")

        rgb = rgb_frame if rgb_frame is not None else cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        sq_rgb, orig_h, orig_w, side, pad_top, pad_left = pad_to_square_rgb(rgb)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(sq_rgb)
        )

        if self._use_video_mode:
            ts = int(timestamp_ms) if timestamp_ms is not None else (self._last_ts_ms + 33)
            if ts <= self._last_ts_ms:
                ts = self._last_ts_ms + 1
            self._last_ts_ms = ts
            res = self._landmarker.detect_for_video(mp_image, ts)
        else:
            res = self._landmarker.detect(mp_image)

        for lm_list in (
            res.pose_landmarks,
            res.left_hand_landmarks,
            res.right_hand_landmarks,
            res.face_landmarks,
        ):
            _unpad_landmark_list(lm_list, orig_h, orig_w, side, pad_top, pad_left)

        pose_ok = len(res.pose_landmarks) >= 25
        lh_ok = len(res.left_hand_landmarks) == 21
        rh_ok = len(res.right_hand_landmarks) == 21
        face_ok = len(res.face_landmarks) > 0

        pose_vec = (
            _landmarks_to_xyz(res.pose_landmarks, UPPER_BODY_POSE_INDICES)
            if pose_ok
            else np.zeros(len(UPPER_BODY_POSE_INDICES) * 3, dtype=np.float32)
        )
        lh_vec = (
            _landmarks_to_xyz(res.left_hand_landmarks)
            if lh_ok
            else np.zeros(21 * 3, dtype=np.float32)
        )
        rh_vec = (
            _landmarks_to_xyz(res.right_hand_landmarks)
            if rh_ok
            else np.zeros(21 * 3, dtype=np.float32)
        )

        vec = np.concatenate([pose_vec, lh_vec, rh_vec]).astype(np.float32)
        assert vec.shape == (RAW_FEATURE_DIM,)

        return LandmarkExtraction(
            vector=vec,
            hand_detected=(lh_ok or rh_ok),
            pose_detected=pose_ok,
            face_detected=face_ok,
            mouth_open_ratio=_compute_mouth_open_ratio(res.face_landmarks) if face_ok else 0.0,
            raw_result=res,
        )

    def draw_landmarks(
        self,
        frame: np.ndarray,
        extraction: LandmarkExtraction,
        draw_face_subset: bool = True,
    ) -> np.ndarray:
        """Overlay upper-body pose, hand skeletons, and face cues onto BGR/RGB frame."""
        res = extraction.raw_result
        if res is None:
            return frame

        h, w = frame.shape[:2]

        def _px(lm: Any) -> Tuple[int, int]:
            return int(np.clip(lm.x * w, 0, w - 1)), int(np.clip(lm.y * h, 0, h - 1))

        if len(res.pose_landmarks) >= 25:
            for a, b in UPPER_POSE_CONNECTIONS:
                cv2.line(
                    frame,
                    _px(res.pose_landmarks[a]),
                    _px(res.pose_landmarks[b]),
                    (180, 200, 220),
                    2,
                )
            for idx in UPPER_BODY_POSE_INDICES:
                cv2.circle(frame, _px(res.pose_landmarks[idx]), 4, (255, 190, 90), -1)

        for hand_lms, line_col, pt_col in (
            (res.left_hand_landmarks, (80, 220, 140), (30, 255, 100)),
            (res.right_hand_landmarks, (90, 180, 255), (40, 140, 255)),
        ):
            if len(hand_lms) == 21:
                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame, _px(hand_lms[a]), _px(hand_lms[b]), line_col, 2)
                for lm in hand_lms:
                    cv2.circle(frame, _px(lm), 3, pt_col, -1)

        if draw_face_subset and len(res.face_landmarks) > max(FACE_SUBSET_INDICES):
            for idx in FACE_SUBSET_INDICES:
                cv2.circle(frame, _px(res.face_landmarks[idx]), 2, (255, 220, 120), -1)

        return frame

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            finally:
                self._landmarker = None


def extract(
    frame: np.ndarray,
    model_path: Optional[Path | str] = None,
) -> np.ndarray:
    """Single-frame convenience helper matching Section 10.2 interface."""
    root = Path(__file__).resolve().parent.parent
    m_path = (
        Path(model_path)
        if model_path
        else root / "artifacts" / "mediapipe_models" / "holistic_landmarker.task"
    )
    extractor = HolisticExtractor(m_path, use_video_mode=False)
    try:
        return extractor.extract(frame).vector
    finally:
        extractor.close()
