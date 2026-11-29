"""Static ISL A-Z fingerspelling classifier (MobileNetV3 ONNX) and word builder."""

import json
from collections import Counter, deque
from pathlib import Path
from typing import Any, Deque, List, Optional, Sequence, Tuple
import cv2
import numpy as np


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def crop_hand_roi(
    bgr_frame: np.ndarray,
    hand_landmarks: Sequence[Any],
    pad_ratio: float = 0.28,
) -> Optional[np.ndarray]:
    """Extract square padded BGR hand crop from MediaPipe 21 hand landmarks."""
    if not hand_landmarks or len(hand_landmarks) < 21:
        return None
    h, w = bgr_frame.shape[:2]
    xs = [float(lm.x) * w for lm in hand_landmarks]
    ys = [float(lm.y) * h for lm in hand_landmarks]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    box_size = max(x_max - x_min, y_max - y_min, 20.0)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    half = 0.5 * box_size * (1.0 + pad_ratio * 2.0)

    x1 = max(0, int(cx - half))
    y1 = max(0, int(cy - half))
    x2 = min(w, int(cx + half))
    y2 = min(h, int(cy + half))
    if x2 - x1 < 12 or y2 - y1 < 12:
        return None
    return bgr_frame[y1:y2, x1:x2]


class AlphabetClassifier:
    """ONNX CPU classifier for static A-Z ISL hand crops."""

    def __init__(
        self,
        onnx_path: Path | str,
        classes_path: Path | str,
        image_size: int = 128,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.classes_path = Path(classes_path)
        self.image_size = image_size
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"Alphabet ONNX model not found: {self.onnx_path}")
        if not self.classes_path.exists():
            raise FileNotFoundError(f"Alphabet classes file not found: {self.classes_path}")

        with open(self.classes_path, "r", encoding="utf-8") as f:
            self.classes: List[str] = json.load(f)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, bgr_crop: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        chw = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        return ((chw - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)

    def predict(self, bgr_crop: np.ndarray) -> Tuple[str, float, np.ndarray]:
        tensor = self.preprocess(bgr_crop)
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0]
        probs = _softmax(logits)[0]
        idx = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx]), probs


class FingerspellingBuilder:
    """Smooths frame-level A-Z detections into stable fingerspelled words."""

    def __init__(
        self,
        confidence_threshold: float = 0.72,
        window_size: int = 7,
        min_votes: int = 5,
        cooldown_frames: int = 16,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self._history: Deque[str] = deque(maxlen=window_size)
        self.min_votes = min_votes
        self.cooldown_frames = cooldown_frames
        self._cooldown = 0
        self._last_letter: Optional[str] = None
        self.letters: List[str] = []

    def reset(self) -> None:
        self._history.clear()
        self._cooldown = 0
        self._last_letter = None
        self.letters.clear()

    def add_space(self) -> None:
        if self.letters and self.letters[-1] != " ":
            self.letters.append(" ")

    def backspace(self) -> None:
        if self.letters:
            self.letters.pop()

    @property
    def text(self) -> str:
        return "".join(self.letters)

    def update(self, letter: str, confidence: float) -> Optional[str]:
        if self._cooldown > 0:
            self._cooldown -= 1

        if confidence < self.confidence_threshold:
            self._history.append("__UNK__")
            return None

        self._history.append(letter)
        valid = [x for x in self._history if x != "__UNK__"]
        if not valid:
            return None
        winner, count = Counter(valid).most_common(1)[0]
        if count >= self.min_votes:
            if winner != self._last_letter or self._cooldown == 0:
                self.letters.append(winner)
                self._last_letter = winner
                self._cooldown = self.cooldown_frames
                return winner
        return None
