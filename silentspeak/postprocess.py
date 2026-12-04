"""Temporal smoothing, confidence filtering, and debounce for SilentSpeak."""

from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Optional, Sequence
import numpy as np


@dataclass
class PredictionResult:
    label: str
    confidence: float
    margin: float
    is_confident: bool
    emitted_label: Optional[str] = None
    mean_recent_confidence: float = 0.0


class TemporalSmoother:
    """Applies confidence + margin gating, majority voting, and cooldown debounce."""

    def __init__(
        self,
        confidence_threshold: float = 0.65,
        margin_threshold: float = 0.12,
        smoothing_window: int = 7,
        majority_min_votes: int = 4,
        cooldown_frames: int = 15,
        confidence_alert_window: int = 20,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold
        self.smoothing_window = max(1, smoothing_window)
        self.majority_min_votes = max(1, majority_min_votes)
        self.cooldown_frames = max(0, cooldown_frames)

        self._history: Deque[str] = deque(maxlen=self.smoothing_window)
        self._prob_history: Deque[np.ndarray] = deque(maxlen=3)
        self._conf_history: Deque[float] = deque(maxlen=max(1, confidence_alert_window))
        self._last_emitted: Optional[str] = None
        self._cooldown_remaining: int = 0
        self._idle_streak: int = 0
        self.reset_after_idle_frames: int = 6

    def reset(self) -> None:
        self._history.clear()
        self._prob_history.clear()
        self._conf_history.clear()
        self._last_emitted = None
        self._cooldown_remaining = 0
        self._idle_streak = 0

    def mark_idle(self) -> None:
        """Clear active latch when hand is lowered so the same sign can be performed again."""
        self._history.clear()
        self._prob_history.clear()
        self._last_emitted = None
        self._cooldown_remaining = 0
        self._idle_streak = 0

    def update(self, probs: np.ndarray, classes: Sequence[str]) -> PredictionResult:
        """Evaluate a softmax probability vector and return smoothed prediction state."""
        probs_arr = np.asarray(probs, dtype=np.float32).flatten()
        if probs_arr.size == 0 or len(classes) != probs_arr.size:
            raise ValueError("Probability vector length must match classes length.")

        # Reset probability history cleanly if model hot-reloaded with a new class count
        if self._prob_history and self._prob_history[-1].shape != probs_arr.shape:
            self.reset()

        self._prob_history.append(probs_arr)
        if len(self._prob_history) > 1:
            smoothed_probs = np.mean(np.stack(list(self._prob_history), axis=0), axis=0)
        else:
            smoothed_probs = probs_arr

        sorted_idx = np.argsort(smoothed_probs)[::-1]
        top1_idx = int(sorted_idx[0])
        top1_conf = float(smoothed_probs[top1_idx])
        top2_conf = float(smoothed_probs[sorted_idx[1]]) if smoothed_probs.size > 1 else 0.0
        margin = top1_conf - top2_conf
        top1_label = str(classes[top1_idx])

        self._conf_history.append(top1_conf)
        mean_conf = float(np.mean(self._conf_history))

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        confident = (
            top1_conf >= self.confidence_threshold and margin >= self.margin_threshold
        )

        if not confident:
            self._history.append("__UNKNOWN__")
            self._idle_streak += 1
            if self._idle_streak >= self.reset_after_idle_frames:
                self._last_emitted = None
            return PredictionResult(
                label="Unknown / Listening",
                confidence=top1_conf,
                margin=margin,
                is_confident=False,
                emitted_label=None,
                mean_recent_confidence=mean_conf,
            )

        self._idle_streak = 0
        self._history.append(top1_label)
        valid_votes = [lbl for lbl in self._history if lbl != "__UNKNOWN__"]
        emitted: Optional[str] = None
        stable_label = top1_label

        if valid_votes:
            winner, votes = Counter(valid_votes).most_common(1)[0]
            stable_label = winner
            if votes >= self.majority_min_votes and winner != self._last_emitted:
                if self._cooldown_remaining == 0 or self._last_emitted is None:
                    emitted = winner
                    self._last_emitted = winner
                    self._cooldown_remaining = self.cooldown_frames

        return PredictionResult(
            label=stable_label,
            confidence=top1_conf,
            margin=margin,
            is_confident=True,
            emitted_label=emitted,
            mean_recent_confidence=mean_conf,
        )


def smooth(
    preds: Sequence[tuple[str, float]],
    confidence_threshold: float = 0.65,
    min_votes: int = 3,
) -> Optional[str]:
    """Stateless helper (Section 10.2) returning majority-voted label above threshold."""
    confident_labels = [
        lbl for lbl, conf in preds if conf >= confidence_threshold and lbl != "__UNKNOWN__"
    ]
    if not confident_labels:
        return None
    winner, count = Counter(confident_labels).most_common(1)[0]
    return winner if count >= min_votes else None
