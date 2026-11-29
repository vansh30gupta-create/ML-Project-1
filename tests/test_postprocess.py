"""Unit tests for temporal smoothing, confidence filtering, and debounce."""

import numpy as np

from silentspeak.postprocess import TemporalSmoother, smooth


def test_low_confidence_rejected() -> None:
    smoother = TemporalSmoother(confidence_threshold=0.70, margin_threshold=0.10, majority_min_votes=2)
    probs = np.array([0.45, 0.35, 0.20], dtype=np.float32)
    res = smoother.update(probs, ["Hello", "Bank", "Hospital"])
    assert not res.is_confident
    assert res.emitted_label is None


def test_majority_vote_and_cooldown() -> None:
    smoother = TemporalSmoother(
        confidence_threshold=0.60,
        margin_threshold=0.10,
        smoothing_window=5,
        majority_min_votes=3,
        cooldown_frames=5,
    )
    classes = ["Hello", "Bank", "Hospital"]
    probs_hello = np.array([0.85, 0.10, 0.05], dtype=np.float32)

    r1 = smoother.update(probs_hello, classes)
    r2 = smoother.update(probs_hello, classes)
    r3 = smoother.update(probs_hello, classes)
    assert r1.emitted_label is None
    assert r2.emitted_label is None
    assert r3.emitted_label == "Hello"

    # Immediate next frame AND continued holding of the same sign must NOT re-emit
    for _ in range(25):
        r_hold = smoother.update(probs_hello, classes)
        assert r_hold.emitted_label is None

    # Only after lowering hand / idle frames can the same sign re-emit
    smoother.mark_idle()
    assert smoother.update(probs_hello, classes).emitted_label is None
    assert smoother.update(probs_hello, classes).emitted_label is None
    assert smoother.update(probs_hello, classes).emitted_label == "Hello"


def test_stateless_smooth() -> None:
    preds = [("Hello", 0.9), ("Hello", 0.8), ("Bank", 0.4), ("Hello", 0.75)]
    assert smooth(preds, confidence_threshold=0.65, min_votes=3) == "Hello"
    assert smooth([("Hello", 0.3), ("Bank", 0.2)], confidence_threshold=0.65, min_votes=2) is None
