"""Unit tests for wrist-relative and shoulder-relative feature engineering."""

import numpy as np
import pytest

from silentspeak.features import (
    ENGINEERED_FEATURE_DIM,
    RAW_FEATURE_DIM,
    SEQ_LEN,
    convert_258_to_153,
    normalize,
)


def _make_sample_frame(offset_xyz=(0.0, 0.0, 0.0), scale=1.0) -> np.ndarray:
    pts = np.zeros((51, 3), dtype=np.float32)
    pts[0] = [0.5, 0.25, 0.0]   # Nose
    pts[1] = [0.4, 0.4, 0.0]    # Left shoulder
    pts[2] = [0.6, 0.4, 0.0]    # Right shoulder
    pts[9:30] = np.linspace(0.25, 0.35, 63).reshape(21, 3)
    pts[30:51] = np.linspace(0.65, 0.75, 63).reshape(21, 3)
    detected = np.any(pts != 0.0, axis=-1)
    pts[detected] = pts[detected] * scale + np.array(offset_xyz, dtype=np.float32)
    return pts.flatten()


def test_normalize_shapes() -> None:
    single = _make_sample_frame()
    assert normalize(single).shape == (ENGINEERED_FEATURE_DIM,)

    seq = np.stack([_make_sample_frame() for _ in range(SEQ_LEN)], axis=0)
    assert normalize(seq).shape == (SEQ_LEN, ENGINEERED_FEATURE_DIM)

    batch = np.stack([seq, seq], axis=0)
    assert normalize(batch).shape == (2, SEQ_LEN, ENGINEERED_FEATURE_DIM)


def test_translation_and_scale_invariance() -> None:
    base = np.stack([_make_sample_frame() for _ in range(SEQ_LEN)], axis=0)
    shifted = np.stack(
        [_make_sample_frame(offset_xyz=(0.15, -0.1, 0.05), scale=1.4) for _ in range(SEQ_LEN)],
        axis=0,
    )
    f_base = normalize(base)
    f_shift = normalize(shifted)
    assert np.allclose(f_base, f_shift, atol=1e-4)


def test_legacy_258_conversion() -> None:
    legacy = np.ones((SEQ_LEN, 258), dtype=np.float32)
    conv = convert_258_to_153(legacy)
    assert conv.shape == (SEQ_LEN, RAW_FEATURE_DIM)
    assert normalize(legacy).shape == (SEQ_LEN, ENGINEERED_FEATURE_DIM)


def test_invalid_shape_raises() -> None:
    with pytest.raises(ValueError):
        normalize(np.zeros((10, 50), dtype=np.float32))
