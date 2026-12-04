"""End-to-end integration tests for SilentSpeak pipeline and privacy compliance."""

from pathlib import Path
import json
import shutil
import numpy as np
import pytest

from scripts.verify_privacy import verify_privacy
from silentspeak.collector import GestureSampleCollector
from silentspeak.database import SilentSpeakDB
from silentspeak.features import RAW_FEATURE_DIM, SEQ_LEN, normalize
from silentspeak.model import ONNXGestureClassifier, build_model, export_to_onnx
from silentspeak.postprocess import TemporalSmoother
from silentspeak.sentence_builder import SentenceBuilder

VOCAB_SRC = Path(__file__).resolve().parent.parent / "data" / "vocabulary.json"


@pytest.mark.requires_torch
def test_collector_and_pipeline_e2e(tmp_path: Path) -> None:
    vocab_path = tmp_path / "vocabulary.json"
    shutil.copy2(VOCAB_SRC, vocab_path)
    db = SilentSpeakDB(tmp_path / "ss.db")
    try:
        collector = GestureSampleCollector(tmp_path / "raw", vocab_path, db=db)
        seq = np.random.randn(SEQ_LEN, RAW_FEATURE_DIM).astype(np.float32)
        saved = collector.save_sequence(
            label="Pain",
            sequence=seq,
            signer_code="S01",
            domain="Hospital",
            phrase_text="I am in pain.",
        )
        assert saved.exists()
        assert collector.count_samples("Pain") == 1

        classes = ["Hello", "Pain"]
        classes_path = tmp_path / "classes.json"
        classes_path.write_text(json.dumps(classes), encoding="utf-8")

        model = build_model("cnn_bigru", input_dim=454, num_classes=2).eval()
        onnx_path = tmp_path / "model.onnx"
        export_to_onnx(model, onnx_path, seq_len=SEQ_LEN, input_dim=454)

        clf = ONNXGestureClassifier(onnx_path, classes_path)
        feat = normalize(seq)
        _, _, probs = clf.predict(feat)

        smoother = TemporalSmoother(
            confidence_threshold=0.0,
            margin_threshold=0.0,
            smoothing_window=3,
            majority_min_votes=2,
        )
        sb = SentenceBuilder(vocab_path, domain="Hospital", language="en")
        emitted = None
        for _ in range(3):
            res = smoother.update(probs, classes)
            if res.emitted_label:
                emitted = res.emitted_label
        assert emitted in classes
        phrase = sb.add_gesture(emitted)
        assert len(phrase) > 0
    finally:
        db.close()


def test_privacy_verification() -> None:
    assert verify_privacy() is True


@pytest.mark.requires_torch
def test_ten_sample_custom_gesture_generalizes_to_other_users() -> None:
    from scripts.prepare_dataset import augment_raw_sequence, perform_group_aware_split
    from scripts.train import train_architecture

    rng = np.random.default_rng(7)
    classes = ["Base_A", "Base_B", "Custom_Water"]

    def make_sign(cls_idx: int, offset_xy=(0.0, 0.0), scale=1.0, speed_phase=0.0) -> np.ndarray:
        seq = np.zeros((SEQ_LEN, 51, 3), dtype=np.float32)
        seq[:, 0] = [0.5, 0.25, 0.0]
        seq[:, 1] = [0.4, 0.40, 0.0]
        seq[:, 2] = [0.6, 0.40, 0.0]
        t = np.linspace(0.0, 1.0, SEQ_LEN, dtype=np.float32) + speed_phase
        if cls_idx == 0:
            seq[:, 30:51, 0] = 0.65 + 0.06 * np.sin(t)[:, None]
            seq[:, 30:51, 1] = 0.35
        elif cls_idx == 1:
            seq[:, 9:30, 0] = 0.35 - 0.06 * np.cos(t)[:, None]
            seq[:, 9:30, 1] = 0.45
        else:
            seq[:, 30:51, 0] = 0.52
            seq[:, 30:51, 1] = 0.28 + 0.08 * np.sin(2 * np.pi * t)[:, None]
        detected = np.any(seq != 0.0, axis=-1)
        seq[detected, 0] = (seq[detected, 0] - 0.5) * scale + 0.5 + offset_xy[0]
        seq[detected, 1] = (seq[detected, 1] - 0.4) * scale + 0.4 + offset_xy[1]
        seq[detected] += rng.normal(0.0, 0.004, size=seq[detected].shape).astype(np.float32)
        return seq.reshape(SEQ_LEN, RAW_FEATURE_DIM)

    X_list, y_list, grp_list = [], [], []
    for c in (0, 1):
        for g_idx in range(4):
            for _ in range(5):
                X_list.append(make_sign(c, offset_xy=(0.01 * g_idx, 0.0), scale=1.0 + 0.03 * g_idx))
                y_list.append(c)
                grp_list.append(f"SESSION_{g_idx}")

    # Only 10 samples from single admin user S01 for custom gesture
    for _ in range(10):
        X_list.append(make_sign(2, offset_xy=(0.0, 0.0), scale=1.0))
        y_list.append(2)
        grp_list.append("S01")

    X_raw = np.stack(X_list, axis=0)
    y_arr = np.array(y_list, dtype=np.int64)
    g_arr = np.array(grp_list)

    tr_idx, val_idx, _ = perform_group_aware_split(X_raw, y_arr, g_arr, seed=42)
    X_tr_raw, y_tr = X_raw[tr_idx], y_arr[tr_idx]
    aug_x, aug_y = [X_tr_raw], [y_tr]
    for cid in range(len(classes)):
        c_idx = np.where(y_tr == cid)[0]
        picks = rng.choice(c_idx, size=40, replace=True)
        aug_x.append(np.stack([augment_raw_sequence(X_tr_raw[i], rng, strong=True) for i in picks]))
        aug_y.append(np.full(40, cid, dtype=np.int64))

    X_train = normalize(np.concatenate(aug_x, axis=0))
    y_train = np.concatenate(aug_y, axis=0)
    X_val = normalize(X_raw[val_idx])
    y_val = y_arr[val_idx]

    model, _, _ = train_architecture(
        "tcn_1d", X_train, y_train, X_val, y_val, num_classes=len(classes), epochs=20, batch_size=16
    )

    # Simulate DIFFERENT user ("User B"): shifted position, different height/scale, shifted phase
    other_user_custom = normalize(
        np.stack(
            [make_sign(2, offset_xy=(-0.08, 0.06), scale=1.18, speed_phase=0.08) for _ in range(5)],
            axis=0,
        )
    )
    import torch

    with torch.no_grad():
        preds = torch.argmax(model(torch.from_numpy(other_user_custom)), dim=-1).numpy()
    assert np.mean(preds == 2) >= 0.80
